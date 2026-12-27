"""Train HELM-D with a chosen residual connection (launch with `accelerate launch`, see
scripts/train.sh). The Euclidean DeepSeek-V3 baseline has its own entrypoint,
euc_deepseek.py."""
import math
import os
import sys

import torch
import torch.nn as nn
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoTokenizer

from config.args import parser
from helm.hypercore.manifolds import Lorentz
from helm.hypercore.nn.attention.lorentz_former_conv import LorentzMultiheadAttention
from helm.modules.helm_d import LTransformerDecoder
from helm.utils.train_util import prepare_accelerator, prepare_data, resolve_resume_path, save_checkpoint_both

TOKENIZER = "meta-llama/Llama-3.1-8B"


def train(args, tokenizer):
    tokenizer.pad_token = tokenizer.eos_token
    CHECKPOINT_DIR = args.CHECKPOINT_DIR

    print("Initializing training...")
    # gradient_as_bucket_view: DDP's gradient buckets alias .grad instead of holding a
    # second copy (saves 4 bytes/param; numerics unchanged)
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters, broadcast_buffers=True,
                                               gradient_as_bucket_view=True)
    gradient_accumulation_steps = args.gradient_accumulation_steps
    accelerator = Accelerator(gradient_accumulation_steps=gradient_accumulation_steps, kwargs_handlers=[ddp_kwargs])
    set_seed(args.seed, device_specific=True)

    # With broken CUDA, accelerate silently falls back to CPU and crawls; fail loudly.
    if accelerator.device.type != "cuda":
        raise RuntimeError(f"accelerator.device is {accelerator.device}, not cuda")

    print(f"Loading model: arch={args.arch} residual={args.residual} uniform={args.uniform} "
          f"attn_value_centroid_fp32={args.attn_value_centroid_fp32} grad_checkpoint={args.grad_checkpoint}")
    # must be set before the attention modules are constructed
    LorentzMultiheadAttention.fp32_value_centroid_default = bool(args.attn_value_centroid_fp32)
    decoder = LTransformerDecoder(
        Lorentz(1.0), Lorentz(1.0), Lorentz(1.0),
        args.arch, args.vocab_size, args.max_seq_len,
        residual=args.residual, uniform=args.uniform,
        history="shared" if args.memory_saving_history else "stack",
        grad_checkpoint=args.grad_checkpoint,
    )
    num_params = sum(p.numel() for p in decoder.parameters())
    print(f"Total parameters: {num_params:,}")
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    train_dataloader = prepare_data(tokenizer, args)
    print("Dataset loaded and DataLoader prepared.")

    train_dataloader, decoder, scheduler_euc, scheduler_hyp, optimizer = prepare_accelerator(accelerator, train_dataloader, decoder, args)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    global_step = 0
    resume_path = resolve_resume_path(args.resume_from, CHECKPOINT_DIR)
    if resume_path is not None:
        print(f"Resuming from checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        accelerator.unwrap_model(decoder).load_state_dict(ckpt["model_state_dict"])
        for opt, sd in zip(optimizer.optimizer, ckpt["optimizer_state_dict"]):
            opt.load_state_dict(sd)
        scheduler_hyp.load_state_dict(ckpt["scheduler_hyp_state_dict"])
        scheduler_euc.load_state_dict(ckpt["scheduler_euc_state_dict"])
        global_step = int(ckpt["global_step"])
        if global_step >= math.ceil(len(train_dataloader) / gradient_accumulation_steps):
            print(f"Run already complete at global_step={global_step}; nothing to do.")
            return
        skip_batches = global_step * gradient_accumulation_steps
        train_dataloader = accelerator.skip_first_batches(train_dataloader, skip_batches)
        print(f"Resumed at global_step={global_step}; skipping {skip_batches} dataloader batches")
    elif args.resume_from:
        print(f"resume_from={args.resume_from!r} but no checkpoint found; starting fresh")

    print('Training started...')
    writer = SummaryWriter(log_dir=args.log_dir) if accelerator.is_main_process else None

    decoder.train()
    avg_loss = 0.0
    grad_norm = None
    total_steps = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    print(f"{total_steps} optimizer steps remaining ({accelerator.num_processes} processes x "
          f"{gradient_accumulation_steps} accumulation steps per update)")
    progress_bar = tqdm(range(total_steps), unit="update")
    for batch in train_dataloader:
        # skip_first_batches past the end of the data (resuming a finished run) yields None
        if batch is None:
            continue
        seq_ids = batch["sequence_id"]
        same_doc = seq_ids.unsqueeze(1) == seq_ids.unsqueeze(2)
        block_mask = ~same_doc
        with accelerator.accumulate(decoder):
            input_ids = batch["input_ids"]
            labels = batch["labels"]
            logits = decoder(input_ids, attn_mask=block_mask)
            loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
            accelerator.backward(loss)
            avg_loss += loss.item()

            if accelerator.sync_gradients:
                grad_norm = accelerator.clip_grad_norm_(decoder.parameters(), args.grad_clip)
                optimizer.step()
                scheduler_euc.step()
                scheduler_hyp.step()
                optimizer.zero_grad()

                gathered_loss = accelerator.gather(torch.tensor(avg_loss, device=accelerator.device))
                mean_loss = gathered_loss.mean().item() / accelerator.gradient_accumulation_steps
                avg_loss = 0.0

                if writer is not None:
                    writer.add_scalar("train/loss", mean_loss, global_step)
                    writer.add_scalar("train/lr_euc", scheduler_euc.get_last_lr()[0], global_step)
                    writer.add_scalar("train/lr_hyp", scheduler_hyp.get_last_lr()[0], global_step)
                    if grad_norm is not None:
                        writer.add_scalar("train/grad_norm", float(grad_norm), global_step)
                progress_bar.set_postfix({"Batch Loss": f"{mean_loss:.4f}"})

                # mean_loss is gathered, so every rank exits together (no NCCL hang)
                # and before the save path (no NaN checkpoint).
                if args.abort_on_nan and not math.isfinite(mean_loss):
                    if accelerator.is_main_process:
                        print(f"Loss is non-finite ({mean_loss}) at global_step={global_step}; aborting (--abort_on_nan).")
                    sys.exit(1)
                global_step += 1
                if global_step <= 2 or global_step % 50 == 0:
                    # peak since start, per rank: the number to watch when adapting to new GPUs
                    gib = torch.cuda.max_memory_allocated() / 2**30
                    rsv = torch.cuda.max_memory_reserved() / 2**30
                    print(f"[mem] step {global_step} rank {accelerator.process_index}: "
                          f"peak allocated {gib:.1f} GiB, peak reserved {rsv:.1f} GiB", flush=True)

                if global_step == 100 or (args.save_every_steps > 0 and global_step % args.save_every_steps == 0):
                    save_checkpoint_both(accelerator, decoder, optimizer, scheduler_euc, scheduler_hyp, CHECKPOINT_DIR, global_step)
                    accelerator.wait_for_everyone()
                progress_bar.update(1)
                if args.max_steps > 0 and global_step >= args.max_steps:
                    print(f"--max_steps {args.max_steps} reached")
                    break
    if args.save_final:
        save_checkpoint_both(accelerator, decoder, optimizer, scheduler_euc, scheduler_hyp, CHECKPOINT_DIR, global_step)


def main() -> None:
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, token=os.environ.get("HF_TOKEN"))
    tokenizer.pad_token = tokenizer.eos_token
    train(args, tokenizer)


if __name__ == "__main__":
    main()
