"""Stage 1 masked-language-model pretraining with DeepSpeed (ZeRO-2, BF16).

Slimmed from ``trainers/base.py`` + ``trainers/mlm.py`` of hyprag-attnres, keeping the path the
published runs took: DeepSpeed engine, torch AdamW with decay/no-decay groups, cosine schedule
with linear warmup over a ``schedule_num_epochs`` horizon, epoch-end validation, a standalone
HF export every ``save_epoch_model_every`` epochs, per-epoch recovery state and ``final_model``.
"""
import json
import os
import random
import re
import shutil
from contextlib import contextmanager
from pathlib import Path

import deepspeed
import numpy as np
import torch
import torch.distributed as dist
from datasets import load_dataset
from deepspeed.checkpoint.utils import clone_tensors_for_torch_save
from torch.optim import AdamW
from torch.utils.data import DataLoader, DistributedSampler
from torchmetrics import MeanMetric
from tqdm import tqdm
from transformers import DataCollatorForLanguageModeling, get_cosine_schedule_with_warmup

from .models import build_pretraining_model


def gather(t):
    """All-gather a tensor from every rank (concatenated along dim 0)."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return t
    if t.ndim == 0:
        t = t.unsqueeze(0)
    gathered = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, t)
    gathered[dist.get_rank()] = t
    return torch.cat(gathered, dim=0)


def param_groups(model, train_args):
    """Weight decay on every >=2-D, non-bias trainable tensor; none on biases, norms and scalars."""
    decay, no_decay = set(), set()
    named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    for name, param in named:
        if param.squeeze().ndim < 2 or "bias" in name:
            no_decay.add(name)
        else:
            decay.add(name)
    params = dict(named)
    return [
        {"params": [params[n] for n in sorted(decay)], "weight_decay": train_args.weight_decay, "lr": train_args.learning_rate},
        {"params": [params[n] for n in sorted(no_decay)], "weight_decay": 0.0, "lr": train_args.learning_rate},
    ]


class MLMTrainer:
    def __init__(self, config, ds_config: dict):
        self.config = config
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.set_seed(config.data_args.seed)

        self.tracker = self.init_wandb() if config.train_args.wandb else None
        self.print(json.dumps(config.model_dump(), indent=2))
        self.print(f"World size: {self.world_size}")

        built = build_pretraining_model(config.model_args)
        self.tokenizer = built["tokenizer"]
        model = built["model"].to("cuda")
        self.print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

        self.dataloaders = self.get_dataloaders()
        train_args = config.train_args
        optimizer = AdamW(
            param_groups(model, train_args), betas=(train_args.adam_beta1, train_args.adam_beta2), eps=train_args.eps
        )
        scheduler = self.get_scheduler(optimizer)

        ds_config = dict(ds_config)
        ds_config["steps_per_print"] = float("inf")
        ds_config["gradient_accumulation_steps"] = train_args.gradient_accumulation_steps
        ds_config["train_micro_batch_size_per_gpu"] = config.data_args.batch_size // self.world_size
        ds_config["train_batch_size"] = config.data_args.batch_size * train_args.gradient_accumulation_steps
        ds_config["gradient_clipping"] = train_args.max_grad_norm
        self.engine, self.optimizer, _, self.scheduler = deepspeed.initialize(
            model=model, config=ds_config, optimizer=optimizer, lr_scheduler=scheduler
        )

    # ------------------------------------------------------------------ utilities
    def print(self, msg):
        if self.rank == 0:
            print(msg, flush=True)

    def set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def log(self, metrics, step):
        if self.tracker is not None and self.rank == 0:
            self.tracker.log(metrics, step=step)

    def init_wandb(self):
        if self.rank != 0:
            return None
        import wandb

        train_args = self.config.train_args
        hyperparams = {
            f"{section}_{key}": value
            for section, params in self.config.model_dump().items()
            for key, value in params.items()
        }
        return wandb.init(
            project=train_args.wandb_project_name,
            name=train_args.wandb_run_name,
            mode=train_args.wandb_mode,
            config=hyperparams,
            settings=wandb.Settings(mode=train_args.wandb_mode, console="off"),
        )

    @contextmanager
    def main_process_first(self):
        if self.rank != 0:
            dist.barrier()
        yield
        if self.rank == 0:
            dist.barrier()

    # ------------------------------------------------------------------ data / schedule
    def get_dataloaders(self):
        data_args = self.config.data_args
        if data_args.batch_size % self.world_size != 0:
            raise ValueError(
                f"global micro-batch {data_args.batch_size} must be divisible by world size {self.world_size}"
            )
        per_rank_batch_size = data_args.batch_size // self.world_size

        with self.main_process_first():
            dataset = load_dataset(data_args.tokenized_dataset, split="train", revision=data_args.dataset_revision)
            dataset = dataset.shuffle(seed=data_args.seed)
            split = dataset.train_test_split(test_size=data_args.val_pct, seed=data_args.seed)
            train, val = split["train"], split["test"]

        if self.world_size > 1:
            train_sampler, val_sampler = DistributedSampler(train), DistributedSampler(val)
        else:
            train_sampler = val_sampler = None

        train_loader = DataLoader(
            train,
            batch_size=per_rank_batch_size,
            shuffle=train_sampler is None,
            num_workers=data_args.workers,
            collate_fn=DataCollatorForLanguageModeling(tokenizer=self.tokenizer, mlm_probability=data_args.mlm_prob),
            drop_last=True,
            persistent_workers=True,
            sampler=train_sampler,
        )
        val_loader = DataLoader(
            val,
            batch_size=per_rank_batch_size,
            shuffle=False,
            num_workers=data_args.workers,
            collate_fn=DataCollatorForLanguageModeling(tokenizer=self.tokenizer, mlm_probability=data_args.val_mlm_prob),
            drop_last=True,
            persistent_workers=True,
            sampler=val_sampler,
        )
        # Micro-batches per rank per epoch.
        self.steps_per_epoch = len(train_loader)
        return {"train": train_loader, "val": val_loader}

    def get_scheduler(self, optimizer):
        train_args = self.config.train_args
        schedule_epochs = train_args.schedule_num_epochs or train_args.num_epochs
        total_updates = self.steps_per_epoch * schedule_epochs // train_args.gradient_accumulation_steps
        self.print(
            f"LR schedule: cosine over {total_updates} optimizer updates ({schedule_epochs} epochs), "
            f"{train_args.warmup_steps} warmup updates; {train_args.num_epochs} epochs will run"
        )
        return get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=train_args.warmup_steps, num_training_steps=total_updates
        )

    # ------------------------------------------------------------------ checkpoints
    def save_model(self, output_dir):
        """Write a standalone HF export (config.json + pytorch_model.bin + tokenizer)."""
        unwrapped = self.engine.module
        if self.rank == 0:
            target = Path(output_dir)
            if target.exists():
                raise FileExistsError(f"Refusing to overwrite existing model export: {target}")
            temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
            state_dict = clone_tensors_for_torch_save(unwrapped.state_dict())
            unwrapped.save_pretrained(temporary, state_dict=state_dict, safe_serialization=False)
            self.tokenizer.save_pretrained(temporary)
            os.replace(temporary, target)
        dist.barrier()

    def save_state(self, output_dir):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.save_model(f"{output_dir}/model")
        self.engine.save_checkpoint(output_dir)
        torch.save(
            {
                "torch": torch.get_rng_state(),
                "numpy": np.random.get_state(),
                "random": random.getstate(),
                "cuda": torch.cuda.get_rng_state_all(),
            },
            f"{output_dir}/random_states_{self.rank}.pt",
        )
        dist.barrier()

        limit = self.config.train_args.save_total_limit
        parent = os.path.dirname(output_dir)
        if limit and self.rank == 0:
            states = [d for d in os.listdir(parent) if re.fullmatch(r"epoch_\d+", d)]
            states.sort(key=lambda d: int(d.split("_")[1]))
            for old in states[: max(0, len(states) - limit)]:
                shutil.rmtree(os.path.join(parent, old))
        dist.barrier()

    def load_state(self, input_dir):
        loaded, _ = self.engine.load_checkpoint(input_dir)
        if loaded is None:
            raise RuntimeError(f"DeepSpeed did not load checkpoint: {input_dir}")
        states = torch.load(f"{input_dir}/random_states_{self.rank}.pt", weights_only=False)
        torch.set_rng_state(states["torch"])
        np.random.set_state(states["numpy"])
        random.setstate(states["random"])
        torch.cuda.set_rng_state_all(states["cuda"])

    # ------------------------------------------------------------------ loops
    @torch.no_grad()
    def evaluate(self, step):
        model = self.engine
        model.eval()
        val_loss = MeanMetric(nan_strategy="error").to(model.device)
        for batch in tqdm(self.dataloaders["val"], desc="validation", disable=self.rank != 0):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            val_loss.update(gather(model(**batch).loss.detach().float()))
        loss = val_loss.compute()
        metrics = {"val_loss": loss.item(), "val_ppl": torch.exp(loss).item()}
        self.print(metrics)
        self.log(metrics, step)
        model.train()

    def train(self):
        train_args = self.config.train_args
        accum = train_args.gradient_accumulation_steps
        train_loader = self.dataloaders["train"]

        start_epoch = 0
        if train_args.checkpoint:
            name = Path(train_args.checkpoint.rstrip("/")).name
            if not re.fullmatch(r"epoch_\d+", name):
                raise ValueError("resume from an <output_dir>/epoch_N recovery checkpoint")
            self.load_state(train_args.checkpoint)
            start_epoch = int(name.split("_")[1]) + 1  # epoch_N is written after epoch N completes

        self.engine.train()
        for epoch in range(start_epoch, train_args.num_epochs):
            if isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(epoch)
            progress = tqdm(train_loader, desc=f"Epoch {epoch}", disable=self.rank != 0)
            for step, batch in enumerate(progress):
                batch = {k: v.to(self.engine.device) for k, v in batch.items()}
                output = self.engine(**batch)
                loss = output.loss

                nonfinite = (~torch.isfinite(loss.detach())).to(torch.int32)
                dist.all_reduce(nonfinite, op=dist.ReduceOp.MAX)
                if nonfinite.item():
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch} micro-step {step}")

                self.engine.backward(loss)
                self.engine.step()

                if step % (accum * train_args.log_every) == 0:
                    metrics = {"loss": gather(loss.detach().float()).mean().item()}
                    for key, value in (output.info or {}).items():
                        metrics[key] = gather(value.detach().float()).mean().item()
                    metrics["lr"] = self.scheduler.get_last_lr()[0]
                    updates = self.engine.global_steps
                    if self.rank == 0:
                        progress.set_postfix(loss=f"{metrics['loss']:.4f}", lr=f"{metrics['lr']:.2e}")
                    self.log(metrics, updates)

            self.evaluate(self.engine.global_steps)

            if train_args.output_dir is not None:
                if (epoch + 1) % train_args.save_epoch_model_every == 0:
                    self.save_model(f"{train_args.output_dir}/epoch_{epoch}_model")
                self.save_state(f"{train_args.output_dir}/epoch_{epoch}")

        if train_args.output_dir is not None:
            self.save_model(f"{train_args.output_dir}/final_model")
