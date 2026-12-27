"""Command-line arguments shared by train.py (HELM-D) and euc_deepseek.py (Euclidean baseline).

Defaults are the training recipe used for all runs; scripts/train.sh passes everything that differs
between runs explicitly.
"""
import argparse

from helm.modules.helm_d import RESIDUALS


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("true", "1", "yes", "y"):
        return True
    if v.lower() in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {v!r}")


parser = argparse.ArgumentParser()

# --- optimisation -----------------------------------------------------------------
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--lr", type=float, default=4e-4, help="peak learning rate (HELM-D 4e-4, Euclidean 2e-4)")
parser.add_argument("--min_lr_ratio", type=float, default=0.1, help="floor of the cosine schedule, as a fraction of --lr")
parser.add_argument("--warm_up_ratio", type=float, default=0.03, help="fraction of steps used for linear warm-up (HELM-D 0.03, Euclidean 0.06)")
parser.add_argument("--weight_decay", type=float, default=0.01)
parser.add_argument("--grad_clip", type=float, default=1.0)
parser.add_argument("--gradient_accumulation_steps", type=int, default=64,
                    help="micro-steps per optimizer step, per process. Keep num_processes * this = 128 "
                         "to keep the global batch at 128 sequences (scripts/train.sh does this for you)")
parser.add_argument("--find_unused_parameters", type=str2bool, default=True)

# --- data -------------------------------------------------------------------------
parser.add_argument("--data_path", type=str, required=True, help="tokenized Wikipedia built by helm/utils/prep_data.py")
parser.add_argument("--max_seq_len", type=int, default=2048)
parser.add_argument("--max_batch_size", type=int, default=4,
                    help="packing parameter, not a memory knob: each micro-batch is ONE packed row of "
                         "max_seq_len tokens drawn from round(max_batch_size * packing_ratio) documents. "
                         "Leave at 4")
parser.add_argument("--packing_ratio", type=float, default=3.0)
parser.add_argument("--vocab_size", type=int, default=128256, help="Llama-3.1 tokenizer vocabulary")

# --- checkpointing / logging ------------------------------------------------------
parser.add_argument("--CHECKPOINT_DIR", type=str, required=True)
parser.add_argument("--log_dir", type=str, required=True, help="TensorBoard dir (scalar train/loss)")
parser.add_argument("--save_every_steps", type=int, default=250,
                    help="checkpoint cadence; only the latest StepN.pt is kept")
parser.add_argument("--resume_from", type=str, default="",
                    help='checkpoint path, or "auto" for the latest StepN.pt in CHECKPOINT_DIR; empty = fresh')
parser.add_argument("--max_steps", type=int, default=0,
                    help="stop after this many optimizer steps (0 = the full epoch); for smoke tests")
parser.add_argument("--save_final", type=str2bool, default=True,
                    help="save a checkpoint when training stops; set False for smoke tests")
parser.add_argument("--abort_on_nan", type=str2bool, default=True,
                    help="exit (without saving) as soon as the loss is non-finite")

# --- HELM-D -----------------------------------------------------------------------
parser.add_argument("--arch", type=str, default="L6_W390_A6",
                    help="L{layers}_W{width}_A{heads}: 1x = L6_W390_A6, 2x = L6_W780_A12")
parser.add_argument("--residual", type=str, default="lresnet", choices=RESIDUALS)
parser.add_argument("--attn_value_centroid_fp32", type=str2bool, default=True,
                    help="run the attention-weighted Lorentzian centroid over the value vectors in fp32 "
                         "(autocast off), cast back afterwards; scores, softmax and head merge unchanged. "
                         "On by default; pass False for the original all-bf16 path")
parser.add_argument("--grad_checkpoint", type=str2bool, default=False,
                    help="activation checkpointing per decoder block: recompute activations in the "
                         "backward pass (same numerics, ~1/3 more compute, much less memory)")
parser.add_argument("--uniform", type=str2bool, default=False,
                    help="lattnres/tangentattnres only: fixed 1/l weights, no learnable scorer (uniform-weight ablation)")

parser.add_argument("--memory_saving_history", type=str2bool, default=False,
                    help="lattnres/tangentattnres only: store each layer output once and recompute the stacked history in backward")

# --- Euclidean DeepSeek-V3 (euc_deepseek.py) --------------------------------------
parser.add_argument("--dim", type=int, default=384)
parser.add_argument("--inter_dim", type=int, default=1536)
parser.add_argument("--moe_inter_dim", type=int, default=768)
parser.add_argument("--n_heads", type=int, default=6)
parser.add_argument("--n_layers", type=int, default=6)
parser.add_argument("--n_dense_layers", type=int, default=1)
parser.add_argument("--n_routed_experts", type=int, default=4)
parser.add_argument("--n_shared_experts", type=int, default=1)
parser.add_argument("--n_activated_experts", type=int, default=2)
parser.add_argument("--n_expert_groups", type=int, default=1)
parser.add_argument("--n_limited_groups", type=int, default=1)
parser.add_argument("--score_func", type=str, default="softmax")
parser.add_argument("--route_scale", type=float, default=1.0)
parser.add_argument("--bias_update_speed", type=float, default=0.005)
parser.add_argument("--seq_bal_alpha", type=float, default=1e-4)
parser.add_argument("--q_lora_rank", type=int, default=0)
parser.add_argument("--kv_lora_rank", type=int, default=64)
parser.add_argument("--qk_nope_head_dim", type=int, default=32)
parser.add_argument("--qk_rope_head_dim", type=int, default=16)
parser.add_argument("--v_head_dim", type=int, default=32)
parser.add_argument("--original_seq_len", type=int, default=2048)
parser.add_argument("--rope_theta", type=float, default=10000.0)
parser.add_argument("--rope_factor", type=float, default=40.0)
parser.add_argument("--beta_fast", type=int, default=32)
parser.add_argument("--beta_slow", type=int, default=1)
parser.add_argument("--euc_attnres", type=str2bool, default=False,
                    help="replace the additive residuals with EucAttnRes (DeepSeek-V3-AttnRes)")
