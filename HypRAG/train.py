#!/usr/bin/env python3
"""Stage 1 MLM pretraining entry point.

Launch with any torch.distributed launcher, one process per GPU, e.g.

    torchrun --nproc_per_node=8 train.py --config=configs/stage1/h756-lresnet.yaml \
        --micro_batch_size_per_gpu=4 --train_args.output_dir=runs/h756-lresnet

Any config field can be overridden as ``--<section>.<field>=<value>``.

``--micro_batch_size_per_gpu`` makes the recipe hardware-independent: the sequences per
optimizer update (data_args.batch_size * train_args.gradient_accumulation_steps = 480 in every
published recipe) are held fixed, and gradient accumulation absorbs whatever micro-batch and
GPU count you use. Without it, the config's batch_size (a *global* micro-batch, 96 = 3 per GPU
on the original 32 GPUs) and accumulation (5) are used as written.
"""
import datetime
import json
import os
from pathlib import Path

import deepspeed
import fire
import torch
import torch.distributed as dist

from hyprag.config import read_config, resolve_batching
from hyprag.trainer import MLMTrainer

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DS_CONFIG = REPO_ROOT / "configs" / "deepspeed.json"


def apply_overrides(config, overrides):
    """Apply ``section.field=value`` overrides, then validate the result as a whole."""
    values = config.model_dump()
    for key, value in overrides.items():
        section, _, field = key.partition(".")
        if section not in values or field not in values[section]:
            raise ValueError(f"Unknown config key {key}")
        values[section][field] = value
    return type(config)(**values)


def main(config, deepspeed_config=str(DEFAULT_DS_CONFIG), micro_batch_size_per_gpu=None, local_rank=None, **overrides):
    config = apply_overrides(read_config(config), overrides)
    with open(deepspeed_config) as handle:
        ds_config = json.load(handle)

    deepspeed.init_distributed(dist_backend="nccl", timeout=datetime.timedelta(hours=2))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))

    per_update = resolve_batching(config, dist.get_world_size(), micro_batch_size_per_gpu)
    if dist.get_rank() == 0:
        print(
            f"[hyprag] {dist.get_world_size()} ranks x {config.data_args.batch_size // dist.get_world_size()} "
            f"sequences x {config.train_args.gradient_accumulation_steps} accumulation = {per_update} "
            f"sequences per optimizer update",
            flush=True,
        )

    MLMTrainer(config, ds_config).train()
    dist.destroy_process_group()


if __name__ == "__main__":
    torch.set_printoptions(sci_mode=False)
    fire.Fire(main)
