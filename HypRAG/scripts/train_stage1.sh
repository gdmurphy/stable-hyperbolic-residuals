#!/usr/bin/env bash
# Stage 1 pretraining on the GPUs of this machine (or, with the usual torchrun rendezvous
# variables, across nodes).
#
#   bash scripts/train_stage1.sh <model> [extra train.py args...]
#
#   <model>: h756-lresnet | h756-tangentattnres | h1512-lresnet | h1512-tangentattnres
#
# Environment (all optional):
#   NPROC_PER_NODE   GPUs per node                       (default: all visible GPUs)
#   NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT          multi-node rendezvous (default: 1 node)
#   MICRO_BATCH      sequences per GPU per forward pass  (default: config as written, 96 global)
#   OUTPUT_DIR       run directory                       (default: runs/<model>)
#
# 480 sequences per optimizer update are kept whatever MICRO_BATCH and GPU count you choose:
# NNODES * NPROC_PER_NODE * MICRO_BATCH must divide 480.
set -euo pipefail

MODEL="${1:?usage: train_stage1.sh <model> [extra train.py args]}"
shift
cd "$(dirname "$0")/.."
CONFIG="configs/stage1/${MODEL}.yaml"
[ -f "$CONFIG" ] || { echo "no such config: $CONFIG" >&2; exit 1; }

NPROC_PER_NODE="${NPROC_PER_NODE:-$(python -c 'import torch; print(torch.cuda.device_count())')}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/${MODEL}}"

ARGS=(--config="$CONFIG" --train_args.output_dir="$OUTPUT_DIR")
if [ -n "${MICRO_BATCH:-}" ]; then
  ARGS+=(--micro_batch_size_per_gpu="$MICRO_BATCH")
fi

exec torchrun \
  --nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node="$NPROC_PER_NODE" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  train.py "${ARGS[@]}" "$@"
