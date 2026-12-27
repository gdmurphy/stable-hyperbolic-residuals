#!/usr/bin/env bash
# Train one run on however many GPUs this machine has.
#
#   scripts/train.sh <run>          # e.g. helm_d_2x_tangentattnres; see `python runs.py list`
#
# Environment (all optional):
#   NUM_GPUS    GPUs to use (default: all visible). Must divide 128.
#   DATA_PATH   tokenized Wikipedia from scripts/prep_data.sh (default: data/wiki_dataset)
#   OUT_DIR     where <run>/ckpt and <run>/tb go (default: outputs)
#   PORT        torch.distributed port (default: 29500)
#   EXTRA_ARGS  extra train.py flags appended last, e.g. "--max_steps 3 --save_final False"
#
# The global batch is 128 packed sequences of 2048 tokens per optimizer step
# (2 GPUs x 64 accumulation steps x 1 sequence). This script keeps that fixed by
# setting gradient_accumulation_steps = 128 / NUM_GPUS, so the number of optimizer
# steps, the LR schedule and the data consumed per step are the same on any GPU count.
# Re-running the same command resumes from the latest checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."

RUN=${1:?usage: scripts/train.sh <run>   (python runs.py list)}
ARGS=$(python runs.py args "${RUN}")
ENTRY=$(python runs.py entry "${RUN}")

NUM_GPUS=${NUM_GPUS:-$(python -c "import torch; print(torch.cuda.device_count())")}
if [ "${NUM_GPUS}" -lt 1 ]; then echo "no CUDA GPUs visible" >&2; exit 1; fi
if [ $((128 % NUM_GPUS)) -ne 0 ]; then echo "NUM_GPUS=${NUM_GPUS} must divide 128" >&2; exit 1; fi
ACCUM=$((128 / NUM_GPUS))

DATA_PATH=${DATA_PATH:-data/wiki_dataset}
OUT_DIR=${OUT_DIR:-outputs}
CKPT_DIR=${OUT_DIR}/${RUN}/ckpt
TB_DIR=${OUT_DIR}/${RUN}/tb
mkdir -p "${CKPT_DIR}" "${TB_DIR}"

MULTI=()
[ "${NUM_GPUS}" -gt 1 ] && MULTI=(--multi_gpu)

echo "run=${RUN} entry=${ENTRY} gpus=${NUM_GPUS} grad_accum=${ACCUM}"
echo "args: ${ARGS}"
export TOKENIZERS_PARALLELISM=false

# shellcheck disable=SC2086  # ARGS is a flag list
accelerate launch "${MULTI[@]}" \
    --num_processes "${NUM_GPUS}" --num_machines 1 \
    --mixed_precision bf16 --dynamo_backend no \
    --main_process_port "${PORT:-29500}" \
  "${ENTRY}" ${ARGS} \
    --gradient_accumulation_steps "${ACCUM}" \
    --max_batch_size 4 \
    --max_seq_len 2048 \
    --data_path "${DATA_PATH}" \
    --CHECKPOINT_DIR "${CKPT_DIR}" \
    --log_dir "${TB_DIR}" \
    --save_every_steps 250 \
    --resume_from auto \
    ${EXTRA_ARGS:-}
