#!/bin/bash
# Two-phase MLM + NSP pre-training of one model.
#
#   bash scripts/pretrain.sh <residual> <scale>
#     residual: lresnet | lattnres | tangentres | tangentattnres
#     scale:    1x | 2x | 4x
#
#   phase 1: seq 128, 30000 steps, LR 2e-3     phase 2: seq 512, 3000 steps, LR 2e-4
#   global batch 1024 in both phases, fp32, seed 12439
#
# Output: $OUT_DIR/pretrain/<residual>_<scale>/checkpoints/ckpt_33000.pt (the final
# checkpoint, the one fine-tuned on GLUE), plus phase{1,2}.log.
#
# Uses every GPU visible on this machine (restrict with CUDA_VISIBLE_DEVICES). The
# per-GPU batch is derived from GLOBAL_BATCH / total GPUs, so the optimisation is
# the same on any GPU count; only the gradient-accumulation depth changes.
#
# Environment:
#   GLOBAL_BATCH      sequences per optimizer step (default 1024; do not change to reproduce)
#   MICRO_BATCH_P1    sequences per GPU per forward pass in phase 1
#   MICRO_BATCH_P2    same for phase 2
#                     (defaults 32/8 at 1x, which fit 48 GB, and 16/4 at 2x/4x, run on
#                      180 GB B200s; lower them if you run out of memory -- this does not
#                      change results)
#   NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT
#                     multi-node: run this script once per node with the same values
#                     (default single node)
#   CORPUS_DIR, OUT_DIR   see scripts/common.sh
#   MAX_STEPS_P1, MAX_STEPS_P2, CKPT_EVERY
#                     30000 / 3000 / 500; change only for smoke tests
#
# Resumable: checkpoints are written atomically every 500 steps and the two most
# recent are kept. Re-running the same command resumes from the latest one, in
# either phase. An interrupt loses at most 500 steps.
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ $# -eq 2 ] || { sed -n 2,6p "$0"; exit 1; }
resolve_model "$1" "$2"

GLOBAL_BATCH=${GLOBAL_BATCH:-1024}
if [ "$SCALE" = "1x" ]; then
    MICRO_BATCH_P1=${MICRO_BATCH_P1:-32}; MICRO_BATCH_P2=${MICRO_BATCH_P2:-8}
else
    MICRO_BATCH_P1=${MICRO_BATCH_P1:-16}; MICRO_BATCH_P2=${MICRO_BATCH_P2:-4}
fi
MAX_STEPS_P1=${MAX_STEPS_P1:-30000}
MAX_STEPS_P2=${MAX_STEPS_P2:-3000}
CKPT_EVERY=${CKPT_EVERY:-500}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}

RUN_DIR=$OUT_DIR/pretrain/$TAG
CKPT_DIR=$RUN_DIR/checkpoints
DATA_P1=$CORPUS_DIR/hdf5_seq128_pred20
DATA_P2=$CORPUS_DIR/hdf5_seq512_pred80
FINAL_CKPT=$CKPT_DIR/ckpt_$(( MAX_STEPS_P1 + MAX_STEPS_P2 )).pt

if [ -f "$FINAL_CKPT" ]; then
    echo "already complete: $FINAL_CKPT"; exit 0
fi

GPUS_PER_NODE=$(count_gpus)
[ "$GPUS_PER_NODE" -ge 1 ] || { echo "ERROR: no CUDA device visible"; exit 1; }
WORLD=$(( GPUS_PER_NODE * NNODES ))
if [ $(( GLOBAL_BATCH % WORLD )) -ne 0 ]; then
    echo "ERROR: GLOBAL_BATCH=$GLOBAL_BATCH is not divisible by $WORLD GPUs"; exit 1
fi
BATCH=$(( GLOBAL_BATCH / WORLD ))              # sequences per GPU per optimizer step

# run_pretraining.py takes --train_batch_size = per-GPU batch per optimizer step and
# divides it by --gradient_accumulation_steps to get the micro-batch.
accum_for() {   # accum_for <micro batch>
    local mb=$(( $1 < BATCH ? $1 : BATCH ))
    if [ $(( BATCH % mb )) -ne 0 ]; then
        echo "ERROR: per-GPU batch $BATCH is not divisible by micro-batch $mb" >&2; return 1
    fi
    echo $(( BATCH / mb ))
}
ACCUM_P1=$(accum_for "$MICRO_BATCH_P1")
ACCUM_P2=$(accum_for "$MICRO_BATCH_P2")

for d in "$DATA_P1" "$DATA_P2"; do
    ls "$d"/*.hdf5 >/dev/null 2>&1 || { echo "ERROR: no HDF5 shards in $d (run scripts/prepare_pretraining_data.sh)"; exit 1; }
done
mkdir -p "$CKPT_DIR"

echo "=== pre-training $TAG ==="
echo "config: $CONFIG_FILE   residual flag: ${RESIDUAL_FLAG:-<none: LResNet>}"
echo "GPUs: $GPUS_PER_NODE x $NNODES node(s) = $WORLD   global batch: $GLOBAL_BATCH ($BATCH per GPU)"
echo "micro-batch/accumulation: phase 1 $(( BATCH / ACCUM_P1 ))x$ACCUM_P1, phase 2 $(( BATCH / ACCUM_P2 ))x$ACCUM_P2"
echo "output: $RUN_DIR"

latest_step() {
    local best=-1 f s
    for f in "$CKPT_DIR"/ckpt_*.pt; do
        [ -e "$f" ] || continue
        s=${f##*/ckpt_}; s=${s%.pt}
        [[ "$s" =~ ^[0-9]+$ ]] && [ "$s" -gt "$best" ] && best=$s
    done
    echo $best
}

launch() {
    torchrun --nnodes "$NNODES" --node_rank "$NODE_RANK" --nproc_per_node "$GPUS_PER_NODE" \
        --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" \
        "$REPO/run_pretraining.py" \
        --output_dir "$CKPT_DIR" --config_file "$CONFIG_FILE" \
        --bert_model bert-base-uncased --train_batch_size "$BATCH" \
        --warmup_proportion 0.1 --weight_decay 0.3 --poly_degree 1 --max_grad_norm 1 \
        --num_steps_per_checkpoint "$CKPT_EVERY" --seed 12439 --log_freq 10 --do_train \
        $RESIDUAL_FLAG "$@"
}

LATEST=$(latest_step)
if [ "$LATEST" -lt "$MAX_STEPS_P1" ]; then
    if [ "$LATEST" -ge 0 ]; then
        RESUME="--resume_from_checkpoint"; echo "=== phase 1 (resuming from step $LATEST) ==="
    else
        RESUME="";                         echo "=== phase 1 (fresh start) ==="
    fi
    launch --input_dir "$DATA_P1" --max_seq_length 128 --max_predictions_per_seq 20 \
        --max_steps $MAX_STEPS_P1 --learning_rate 2e-3 \
        --gradient_accumulation_steps "$ACCUM_P1" $RESUME \
        --json-summary "$RUN_DIR/dllogger_phase1.json" 2>&1 | tee -a "$RUN_DIR/phase1.log"
fi

LATEST=$(latest_step)
[ "$LATEST" -ge "$MAX_STEPS_P1" ] || { echo "ERROR: phase 1 did not finish (latest step $LATEST)"; exit 1; }
echo "=== phase 2 (from step $LATEST) ==="
launch --input_dir "$DATA_P2" --max_seq_length 512 --max_predictions_per_seq 80 \
    --max_steps $MAX_STEPS_P2 --learning_rate 2e-4 \
    --gradient_accumulation_steps "$ACCUM_P2" \
    --phase2 --phase1_end_step $MAX_STEPS_P1 --resume_from_checkpoint \
    --json-summary "$RUN_DIR/dllogger_phase2.json" 2>&1 | tee -a "$RUN_DIR/phase2.log"

[ -f "$FINAL_CKPT" ] || { echo "ERROR: phase 2 did not produce $FINAL_CKPT"; exit 1; }
echo "=== done: $FINAL_CKPT ==="
