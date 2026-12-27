#!/bin/bash
# GLUE fine-tuning sweep for one pre-trained model.
#
#   bash scripts/finetune_glue.sh <residual> <scale> [checkpoint]
#     residual:   lresnet | lattnres | tangentres | tangentattnres
#     scale:      1x | 2x | 4x
#     checkpoint: default $OUT_DIR/pretrain/<residual>_<scale>/checkpoints/ckpt_33000.pt
#
# Sweep: 8 tasks x LR {1,2,3,4,5}e-5 x seeds {0,1,2} = 120 fine-tuning runs ("cells"),
# each 3 epochs, seq 128, batch 32, weight decay 0.01, warmup 0.1. Each cell writes
# $OUT_DIR/glue/<residual>_<scale>/<task>/lr<LR>_seed<S>/{run.log,results.json}.
# Summarise with scripts/summarize_glue.py.
#
# Each cell uses one GPU. One worker is started per visible GPU (restrict with
# CUDA_VISIBLE_DEVICES) and the workers split the cells between them.
#
# Environment:
#   TASKS        subset of tasks (default "cola sst-2 mrpc sts-b qqp qnli rte mnli")
#   NUM_JOBS / JOB_INDEX
#                split the sweep across several machines or cluster jobs: this
#                invocation only runs cells c with c % NUM_JOBS == JOB_INDEX.
#   GLUE_DATA, OUT_DIR   see scripts/common.sh
#
# Resumable: a cell is marked done only after it exits cleanly; re-running the same
# command skips finished cells and re-runs anything interrupted.
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ $# -ge 2 ] || { sed -n 2,7p "$0"; exit 1; }
resolve_model "$1" "$2"
CKPT=${3:-$OUT_DIR/pretrain/$TAG/checkpoints/ckpt_33000.pt}

TASKS=(${TASKS:-cola sst-2 mrpc sts-b qqp qnli rte mnli})
LRS=(1e-5 2e-5 3e-5 4e-5 5e-5)
SEEDS=(0 1 2)
NUM_JOBS=${NUM_JOBS:-1}
JOB_INDEX=${JOB_INDEX:-0}
RESULTS=$OUT_DIR/glue/$TAG

# Only the final pre-training checkpoint loads here: intermediate ones embed the
# live DataLoader and cannot be unpickled with torch's weights_only default.
[ -f "$CKPT" ] || { echo "ERROR: checkpoint not found: $CKPT"; exit 1; }
for t in "${TASKS[@]}"; do
    [ -d "$GLUE_DATA/$t" ] || { echo "ERROR: $GLUE_DATA/$t missing (run scripts/prepare_glue_data.py)"; exit 1; }
done

# Visible GPUs: honour CUDA_VISIBLE_DEVICES if set, else enumerate all.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
else
    n=$(count_gpus); GPUS=(); for (( g=0; g<n; g++ )); do GPUS+=("$g"); done
fi
[ ${#GPUS[@]} -ge 1 ] || { echo "ERROR: no CUDA device visible"; exit 1; }

# This job's cells, as "task lr seed" lines.
CELLS=(); c=0
for t in "${TASKS[@]}"; do for lr in "${LRS[@]}"; do for s in "${SEEDS[@]}"; do
    [ $(( c % NUM_JOBS )) -eq "$JOB_INDEX" ] && CELLS+=("$t $lr $s")
    c=$(( c + 1 ))
done; done; done

echo "=== GLUE sweep $TAG: ${#CELLS[@]} cells on ${#GPUS[@]} GPU(s) [${GPUS[*]}] ==="
echo "checkpoint: $CKPT"
echo "results:    $RESULTS"

run_cell() {   # run_cell <gpu> <task> <lr> <seed>
    local gpu=$1 task=$2 lr=$3 seed=$4
    local out=$RESULTS/$task/lr${lr}_seed${seed}
    [ -f "$out/.done" ] && { echo "[gpu $gpu] skip $task lr=$lr seed=$seed (done)"; return 0; }
    mkdir -p "$out"; rm -f "$out/results.json"
    # evaluate on dev roughly every ~1/40 epoch (small tasks) to ~1/10 epoch (large)
    local eval_step
    case $task in
        rte) eval_step=8 ;;    mnli) eval_step=1227 ;;  qqp) eval_step=1137 ;;
        qnli) eval_step=200 ;; sst-2) eval_step=210 ;;  cola) eval_step=26 ;;
        mrpc) eval_step=11 ;;  sts-b) eval_step=18 ;;
    esac
    echo "[gpu $gpu] run  $task lr=$lr seed=$seed  ($(date +%T))"
    if ( cd "$REPO" && CUDA_VISIBLE_DEVICES=$gpu python run_glue.py \
            --task_name "$task" --do_train --do_eval --do_lower_case \
            --data_dir "$GLUE_DATA/$task" --output_dir "$out" \
            --init_checkpoint "$CKPT" --config_file "$CONFIG_FILE" --vocab_file "$VOCAB" \
            --bert_model bert-base-uncased \
            --train_batch_size 32 --eval_batch_size 32 --gradient_accumulation_steps 1 \
            --max_seq_length 128 --num_train_epochs 3 --max_steps -1.0 \
            --learning_rate "$lr" --warmup_proportion 0.1 --weight_decay 0.01 \
            --max_grad_norm 1 --margin 10 --seed "$seed" --eval_step "$eval_step" \
            --skip_checkpoint $RESIDUAL_FLAG ) > "$out/run.log" 2>&1 \
       && [ -f "$out/results.json" ]; then
        touch "$out/.done"
        echo "[gpu $gpu] done $task lr=$lr seed=$seed  $(grep -o '"best_result": [0-9.]*' "$out/results.json")"
    else
        echo "[gpu $gpu] FAIL $task lr=$lr seed=$seed  (see $out/run.log)"
        return 1
    fi
}

# Worker w runs cells w, w+G, w+2G, ... on GPU GPUS[w]. Consecutive cells share a
# task, so striding spreads the long tasks (qqp, mnli) evenly over the workers.
pids=()
for w in "${!GPUS[@]}"; do
    (
        fails=0
        for (( i=w; i<${#CELLS[@]}; i+=${#GPUS[@]} )); do
            run_cell "${GPUS[$w]}" ${CELLS[$i]} || fails=$(( fails + 1 ))
        done
        exit $(( fails > 0 ))
    ) &
    pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done

[ "$status" -eq 0 ] && echo "=== all cells finished ===" \
                    || echo "=== some cells FAILED -- fix the cause and re-run the same command ==="
exit $status
