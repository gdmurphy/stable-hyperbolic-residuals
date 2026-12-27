#!/bin/bash
# Build the Wikipedia pre-training corpus: text shards, then phase-1 and phase-2 HDF5.
#
#   bash scripts/prepare_pretraining_data.sh
#
# Output (under $CORPUS_DIR, default data/wiki):
#   txt_shards/          500 text shards, ~18 GB
#   hdf5_seq128_pred20/  phase 1 (seq 128, 20 masked tokens), ~66 GB
#   hdf5_seq512_pred80/  phase 2 (seq 512, 80 masked tokens), ~71 GB
#
# Recipe: lower-cased, masked_lm_prob 0.15, dupe_factor 5, random_seed 12345.
#
# Environment:
#   NUM_WORKERS  parallel processes (default: all cores). create_pretraining_data.py
#                is single-threaded and holds a whole shard in memory (~3 GB RSS for
#                a typical shard, up to ~8 GB for the largest), so keep
#                NUM_WORKERS <= RAM / 8 GB.
#   STAGE        all | text | hdf5   (default all)
#   PHASES       HDF5 phases to build (default "1 2")
#   NUM_SHARDS   text shards (default 500)
#   TASK_ID / NUM_TASKS
#                split the HDF5 stage across several machines or cluster jobs:
#                this invocation only converts shards i with i % NUM_TASKS == TASK_ID.
#                (Run STAGE=text once first.)
#
# Every step is idempotent (atomic writes, finished files skipped), so re-running
# the same command resumes after an interruption.
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

NUM_WORKERS=${NUM_WORKERS:-$(nproc)}
STAGE=${STAGE:-all}
PHASES=${PHASES:-"1 2"}
NUM_SHARDS=${NUM_SHARDS:-500}
TASK_ID=${TASK_ID:-0}
NUM_TASKS=${NUM_TASKS:-1}
TXT_DIR=$CORPUS_DIR/txt_shards

echo "corpus dir: $CORPUS_DIR   workers: $NUM_WORKERS   stage: $STAGE"

if [ "$STAGE" = "all" ] || [ "$STAGE" = "text" ]; then
    echo "=== stage 1: Wikipedia -> $NUM_SHARDS text shards ==="
    python "$REPO/scripts/prepare_text_shards.py" \
        --output_dir "$TXT_DIR" --num_shards "$NUM_SHARDS" --num_workers "$NUM_WORKERS"
fi

[ "$STAGE" = "text" ] && exit 0

make_one() {   # make_one <txt shard> <out dir> <seq len> <max pred>
    local out="$2/$(basename "$1" .txt)_training.hdf5"
    [ -f "$out" ] && return 0
    python "$REPO/create_pretraining_data.py" \
        --input_file "$1" --output_file "$out.tmp.$$" --vocab_file "$VOCAB" \
        --max_seq_length "$3" --max_predictions_per_seq "$4" \
        --masked_lm_prob 0.15 --random_seed 12345 --dupe_factor 5 --do_lower_case \
        > "$out.log" 2>&1 || { echo "  FAILED $(basename "$1") (see $out.log)"; return 1; }
    mv "$out.tmp.$$" "$out" && rm -f "$out.log"
    echo "  wrote $(basename "$out")"
}
export -f make_one
export REPO VOCAB

mapfile -t SHARDS < <(ls "$TXT_DIR"/wiki_shard_*.txt 2>/dev/null | sort)
[ ${#SHARDS[@]} -gt 0 ] || { echo "ERROR: no text shards in $TXT_DIR (run STAGE=text first)"; exit 1; }
MINE=()
for i in "${!SHARDS[@]}"; do
    [ $(( i % NUM_TASKS )) -eq "$TASK_ID" ] && MINE+=("${SHARDS[$i]}")
done

for PHASE in $PHASES; do
    case $PHASE in
        1) SEQ=128; PRED=20 ;;
        2) SEQ=512; PRED=80 ;;
        *) echo "ERROR: phase must be 1 or 2"; exit 1 ;;
    esac
    HDF5_DIR=$CORPUS_DIR/hdf5_seq${SEQ}_pred${PRED}
    mkdir -p "$HDF5_DIR"
    echo "=== stage 2, phase $PHASE: ${#MINE[@]} shards -> $HDF5_DIR (task $TASK_ID/$NUM_TASKS) ==="
    printf '%s\n' "${MINE[@]}" | \
        xargs -P "$NUM_WORKERS" -I{} bash -c 'make_one "$@"' _ {} "$HDF5_DIR" $SEQ $PRED
    echo "phase $PHASE: $(ls "$HDF5_DIR"/*.hdf5 2>/dev/null | wc -l) / ${#SHARDS[@]} shards present"
done
