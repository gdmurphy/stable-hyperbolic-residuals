#!/usr/bin/env bash
# Evaluate trained runs on the four held-out corpora and print the results tables.
#
#   scripts/eval.sh                 # every run that has a checkpoint
#   scripts/eval.sh <run> [<run>..] # just these
#
# Environment: OUT_DIR (default outputs), RESULTS (default results),
#              EVAL_DATA_ROOT (default data/eval). Uses one GPU if available.
# A run whose JSON already exists is skipped; delete it to re-evaluate.
set -uo pipefail
cd "$(dirname "$0")/.."

OUT_DIR=${OUT_DIR:-outputs}
RESULTS=${RESULTS:-results}
export EVAL_DATA_ROOT=${EVAL_DATA_ROOT:-data/eval}
export TOKENIZERS_PARALLELISM=false
mkdir -p "${RESULTS}"

if [ $# -gt 0 ]; then RUNS_TO_EVAL=("$@"); else mapfile -t RUNS_TO_EVAL < <(python runs.py list); fi

for RUN in "${RUNS_TO_EVAL[@]}"; do
  OUT=${RESULTS}/${RUN}.json
  [ -f "${OUT}" ] && { echo "=== ${RUN}: done, skipping"; continue; }
  CKPT=$(ls -1 "${OUT_DIR}/${RUN}/ckpt"/Step*.pt 2>/dev/null | sed 's|.*/Step\([0-9]*\)\.pt$|\1 &|' | sort -n | tail -1 | cut -d' ' -f2-)
  if [ -z "${CKPT}" ]; then echo "=== ${RUN}: no checkpoint in ${OUT_DIR}/${RUN}/ckpt, skipping"; continue; fi
  echo "=== ${RUN}: ${CKPT}"
  python eval.py --run "${RUN}" --ckpt "${CKPT}" --out "${OUT}" || echo "=== ${RUN}: FAILED" >&2
done

python summarize.py --results "${RESULTS}"
