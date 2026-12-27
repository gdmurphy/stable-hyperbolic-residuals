#!/usr/bin/env bash
# Build the training set (English Wikipedia 20231101, Llama-3.1 tokenizer) and download
# the four eval corpora. Needs network access and a Hugging Face token with access to
# meta-llama/Llama-3.1-8B (export HF_TOKEN=... or `huggingface-cli login`).
#
#   scripts/prep_data.sh            # both
#   scripts/prep_data.sh train      # training data only
#   scripts/prep_data.sh eval       # eval corpora only
#
# Environment: DATA_DIR (default data). The training set streams ~6.4M articles and
# takes on the order of half a day on a couple of CPU cores; it can be resumed only
# from scratch, so run it somewhere it will not be interrupted.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_DIR=${DATA_DIR:-data}
WHAT=${1:-all}
export TOKENIZERS_PARALLELISM=false

if [ "${WHAT}" = all ] || [ "${WHAT}" = train ]; then
  python helm/utils/prep_data.py \
      --shard_dir "${DATA_DIR}/wiki_shards" \
      --final_save_path "${DATA_DIR}/wiki_dataset" \
      --chunk_size 300000 --block_size 2048
  echo "Training data in ${DATA_DIR}/wiki_dataset (the shards in ${DATA_DIR}/wiki_shards can be deleted)."
fi
if [ "${WHAT}" = all ] || [ "${WHAT}" = eval ]; then
  python prep_eval_data.py --out_root "${DATA_DIR}/eval"
fi
