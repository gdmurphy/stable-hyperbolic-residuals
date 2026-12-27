#!/usr/bin/env bash
# =============================================================================
# Slurm launcher for the scaling config helm_d_8x_L34_tangentattnres
# (HELM-D, 34 layers, width 3120, 48 heads, TangentAttnRes; 6.09B params).
#
# Generic template: every line marked ADAPT is cluster-specific. Everything else
# (the model, the recipe, the global batch) is fixed by runs.py + scripts/train.sh.
#
#   sbatch scripts/train_8x_L34.sbatch            # from the HELM-D directory
#
# One node, all of its GPUs, one process per GPU (accelerate launches them; Slurm
# runs ONE task). The global batch is fixed at 128 sequences x 2048 tokens per
# optimizer step: scripts/train.sh sets grad accumulation = 128 / NUM_GPUS, so the
# GPU count must divide 128 (1, 2, 4, 8, 16, ...).
#
# Memory per GPU has NOT been measured for this config. Weights + gradients +
# AdamW state alone are ~91 GiB per GPU (replicated, DDP), plus activations, so it
# may not fit even on a 141 GB H200. Run the smoke test in the README first and
# read the "[mem] ... peak reserved" lines in the log; if it does not fit, see
# "If it does not fit" in the README.
#
# Wall clock: one epoch is 4,372 optimizer steps; on 2x H200 the README estimates
# ~110-115 s/step (~5.7 days), less with more GPUs. A run longer than your
# partition's time limit is fine: the job is requeue-safe and resumes from the
# latest checkpoint (--resume_from auto is always on), so chain segments with
#   j=$(sbatch --parsable scripts/train_8x_L34.sbatch)
#   sbatch --dependency=afterany:$j scripts/train_8x_L34.sbatch
# A segment that starts after the run is finished exits immediately.
# =============================================================================
#SBATCH --job-name=helm_d_8x_L34
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8                 # ADAPT: GPU count/type, e.g. gpu:h200:8, gpu:a100:8
#SBATCH --cpus-per-task=32           # ADAPT: ~4 per GPU is plenty (data loading is light)
#SBATCH --mem=400G                   # ADAPT: host RAM; >= ~200 GB (checkpoint save/load of a ~73 GB state)
#SBATCH --time=48:00:00              # ADAPT: your partition's limit; chain segments for more
#SBATCH --partition=CHANGE_ME        # ADAPT
##SBATCH --account=CHANGE_ME         # ADAPT: uncomment if your cluster needs it
##SBATCH --qos=CHANGE_ME             # ADAPT: uncomment if your cluster needs it
#SBATCH --requeue                    # preemption-safe: a requeued job resumes from its checkpoint
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
# sbatch runs a copy of this file, so locate the repo from the submit directory
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f runs.py ] || { echo "submit from the HELM-D directory (runs.py not found in $(pwd))" >&2; exit 1; }
mkdir -p logs

RUN=helm_d_8x_L34_tangentattnres

# ---- ADAPT: environment ------------------------------------------------------
# Activate the env from README section 1 (conda, venv, module load, container ...).
# source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate tangentattnres
# module load cuda/12.4
# export HF_TOKEN=hf_...            # gated Llama-3.1 tokenizer (or huggingface-cli login once)
# export HF_HOME=/path/with/space/hf_cache

# ---- ADAPT: paths ---------------------------------------------------------------
export DATA_PATH=${DATA_PATH:-data/wiki_dataset}   # from scripts/prep_data.sh train (~68 GB)
export OUT_DIR=${OUT_DIR:-outputs}                 # checkpoints need ~150 GB free (see README)

# ---- GPUs and port --------------------------------------------------------------
# NUM_GPUS defaults to every GPU this job can see; it must divide 128.
export NUM_GPUS=${NUM_GPUS:-$(python -c "import torch; print(torch.cuda.device_count())")}
# a per-job port so two jobs that share a node do not collide
export PORT=${PORT:-$((29500 + ${SLURM_JOB_ID:-0} % 1000))}

echo "job ${SLURM_JOB_ID:-local} on $(hostname -s): ${NUM_GPUS} GPU(s) [${CUDA_VISIBLE_DEVICES:-all}]"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

# Set EXTRA_ARGS for a smoke test, e.g. EXTRA_ARGS="--max_steps 3 --save_final False"
scripts/train.sh "${RUN}"
