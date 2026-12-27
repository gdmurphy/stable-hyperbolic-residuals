# Shared settings for the scripts in this directory. Sourced, not executed.
#
# Everything is overridable through the environment:
#   DATA_DIR   corpora + GLUE TSVs       (default <repo>/data)
#   OUT_DIR    checkpoints + GLUE runs   (default <repo>/outputs)

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA_DIR=${DATA_DIR:-$REPO/data}
OUT_DIR=${OUT_DIR:-$REPO/outputs}
CORPUS_DIR=${CORPUS_DIR:-$DATA_DIR/wiki}
GLUE_DATA=${GLUE_DATA:-$DATA_DIR/glue}
VOCAB=$REPO/vocab/vocab
export TOKENIZERS_PARALLELISM=false

# resolve_model <residual> <scale>
#   sets RESIDUAL, SCALE, RESIDUAL_FLAG, CONFIG_FILE, TAG
resolve_model() {
    RESIDUAL=$1; SCALE=$2
    case "$RESIDUAL" in
        lresnet)        RESIDUAL_FLAG="" ;;
        lattnres)       RESIDUAL_FLAG="--use_lattn_residual" ;;
        tangentres)     RESIDUAL_FLAG="--use_tangent_residual" ;;
        tangentattnres) RESIDUAL_FLAG="--use_tangent_attn_residual" ;;
        *) echo "ERROR: residual must be one of lresnet|lattnres|tangentres|tangentattnres (got '$RESIDUAL')" >&2
           return 1 ;;
    esac
    case "$SCALE" in
        1x|2x|4x) CONFIG_FILE=$REPO/configs/bert_base_${SCALE}.json ;;
        *) echo "ERROR: scale must be one of 1x|2x|4x (got '$SCALE')" >&2; return 1 ;;
    esac
    TAG=${RESIDUAL}_${SCALE}
}

# Number of visible CUDA devices (0 if torch cannot see any).
count_gpus() {
    python -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)"
}
