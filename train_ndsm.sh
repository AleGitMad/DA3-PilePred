#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Two-phase training for nDSM: Transfer Learning + Fine Tuning
#
# Phase 1 (TL): backbone frozen, lr ~1e-3, early stop after 15 plateau epochs.
#               Saves only best weights (no optimizer state).
#
# Phase 2 (FT): backbone unfrozen, lr ~1e-4, loads TL best weights and continues.
#               Saves full checkpoints so FT can be resumed.
#
# Usage:
#   ./train_ndsm.sh          # runs both phases
#   RUN_TL=false ./train_ndsm.sh   # skip TL, run FT from existing TL weights
#   RUN_FT=false ./train_ndsm.sh   # run only TL
# =============================================================================

# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------
DATA_ROOT="/data/waste/volume-estimation/dfc19"
OUTPUT_BASE="/data/waste/volume-estimation/output/da3metric"

# --- Phase 1: Transfer Learning ---
TL_EPOCHS=100
TL_LR=1e-4
TL_PATIENCE=15           # early stop after 15 epochs of plateau
TL_BATCH_SIZE=16          # smaller batch due to 1024 resolution

# --- Phase 2: Fine Tuning ---
FT_EPOCHS=100
FT_LR=1e-5
FT_PATIENCE=15
FT_BATCH_SIZE=10          # unfrozen backbone = more memory
FT_RESUME=""             # set to a FT checkpoint to resume a previous FT run
                         # (e.g. "${OUTPUT_BASE}/ft/checkpoint_epoch_42.pth")

# --- Model & data ---
MODEL_NAME="da3metric-large-ndsm"
MAX_DEPTH=80.0
PROCESS_RES=1024          # keep full 1024 resolution
CROP_SIZE=0               # 0 = no crop (maintain full image)

# --- Loss ---
LOSS="l1grad"
GRAD_WEIGHT=0.25
GRAD_SCALES=4

# --- Optimizer ---
WEIGHT_DECAY=0.01
GRAD_CLIP=1.0

# --- Hardware ---
NUM_WORKERS=4
AMP="--amp"

# --- Logging ---
LOG_INTERVAL=50
LOG_IMG_INTERVAL=200
VAL_INTERVAL=1
SAVE_INTERVAL=5

# --- Controls ---
RUN_TL=false
RUN_FT=true

# ---------------------------------------------------------------------------
# Derived paths
# ---------------------------------------------------------------------------
TL_OUTPUT="${OUTPUT_BASE}/tl"
TL_WEIGHTS="${TL_OUTPUT}/best_weights.pth"
FT_OUTPUT="${OUTPUT_BASE}/ft"

# ---------------------------------------------------------------------------
# Script location
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/train_ndsm.py"

if [ ! -f "${TRAIN_SCRIPT}" ]; then
    echo "[ERROR] Training script not found: ${TRAIN_SCRIPT}"
    exit 1
fi

if [ ! -d "${DATA_ROOT}" ]; then
    echo "[ERROR] Data root not found: ${DATA_ROOT}"
    exit 1
fi

export CUDA_VISIBLE_DEVICES=1

# ---------------------------------------------------------------------------
# Common arguments builder
# ---------------------------------------------------------------------------
function common_args() {
    local outdir="$1"
    local batch="$2"
    local epochs="$3"
    local lr="$4"
    local patience="$5"
    echo \
        --data_root "${DATA_ROOT}" \
        --output_dir "${outdir}" \
        --model_name "${MODEL_NAME}" \
        --max_depth "${MAX_DEPTH}" \
        --process_res "${PROCESS_RES}" \
        --crop_size "${CROP_SIZE}" \
        --batch_size "${batch}" \
        --epochs "${epochs}" \
        --lr "${lr}" \
        --early_stop_patience "${patience}" \
        --weight_decay "${WEIGHT_DECAY}" \
        --grad_clip "${GRAD_CLIP}" \
        --loss "${LOSS}" \
        --grad_weight "${GRAD_WEIGHT}" \
        --grad_scales "${GRAD_SCALES}" \
        --num_workers "${NUM_WORKERS}" \
        --log_interval "${LOG_INTERVAL}" \
        --log_img_interval "${LOG_IMG_INTERVAL}" \
        --val_interval "${VAL_INTERVAL}" \
        --save_interval "${SAVE_INTERVAL}" \
        ${AMP}
}

# =============================================================================
# Phase 1: Transfer Learning (frozen backbone)
# =============================================================================
if [ "${RUN_TL}" = true ]; then
    echo ""
    echo "======================================================================"
    echo " PHASE 1: Transfer Learning (backbone FROZEN)"
    echo "======================================================================"
    echo "  Data root    : ${DATA_ROOT}"
    echo "  TL output    : ${TL_OUTPUT}"
    echo "  TL weights   : ${TL_WEIGHTS}"
    echo "  Model        : ${MODEL_NAME}"
    echo "  Process res  : ${PROCESS_RES}"
    echo "  Crop size    : ${CROP_SIZE} (0 = no crop)"
    echo "  Epochs       : ${TL_EPOCHS}"
    echo "  LR           : ${TL_LR}"
    echo "  Patience     : ${TL_PATIENCE}"
    echo "  Batch size   : ${TL_BATCH_SIZE}"
    echo "  Backbone     : FROZEN"
    echo "  Save mode    : weights-only"
    echo "======================================================================"
    echo ""

    if [ -f "${TL_WEIGHTS}" ]; then
        echo "[SKIP] TL weights already exist at ${TL_WEIGHTS}"
        echo "       Delete this file or set RUN_TL=false to skip this check."
    else
        mkdir -p "${TL_OUTPUT}"

        TL_CMD=(
            python "${TRAIN_SCRIPT}"
            $(common_args "${TL_OUTPUT}" "${TL_BATCH_SIZE}" "${TL_EPOCHS}" "${TL_LR}" "${TL_PATIENCE}")
            --freeze_backbone
            --save_weights_only
        )

        LOG_FILE="${TL_OUTPUT}/tl_$(date +%Y%m%d_%H%M%S).log"
        echo "[INFO] Logging to: ${LOG_FILE}"

        "${TL_CMD[@]}" 2>&1 | tee "${LOG_FILE}"
        echo ""
        echo "[TL] Phase 1 complete. Best weights saved to ${TL_WEIGHTS}"
    fi
fi

# =============================================================================
# Phase 2: Fine Tuning (unfrozen backbone, loads TL weights)
# =============================================================================
if [ "${RUN_FT}" = true ]; then
    echo ""
    echo "======================================================================"
    echo " PHASE 2: Fine Tuning (backbone UNFROZEN)"
    echo "======================================================================"
    echo "  Data root    : ${DATA_ROOT}"
    echo "  FT output    : ${FT_OUTPUT}"
    echo "  TL weights   : ${TL_WEIGHTS}"
    echo "  Model        : ${MODEL_NAME}"
    echo "  Process res  : ${PROCESS_RES}"
    echo "  Crop size    : ${CROP_SIZE} (0 = no crop)"
    echo "  Epochs       : ${FT_EPOCHS}"
    echo "  LR           : ${FT_LR}"
    echo "  Patience     : ${FT_PATIENCE}"
    echo "  Batch size   : ${FT_BATCH_SIZE}"
    echo "  Backbone     : UNFROZEN"
    echo "  Save mode    : full checkpoints"
    echo "======================================================================"
    echo ""

    if [ ! -f "${TL_WEIGHTS}" ]; then
        echo "[ERROR] TL weights not found: ${TL_WEIGHTS}"
        echo "        Run Phase 1 first (RUN_TL=true) or place TL weights at that path."
        exit 1
    fi

    mkdir -p "${FT_OUTPUT}"

    if [ -n "${FT_RESUME}" ]; then
        # Resume from a previous FT checkpoint
        if [ ! -f "${FT_RESUME}" ]; then
            echo "[ERROR] FT resume checkpoint not found: ${FT_RESUME}"
            exit 1
        fi
        RESUME_ARG="--resume ${FT_RESUME}"
        echo "[INFO] Resuming FT from: ${FT_RESUME}"
    else
        # Fresh FT: load best weights from TL phase
        RESUME_ARG="--resume ${TL_WEIGHTS}"
        echo "[INFO] Starting FT from TL weights: ${TL_WEIGHTS}"
    fi

    FT_CMD=(
        python "${TRAIN_SCRIPT}"
        $(common_args "${FT_OUTPUT}" "${FT_BATCH_SIZE}" "${FT_EPOCHS}" "${FT_LR}" "${FT_PATIENCE}")
        ${RESUME_ARG}
    )

    LOG_FILE="${FT_OUTPUT}/ft_$(date +%Y%m%d_%H%M%S).log"
    echo "[INFO] Logging to: ${LOG_FILE}"

    "${FT_CMD[@]}" 2>&1 | tee "${LOG_FILE}"
    echo ""
    echo "[FT] Phase 2 complete."
fi

echo ""
echo "[INFO] All training phases finished."
