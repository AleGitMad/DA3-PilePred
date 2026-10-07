#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Launcher for JOINt TRAINING DA3 Metric Large on DFC19 + DFC23 (nDSM)
#
# Strategy:
#   - 50/50 sampling (WeightedRandomSampler) from both datasets
#   - Loss weighting: dfc_weight ramps linearly from 0.3 to 0.9 over 30 epochs
#   - L2-SP with lambda=0.005 anchors backbone to DFC19-pretrained checkpoint
#   - DFC23 val is auto-split 80/20 from train data
#
# Usage:
#   1) First train on DFC19 alone to get a good checkpoint:
#      (set DATA_ROOT=dfc19, comment out DFC23 vars, run this script)
#   2) Then joint train:
#      (set DATA_ROOT=dfc19, DFC23_ROOT=dfc23, L2SP_CKPT=<dfc19 checkpoint>, run this script)
# =============================================================================

# ---------------------------------------------------------------------------
# Paths – EDIT THESE
# ---------------------------------------------------------------------------
DATA_ROOT="/data/waste/volume-estimation/dfc19"
DFC23_ROOT="/data/waste/volume-estimation/dfc23/track2"
OUTPUT_DIR="/data/waste/volume-estimation/output/da3metric_joint"
L2SP_CKPT="/data/waste/volume-estimation/output/da3metric/models/20260511_153012/best_model.pth"  # DFC19 checkpoint
RESUME=""

# Model & data
MODEL_NAME="da3metric-large-ndsm"
MAX_DEPTH=80.0
PROCESS_RES=518
CROP_SIZE=448

# Training hyperparameters (AdamW)
BATCH_SIZE=16
EPOCHS=50
LR=2e-5
LR_HEAD_MULT=3.0
WEIGHT_DECAY=0.01
GRAD_CLIP=1.0

# LR schedule
WARMUP_EPOCHS=2

# Joint training parameters
DFC_WEIGHT_START=0.3       # Starting DFC23 loss weight
DFC_WEIGHT_END=0.9         # Final DFC23 loss weight
DFC_RAMP_EPOCHS=30         # Epochs to ramp weight from start to end
L2SP_LAMBDA=0.005          # L2-SP penalty (0 = disable)
# L2SP_CKPT set above       # Path to DFC19-pretrained checkpoint

# Loss
LOSS="l1grad"
GRAD_WEIGHT=0.25
GRAD_SCALES=4

# Hardware / performance
NUM_WORKERS=4
AMP="--amp"

# Logging & checkpointing
LOG_INTERVAL=50
LOG_IMG_INTERVAL=200
VAL_INTERVAL=1
SAVE_INTERVAL=5

# ---------------------------------------------------------------------------
# Script location
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/train_ndsm.py"

# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
if [ ! -f "${TRAIN_SCRIPT}" ]; then
    echo "[ERROR] Training script not found: ${TRAIN_SCRIPT}"
    exit 1
fi

if [ ! -d "${DATA_ROOT}" ]; then
    echo "[ERROR] DFC19 data root not found: ${DATA_ROOT}"
    exit 1
fi

if [ -n "${DFC23_ROOT}" ] && [ ! -d "${DFC23_ROOT}" ]; then
    echo "[ERROR] DFC23 data root not found: ${DFC23_ROOT}"
    exit 1
fi

if [ -n "${L2SP_CKPT}" ] && [ ! -f "${L2SP_CKPT}" ]; then
    echo "[WARN] L2-SP checkpoint not found: ${L2SP_CKPT}"
    echo "      L2-SP will be disabled. Train on DFC19 first to get a checkpoint."
    L2SP_CKPT=""
    L2SP_LAMBDA="0.0"
fi

mkdir -p "${OUTPUT_DIR}"

export CUDA_VISIBLE_DEVICES=1

# ---------------------------------------------------------------------------
# Build command
# ---------------------------------------------------------------------------
CMD=(
    python "${TRAIN_SCRIPT}"
    --data_root "${DATA_ROOT}"
    --output_dir "${OUTPUT_DIR}"
    --model_name "${MODEL_NAME}"
    --max_depth "${MAX_DEPTH}"
    --process_res "${PROCESS_RES}"
    --crop_size "${CROP_SIZE}"
    --batch_size "${BATCH_SIZE}"
    --epochs "${EPOCHS}"
    --lr "${LR}"
    --lr_head_multiplier "${LR_HEAD_MULT}"
    --weight_decay "${WEIGHT_DECAY}"
    --grad_clip "${GRAD_CLIP}"
    --warmup_epochs "${WARMUP_EPOCHS}"
    --loss "${LOSS}"
    --grad_weight "${GRAD_WEIGHT}"
    --grad_scales "${GRAD_SCALES}"
    --num_workers "${NUM_WORKERS}"
    --log_interval "${LOG_INTERVAL}"
    --log_img_interval "${LOG_IMG_INTERVAL}"
    --val_interval "${VAL_INTERVAL}"
    --save_interval "${SAVE_INTERVAL}"
    ${AMP}
)

# Joint training args
if [ -n "${DFC23_ROOT}" ]; then
    CMD+=(
        --dfc23_root "${DFC23_ROOT}"
        --dfc_weight_start "${DFC_WEIGHT_START}"
        --dfc_weight_end "${DFC_WEIGHT_END}"
        --dfc_ramp_epochs "${DFC_RAMP_EPOCHS}"
    )
fi

if [ -n "${L2SP_CKPT}" ] && [ "${L2SP_LAMBDA}" != "0.0" ]; then
    CMD+=(
        --l2sp_lambda "${L2SP_LAMBDA}"
        --l2sp_ckpt "${L2SP_CKPT}"
    )
fi

if [ -n "${RESUME}" ]; then
    CMD+=(--resume "${RESUME}")
fi

# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------
MODE="single-dataset"
[ -n "${DFC23_ROOT}" ] && MODE="JOINT DFC19+DFC23"

echo "======================================================================"
echo " Training DA3 Metric Large on nDSM – ${MODE}"
echo "======================================================================"
echo "  DFC19 root   : ${DATA_ROOT}"
echo "  DFC23 root   : ${DFC23_ROOT:-disabled}"
echo "  Output dir   : ${OUTPUT_DIR}"
echo "  Model        : ${MODEL_NAME}"
echo "  Max depth    : ${MAX_DEPTH}"
echo "  Batch size   : ${BATCH_SIZE}"
echo "  Epochs       : ${EPOCHS}"
echo "  LR           : ${LR} (head x${LR_HEAD_MULT})"
echo "  Warmup       : ${WARMUP_EPOCHS} epochs"
echo "  Optimizer    : AdamW + cosine LR"
if [ -n "${DFC23_ROOT}" ]; then
echo "  DFC weight   : ${DFC_WEIGHT_START} → ${DFC_WEIGHT_END} (ramp ${DFC_RAMP_EPOCHS} ep)"
echo "  L2-SP lambda : ${L2SP_LAMBDA}"
echo "  L2-SP ckpt   : ${L2SP_CKPT:-none}"
fi
echo "  Resume       : ${RESUME:-none}"
echo "======================================================================"
echo ""

LOG_FILE="${OUTPUT_DIR}/train_$(date +%Y%m%d_%H%M%S).log"

echo "[INFO] Starting training..."
echo "[INFO] Logging to: ${LOG_FILE}"
echo ""

"${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"

echo ""
echo "[INFO] Training finished. Log saved to: ${LOG_FILE}"
