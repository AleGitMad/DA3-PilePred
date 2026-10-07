#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Launcher for training DA3 Metric Large on nDSM (DFC19 / DFC23)
#
# Strategy:
#   Phase 1 (DFC19):  --epochs 50 --lr 2e-5 --lr_head_multiplier 3.0 --warmup_epochs 2
#   Phase 2 (DFC23):  --epochs 50 --lr 1e-5 --lr_head_multiplier 2.0 --warmup_epochs 1 \
#                     --resume <dfc19_best_checkpoint>
# =============================================================================

# ---------------------------------------------------------------------------
# User-configurable paths and hyperparameters
# ---------------------------------------------------------------------------
DATA_ROOT="/data/waste/volume-estimation/dfc19"                    # <-- change this
OUTPUT_DIR="/data/waste/volume-estimation/output/da3metric"         # <-- change this
RESUME=""                                                           # set to checkpoint path to resume, e.g. "./checkpoints/.../checkpoint_epoch_10.pth"

# Model & data
MODEL_NAME="da3metric-large-ndsm"
MAX_DEPTH=80.0
PROCESS_RES=518
CROP_SIZE=448

# Training hyperparameters (AdamW standard ViT fine-tuning)
BATCH_SIZE=16
EPOCHS=50
LR=2e-5
LR_HEAD_MULT=3.0
WEIGHT_DECAY=0.01
GRAD_CLIP=1.0

# LR schedule
WARMUP_EPOCHS=2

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
    echo "[ERROR] Data root not found: ${DATA_ROOT}"
    exit 1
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

if [ -n "${RESUME}" ]; then
    CMD+=(--resume "${RESUME}")
fi

# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------
echo "======================================================================"
echo " Training DA3 Metric Large on nDSM"
echo "======================================================================"
echo "  Data root    : ${DATA_ROOT}"
echo "  Output dir   : ${OUTPUT_DIR}"
echo "  Model        : ${MODEL_NAME}"
echo "  Max depth    : ${MAX_DEPTH}"
echo "  Batch size   : ${BATCH_SIZE}"
echo "  Epochs       : ${EPOCHS}"
echo "  LR           : ${LR} (head x${LR_HEAD_MULT})"
echo "  Warmup       : ${WARMUP_EPOCHS} epochs"
echo "  Schedule     : cosine annealing"
echo "  Optimizer    : AdamW"
echo "  Crop size    : ${CROP_SIZE}"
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
