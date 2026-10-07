#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Launcher for training DA3 Metric Large on nDSM (DFC19 / DFC23)
#
# Transfer-learning setup:
#   - Mild augmentations (preserve depth cues: shadows, texture, edges)
#   - Phase 1 (ep 1-15): freeze backbone, train head only @ 6e-5
#     CosineAnnealingWarmRestarts con T_0=15 → restart coincide con unfreeze
#   - Phase 2 (ep 16-100): unfreeze backbone @ 6e-6, full fine-tuning
#     CosineAnnealingLR senza restart per il resto delle epoche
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
PROCESS_RES=770
CROP_SIZE=672

# Training hyperparameters (AdamW standard ViT fine-tuning)
BATCH_SIZE=16
EPOCHS=100
LR=2e-5
LR_HEAD_MULT=3.0
WEIGHT_DECAY=0.01
GRAD_CLIP=1.0

# Transfer learning: two-phase
FREEZE_BACKBONE_EPOCHS=15
FREEZE_BACKBONE_FINETUNE_LR_RATIO=0.3       # backbone LR after unfreeze = LR * ratio = 6e-6

# LR schedule
WARMUP_EPOCHS=2
COSINE_RESTART_PERIOD=${FREEZE_BACKBONE_EPOCHS}   # phase-1 restart aligns with unfreeze

# Loss (original baseline — l1grad with multi-scale gradient penalty)
LOSS="l1grad"
GRAD_WEIGHT=0.25
GRAD_SCALES=4
SILOG_WEIGHT=0.5
SILOG_VARIANCE_FOCUS=0.85

# Hardware / performance
NUM_WORKERS=4
AMP="--amp"

# Logging & checkpointing
LOG_INTERVAL=50
LOG_IMG_INTERVAL=200
VAL_INTERVAL=1
SAVE_INTERVAL=10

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
    --freeze_backbone_epochs "${FREEZE_BACKBONE_EPOCHS}"
    --freeze_backbone_finetune_lr_ratio "${FREEZE_BACKBONE_FINETUNE_LR_RATIO}"
    --warmup_epochs "${WARMUP_EPOCHS}"
    --cosine_restart_period "${COSINE_RESTART_PERIOD}"
    --loss "${LOSS}"
    --grad_weight "${GRAD_WEIGHT}"
    --grad_scales "${GRAD_SCALES}"
    --silog_weight "${SILOG_WEIGHT}"
    --silog_variance_focus "${SILOG_VARIANCE_FOCUS}"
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
echo " Training DA3 Metric Large on nDSM (Transfer Learning — Two-Phase)"
echo "======================================================================"
echo "  Data root         : ${DATA_ROOT}"
echo "  Output dir        : ${OUTPUT_DIR}"
echo "  Model             : ${MODEL_NAME}"
echo "  Max depth         : ${MAX_DEPTH}"
echo "  Process res       : ${PROCESS_RES} (crop: ${CROP_SIZE})"
echo "  Batch size        : ${BATCH_SIZE}"
echo "  Epochs            : ${EPOCHS}"
echo "  LR                : ${LR}"
echo "  ---- Phase 1 (ep 1-${FREEZE_BACKBONE_EPOCHS}) ----"
echo "    Backbone        : FROZEN"
echo "    Head LR         : $(python3 -c "print(${LR} * ${LR_HEAD_MULT})")"
echo "    Schedule        : warmup(${WARMUP_EPOCHS}ep) + CosineWarmRestarts(T_0=${COSINE_RESTART_PERIOD}ep)"
echo "  ---- Phase 2 (ep $((FREEZE_BACKBONE_EPOCHS+1))-${EPOCHS}) ----"
echo "    Backbone LR     : $(python3 -c "print(${LR} * ${FREEZE_BACKBONE_FINETUNE_LR_RATIO})")  (ratio=${FREEZE_BACKBONE_FINETUNE_LR_RATIO})"
echo "    Head LR         : $(python3 -c "print(${LR} * ${LR_HEAD_MULT})")  (restart from unwarmup)"
echo "    Schedule        : CosineAnnealingLR (no more restarts)"
echo "  Loss              : ${LOSS} (multi-scale gradient penalty)"
echo "  Augmentations     : hflip, vflip, mild scale (0.9-1.1), ±15° rotation,"
echo "                      mild color jitter (0.2), NO gaussian blur"
echo "  Optimizer         : AdamW"
echo "  Resume            : ${RESUME:-none}"
echo "======================================================================"
echo ""

LOG_FILE="${OUTPUT_DIR}/train_$(date +%Y%m%d_%H%M%S).log"

echo "[INFO] Starting training..."
echo "[INFO] Logging to: ${LOG_FILE}"
echo ""

"${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"

echo ""
echo "[INFO] Training finished. Log saved to: ${LOG_FILE}"
