#!/usr/bin/env bash
set -euo pipefail

# Two-phase joint training on DFC19 + WV3/DBGT GeoJSON.
#   ./train_ndsm_geojson.sh                  # TL followed by FT
#   RUN_TL=false ./train_ndsm_geojson.sh     # skip TL, use existing TL weights
#   RUN_FT=false ./train_ndsm_geojson.sh     # run only TL
#   WV3_GAMMA="0.53 0.56 0.51" OUTPUT_BASE=/path/to/gamma_run ./train_ndsm_geojson.sh

# ---------------------------------------------------------------------------
# Data and output
# ---------------------------------------------------------------------------
DFC19_ROOT="/data/waste/volume-estimation/dfc19"
GEOJSON="/data/waste/volume-estimation/dataset/processed_dbgt_added/dataset_dual_split.geojson"
RGB_STATS="/data/waste/volume-estimation/dataset/processed_dbgt_added/wv3_rgb_stats.json"
OUTPUT_BASE="${OUTPUT_BASE:-/data/waste/volume-estimation/output/da3metric/geojson_joint_dbgt_added_positive}"

# ---------------------------------------------------------------------------
# Phase 1: Transfer Learning, frozen backbone
# ---------------------------------------------------------------------------
TL_EPOCHS="${TL_EPOCHS:-100}"
TL_LR="${TL_LR:-1e-4}"
TL_PATIENCE="${TL_PATIENCE:-15}"
TL_BATCH_SIZE="${TL_BATCH_SIZE:-10}"
TL_WARMUP_EPOCHS="${TL_WARMUP_EPOCHS:-2}"

# ---------------------------------------------------------------------------
# Phase 2: Fine Tuning, unfrozen backbone
# ---------------------------------------------------------------------------
FT_EPOCHS="${FT_EPOCHS:-100}"
FT_LR="${FT_LR:-1e-5}"
FT_PATIENCE="${FT_PATIENCE:-15}"
FT_BATCH_SIZE="${FT_BATCH_SIZE:-6}"
FT_WARMUP_EPOCHS="${FT_WARMUP_EPOCHS:-2}"
FT_RESUME="${FT_RESUME:-}"

# ---------------------------------------------------------------------------
# Shared model, data, loss, and runtime configuration
# ---------------------------------------------------------------------------
MODEL_NAME="${MODEL_NAME:-da3metric-large-ndsm-positive}"
MIN_DEPTH="${MIN_DEPTH:--50.0}"
MAX_DEPTH="${MAX_DEPTH:-80.0}"
VIS_MIN_DEPTH="${VIS_MIN_DEPTH:-0.0}"
VIS_MAX_DEPTH="${VIS_MAX_DEPTH:-80.0}"
VIS_LOG_SCALE="${VIS_LOG_SCALE:-0.5}"
PROCESS_RES="${PROCESS_RES:-1024}"
CROP_SIZE="${CROP_SIZE:-0}"
EXTRA_DATASET_WEIGHT="${EXTRA_DATASET_WEIGHT:-0.5}"
SAMPLING_MODE="${SAMPLING_MODE:-shuffle}"
WV3_GAMMA="${WV3_GAMMA:-}"
GRAD_WEIGHT="${GRAD_WEIGHT:-0.25}"
GRAD_SCALES="${GRAD_SCALES:-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
NUM_WORKERS="${NUM_WORKERS:-4}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
LOG_INTERVAL="${LOG_INTERVAL:-50}"
LOG_IMG_INTERVAL="${LOG_IMG_INTERVAL:-200}"
VAL_INTERVAL="${VAL_INTERVAL:-1}"
SAVE_INTERVAL="${SAVE_INTERVAL:-5}"
RUN_TL="${RUN_TL:-true}"
RUN_FT="${RUN_FT:-true}"
AMP="${AMP:---amp}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/train_ndsm_geojson.py"
TL_OUTPUT="${OUTPUT_BASE}/tl"
TL_WEIGHTS="${TL_OUTPUT}/best_weights.pth"
FT_OUTPUT="${OUTPUT_BASE}/ft"

for required in "${DFC19_ROOT}" "${GEOJSON}" "${RGB_STATS}" "${TRAIN_SCRIPT}"; do
    if [[ ! -e "${required}" ]]; then
        echo "[ERROR] Required path not found: ${required}"
        exit 1
    fi
done

if [[ "${EXTRA_DATASET_WEIGHT}" == "0" || "${EXTRA_DATASET_WEIGHT}" == "1" ]]; then
    echo "[ERROR] EXTRA_DATASET_WEIGHT must be strictly between 0 and 1 for joint training"
    exit 1
fi

WV3_GAMMA_ARGS=()
if [[ -n "${WV3_GAMMA}" ]]; then
    read -r -a WV3_GAMMA_VALUES <<< "${WV3_GAMMA}"
    if [[ "${#WV3_GAMMA_VALUES[@]}" -ne 3 ]]; then
        echo "[ERROR] WV3_GAMMA must contain exactly three values: R G B"
        exit 1
    fi
    WV3_GAMMA_ARGS=(--wv3_gamma "${WV3_GAMMA_VALUES[@]}")
    echo "[INFO] WV3 gamma enabled (RGB): ${WV3_GAMMA_VALUES[*]}"
else
    echo "[INFO] WV3 gamma disabled"
fi

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"

common_args() {
    local output_dir="$1"
    local batch_size="$2"
    local epochs="$3"
    local lr="$4"
    local patience="$5"
    local warmup="$6"
    printf '%s\n' \
        --data_root "${DFC19_ROOT}" \
        --geojson "${GEOJSON}" \
        --rgb_stats "${RGB_STATS}" \
        --output_dir "${output_dir}" \
        --extra_dataset_weight "${EXTRA_DATASET_WEIGHT}" \
        --sampling_mode "${SAMPLING_MODE}" \
        --model_name "${MODEL_NAME}" \
        --min_depth "${MIN_DEPTH}" \
        --max_depth "${MAX_DEPTH}" \
        --vis_min_depth "${VIS_MIN_DEPTH}" \
        --vis_max_depth "${VIS_MAX_DEPTH}" \
        --vis_log_scale "${VIS_LOG_SCALE}" \
        --process_res "${PROCESS_RES}" \
        --crop_size "${CROP_SIZE}" \
        --batch_size "${batch_size}" \
        --epochs "${epochs}" \
        --lr "${lr}" \
        --early_stop_patience "${patience}" \
        --warmup_epochs "${warmup}" \
        --weight_decay "${WEIGHT_DECAY}" \
        --grad_clip "${GRAD_CLIP}" \
        --grad_weight "${GRAD_WEIGHT}" \
        --grad_scales "${GRAD_SCALES}" \
        --num_workers "${NUM_WORKERS}" \
        --log_interval "${LOG_INTERVAL}" \
        --log_img_interval "${LOG_IMG_INTERVAL}" \
        --val_interval "${VAL_INTERVAL}" \
        --save_interval "${SAVE_INTERVAL}" \
        ${AMP}
    if [[ "${#WV3_GAMMA_ARGS[@]}" -gt 0 ]]; then
        printf '%s\n' "${WV3_GAMMA_ARGS[@]}"
    fi
}

if [[ "${RUN_TL}" == "true" ]]; then
    echo "======================================================================"
    echo " PHASE 1: Transfer Learning (backbone FROZEN)"
    echo " Output: ${TL_OUTPUT}"
    echo " Epochs: ${TL_EPOCHS} | LR: ${TL_LR} | Batch: ${TL_BATCH_SIZE}"
    echo "======================================================================"
    mkdir -p "${TL_OUTPUT}"
    if [[ -f "${TL_WEIGHTS}" ]]; then
        echo "[SKIP] TL weights already exist: ${TL_WEIGHTS}"
    else
        TL_CMD=(python "${TRAIN_SCRIPT}" $(common_args "${TL_OUTPUT}" "${TL_BATCH_SIZE}" "${TL_EPOCHS}" "${TL_LR}" "${TL_PATIENCE}" "${TL_WARMUP_EPOCHS}") --freeze_backbone --save_weights_only)
        LOG_FILE="${TL_OUTPUT}/tl_$(date +%Y%m%d_%H%M%S).log"
        echo "[INFO] Logging to ${LOG_FILE}"
        "${TL_CMD[@]}" 2>&1 | tee "${LOG_FILE}"
    fi
fi

if [[ "${RUN_FT}" == "true" ]]; then
    echo "======================================================================"
    echo " PHASE 2: Fine Tuning (backbone UNFROZEN)"
    echo " Output: ${FT_OUTPUT}"
    echo " Epochs: ${FT_EPOCHS} | LR: ${FT_LR} | Batch: ${FT_BATCH_SIZE}"
    echo "======================================================================"
    if [[ ! -f "${TL_WEIGHTS}" ]]; then
        echo "[ERROR] TL weights not found: ${TL_WEIGHTS}"
        echo "        Run with RUN_TL=true first."
        exit 1
    fi
    mkdir -p "${FT_OUTPUT}"
    if [[ -n "${FT_RESUME}" ]]; then
        if [[ ! -f "${FT_RESUME}" ]]; then
            echo "[ERROR] FT resume checkpoint not found: ${FT_RESUME}"
            exit 1
        fi
        RESUME_ARG=(--resume "${FT_RESUME}")
    else
        RESUME_ARG=(--resume "${TL_WEIGHTS}")
    fi
    FT_CMD=(python "${TRAIN_SCRIPT}" $(common_args "${FT_OUTPUT}" "${FT_BATCH_SIZE}" "${FT_EPOCHS}" "${FT_LR}" "${FT_PATIENCE}" "${FT_WARMUP_EPOCHS}") "${RESUME_ARG[@]}")
    LOG_FILE="${FT_OUTPUT}/ft_$(date +%Y%m%d_%H%M%S).log"
    echo "[INFO] Logging to ${LOG_FILE}"
    "${FT_CMD[@]}" 2>&1 | tee "${LOG_FILE}"
fi

echo "[INFO] All training phases finished."
