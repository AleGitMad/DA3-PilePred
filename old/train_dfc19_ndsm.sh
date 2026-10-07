#!/bin/bash
# =============================================================================
# Launcher per fine-tuning Depth Anything 3 Metric Large su DFC19 (nDSM)
# =============================================================================
now=$(date +"%Y%m%d_%H%M%S")

# ---------------------------------------------------------------------------
# Iperparametri
# ---------------------------------------------------------------------------
EPOCHS=50
BS=2                        # Riduci se OOM (DA3-Large è pesante a 518px)
GPUS=1                      # Al momento lo script Python non è DDP-ready
LR=1e-5
LR_HEAD_MUL=2.0             # LR maggiore per la testa DPT
PROCESS_RES=518             # Lato lungo resize (multiplo di 14)
CROP_SIZE=448               # Random crop in training

DATA_ROOT=/data/waste/volume-estimation/dfc19
SAVE_PATH=/data/waste/volume-estimation/output/da3metric

MODEL_NAME="depth-anything/DA3METRIC-LARGE"

# Loss weights
W_L1=1.0
W_BERHU=1.0
W_LOG=0.5
W_GRAD=0.1

# Ottimizzatore
GRAD_CLIP=1.0
WEIGHT_DECAY=0.05

# ---------------------------------------------------------------------------
# Selezione GPU
# ---------------------------------------------------------------------------
export CUDA_VISIBLE_DEVICES=1   # <-- cambia in 0, 1, 2, 3 in base alla tua GPU libera

# ---------------------------------------------------------------------------
# Prepara directory
# ---------------------------------------------------------------------------
mkdir -p $SAVE_PATH/logs
mkdir -p $SAVE_PATH/old

# Sposta vecchi log TensorBoard per non mischiarli
if [ -d "$SAVE_PATH/tb" ]; then
    mv $SAVE_PATH/tb $SAVE_PATH/old/tb_${now}
fi

# ---------------------------------------------------------------------------
# Logica di RESUME automatico
# ---------------------------------------------------------------------------
CHECKPOINT_FILE="$SAVE_PATH/best_model.pth"
RESUME_ARG=""

if [ -f "$CHECKPOINT_FILE" ]; then
    echo "--------------------------------------------------------"
    echo "Checkpoint trovato! Riprendo il training da: $CHECKPOINT_FILE"
    echo "--------------------------------------------------------"
    RESUME_ARG="--resume $CHECKPOINT_FILE"
else
    echo "--------------------------------------------------------"
    echo "Nessun checkpoint trovato. Inizio nuovo training."
    echo "--------------------------------------------------------"
fi

# ---------------------------------------------------------------------------
# Lancio training
# Nota: usiamo 'python' perché train_dfc19_ndsm.py NON è ancora DDP-ready.
# Se vuoi usare torchrun + DDP, va prima aggiunto il supporto rank/world_size.
# ---------------------------------------------------------------------------
python train_dfc19_ndsm.py \
    --data_root $DATA_ROOT \
    --output_dir $SAVE_PATH \
    --batch_size $BS \
    --epochs $EPOCHS \
    --lr $LR \
    --lr_head_multiplier $LR_HEAD_MUL \
    --process_res $PROCESS_RES \
    --crop_size $CROP_SIZE \
    --w_l1 $W_L1 \
    --w_berhu $W_BERHU \
    --w_log $W_LOG \
    --w_grad $W_GRAD \
    --grad_clip $GRAD_CLIP \
    --weight_decay $WEIGHT_DECAY \
    --normalize_per_image \
    --amp \
    --scheduler cosine \
    --warmup_epochs 2 \
    --save_interval 5 \
    --val_interval 1 \
    $RESUME_ARG \
    2>&1 | tee -a $SAVE_PATH/logs/${now}.log
