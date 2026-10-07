"""
Script per testare Depth Anything 3 (da3metric-large) su DFC19.
Carica le immagini RGB, predice la profondità metrica, converte in nDSM,
genera maschere binarie e confronta con il DSM ground truth.
"""

import os
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# Assicurati che il pacchetto depth_anything_3 sia nel path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from depth_anything_3.api import DepthAnything3

# ---------------------------------------------------------------------------
# Configurazione
# ---------------------------------------------------------------------------
DATASET_ROOT = Path("/data/waste/volume-estimation/dfc19")
SPLIT = "val"                       # "train" o "val"
RGB_DIR = DATASET_ROOT / SPLIT / "rgb"
DSM_DIR = DATASET_ROOT / SPLIT / "dsm"
OUTPUT_DIR = Path("output_dfc19_da3")
NUM_SAMPLES = None                  # None = tutto lo split; altrimenti un int

# Parametri per la maschera binaria (alberi vs suolo)
HEIGHT_THRESHOLD = 2.0              # metri

# Parametri inferenza DA3
PROCESS_RES = 504                   # risoluzione di processing (default modello)
BATCH_SIZE = 1                      # DA3 lavora meglio con piccoli batch su immagini grandi

OUTPUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Caricamento modello
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[*] Using device: {device}")

print("[*] Loading depth-anything/da3metric-large ...")
model = DepthAnything3.from_pretrained("depth-anything/da3metric-large")
model = model.to(device=device)
model.eval()
print("[*] Model loaded.")

# ---------------------------------------------------------------------------
# Utilità
# ---------------------------------------------------------------------------

def load_rgb(path: Path) -> np.ndarray:
    """Carica un'immagine RGB (PIL supporta TIFF DFC19)."""
    img = Image.open(path).convert("RGB")
    return np.array(img)


def load_dsm(path: Path) -> np.ndarray:
    """Carica il DSM ground truth in metri."""
    img = Image.open(path)
    arr = np.array(img)
    return arr.astype(np.float32)


def resize_pred_to_gt(pred: np.ndarray, gt_shape: tuple) -> np.ndarray:
    """Ridimensiona la predizione alla risoluzione del GT con interpolazione bilineare."""
    t = torch.from_numpy(pred).unsqueeze(0).unsqueeze(0).float()  # [1,1,H,W]
    t = F.interpolate(t, size=gt_shape, mode="bilinear", align_corners=False)
    return t.squeeze().numpy()


def compute_mask(ndsm: np.ndarray, threshold: float = HEIGHT_THRESHOLD) -> np.ndarray:
    """Maschera binaria: True dove l'altezza è sopra soglia."""
    return ndsm > threshold


def compute_metrics(mask_gt: np.ndarray, mask_pred: np.ndarray) -> dict:
    """Calcola IoU, Accuracy, Precision, Recall, F1 per maschere binarie."""
    tp = int(np.logical_and(mask_gt, mask_pred).sum())
    fp = int(np.logical_and(~mask_gt, mask_pred).sum())
    fn = int(np.logical_and(mask_gt, ~mask_pred).sum())
    tn = int(np.logical_and(~mask_gt, ~mask_pred).sum())

    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    acc = (tp + tn) / mask_gt.size
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "iou": iou,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def align_pred_to_gt(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray = None):
    """
    Allinea la predizione alla GT con una trasformazione affine robusta
    basata sui percentili 2 e 98. Questo evita outlier e scala negativi.
    Ritorna predizione allineata.
    """
    if mask is None:
        mask = np.isfinite(pred) & np.isfinite(gt)
    p = pred[mask]
    g = gt[mask]

    p_low, p_high = np.percentile(p, [2, 98])
    g_low, g_high = np.percentile(g, [2, 98])

    if p_high - p_low < 1e-6:
        # Predizione quasi costante, ritorna solo shift della mediana
        return pred - np.median(p) + np.median(g)

    scale = (g_high - g_low) / (p_high - p_low)
    aligned = (pred - p_low) * scale + g_low
    return aligned


# ---------------------------------------------------------------------------
# Loop inferenza
# ---------------------------------------------------------------------------

rgb_files = sorted([f for f in RGB_DIR.iterdir() if f.suffix.lower() in (".tif", ".tiff")])
if NUM_SAMPLES is not None:
    rgb_files = rgb_files[:NUM_SAMPLES]

print(f"[*] Found {len(rgb_files)} RGB images in {RGB_DIR}")

results = []

for rgb_path in tqdm(rgb_files, desc="Inference"):
    basename = rgb_path.stem  # es. JAX_004_010_RGB
    # DFC19: i file DSM hanno lo stesso nome senza suffisso _RGB
    dsm_name = basename.replace("_RGB", "") + ".tif"
    dsm_path = DSM_DIR / dsm_name
    if not dsm_path.exists():
        # Prova a cercare senza sostituire (alcuni dataset usano nomi identici)
        dsm_path = DSM_DIR / (basename + ".tif")
        if not dsm_path.exists():
            warnings.warn(f"DSM not found for {rgb_path.name}, skipping.")
            continue

    # --- Inferenza DA3 ----------------------------------------------------
    try:
        prediction = model.inference(
            [str(rgb_path)],
            export_dir=None,
            process_res=PROCESS_RES,
        )
    except Exception as e:
        warnings.warn(f"Inference failed for {rgb_path.name}: {e}")
        continue

    # depth shape: [N, H, W]
    pred_depth = prediction.depth[0]  # [H, W] float32

    # --- Carica GT --------------------------------------------------------
    dsm_gt = load_dsm(dsm_path)  # [H_gt, W_gt]

    # --- Ridimensiona predizione alla risoluzione GT ----------------------
    pred_depth_resized = resize_pred_to_gt(pred_depth, dsm_gt.shape)

    # --- Calcola nDSM GT --------------------------------------------------
    # Il DSM fornito è già in metri. Approssimiamo il suolo con il minimo.
    ndsm_gt = dsm_gt - np.nanmin(dsm_gt)
    # Ignora eventuali NaN
    valid_mask = np.isfinite(ndsm_gt)

    # --- Calcola nDSM Predetto --------------------------------------------
    # DA3 metric restituisce la distanza dalla camera.
    # Per immagini aeree nadir, assumiamo che il punto più lontano (massima depth)
    # corrisponda al suolo e l'altezza sia proporzionale a (max_depth - depth).
    # Se il modello non fosse addestrato su aeree, applichiamo anche un allineamento
    # lineare alla GT per compensare offset/scala.
    ndsm_pred_raw = np.max(pred_depth_resized) - pred_depth_resized

    # Allineamento affine per massimizzare la comparabilità metrica
    ndsm_pred = align_pred_to_gt(ndsm_pred_raw, ndsm_gt, mask=valid_mask)

    # --- Maschere binarie -------------------------------------------------
    mask_gt = compute_mask(ndsm_gt, HEIGHT_THRESHOLD)
    mask_pred = compute_mask(ndsm_pred, HEIGHT_THRESHOLD)

    # --- Metriche ---------------------------------------------------------
    metrics = compute_metrics(mask_gt, mask_pred)

    # --- Metriche di regressione (nDSM) -----------------------------------
    diff = np.abs(ndsm_gt[valid_mask] - ndsm_pred[valid_mask])
    metrics["mae"] = float(np.mean(diff))
    metrics["rmse"] = float(np.sqrt(np.mean(diff ** 2)))

    # --- Salvataggio immagini ---------------------------------------------
    rgb_img = load_rgb(rgb_path)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(rgb_img)
    axes[0].set_title("RGB")
    axes[1].imshow(ndsm_gt, cmap="turbo", vmin=0, vmax=np.percentile(ndsm_gt[valid_mask], 98))
    axes[1].set_title("nDSM GT")
    axes[2].imshow(ndsm_pred, cmap="turbo", vmin=0, vmax=np.percentile(ndsm_pred[valid_mask], 98))
    axes[2].set_title("nDSM Pred (aligned)")
    # Overlay maschere: verde=TP, rosso=FP, blu=FN
    overlay = np.zeros((*mask_gt.shape, 3), dtype=np.uint8)
    overlay[np.logical_and(mask_gt, mask_pred)] = [0, 255, 0]      # TP
    overlay[np.logical_and(~mask_gt, mask_pred)] = [255, 0, 0]      # FP
    overlay[np.logical_and(mask_gt, ~mask_pred)] = [0, 0, 255]      # FN
    axes[3].imshow(overlay)
    axes[3].set_title(
        f"Masks  IoU={metrics['iou']:.2f}  Acc={metrics['accuracy']:.2f}"
    )
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    out_path = OUTPUT_DIR / f"{rgb_path.stem}_compare.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    results.append({
        "name": rgb_path.name,
        **metrics,
    })

    tqdm.write(
        f"{rgb_path.name}: IoU={metrics['iou']:.3f}, Acc={metrics['accuracy']:.3f}, "
        f"MAE={metrics['mae']:.2f}m, RMSE={metrics['rmse']:.2f}m"
    )

# ---------------------------------------------------------------------------
# Riassunto finale
# ---------------------------------------------------------------------------
if results:
    import pandas as pd

    df = pd.DataFrame(results)
    summary_path = OUTPUT_DIR / "summary.csv"
    df.to_csv(summary_path, index=False)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(df[["iou", "accuracy", "precision", "recall", "f1", "mae", "rmse"]].mean())
    print(f"\n[*] Risultati salvati in: {OUTPUT_DIR}")
else:
    print("[!] Nessun risultato prodotto.")
