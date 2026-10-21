#!/usr/bin/env python3
"""
Run inference on all val images using a trained nDSM model (TL or FT),
compute per-image metrics, and show the error distribution:
  - per-metric histogram + cumulative count below (MAE/RMSE) or above (s1/delta1) thresholds
  - text table on stdout
  - matplotlib figure saved to disk

Usage:
    python eval_error_distribution.py \
        --checkpoint /data/waste/volume-estimation/output/da3metric/tl/best_weights.pth \
        --data_root /data/waste/volume-estimation/dfc19

    python eval_error_distribution.py \
        --checkpoint /data/waste/volume-estimation/output/da3metric/ft/best_model.pth \
        --data_root /data/waste/volume-estimation/dfc19 \
        --out_plot ./error_distribution.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.cuda.amp import autocast
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from depth_anything_3.api import DepthAnything3
from dataset.dfc_dataset import DFCDataset
from util.metric_dsm import eval_depth


# ---------------------------------------------------------------------------
#  Default thresholds for each metric
# ---------------------------------------------------------------------------
# "lower is better"  -> count images BELOW threshold
# "higher is better" -> count images ABOVE threshold

MAE_THRESHOLDS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0]
RMSE_THRESHOLDS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0]
S1_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
DELTA1_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]


def print_distribution_table(values, thresholds, metric_name, total_images, lower_is_better):
    header = f"  {'Threshold':>10}  {'Count':>6}  {'Ratio':>8}"
    print(f"\n--- {metric_name} ---")
    print(header)
    print(f"  {'-' * 26}")

    if lower_is_better:
        counts = [(t, int((values <= t).sum())) for t in thresholds]
    else:
        counts = [(t, int((values >= t).sum())) for t in thresholds]

    for t, cnt in counts:
        ratio = cnt / total_images
        print(f"  {t:>10.3f}  {cnt:>6d}  {ratio:>7.2%}")

    return counts


def plot_distribution(values, thresholds, metric_name, ax_hist, ax_cum, total_images, lower_is_better, color):
    ax_hist.hist(values, bins=50, color=color, alpha=0.7, edgecolor="white", linewidth=0.3)
    ax_hist.set_title(f"{metric_name} histogram")
    ax_hist.set_ylabel("count")
    ax_hist.set_xlabel(metric_name)

    if lower_is_better:
        cum_counts = [int((values <= t).sum()) for t in thresholds]
    else:
        cum_counts = [int((values >= t).sum()) for t in thresholds]

    cum_ratios = [c / total_images for c in cum_counts]
    ax_cum.plot(thresholds, cum_ratios, marker="o", color=color, linewidth=1.5, markersize=4)
    ax_cum.set_title(f"{metric_name} – cumulative fraction")
    ax_cum.set_ylabel("fraction of images")
    ax_cum.set_xlabel("threshold")
    ax_cum.set_ylim(0, 1.05)
    ax_cum.grid(True, alpha=0.3)


# ---------------------------------------------------------------------------
@torch.no_grad()
def run_inference(
    checkpoint_path: str,
    data_root: str,
    process_res: int,
    max_depth: float,
    device: torch.device,
    out_plot: str,
):
    args_dict = {}
    cfg_dir = Path(checkpoint_path).parent
    cfg_json = cfg_dir / "args.json"
    if cfg_json.exists():
        with open(cfg_json) as f:
            args_dict = json.load(f)
        print(f"[*] Loaded training config from {cfg_json}")

    process_res = args_dict.get("process_res", process_res)
    max_depth = args_dict.get("max_depth", max_depth)
    model_name = args_dict.get("model_name", "da3metric-large-ndsm")
    print(f"[*] process_res={process_res}, max_depth={max_depth}, model_name={model_name}")

    ds = DFCDataset(
        root=data_root,
        split="val",
        process_res=process_res,
        augment=False,
        crop_size=None,
        max_depth=max_depth,
    )
    total = len(ds)
    print(f"[*] Loaded {total} validation samples from {data_root}/val")

    print(f"[*] Creating model: {model_name}")
    model = DepthAnything3(model_name=model_name).to(device)
    model.eval()

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            print("[*] Loading full checkpoint (model + optimizer + scheduler)")
            state_dict = checkpoint["model"]
        elif "args" in checkpoint and "model" not in checkpoint:
            raise ValueError(
                "Checkpoint appears to be a full checkpoint but missing 'model' key. "
                "Use a .pth file from the FT phase or a weights-only file from TL."
            )
        else:
            print("[*] Treating checkpoint as weights-only (state_dict)")
            state_dict = checkpoint
    else:
        raise ValueError(f"Unexpected checkpoint format: {type(checkpoint)}")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[!] Missing keys ({len(missing)}): {missing[:5]}...")
    if unexpected:
        print(f"[!] Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")
    print("[*] Model weights loaded.")

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else None
    print(f"[*] AMP dtype: {amp_dtype}")

    # ---- collect per-image metrics ----
    all_mae = np.empty(total, dtype=np.float32)
    all_rmse = np.empty(total, dtype=np.float32)
    all_s1 = np.empty(total, dtype=np.float32)
    all_delta1 = np.empty(total, dtype=np.float32)

    for idx in tqdm(range(total), desc="Inference"):
        batch = ds[idx]
        rgb = batch["rgb"].to(device, non_blocking=True)
        ndsm_gt = batch["ndsm"]
        valid = batch["valid_mask"]

        rgb_input = rgb.unsqueeze(0).unsqueeze(1)

        with autocast(dtype=amp_dtype, enabled=amp_dtype is not None):
            output = model.model(rgb_input)
            pred = output["ndsm"].squeeze(0).squeeze(0).cpu() * max_depth

        ndsm_gt_dev = ndsm_gt.to(device)
        valid_dev = valid.to(device)
        pred_dev = pred.to(device)

        metrics = eval_depth(pred_dev, ndsm_gt_dev, valid_dev)

        all_mae[idx] = metrics["MAE"]
        all_rmse[idx] = metrics["rmse"]
        all_s1[idx] = metrics["s1"]
        all_delta1[idx] = metrics["delta1"]

    # ---- global stats ----
    print(f"\n[*] Global per-image statistics (mean ± std):")
    for name, arr in [("MAE", all_mae), ("rmse", all_rmse), ("s1", all_s1), ("delta1", all_delta1)]:
        print(f"    {name:>8s}: {np.mean(arr):.4f} ± {np.std(arr):.4f}")

    # ---- distribution tables (stdout) ----
    print(f"\n[*] Distribution of {total} images across thresholds:")

    print_distribution_table(all_mae,   MAE_THRESHOLDS,    "MAE   (lower is better)",               total, lower_is_better=True)
    print_distribution_table(all_rmse,  RMSE_THRESHOLDS,   "rmse  (lower is better)",               total, lower_is_better=True)
    print_distribution_table(all_s1,    S1_THRESHOLDS,     "s1    (% within 1.1  — higher better)", total, lower_is_better=False)
    print_distribution_table(all_delta1,DELTA1_THRESHOLDS, "delta1 (% within 1.25 — higher better)", total, lower_is_better=False)

    # ---- matplotlib figure ----
    fig, axes = plt.subplots(4, 2, figsize=(14, 18))
    fig.suptitle("Per-image error distribution", fontsize=14, y=1.01)

    plot_distribution(all_mae,   MAE_THRESHOLDS,    "MAE",              axes[0, 0], axes[0, 1], total, lower_is_better=True,  color="tab:red")
    plot_distribution(all_rmse,  RMSE_THRESHOLDS,   "rmse",             axes[1, 0], axes[1, 1], total, lower_is_better=True,  color="tab:orange")
    plot_distribution(all_s1,    S1_THRESHOLDS,     "s1 (within 1.1)",  axes[2, 0], axes[2, 1], total, lower_is_better=False, color="tab:green")
    plot_distribution(all_delta1,DELTA1_THRESHOLDS, "delta1 (within 1.25)", axes[3, 0], axes[3, 1], total, lower_is_better=False, color="tab:blue")

    fig.tight_layout()
    fig.savefig(out_plot, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[*] Plot saved to {out_plot}")


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Error distribution analysis for nDSM predictions")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to TL weights or FT full checkpoint (.pth)")
    parser.add_argument("--data_root", type=str, default="/data/waste/volume-estimation/dfc19")
    parser.add_argument("--out_plot", type=str, default=None, help="Output plot path (default: <checkpoint_dir>/error_distribution.png)")
    parser.add_argument("--process_res", type=int, default=1024, help="Fallback process resolution if args.json not found")
    parser.add_argument("--max_depth", type=float, default=80.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device: {device}")

    if args.out_plot is None:
        ckpt_dir = Path(args.checkpoint).parent
        args.out_plot = str(ckpt_dir / "error_distribution.png")

    run_inference(
        checkpoint_path=args.checkpoint,
        data_root=args.data_root,
        process_res=args.process_res,
        max_depth=args.max_depth,
        device=device,
        out_plot=args.out_plot,
    )


if __name__ == "__main__":
    main()
