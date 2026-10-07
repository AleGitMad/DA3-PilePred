#!/usr/bin/env python3
"""
Run inference on all val images using a trained nDSM model (TL or FT),
compute per-image metrics, and log the N worst predictions to TensorBoard.

Usage:
    # Use TL weights
    python eval_worst.py \
        --checkpoint /data/waste/volume-estimation/output/da3metric/tl/best_weights.pth \
        --data_root /data/waste/volume-estimation/dfc19 \
        --top_k 20

    # Use FT model (full checkpoint)
    python eval_worst.py \
        --checkpoint /data/waste/volume-estimation/output/da3metric/ft/best_model.pth \
        --data_root /data/waste/volume-estimation/dfc19 \
        --top_k 20

    # FT model + custom output dir for TensorBoard
    python eval_worst.py \
        --checkpoint /data/waste/volume-estimation/output/da3metric/ft/best_model.pth \
        --data_root /data/waste/volume-estimation/dfc19 \
        --top_k 20 \
        --tb_dir ./tb_worst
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
import torch.nn as nn
from torch.cuda.amp import autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from depth_anything_3.api import DepthAnything3
from dataset.dfc_dataset import DFCDataset
from util.metric_dsm import eval_depth

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def colorize(
    value: torch.Tensor,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "turbo",
) -> torch.Tensor:
    arr = value.detach().cpu().numpy()
    vmin = arr.min() if vmin is None else vmin
    vmax = arr.max() if vmax is None else vmax
    if vmax - vmin > 1e-6:
        arr = (arr - vmin) / (vmax - vmin)
    else:
        arr = arr * 0.0
    cmapper = plt.get_cmap(cmap)
    arr = cmapper(arr)[:, :, :3]
    return torch.from_numpy(arr).permute(2, 0, 1).float()


@torch.no_grad()
def run_inference(
    checkpoint_path: str,
    data_root: str,
    top_k: int,
    tb_dir: str,
    process_res: int,
    max_depth: float,
    device: torch.device,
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
    print(f"[*] Loaded {len(ds)} validation samples from {data_root}/val")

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

    writer = SummaryWriter(log_dir=tb_dir)
    print(f"[*] TensorBoard logs: {tb_dir}")

    results = []

    for idx in tqdm(range(len(ds)), desc="Inference"):
        batch = ds[idx]
        rgb = batch["rgb"].to(device, non_blocking=True)
        ndsm_gt = batch["ndsm"]
        valid = batch["valid_mask"]
        name = batch["name"]

        rgb_input = rgb.unsqueeze(0).unsqueeze(1)

        with autocast(dtype=amp_dtype, enabled=amp_dtype is not None):
            output = model.model(rgb_input)
            pred = output["ndsm"].squeeze(0).squeeze(0).cpu() * max_depth

        ndsm_gt_dev = ndsm_gt.to(device)
        valid_dev = valid.to(device)
        pred_dev = pred.to(device)

        metrics = eval_depth(pred_dev, ndsm_gt_dev, valid_dev)

        gt_valid = ndsm_gt[valid]
        pred_valid = pred[valid]
        metrics["gt_min"] = gt_valid.min().item() if gt_valid.numel() > 0 else 0.0
        metrics["gt_max"] = gt_valid.max().item() if gt_valid.numel() > 0 else 0.0
        metrics["pred_min"] = pred_valid.min().item() if pred_valid.numel() > 0 else 0.0
        metrics["pred_max"] = pred_valid.max().item() if pred_valid.numel() > 0 else 0.0
        metrics["name"] = name
        metrics["idx"] = idx
        results.append((metrics["MAE"], metrics))

    results.sort(key=lambda x: x[0], reverse=True)

    n_worst = min(top_k, len(results))
    print(f"\n[*] Top {n_worst} worst predictions (by MAE):")
    print(f"{'Rank':<6} {'Name':<20} {'MAE':<8} {'rmse':<8} {'s1':<8} {'d1':<8} {'pred_min':<9} {'pred_max':<9} {'gt_min':<9} {'gt_max':<9}")
    print("-" * 100)

    for rank, (_, m) in enumerate(results[:n_worst], 1):
        print(
            f"{rank:<6} {m['name']:<20} "
            f"{m['MAE']:<8.3f} {m['rmse']:<8.3f} "
            f"{m['s1']:<8.4f} {m['delta1']:<8.4f} "
            f"{m['pred_min']:<9.2f} {m['pred_max']:<9.2f} "
            f"{m['gt_min']:<9.2f} {m['gt_max']:<9.2f}"
        )

    print(f"\n[*] Logging worst {n_worst} samples to TensorBoard...")
    print(f"    Color scale: fixed 0 to max_depth={max_depth:.1f}m (red = {max_depth:.1f}m)")
    mean_t = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)

    for rank, (_, m) in enumerate(results[:n_worst], 1):
        idx = m["idx"]
        batch = ds[idx]
        rgb = batch["rgb"].to(device)
        ndsm_gt = batch["ndsm"]
        valid = batch["valid_mask"]
        name = batch["name"]

        rgb_input = rgb.unsqueeze(0).unsqueeze(1)
        with autocast(dtype=amp_dtype, enabled=amp_dtype is not None):
            output = model.model(rgb_input)
            pred = output["ndsm"].squeeze(0).squeeze(0) * max_depth

        pred = pred.cpu()
        vis_img = (rgb * std_t + mean_t).clamp(0, 1).cpu()

        ndsm_gt_dev = ndsm_gt
        valid_dev = valid

        vis_gt = ndsm_gt_dev.clone()
        vis_gt[~valid_dev] = 0.0

        gt_color = colorize(vis_gt, vmin=0.0, vmax=max_depth)
        pred_color = colorize(pred, vmin=0.0, vmax=max_depth)

        diff = torch.abs(pred - ndsm_gt_dev)
        diff[~valid_dev] = 0.0
        diff_color = colorize(diff, vmin=0.0, vmax=max_depth)

        tag = f"worst_{rank:02d}_{name}"
        writer.add_image(f"{tag}/1_rgb", vis_img, 0)
        writer.add_image(f"{tag}/2_ndsm_gt", gt_color, 0)
        writer.add_image(f"{tag}/3_ndsm_pred", pred_color, 0)
        writer.add_image(f"{tag}/4_ndsm_diff", diff_color, 0)

        writer.add_scalar(f"{tag}/MAE", m["MAE"], 0)
        writer.add_scalar(f"{tag}/rmse", m["rmse"], 0)

    summary_maes = [m["MAE"] for _, m in results[:n_worst]]
    writer.add_scalar("worst/avg_MAE", np.mean(summary_maes), 0)
    writer.add_scalar("worst/min_MAE", np.min(summary_maes), 0)
    writer.add_scalar("worst/max_MAE", np.max(summary_maes), 0)

    all_maes = [m["MAE"] for _, m in results]
    writer.add_scalar("all/avg_MAE", np.mean(all_maes), 0)
    writer.add_scalar("all/median_MAE", np.median(all_maes), 0)
    writer.add_scalar("all/rmse", np.sqrt(np.mean([m["rmse"] ** 2 for _, m in results])), 0)

    writer.flush()
    writer.close()

    print(f"\n[*] Done. Run: tensorboard --logdir {tb_dir}")
    print(f"    All samples: {len(results)}  |  Worst shown: {n_worst}")


def main():
    parser = argparse.ArgumentParser(description="Find and visualize worst nDSM predictions")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to TL weights (.pth) or FT full checkpoint (.pth)",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="/data/waste/volume-estimation/dfc19",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=20,
        help="Number of worst predictions to show on TensorBoard",
    )
    parser.add_argument(
        "--tb_dir",
        type=str,
        default=None,
        help="TensorBoard log directory (default: auto-generated from checkpoint dir)",
    )
    parser.add_argument(
        "--process_res",
        type=int,
        default=1024,
        help="Fallback process resolution if args.json not found",
    )
    parser.add_argument(
        "--max_depth",
        type=float,
        default=80.0,
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device: {device}")

    if args.tb_dir is None:
        ckpt_dir = Path(args.checkpoint).parent
        args.tb_dir = str(ckpt_dir / "tb_worst")
    os.makedirs(args.tb_dir, exist_ok=True)

    run_inference(
        checkpoint_path=args.checkpoint,
        data_root=args.data_root,
        top_k=args.top_k,
        tb_dir=args.tb_dir,
        process_res=args.process_res,
        max_depth=args.max_depth,
        device=device,
    )


if __name__ == "__main__":
    main()
