#!/usr/bin/env python3
"""
Evaluate a checkpoint trained with train_ndsm.py on a DFC dataset split.

Use case: after fine-tuning on DFC23, check how the model performs on the
original DFC19 validation data to detect catastrophic forgetting, or evaluate
on DFC23 train split (which has DSM ground truth) when val has no DSM.

Usage:
    python eval_model.py \
        --ckpt /path/to/best_model.pth \
        --data_root /data/waste/volume-estimation/dfc19 \
        --split val \
        --batch_size 16 \
        --output_dir ./eval_results
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Ensure depth_anything_3 is importable
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from depth_anything_3.api import DepthAnything3
from dataset.dfc_dataset import DFCDataset
from util.loss_dsm import L1GradientLoss
from util.metric_dsm import eval_depth

# =============================================================================
# Validation loop (same logic as validate() in train_ndsm.py)
# =============================================================================
@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_depth: float,
    amp_dtype: torch.dtype | None = None,
) -> tuple[float, dict[str, float]]:
    model.eval()
    total_loss = 0.0
    metrics_accum = {"s1": 0.0, "delta1": 0.0, "MAE": 0.0, "rmse": 0.0}
    num_batches = 0

    pbar = tqdm(dataloader, desc="Eval")
    for batch in pbar:
        rgb = batch["rgb"].to(device, non_blocking=True)
        ndsm_gt = batch["ndsm"].to(device, non_blocking=True)
        valid = batch["valid_mask"].to(device, non_blocking=True)

        rgb_input = rgb.unsqueeze(1)

        with autocast(dtype=amp_dtype, enabled=amp_dtype is not None):
            output = model.model(rgb_input)
            pred = output["ndsm"].squeeze(1) * max_depth
            loss = criterion(pred, ndsm_gt, valid)

        metrics = eval_depth(pred, ndsm_gt, valid)

        total_loss += loss.item()
        for k in metrics_accum:
            metrics_accum[k] += metrics[k]
        num_batches += 1

        pbar.set_postfix(
            {
                "loss": f"{loss.item():.4f}",
                "MAE": f"{metrics['MAE']:.3f}",
                "rmse": f"{metrics['rmse']:.3f}",
            }
        )

    avg_loss = total_loss / max(num_batches, 1)
    avg_metrics = {k: v / max(num_batches, 1) for k, v in metrics_accum.items()}
    return avg_loss, avg_metrics


# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate nDSM checkpoint on a DFC dataset split"
    )
    parser.add_argument(
        "--ckpt", type=str, required=True,
        help="Path to the checkpoint (.pth) from train_ndsm.py",
    )
    parser.add_argument(
        "--split", type=str, default="val",
        help="Dataset split to evaluate on (e.g. train, val)",
    )
    parser.add_argument(
        "--data_root", type=str, required=True,
        help="Root directory of the DFC dataset",
    )
    parser.add_argument(
        "--output_dir", type=str, default="./eval_results",
        help="Directory to save evaluation results",
    )
    parser.add_argument("--model_name", type=str, default="da3metric-large-ndsm")
    parser.add_argument("--max_depth", type=float, default=80.0)
    parser.add_argument("--process_res", type=int, default=518)
    parser.add_argument("--crop_size", type=int, default=448)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU device id to use (sets CUDA_VISIBLE_DEVICES)")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device: {device}")
    print(f"[*] Checkpoint: {args.ckpt}")
    print(f"[*] Data root: {args.data_root}")
    print(f"[*] Output dir: {args.output_dir}")
    os.makedirs(args.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    print(f"[*] Loading dataset split: {args.split} ...")
    val_ds = DFCDataset(
        root=args.data_root,
        split=args.split,
        process_res=args.process_res,
        augment=False,
        crop_size=args.crop_size,
        max_depth=args.max_depth,
    )
    print(f"    Val samples: {len(val_ds)}")

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    print(f"[*] Loading model config: {args.model_name}")
    model = DepthAnything3(model_name=args.model_name)

    # Transfer pretrained backbone/head from DA3METRIC-LARGE, then overwrite
    # with fine-tuned weights from the checkpoint.
    print("[*] Loading pretrained weights from depth-anything/DA3METRIC-LARGE ...")
    try:
        pretrained = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE")
        pretrained_model = pretrained.model

        if hasattr(pretrained_model, "da3_metric") and hasattr(pretrained_model, "da3"):
            src_state = pretrained_model.da3_metric.state_dict()
        else:
            src_state = pretrained_model.state_dict()

        dst_state = model.model.state_dict()
        loaded, skipped = 0, 0
        for k, v in src_state.items():
            if k in dst_state and v.shape == dst_state[k].shape:
                dst_state[k] = v.clone()
                loaded += 1
            else:
                skipped += 1
        model.model.load_state_dict(dst_state, strict=True)
        print(f"    Transferred {loaded} pretrained params ({skipped} skipped).")
    except Exception as e:
        print(f"    WARNING: Could not load pretrained model: {e}")

    print(f"[*] Loading checkpoint weights: {args.ckpt}")
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    ckpt_args = checkpoint.get("args", {})
    ckpt_epoch = checkpoint.get("epoch", "?")
    ckpt_best_mae = checkpoint.get("best_mae", None)

    # Use max_depth from checkpoint args if available, else CLI default
    if ckpt_args and "max_depth" in ckpt_args:
        max_depth = ckpt_args["max_depth"]
        print(f"    Using max_depth={max_depth} from checkpoint args.")
    else:
        max_depth = args.max_depth

    model.load_state_dict(checkpoint["model"])
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    Total params: {total_params:,}  |  Trainable: {trainable_params:,}")

    if ckpt_epoch != "?":
        print(f"    Checkpoint epoch: {ckpt_epoch}")
    if ckpt_best_mae is not None:
        print(f"    Checkpoint best MAE: {ckpt_best_mae:.4f}")

    # ------------------------------------------------------------------
    # Loss (for reporting only)
    # ------------------------------------------------------------------
    criterion = L1GradientLoss(
        grad_weight=0.25, scales=4
    ).to(device)

    # ------------------------------------------------------------------
    # AMP
    # ------------------------------------------------------------------
    amp_dtype = None
    if not args.no_amp and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        print("[*] Using bfloat16 autocast.")
    elif not args.no_amp:
        amp_dtype = torch.float16
        print("[*] Using float16 autocast.")

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------
    print(f"\n[*] Running evaluation on split '{args.split}' ...")
    val_loss, val_metrics = evaluate(
        model, val_loader, criterion, device, max_depth, amp_dtype
    )

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"  Loss   : {val_loss:.4f}")
    print(f"  MAE    : {val_metrics['MAE']:.4f} m")
    print(f"  RMSE   : {val_metrics['rmse']:.4f} m")
    print(f"  s1      : {val_metrics['s1']:.4f}")
    print(f"  delta1  : {val_metrics['delta1']:.4f}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Save results JSON
    # ------------------------------------------------------------------
    results = {
        "checkpoint": args.ckpt,
        "checkpoint_epoch": ckpt_epoch,
        "checkpoint_best_mae": ckpt_best_mae,
        "data_root": args.data_root,
        "split": args.split,
        "model_name": args.model_name,
        "max_depth": max_depth,
        "num_val_samples": len(val_ds),
        "val_loss": val_loss,
        **val_metrics,
    }
    results_path = os.path.join(args.output_dir, "eval.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[*] Results saved to {results_path}")


if __name__ == "__main__":
    main()
