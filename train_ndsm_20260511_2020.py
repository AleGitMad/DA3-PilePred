#!/usr/bin/env python3
"""
Train Depth Anything 3 Metric Large on DFC19/23 for nDSM prediction.

The model is fine-tuned to predict normalized Digital Surface Model (nDSM)
from aerial/satellite RGB images.

Usage:
    python train_ndsm.py \
        --data_root /data/waste/volume-estimation/dfc19 \
        --output_dir ./checkpoints/da3_ndsm \
        --batch_size 2 \
        --epochs 50 \
        --lr 5e-5 \
        --lr_head_multiplier 10.0 \
        --process_res 518 \
        --crop_size 448 \
        --max_depth 80.0
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

# Enable TF32 on Ampere/Hopper/Blackwell GPUs for much faster matmuls
torch.set_float32_matmul_precision('high')
from torch import nn
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, ConcatDataset, Subset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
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

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# =============================================================================
# Visualization helpers
# =============================================================================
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


# =============================================================================
# Head bias initialization helper
# =============================================================================
@torch.no_grad()
def init_head_bias(model: nn.Module, dataset: torch.utils.data.Dataset, max_depth: float, num_samples: int = 100):
    """
    Inizializza il bias dell'ultimo layer conv dell'head in modo che
    l'output iniziale (prima del training) sia vicino alla media del target.
    Questo previene il collasso a zero del sigmoid quando il target è molto
    più basso del punto medio (0.5 * max_depth).
    """
    total = 0.0
    count = 0
    for i in range(min(num_samples, len(dataset))):
        sample = dataset[i]
        ndsm = sample["ndsm"]
        valid = sample["valid_mask"]
        if valid.sum() > 0:
            total += ndsm[valid].sum().item()
            count += valid.sum().item()

    if count == 0:
        print("[!] Warning: no valid pixels found for head bias init.")
        return

    mean_depth = total / count
    target_prob = np.clip(mean_depth / max_depth, 0.001, 0.999)
    bias_init = float(np.log(target_prob / (1.0 - target_prob)))

    head = model.model.head
    last_conv = head.scratch.output_conv2[-1]  # nn.Conv2d finale
    if last_conv.bias is not None:
        last_conv.bias.fill_(bias_init)

    print(
        f"[*] Head bias initialized to {bias_init:.4f} "
        f"(target_prob={target_prob:.4f}, mean_depth={mean_depth:.2f}m)"
    )


# =============================================================================
# Training / Validation loops
# =============================================================================
def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler | None,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    args,
    amp_dtype: torch.dtype | None,
    use_fp16_scaler: bool,
    ref_weights: dict | None = None,
    dfc_weight: float = 0.5,
    writer: SummaryWriter | None = None,
):
    model.train()
    is_joint = ref_weights is not None and args.dfc23_root is not None

    accum = {"loss": 0.0}
    if is_joint:
        accum.update({"loss_19": 0.0, "loss_23": 0.0, "l2sp": 0.0})
        metrics_keys = ["s1", "delta1", "MAE", "rmse"]
        metrics_accum = {f"{m}_19": 0.0 for m in metrics_keys}
        metrics_accum.update({f"{m}_23": 0.0 for m in metrics_keys})
        metrics_accum.update({f"{m}_all": 0.0 for m in metrics_keys})
    else:
        metrics_accum = {"s1": 0.0, "delta1": 0.0, "MAE": 0.0, "rmse": 0.0}
    num_batches = 0
    pbar = tqdm(dataloader, desc=f"Train Epoch {epoch}")

    for batch_idx, batch in enumerate(pbar):
        rgb = batch["rgb"].to(device, non_blocking=True)
        ndsm_gt = batch["ndsm"].to(device, non_blocking=True)
        valid = batch["valid_mask"].to(device, non_blocking=True)
        rgb_input = rgb.unsqueeze(1)

        optimizer.zero_grad()

        with autocast(device_type=device.type, dtype=amp_dtype, enabled=args.amp):
            output = model.model(rgb_input)
            pred = output["ndsm"].squeeze(1) * args.max_depth

            if is_joint and "dataset_id" in batch:
                ids = batch["dataset_id"].to(device)
                mask_19 = ids == 0
                mask_23 = ids == 1

                loss_19 = masked_criterion(
                    criterion, pred[mask_19], ndsm_gt[mask_19], valid[mask_19]
                )
                loss_23 = masked_criterion(
                    criterion, pred[mask_23], ndsm_gt[mask_23], valid[mask_23]
                )
                l2sp = args.l2sp_lambda * compute_l2sp(model, ref_weights)

                loss = (1 - dfc_weight) * loss_19 + dfc_weight * loss_23 + l2sp
            else:
                loss = criterion(pred, ndsm_gt, valid)

        # Debug: log pred stats on first batch to catch zero-collapse early
        if batch_idx == 0 and epoch == 0:
            with torch.no_grad():
                print(
                    f"    [Debug Epoch 0 Batch 0] pred range: [{pred.min():.3f}, {pred.max():.3f}] "
                    f"mean: {pred.mean():.3f}  |  GT range: [{ndsm_gt[valid].min():.3f}, {ndsm_gt[valid].max():.3f}] "
                    f"GT mean: {ndsm_gt[valid].mean():.3f}"
                )

        if use_fp16_scaler:
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        scheduler.step()

        with torch.no_grad():
            if is_joint and "dataset_id" in batch:
                m_all = eval_depth(pred, ndsm_gt, valid)
                m_19 = eval_depth(pred[mask_19], ndsm_gt[mask_19], valid[mask_19]) if mask_19.any() else {k: 0.0 for k in m_all}
                m_23 = eval_depth(pred[mask_23], ndsm_gt[mask_23], valid[mask_23]) if mask_23.any() else {k: 0.0 for k in m_all}
            else:
                m_all = eval_depth(pred, ndsm_gt, valid)

        accum["loss"] += loss.item()
        if is_joint and "dataset_id" in batch:
            accum["loss_19"] += loss_19.item() if mask_19.any() else 0.0
            accum["loss_23"] += loss_23.item() if mask_23.any() else 0.0
            accum["l2sp"] += l2sp.item()
            for k in metrics_keys:
                metrics_accum[f"{k}_19"] += m_19[k]
                metrics_accum[f"{k}_23"] += m_23[k]
                metrics_accum[f"{k}_all"] += m_all[k]
            postfix = {
                "loss_19": f"{loss_19.item() if mask_19.any() else 0:.3f}",
                "loss_23": f"{loss_23.item() if mask_23.any() else 0:.3f}",
                "MAE_19": f"{m_19.get('MAE', 0):.2f}",
                "MAE_23": f"{m_23.get('MAE', 0):.2f}",
                "l2sp": f"{l2sp.item():.2e}",
            }
        else:
            for k in metrics_accum:
                metrics_accum[k] += m_all[k]
            postfix = {"loss": f"{loss.item():.4f}", "MAE": f"{m_all['MAE']:.3f}", "rmse": f"{m_all['rmse']:.3f}"}
        num_batches += 1
        pbar.set_postfix(postfix)

        if writer is not None and batch_idx % args.log_interval == 0:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar("train/loss", loss.item(), global_step)
            if is_joint and "dataset_id" in batch:
                writer.add_scalar("train/loss_19", accum["loss_19"] / num_batches, global_step)
                writer.add_scalar("train/loss_23", accum["loss_23"] / num_batches, global_step)
                writer.add_scalar("train/l2sp", l2sp.item(), global_step)
                writer.add_scalar("train/MAE_19", m_19["MAE"], global_step)
                writer.add_scalar("train/MAE_23", m_23["MAE"], global_step)
            else:
                writer.add_scalar("train/MAE", m_all["MAE"], global_step)
                writer.add_scalar("train/rmse", m_all["rmse"], global_step)
                writer.add_scalar("train/s1", m_all["s1"], global_step)
                writer.add_scalar("train/delta1", m_all["delta1"], global_step)
            writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)

        if writer is not None and batch_idx % args.log_img_interval == 0:
            with torch.no_grad():
                global_step = epoch * len(dataloader) + batch_idx
                mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
                std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
                vis_img = (rgb[0] * std + mean).clamp(0, 1)
                vis_gt = ndsm_gt[0].detach()
                vis_pred = pred[0].detach()
                vis_valid = valid[0].detach()
                vis_gt_vis = vis_gt.clone()
                vis_gt_vis[~vis_valid] = 0.0
                vmax = max(vis_gt_vis.max().item(), vis_pred.max().item())
                vmin = 0.0
                gt_color = colorize(vis_gt_vis, vmin=vmin, vmax=vmax)
                pred_color = colorize(vis_pred, vmin=vmin, vmax=vmax)
                diff = torch.abs(vis_pred - vis_gt)
                diff_vis = diff.clone()
                diff_vis[~vis_valid] = 0.0
                diff_color = colorize(diff_vis, vmin=0.0, vmax=max(diff_vis.max().item(), 1e-6))
                writer.add_image("train_vis/1_rgb", vis_img, global_step)
                writer.add_image("train_vis/2_ndsm_gt", gt_color, global_step)
                writer.add_image("train_vis/3_ndsm_pred", pred_color, global_step)
                writer.add_image("train_vis/4_ndsm_diff", diff_color, global_step)
                writer.flush()

    avg = {k: v / max(num_batches, 1) for k, v in accum.items()}
    avg_metrics = {k: v / max(num_batches, 1) for k, v in metrics_accum.items()}
    return avg, avg_metrics


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    args,
    amp_dtype: torch.dtype | None,
    writer: SummaryWriter | None = None,
):
    model.eval()
    total_loss = 0.0
    metrics_accum = {"s1": 0.0, "delta1": 0.0, "MAE": 0.0, "rmse": 0.0}
    num_batches = 0

    for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Val Epoch {epoch}")):
        rgb = batch["rgb"].to(device, non_blocking=True)
        ndsm_gt = batch["ndsm"].to(device, non_blocking=True)
        valid = batch["valid_mask"].to(device, non_blocking=True)

        rgb_input = rgb.unsqueeze(1)

        with autocast(dtype=amp_dtype, enabled=args.amp):
            output = model.model(rgb_input)
            pred = output["ndsm"].squeeze(1) * args.max_depth
            loss = criterion(pred, ndsm_gt, valid)

        metrics = eval_depth(pred, ndsm_gt, valid)

        total_loss += loss.item()
        for k in metrics_accum:
            metrics_accum[k] += metrics[k]
        num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    avg_metrics = {k: v / max(num_batches, 1) for k, v in metrics_accum.items()}

    if writer is not None:
        writer.add_scalar("val/loss", avg_loss, epoch)
        writer.add_scalar("val/MAE", avg_metrics["MAE"], epoch)
        writer.add_scalar("val/rmse", avg_metrics["rmse"], epoch)
        writer.add_scalar("val/s1", avg_metrics["s1"], epoch)
        writer.add_scalar("val/delta1", avg_metrics["delta1"], epoch)

        # Log validation images (last batch)
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
        vis_img = (rgb[0] * std + mean).clamp(0, 1)

        vis_gt = ndsm_gt[0].detach()
        vis_pred = pred[0].detach()
        vis_valid = valid[0].detach()

        vis_gt_vis = vis_gt.clone()
        vis_gt_vis[~vis_valid] = 0.0

        vmax = max(vis_gt_vis.max().item(), vis_pred.max().item())
        vmin = 0.0

        gt_color = colorize(vis_gt_vis, vmin=vmin, vmax=vmax)
        pred_color = colorize(vis_pred, vmin=vmin, vmax=vmax)

        diff = torch.abs(vis_pred - vis_gt)
        diff_vis = diff.clone()
        diff_vis[~vis_valid] = 0.0
        diff_color = colorize(diff_vis, vmin=0.0, vmax=max(diff_vis.max().item(), 1e-6))

        writer.add_image("val_vis/1_rgb", vis_img, epoch)
        writer.add_image("val_vis/2_ndsm_gt", gt_color, epoch)
        writer.add_image("val_vis/3_ndsm_pred", pred_color, epoch)
        writer.add_image("val_vis/4_ndsm_diff", diff_color, epoch)
        writer.flush()

    return avg_loss, avg_metrics


# =============================================================================
# Joint training helpers
# =============================================================================
def compute_l2sp(model, ref_weights):
    """L2-SP penalty: squared L2 distance of backbone params from reference."""
    loss = torch.tensor(0.0, device=next(model.parameters()).device)
    for name, param in model.named_parameters():
        if name in ref_weights:
            loss = loss + torch.sum((param - ref_weights[name]) ** 2)
    return loss


def get_dfcsplit_weight(epoch, args):
    """Linear ramp of DFC23 weight from dfc_weight_start to dfc_weight_end."""
    if epoch < 1:
        return args.dfc_weight_start
    fraction = min(1.0, (epoch - 1) / max(1, args.dfc_ramp_epochs))
    return args.dfc_weight_start + fraction * (args.dfc_weight_end - args.dfc_weight_start)


def masked_criterion(criterion, pred, target, valid_mask):
    """Apply criterion only on tensors that have valid pixels, return 0 otherwise."""
    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    return criterion(pred, target, valid_mask)


@torch.no_grad()
def validate_joint(
    model,
    loader_19,
    loader_23,
    criterion,
    device,
    epoch,
    args,
    amp_dtype,
    writer=None,
):
    model.eval()
    results = {}
    for label, loader in [("dfc19", loader_19), ("dfc23", loader_23)]:
        total_loss = 0.0
        metrics_accum = {"s1": 0.0, "delta1": 0.0, "MAE": 0.0, "rmse": 0.0}
        num_batches = 0
        for batch in tqdm(loader, desc=f"Val {label} E{epoch}"):
            rgb = batch["rgb"].to(device, non_blocking=True)
            ndsm_gt = batch["ndsm"].to(device, non_blocking=True)
            valid = batch["valid_mask"].to(device, non_blocking=True)
            rgb_input = rgb.unsqueeze(1)
            with autocast(device_type=device.type, dtype=amp_dtype, enabled=args.amp):
                output = model.model(rgb_input)
                pred = output["ndsm"].squeeze(1) * args.max_depth
                loss = criterion(pred, ndsm_gt, valid)
            metrics = eval_depth(pred, ndsm_gt, valid)
            total_loss += loss.item()
            for k in metrics_accum:
                metrics_accum[k] += metrics[k]
            num_batches += 1
        avg_loss = total_loss / max(num_batches, 1)
        avg_metrics = {k: v / max(num_batches, 1) for k, v in metrics_accum.items()}
        results[label] = (avg_loss, avg_metrics)
        if writer:
            for k, v in avg_metrics.items():
                writer.add_scalar(f"val_{label}/{k}", v, epoch)
            writer.add_scalar(f"val_{label}/loss", avg_loss, epoch)
    return results
def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune DA3 Metric Large on DFC nDSM"
    )

    # Data
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./checkpoints/da3_ndsm")
    parser.add_argument("--process_res", type=int, default=518)
    parser.add_argument("--crop_size", type=int, default=448)
    parser.add_argument("--num_workers", type=int, default=4)

    # Model
    parser.add_argument(
        "--model_name",
        type=str,
        default="da3metric-large-ndsm",
        help="Model config name (registered in depth_anything_3)",
    )
    parser.add_argument("--max_depth", type=float, default=80.0)
    parser.add_argument("--freeze_backbone", action="store_true")

    # Training
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--lr_head_multiplier", type=float, default=1.0,
                        help="LR multiplier for the head. WARNING: values > 1.0 can cause sigmoid collapse to zero.")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no_amp", dest="amp", action="store_false")

    # Loss
    parser.add_argument("--loss", type=str, default="l1grad", choices=["l1grad"])
    parser.add_argument("--grad_weight", type=float, default=0.25)
    parser.add_argument("--grad_scales", type=int, default=4)

    # Schedule
    parser.add_argument("--warmup_epochs", type=int, default=0)

    # Joint training (DFC19 + DFC23)
    parser.add_argument("--dfc23_root", type=str, default=None,
                        help="DFC23 data root for joint training (enables dual-dataset mode)")
    parser.add_argument("--dfc_weight_start", type=float, default=0.3,
                        help="Starting DFC23 loss weight (0-1)")
    parser.add_argument("--dfc_weight_end", type=float, default=0.9,
                        help="Final DFC23 loss weight (0-1)")
    parser.add_argument("--dfc_ramp_epochs", type=int, default=30,
                        help="Epochs to ramp dfc_weight from start to end")
    parser.add_argument("--l2sp_lambda", type=float, default=0.0,
                        help="L2-SP penalty coefficient (recommended 0.001-0.01)")
    parser.add_argument("--l2sp_ckpt", type=str, default=None,
                        help="DFC19 checkpoint for L2-SP reference weights")

    # Logging & Checkpointing
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--log_img_interval", type=int, default=200)
    parser.add_argument("--val_interval", type=int, default=1)
    parser.add_argument("--save_interval", type=int, default=5)
    parser.add_argument("--resume", type=str, default=None)

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device: {device}")
    print(f"[*] Output dir: {args.output_dir}")
    os.makedirs(args.output_dir, exist_ok=True)

    with open(os.path.join(args.output_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "tb"))

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    # ------------------------------------------------------------------
    # Datasets
    # ------------------------------------------------------------------
    print("[*] Loading datasets...")
    is_joint = args.dfc23_root is not None

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    if is_joint:
        # DFC19 (primary, always has train + val)
        dfc19_train = DFCDataset(
            root=args.data_root, split="train",
            process_res=args.process_res, augment=True,
            crop_size=args.crop_size, max_depth=args.max_depth,
            dataset_id=0,
        )
        val_loader_19 = DataLoader(
            DFCDataset(
                root=args.data_root, split="val",
                process_res=args.process_res, augment=False,
                crop_size=args.crop_size, max_depth=args.max_depth,
                dataset_id=0,
            ),
            shuffle=False, drop_last=False,
            **loader_kwargs,
        )

        # DFC23 (train only → split 80/20 for train/val)
        dfc23_full = DFCDataset(
            root=args.dfc23_root, split="train",
            process_res=args.process_res, augment=True,
            crop_size=args.crop_size, max_depth=args.max_depth,
            dataset_id=1,
        )
        dfc23_val_base = DFCDataset(
            root=args.dfc23_root, split="train",
            process_res=args.process_res, augment=False,
            crop_size=args.crop_size, max_depth=args.max_depth,
            dataset_id=1,
        )
        n23 = len(dfc23_full)
        idx = list(range(n23))
        random.Random(42).shuffle(idx)
        split_23 = int(0.8 * n23)
        dfc23_train = Subset(dfc23_full, idx[:split_23])
        dfc23_val = Subset(dfc23_val_base, idx[split_23:])

        val_loader_23 = DataLoader(
            dfc23_val,
            shuffle=False, drop_last=False,
            **loader_kwargs,
        )

        # Combined dataset with 50/50 weighted sampling
        joint_train = ConcatDataset([dfc19_train, dfc23_train])
        n19, n23t = len(dfc19_train), len(dfc23_train)
        weights = [0.5 / n19] * n19 + [0.5 / n23t] * n23t
        sampler = WeightedRandomSampler(
            weights, num_samples=n19 + n23t, replacement=True,
            generator=torch.Generator().manual_seed(42),
        )
        train_loader = DataLoader(
            joint_train, sampler=sampler,
            drop_last=True, **loader_kwargs,
        )

        # Keep reference for head bias init later
        train_ds_for_bias = dfc19_train

        print(f"    DFC19: train={n19}  val={len(val_loader_19.dataset)}")
        print(f"    DFC23: train={n23t}  val={len(dfc23_val)} (split from train)")
    else:
        # Single-dataset mode
        train_ds = DFCDataset(
            root=args.data_root, split="train",
            process_res=args.process_res, augment=True,
            crop_size=args.crop_size, max_depth=args.max_depth,
        )
        val_ds = DFCDataset(
            root=args.data_root, split="val",
            process_res=args.process_res, augment=False,
            crop_size=args.crop_size, max_depth=args.max_depth,
        )
        print(f"    Train: {len(train_ds)}  |  Val: {len(val_ds)}")

        train_loader = DataLoader(
            train_ds, shuffle=True, drop_last=True, **loader_kwargs,
        )
        val_loader = DataLoader(
            val_ds, shuffle=False, drop_last=False, **loader_kwargs,
        )

        train_ds_for_bias = train_ds

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    print(f"[*] Loading model config: {args.model_name} ...")
    model = DepthAnything3(model_name=args.model_name)
    model = model.to(device)

    # Transfer pretrained weights from official DA3Metric-Large
    # We transfer BOTH backbone (DINOv2) and head (DPT) weights since the
    # DPT architecture is identical -- only the final activation differs
    # (exp -> sigmoid), which is recomputed in forward, not stored in weights.
    print("[*] Loading pretrained model from depth-anything/DA3METRIC-LARGE ...")
    try:
        pretrained = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE")
        pretrained_model = pretrained.model

        if hasattr(pretrained_model, 'da3_metric') and hasattr(pretrained_model, 'da3'):
            src_state = pretrained_model.da3_metric.state_dict()
            print("    Detected nested model -- using da3_metric branch.")
        else:
            src_state = pretrained_model.state_dict()
            print("    Detected single-branch model.")

        dst_state = model.model.state_dict()
        loaded, skipped = 0, 0
        for k, v in src_state.items():
            if k in dst_state and v.shape == dst_state[k].shape:
                dst_state[k] = v.clone()
                loaded += 1
            else:
                skipped += 1

        model.model.load_state_dict(dst_state, strict=True)
        print(f"    Transferred {loaded} params ({skipped} skipped).")
    except Exception as e:
        print(f"    WARNING: Could not load pretrained model: {e}")
        print("    Training from scratch (random init).")

    if args.freeze_backbone:
        print("[*] Freezing backbone (DINOv2).")
        for param in model.model.backbone.parameters():
            param.requires_grad = False

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    Total params: {total_params:,}  |  Trainable: {trainable_params:,}")

    # ------------------------------------------------------------------
    # Initialize head bias to dataset mean (prevents sigmoid collapse)
    # ------------------------------------------------------------------
    init_head_bias(model, train_ds_for_bias, args.max_depth, num_samples=100)

    # ------------------------------------------------------------------
    # L2-SP reference weights (anti-forgetting for joint training)
    # ------------------------------------------------------------------
    ref_weights = None
    if is_joint and args.l2sp_lambda > 0 and args.l2sp_ckpt:
        print(f"[*] Loading L2-SP reference weights from {args.l2sp_ckpt} ...")
        try:
            ckpt = torch.load(args.l2sp_ckpt, map_location=device, weights_only=False)
            ckpt_state = ckpt["model"]
            ref_weights = {}
            for name, param in model.named_parameters():
                if "backbone" in name and name in ckpt_state:
                    ref_weights[name] = ckpt_state[name].clone().to(device)
            print(f"    L2-SP: loaded {len(ref_weights)} backbone reference params "
                  f"(lambda={args.l2sp_lambda})")
        except Exception as e:
            print(f"    WARNING: Could not load L2-SP reference: {e}")
            ref_weights = None

    # ------------------------------------------------------------------
    # Optimizer (differential LR)
    # ------------------------------------------------------------------
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = [
        {"params": backbone_params, "lr": args.lr},
        {"params": head_params, "lr": args.lr * args.lr_head_multiplier},
    ]
    print(
        f"[*] Differential LR: backbone={args.lr}, "
        f"head={args.lr * args.lr_head_multiplier}"
    )

    # Optimizer (AdamW with differential LR)
    # NOTE: We use AdamW (not SGD) because it's the standard for ViT
    # fine-tuning and converges much faster on dense prediction tasks.
    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
    )

    # AMP strategy: bf16 (no scaler needed) > fp16 + GradScaler > fp32
    use_bf16 = args.amp and torch.cuda.is_bf16_supported()
    use_fp16_scaler = args.amp and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if args.amp else None)

    scaler = GradScaler(enabled=use_fp16_scaler)
    if use_bf16:
        print("[*] Using bfloat16 autocast (no GradScaler needed).")
    elif use_fp16_scaler:
        print("[*] Using float16 autocast + GradScaler.")

    # LR scheduler: linear warmup + cosine annealing
    total_iters = args.epochs * len(train_loader)
    warmup_iters = args.warmup_epochs * len(train_loader)

    if warmup_iters > 0:
        warmup = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_iters,
        )
        cosine = CosineAnnealingLR(optimizer, T_max=total_iters - warmup_iters)
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_iters],
        )
        print(
            f"[*] LR schedule: linear warmup ({args.warmup_epochs} epochs) "
            f"+ cosine to 0 over {total_iters} iters."
        )
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=total_iters)
        print(f"[*] LR schedule: cosine to 0 over {total_iters} iters (no warmup).")

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------
    if args.loss == "l1grad":
        criterion = L1GradientLoss(
            grad_weight=args.grad_weight, scales=args.grad_scales
        ).to(device)
    else:
        raise NotImplementedError(f"Unknown loss: {args.loss}")

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------
    start_epoch = 1
    best_mae = float("inf")
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"[*] Resuming from {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            if "scaler" in checkpoint and checkpoint["scaler"] is not None and use_fp16_scaler:
                scaler.load_state_dict(checkpoint["scaler"])
            if "scheduler" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler"])
            start_epoch = checkpoint.get("epoch", 1) + 1
            best_mae = checkpoint.get("best_mae", float("inf"))
            print(f"    Resumed at epoch {start_epoch}, best MAE={best_mae:.3f}")
        else:
            print(f"[!] No checkpoint found at {args.resume}")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    print("[*] Starting training...")
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        dfc_weight = get_dfcsplit_weight(epoch, args) if is_joint else 0.5

        train_accum, train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, criterion,
            device, epoch, args, amp_dtype, use_fp16_scaler,
            ref_weights=ref_weights, dfc_weight=dfc_weight, writer=writer,
        )

        if is_joint:
            print(
                f"[Epoch {epoch}/{args.epochs}] "
                f"L_19: {train_accum['loss_19']:.4f}  "
                f"L_23: {train_accum['loss_23']:.4f}  "
                f"L2SP: {train_accum.get('l2sp', 0):.4f}  "
                f"MAE_19: {train_metrics['MAE_19']:.3f}  "
                f"MAE_23: {train_metrics['MAE_23']:.3f}  "
                f"dfc_w: {dfc_weight:.2f}"
            )
        else:
            print(
                f"[Epoch {epoch}/{args.epochs}] Train Loss: {train_accum['loss']:.4f}  "
                f"MAE: {train_metrics['MAE']:.3f}  rmse: {train_metrics['rmse']:.3f}  "
                f"s1: {train_metrics['s1']:.3f}  delta1: {train_metrics['delta1']:.3f}"
            )

        if epoch % args.val_interval == 0:
            if is_joint:
                val_results = validate_joint(
                    model, val_loader_19, val_loader_23, criterion,
                    device, epoch, args, amp_dtype, writer,
                )
                _, vm19 = val_results["dfc19"]
                _, vm23 = val_results["dfc23"]
                combined_mae = 0.5 * vm19["MAE"] + 0.5 * vm23["MAE"]
                print(
                    f"[Epoch {epoch}/{args.epochs}] "
                    f"Val DFC19 -> Loss: {val_results['dfc19'][0]:.4f}  "
                    f"MAE: {vm19['MAE']:.3f}  rmse: {vm19['rmse']:.3f}"
                )
                print(
                    f"[Epoch {epoch}/{args.epochs}] "
                    f"Val DFC23 -> Loss: {val_results['dfc23'][0]:.4f}  "
                    f"MAE: {vm23['MAE']:.3f}  rmse: {vm23['rmse']:.3f}"
                )
                print(
                    f"    Combined MAE (0.5×dfc19 + 0.5×dfc23): {combined_mae:.3f}"
                )

                if combined_mae < best_mae:
                    best_mae = combined_mae
                    best_path = os.path.join(args.output_dir, "best_model.pth")
                    torch.save({
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict() if use_fp16_scaler else None,
                        "best_mae": best_mae,
                        "val_mae_19": vm19["MAE"],
                        "val_mae_23": vm23["MAE"],
                        "args": vars(args),
                    }, best_path)
                    print(f"    [*] Saved best model (combined MAE={best_mae:.3f}) -> {best_path}")
            else:
                val_loss, val_metrics = validate(
                    model, val_loader, criterion, device, epoch, args, amp_dtype, writer,
                )
                print(
                    f"[Epoch {epoch}/{args.epochs}] Val   Loss: {val_loss:.4f}  "
                    f"MAE: {val_metrics['MAE']:.3f}  rmse: {val_metrics['rmse']:.3f}  "
                    f"s1: {val_metrics['s1']:.3f}  delta1: {val_metrics['delta1']:.3f}"
                )

                if val_metrics["MAE"] < best_mae:
                    best_mae = val_metrics["MAE"]
                    best_path = os.path.join(args.output_dir, "best_model.pth")
                    torch.save({
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict() if use_fp16_scaler else None,
                        "best_mae": best_mae,
                        "args": vars(args),
                    }, best_path)
                    print(f"    [*] Saved best model (MAE={best_mae:.3f}) -> {best_path}")

        if epoch % args.save_interval == 0:
            ckpt_path = os.path.join(
                args.output_dir, f"checkpoint_epoch_{epoch}.pth"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if use_fp16_scaler else None,
                    "scheduler": scheduler.state_dict(),
                    "best_mae": best_mae,
                    "args": vars(args),
                },
                ckpt_path,
            )
            print(f"    [*] Saved checkpoint -> {ckpt_path}")

        epoch_time = time.time() - epoch_start
        print(f"    Epoch time: {epoch_time:.1f}s")

    writer.close()
    print("[*] Training complete.")


if __name__ == "__main__":
    main()
