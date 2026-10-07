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
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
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
    writer: SummaryWriter | None = None,
    pretrained_params: dict | None = None,   # *** NUOVO ***
    ewc_lambda: float = 0.0,                 # *** NUOVO ***
):
    model.train()
    total_loss = 0.0
    metrics_accum = {"s1": 0.0, "delta1": 0.0, "MAE": 0.0, "rmse": 0.0}
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Train Epoch {epoch}")
    for batch_idx, batch in enumerate(pbar):
        rgb = batch["rgb"].to(device, non_blocking=True)
        ndsm_gt = batch["ndsm"].to(device, non_blocking=True)
        valid = batch["valid_mask"].to(device, non_blocking=True)

        rgb_input = rgb.unsqueeze(1)

        optimizer.zero_grad()

        with autocast(dtype=amp_dtype, enabled=args.amp):
            output = model.model(rgb_input)
            pred = output["ndsm"].squeeze(1) * args.max_depth
            loss = criterion(pred, ndsm_gt, valid)
            if ewc_lambda > 0 and pretrained_params:
                ewc_loss = torch.tensor(0.0, device=pred.device)
                for name, param in model.named_parameters():
                    if name in pretrained_params:
                        ewc_loss = ewc_loss + torch.sum(
                            (param - pretrained_params[name].to(pred.device)) ** 2
                        )
                loss = loss + ewc_lambda * ewc_loss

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
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.grad_clip
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.grad_clip
                )
            optimizer.step()

        scheduler.step()

        with torch.no_grad():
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

        if writer is not None and batch_idx % args.log_interval == 0:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar("train/loss", loss.item(), global_step)
            writer.add_scalar("train/MAE", metrics["MAE"], global_step)
            writer.add_scalar("train/rmse", metrics["rmse"], global_step)
            writer.add_scalar("train/s1", metrics["s1"], global_step)
            writer.add_scalar("train/delta1", metrics["delta1"], global_step)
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
                diff_color = colorize(
                    diff_vis, vmin=0.0, vmax=max(diff_vis.max().item(), 1e-6)
                )

                writer.add_image("train_vis/1_rgb", vis_img, global_step)
                writer.add_image("train_vis/2_ndsm_gt", gt_color, global_step)
                writer.add_image("train_vis/3_ndsm_pred", pred_color, global_step)
                writer.add_image("train_vis/4_ndsm_diff", diff_color, global_step)
                writer.flush()

    avg_loss = total_loss / max(num_batches, 1)
    avg_metrics = {k: v / max(num_batches, 1) for k, v in metrics_accum.items()}
    return avg_loss, avg_metrics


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
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune DA3 Metric Large on DFC nDSM"
    )

    # Data
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./checkpoints/da3_ndsm")
    parser.add_argument("--process_res", type=int, default=518)
    parser.add_argument("--crop_size", type=int, default=448)
    parser.add_argument("--val_split", type=float, default=0.0,
                        help="Fraction of training data to use for validation "
                             "(0.0 = use val/ dir on disk; >0.0 = random split from train/)")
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

    # Logging & Checkpointing
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--log_img_interval", type=int, default=200)
    parser.add_argument("--val_interval", type=int, default=1)
    parser.add_argument("--save_interval", type=int, default=5)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--weights", type=str, default=None,
                        help="Load only model weights (not optimizer/scheduler/epoch). "
                             "Use this for fine-tuning on a new dataset.")
    parser.add_argument("--ewc_lambda", type=float, default=0.0,
    help="EWC regularization strength toward pretrained weights (0=disabled). "
         "Recommended: 1.0-100.0. Only used with --weights.")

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
    if args.val_split > 0.0:
        # Split training set into train/val (useful when val/ has no DSM)
        full_ds = DFCDataset(
            root=args.data_root,
            split="train",
            process_res=args.process_res,
            augment=False,
            crop_size=args.crop_size,
            max_depth=args.max_depth,
        )
        all_files = full_ds.rgb_files
        num_val = max(1, int(len(all_files) * args.val_split))
        indices = list(range(len(all_files)))
        rng = random.Random(42)
        rng.shuffle(indices)
        val_indices = set(indices[:num_val])
        train_files = [p for i, p in enumerate(all_files) if i not in val_indices]
        val_files = [p for i, p in enumerate(all_files) if i in val_indices]

        train_ds = DFCDataset(
            root=args.data_root,
            split="train",
            process_res=args.process_res,
            augment=True,
            crop_size=args.crop_size,
            max_depth=args.max_depth,
            files=train_files,
        )
        val_ds = DFCDataset(
            root=args.data_root,
            split="train",
            process_res=args.process_res,
            augment=False,
            crop_size=args.crop_size,
            max_depth=args.max_depth,
            files=val_files,
        )
        print(f"    Train: {len(train_ds)}  |  Val: {len(val_ds)}  (val_split={args.val_split})")
    else:
        train_ds = DFCDataset(
            root=args.data_root,
            split="train",
            process_res=args.process_res,
            augment=True,
            crop_size=args.crop_size,
            max_depth=args.max_depth,
        )
        val_ds = DFCDataset(
            root=args.data_root,
            split="val",
            process_res=args.process_res,
            augment=False,
            crop_size=args.crop_size,
            max_depth=args.max_depth,
        )
        print(f"    Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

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
    init_head_bias(model, train_ds, args.max_depth, num_samples=100)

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
        cosine = CosineAnnealingLR(optimizer, T_max=total_iters - warmup_iters, eta_min=1e-7)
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
    # Resume / Load weights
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

    pretrained_params = {}
    if args.weights:
        if os.path.isfile(args.weights):
            print(f"[*] Loading weights from {args.weights}")
            checkpoint = torch.load(args.weights, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model"])
            print(f"    Weights loaded (epoch={checkpoint.get('epoch', '?')}). "
                  f"Starting from epoch 1 with fresh optimizer/scheduler.")
            if args.ewc_lambda > 0:
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        pretrained_params[name] = param.detach().clone()
                print(f"    Stored {len(pretrained_params)} params for EWC regularization.")
        else:
            print(f"[!] No checkpoint found at {args.weights}")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    print("[*] Starting training...")
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        train_loss, train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            scaler,
            criterion,
            device,
            epoch,
            args,
            amp_dtype,
            use_fp16_scaler,
            writer,
            pretrained_params=pretrained_params,   # *** NUOVO ***
            ewc_lambda=args.ewc_lambda,            # *** NUOVO ***
        )

        print(
            f"[Epoch {epoch}/{args.epochs}] Train Loss: {train_loss:.4f}  "
            f"MAE: {train_metrics['MAE']:.3f}  rmse: {train_metrics['rmse']:.3f}  "
            f"s1: {train_metrics['s1']:.3f}  delta1: {train_metrics['delta1']:.3f}"
        )

        if epoch % args.val_interval == 0:
            val_loss, val_metrics = validate(
                model, val_loader, criterion, device, epoch, args, amp_dtype, writer
            )
            print(
                f"[Epoch {epoch}/{args.epochs}] Val   Loss: {val_loss:.4f}  "
                f"MAE: {val_metrics['MAE']:.3f}  rmse: {val_metrics['rmse']:.3f}  "
                f"s1: {val_metrics['s1']:.3f}  delta1: {val_metrics['delta1']:.3f}"
            )

            if val_metrics["MAE"] < best_mae:
                best_mae = val_metrics["MAE"]
                best_path = os.path.join(args.output_dir, "best_model.pth")
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict() if use_fp16_scaler else None,
                        "best_mae": best_mae,
                        "args": vars(args),
                    },
                    best_path,
                )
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
