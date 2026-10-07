#!/usr/bin/env python3
"""
Train Depth Anything 3 Metric Large on DFC19 for nDSM prediction.

The model is fine-tuned to predict normalized Digital Surface Model (nDSM)
from aerial RGB images.  The DFC19 ground truth provides metric DSM in
meters; we compute nDSM = DSM - min(DSM) per image.

Usage:
    python train_dfc19_ndsm.py \
        --data_root /data/waste/volume-estimation/dfc19 \
        --output_dir ./checkpoints/da3metric_dfc19 \
        --batch_size 2 \
        --epochs 50 \
        --lr 1e-5 \
        --process_res 518
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend before importing pyplot
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch import nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms as T
from torchvision.transforms import functional as TF
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Ensure depth_anything_3 is importable
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from depth_anything_3.api import DepthAnything3

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PATCH_SIZE = 14
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# =============================================================================
# Visualization helpers
# =============================================================================
def colorize(value: torch.Tensor, vmin: float | None = None, vmax: float | None = None, cmap: str = "turbo") -> torch.Tensor:
    """
    Convert a depth tensor [H, W] into an RGB image [3, H, W] using a matplotlib colormap.
    """
    arr = value.detach().cpu().numpy()
    vmin = arr.min() if vmin is None else vmin
    vmax = arr.max() if vmax is None else vmax
    if vmax - vmin > 1e-6:
        arr = (arr - vmin) / (vmax - vmin)
    else:
        arr = arr * 0.0
    cmapper = plt.get_cmap(cmap)
    arr = cmapper(arr)[:, :, :3]  # Discard alpha channel
    return torch.from_numpy(arr).permute(2, 0, 1).float()  # [3, H, W]


# =============================================================================
# Loss functions
# =============================================================================
def l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked L1 loss."""
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    return torch.abs(pred[mask] - target[mask]).mean()


def berhu_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, delta_ratio: float = 0.2
) -> torch.Tensor:
    """Masked berHu (Huber) loss."""
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    diff = torch.abs(pred[mask] - target[mask])
    delta = delta_ratio * diff.max().detach()
    l1 = diff
    l2 = (diff ** 2 + delta ** 2) / (2.0 * delta)
    return torch.where(diff <= delta, l1, l2).mean()


def log_l1_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Masked log-L1 loss. Helps balancing small and large height errors."""
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    return torch.abs(torch.log(pred[mask] + eps) - torch.log(target[mask] + eps)).mean()


def gradient_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Masked first-order gradient loss (Sobel approx)."""
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)

    # Convert 3D [B, H, W] -> 4D [B, 1, H, W] for gradient computation
    if pred.ndim == 3:
        pred = pred.unsqueeze(1)
    if target.ndim == 3:
        target = target.unsqueeze(1)
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)

    def _gradient(x: torch.Tensor):
        dx = x[:, :, :, 1:] - x[:, :, :, :-1]
        dy = x[:, :, 1:, :] - x[:, :, :-1, :]
        return dx, dy

    pred_dx, pred_dy = _gradient(pred)
    target_dx, target_dy = _gradient(target)
    mask_dx = mask[:, :, :, 1:] & mask[:, :, :, :-1]
    mask_dy = mask[:, :, 1:, :] & mask[:, :, :-1, :]

    loss_dx = torch.abs(pred_dx[mask_dx] - target_dx[mask_dx]).mean()
    loss_dy = torch.abs(pred_dy[mask_dy] - target_dy[mask_dy]).mean()
    return (loss_dx + loss_dy) * 0.5


# =============================================================================
# Dataset
# =============================================================================
class DFC19Dataset(Dataset):
    """
    DFC19 dataset for nDSM regression.

    Expects directory layout:
        root/
          train/
            rgb/   -> *.tif, *.tiff
            dsm/   -> *.tif, *.tiff
          val/
            rgb/
            dsm/
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        process_res: int = 518,
        augment: bool = False,
        crop_size: int = 448,
    ):
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.process_res = process_res
        self.augment = augment
        self.crop_size = crop_size

        self.rgb_dir = self.root / split / "rgb"
        self.dsm_dir = self.root / split / "dsm"

        assert self.rgb_dir.exists(), f"RGB dir not found: {self.rgb_dir}"
        assert self.dsm_dir.exists(), f"DSM dir not found: {self.dsm_dir}"

        exts = {".tif", ".tiff"}
        self.rgb_files = sorted([p for p in self.rgb_dir.iterdir() if p.suffix.lower() in exts])
        if len(self.rgb_files) == 0:
            raise RuntimeError(f"No RGB images found in {self.rgb_dir}")

        self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.rgb_files)

    @staticmethod
    def _resize_longest_side(img: Image.Image, target_size: int) -> Image.Image:
        w, h = img.size
        longest = max(w, h)
        if longest == target_size:
            return img
        scale = target_size / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        # Use PIL resize (bicubic for upscale, area-like for downscale)
        method = Image.BICUBIC if scale > 1.0 else Image.LANCZOS
        return img.resize((new_w, new_h), method)

    @staticmethod
    def _nearest_multiple(x: int, p: int) -> int:
        down = (x // p) * p
        up = down + p
        return up if abs(up - x) <= abs(x - down) else down

    def _make_divisible(self, rgb: Image.Image, dsm: np.ndarray, patch: int):
        """Round spatial dims to nearest multiple of patch size."""
        w, h = rgb.size
        new_w = max(1, self._nearest_multiple(w, patch))
        new_h = max(1, self._nearest_multiple(h, patch))
        if new_w != w or new_h != h:
            rgb = rgb.resize((new_w, new_h), Image.BICUBIC)
            # Resize DSM with bilinear interpolation
            dsm_pil = Image.fromarray(dsm)
            dsm_pil = dsm_pil.resize((new_w, new_h), Image.BILINEAR)
            dsm = np.array(dsm_pil, dtype=np.float32)
        return rgb, dsm

    def _match_dsm_name(self, rgb_path: Path) -> Path | None:
        """DFC19 naming: RGB files often have _RGB suffix that DSM lacks."""
        stem = rgb_path.stem
        # Try exact stem
        candidates = [
            self.dsm_dir / (stem + ".tif"),
            self.dsm_dir / (stem + ".tiff"),
        ]
        if "_RGB" in stem:
            base = stem.replace("_RGB", "")
            candidates += [
                self.dsm_dir / (base + ".tif"),
                self.dsm_dir / (base + ".tiff"),
            ]
        for c in candidates:
            if c.exists():
                return c
        return None

    def __getitem__(self, idx: int):
        rgb_path = self.rgb_files[idx]
        dsm_path = self._match_dsm_name(rgb_path)
        if dsm_path is None:
            raise FileNotFoundError(f"DSM not found for {rgb_path}")

        # ------------------------------------------------------------------
        # Load RGB
        # ------------------------------------------------------------------
        rgb = Image.open(rgb_path).convert("RGB")

        # ------------------------------------------------------------------
        # Load DSM
        # ------------------------------------------------------------------
        dsm = Image.open(dsm_path)
        dsm = np.array(dsm).astype(np.float32)

        # ------------------------------------------------------------------
        # Resize pair to process_res (longest side)
        # ------------------------------------------------------------------
        rgb = self._resize_longest_side(rgb, self.process_res)
        dsm_pil = Image.fromarray(dsm)
        dsm_pil = self._resize_longest_side(dsm_pil, self.process_res)
        dsm = np.array(dsm_pil, dtype=np.float32)

        # ------------------------------------------------------------------
        # Ensure divisible by PATCH_SIZE
        # ------------------------------------------------------------------
        rgb, dsm = self._make_divisible(rgb, dsm, PATCH_SIZE)

        # ------------------------------------------------------------------
        # Convert to tensors
        # ------------------------------------------------------------------
        rgb_t = self.normalize(T.ToTensor()(rgb))  # [3, H, W]
        dsm_t = torch.from_numpy(dsm)              # [H, W]

        # Valid mask: finite DSM values
        valid_mask = torch.isfinite(dsm_t)

        # Compute nDSM = DSM - min(DSM)  (per-image ground approximation)
        if valid_mask.sum() > 0:
            ground = dsm_t[valid_mask].min()
            ndsm_t = dsm_t - ground
            # Clamp negatives to 0 (small numerical artifacts)
            ndsm_t = torch.clamp(ndsm_t, min=0.0)
        else:
            ndsm_t = torch.zeros_like(dsm_t)

        # ------------------------------------------------------------------
        # Augmentations (applied consistently to both RGB and nDSM)
        # ------------------------------------------------------------------
        if self.augment:
            # Random horizontal flip
            if random.random() > 0.5:
                rgb_t = TF.hflip(rgb_t)
                ndsm_t = TF.hflip(ndsm_t)
                valid_mask = TF.hflip(valid_mask)

            # Random crop to crop_size (must be divisible by PATCH_SIZE)
            _, H, W = rgb_t.shape
            if H > self.crop_size and W > self.crop_size:
                top = random.randint(0, H - self.crop_size)
                left = random.randint(0, W - self.crop_size)
                rgb_t = TF.crop(rgb_t, top, left, self.crop_size, self.crop_size)
                ndsm_t = TF.crop(ndsm_t, top, left, self.crop_size, self.crop_size)
                valid_mask = TF.crop(valid_mask, top, left, self.crop_size, self.crop_size)

            # Color jitter (RGB only)
            jitter = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
            rgb_t = jitter(rgb_t)

        return {
            "rgb": rgb_t,                 # [3, H, W]
            "ndsm": ndsm_t,               # [H, W]
            "valid": valid_mask,          # [H, W]
            "name": rgb_path.stem,
        }


# =============================================================================
# Metrics
# =============================================================================
@torch.no_grad()
def compute_depth_metrics(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> dict[str, float]:
    """
    Compute regression metrics on masked valid pixels.
    pred, target: [B, 1, H, W] or [B, H, W]
    mask: [B, H, W] bool
    """
    if pred.ndim == 3:
        pred = pred.unsqueeze(1)
    if target.ndim == 3:
        target = target.unsqueeze(1)
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)

    pred = pred[mask]
    target = target[mask]

    if pred.numel() == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "rel": float("nan")}

    mae = torch.abs(pred - target).mean().item()
    rmse = torch.sqrt(((pred - target) ** 2).mean()).item()
    rel = (torch.abs(pred - target) / (target + 1e-6)).mean().item()
    return {"mae": mae, "rmse": rmse, "rel": rel}


# =============================================================================
# Training / Validation loops
# =============================================================================
def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    epoch: int,
    args,
    writer: SummaryWriter | None = None,
):
    model.train()
    total_loss = 0.0
    metrics_accum = {"mae": 0.0, "rmse": 0.0, "rel": 0.0}
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Train Epoch {epoch}")
    for batch_idx, batch in enumerate(pbar):
        rgb = batch["rgb"].to(device, non_blocking=True)      # [B, 3, H, W]
        ndsm_gt = batch["ndsm"].to(device, non_blocking=True) # [B, H, W]
        valid = batch["valid"].to(device, non_blocking=True)  # [B, H, W]

        # Model expects [B, N, 3, H, W] with N=1 for monocular
        rgb_input = rgb.unsqueeze(1)

        optimizer.zero_grad()

        with autocast(enabled=args.amp):
            # Forward through the underlying network (bypass inference_mode)
            output = model.model(rgb_input)
            pred_depth = output["depth"].squeeze(1)  # [B, H, W]

            # ------------------------------------------------------------------
            # Convert predicted metric depth to nDSM
            # ------------------------------------------------------------------
            if args.normalize_per_image:
                # Robust per-image normalization: use 95th percentile as ground proxy
                B = pred_depth.shape[0]
                pred_ndsm_list = []
                for b in range(B):
                    d = pred_depth[b]
                    m = valid[b]
                    if m.sum() > 0:
                        # Use percentile to avoid outliers
                        ground = torch.quantile(d[m], 0.95)
                    else:
                        ground = d.max()
                    pred_ndsm_list.append(ground - d)
                pred_ndsm = torch.stack(pred_ndsm_list, dim=0)
            else:
                # Direct regression: assume model output is already nDSM-like
                # (shift so minimum is zero per-image to match GT convention)
                B = pred_depth.shape[0]
                pred_ndsm_list = []
                for b in range(B):
                    d = pred_depth[b]
                    m = valid[b]
                    if m.sum() > 0:
                        ground = d[m].min()
                    else:
                        ground = d.min()
                    pred_ndsm_list.append(d - ground)
                pred_ndsm = torch.stack(pred_ndsm_list, dim=0)

            # Clamp small negatives caused by numerical noise
            pred_ndsm = torch.clamp(pred_ndsm, min=0.0)

            # Losses
            loss_l1 = l1_loss(pred_ndsm, ndsm_gt, valid)
            loss_berhu = berhu_loss(pred_ndsm, ndsm_gt, valid, delta_ratio=args.berhu_delta)
            loss_log = log_l1_loss(pred_ndsm, ndsm_gt, valid, eps=args.log_eps)
            loss_grad = gradient_loss(pred_ndsm, ndsm_gt, valid)

            loss = (
                args.w_l1 * loss_l1
                + args.w_berhu * loss_berhu
                + args.w_log * loss_log
                + args.w_grad * loss_grad
            )

        if args.amp:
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

        # Metrics (computed without gradients)
        with torch.no_grad():
            metrics = compute_depth_metrics(pred_ndsm, ndsm_gt, valid)

        total_loss += loss.item()
        for k in metrics_accum:
            metrics_accum[k] += metrics[k]
        num_batches += 1

        # Logging
        pbar.set_postfix(
            {
                "loss": f"{loss.item():.4f}",
                "mae": f"{metrics['mae']:.3f}",
                "rmse": f"{metrics['rmse']:.3f}",
            }
        )
        if writer is not None and batch_idx % args.log_interval == 0:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar("train/loss", loss.item(), global_step)
            writer.add_scalar("train/mae", metrics["mae"], global_step)
            writer.add_scalar("train/rmse", metrics["rmse"], global_step)

        # Visualizzazioni TensorBoard (prendendo spunto da MAFENet training)
        if writer is not None and batch_idx % args.log_img_interval == 0:
            with torch.no_grad():
                global_step = epoch * len(dataloader) + batch_idx

                # Denormalizza RGB [0,1]
                mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
                std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
                vis_img = (rgb[0] * std + mean).clamp(0, 1)  # [3, H, W]

                vis_gt = ndsm_gt[0].detach()
                vis_pred = pred_ndsm[0].detach()
                vis_valid = valid[0].detach()

                # Maschera GT per visualizzazione (pixel invalidi = nero)
                vis_gt_vis = vis_gt.clone()
                vis_gt_vis[~vis_valid] = 0.0

                # Vmax comune per confronto diretto GT vs Pred
                vmax = max(vis_gt_vis.max().item(), vis_pred.max().item())
                vmin = 0.0

                gt_color = colorize(vis_gt_vis, vmin=vmin, vmax=vmax)
                pred_color = colorize(vis_pred, vmin=vmin, vmax=vmax)

                # Mappa errore assoluto
                diff = torch.abs(vis_pred - vis_gt)
                diff_vis = diff.clone()
                diff_vis[~vis_valid] = 0.0
                diff_color = colorize(diff_vis, vmin=0.0, vmax=max(diff_vis.max().item(), 1e-6))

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
    device: torch.device,
    epoch: int,
    args,
    writer: SummaryWriter | None = None,
):
    model.eval()
    total_loss = 0.0
    metrics_accum = {"mae": 0.0, "rmse": 0.0, "rel": 0.0}
    num_batches = 0

    for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Val Epoch {epoch}")):
        rgb = batch["rgb"].to(device, non_blocking=True)
        ndsm_gt = batch["ndsm"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)

        rgb_input = rgb.unsqueeze(1)

        with autocast(enabled=args.amp):
            output = model.model(rgb_input)
            pred_depth = output["depth"].squeeze(1)

            if args.normalize_per_image:
                B = pred_depth.shape[0]
                pred_ndsm_list = []
                for b in range(B):
                    d = pred_depth[b]
                    m = valid[b]
                    if m.sum() > 0:
                        ground = torch.quantile(d[m], 0.95)
                    else:
                        ground = d.max()
                    pred_ndsm_list.append(ground - d)
                pred_ndsm = torch.stack(pred_ndsm_list, dim=0)
            else:
                B = pred_depth.shape[0]
                pred_ndsm_list = []
                for b in range(B):
                    d = pred_depth[b]
                    m = valid[b]
                    if m.sum() > 0:
                        ground = d[m].min()
                    else:
                        ground = d.min()
                    pred_ndsm_list.append(d - ground)
                pred_ndsm = torch.stack(pred_ndsm_list, dim=0)

            pred_ndsm = torch.clamp(pred_ndsm, min=0.0)

            loss_l1 = l1_loss(pred_ndsm, ndsm_gt, valid)
            loss_berhu = berhu_loss(pred_ndsm, ndsm_gt, valid, delta_ratio=args.berhu_delta)
            loss_log = log_l1_loss(pred_ndsm, ndsm_gt, valid, eps=args.log_eps)
            loss_grad = gradient_loss(pred_ndsm, ndsm_gt, valid)

            loss = (
                args.w_l1 * loss_l1
                + args.w_berhu * loss_berhu
                + args.w_log * loss_log
                + args.w_grad * loss_grad
            )

        metrics = compute_depth_metrics(pred_ndsm, ndsm_gt, valid)

        total_loss += loss.item()
        for k in metrics_accum:
            metrics_accum[k] += metrics[k]
        num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    avg_metrics = {k: v / max(num_batches, 1) for k, v in metrics_accum.items()}

    if writer is not None:
        writer.add_scalar("val/loss", avg_loss, epoch)
        writer.add_scalar("val/mae", avg_metrics["mae"], epoch)
        writer.add_scalar("val/rmse", avg_metrics["rmse"], epoch)
        writer.add_scalar("val/rel", avg_metrics["rel"], epoch)

        # Logga alcune immagini di validation alla fine dell'epoca
        # (usiamo l'ultimo batch processato)
        with torch.no_grad():
            mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
            std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
            vis_img = (rgb[0] * std + mean).clamp(0, 1)

            vis_gt = ndsm_gt[0].detach()
            vis_pred = pred_ndsm[0].detach()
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
    parser = argparse.ArgumentParser(description="Fine-tune DA3Metric-Large on DFC19 nDSM")

    # Data
    parser.add_argument("--data_root", type=str, required=True, help="Path to DFC19 root")
    parser.add_argument("--output_dir", type=str, default="./checkpoints/da3metric_dfc19")
    parser.add_argument("--process_res", type=int, default=518, help="Longest-side resize resolution")
    parser.add_argument("--crop_size", type=int, default=448, help="Random crop size (train)")
    parser.add_argument("--num_workers", type=int, default=4)

    # Model
    parser.add_argument("--model_name", type=str, default="depth-anything/DA3METRIC-LARGE")
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze DINOv2 backbone")
    parser.add_argument("--normalize_per_image", action="store_true", default=True,
                        help="Normalize pred depth per-image with 95th percentile before nDSM conversion")
    parser.add_argument("--no_normalize_per_image", dest="normalize_per_image", action="store_false")

    # Training
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr_head_multiplier", type=float, default=1.0,
                        help="Multiply LR for the head parameters (if > 1, head learns faster)")
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true", default=True, help="Automatic Mixed Precision")
    parser.add_argument("--no_amp", dest="amp", action="store_false")

    # Loss weights
    parser.add_argument("--w_l1", type=float, default=1.0)
    parser.add_argument("--w_berhu", type=float, default=1.0)
    parser.add_argument("--w_log", type=float, default=0.5)
    parser.add_argument("--w_grad", type=float, default=0.1)
    parser.add_argument("--berhu_delta", type=float, default=0.2)
    parser.add_argument("--log_eps", type=float, default=1e-3)

    # Schedule
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "step", "none"])
    parser.add_argument("--warmup_epochs", type=int, default=2)

    # Logging & Checkpointing
    parser.add_argument("--log_interval", type=int, default=50, help="Log scalar metrics every N batches")
    parser.add_argument("--log_img_interval", type=int, default=200, help="Log image visualizations every N batches")
    parser.add_argument("--val_interval", type=int, default=1, help="Validate every N epochs")
    parser.add_argument("--save_interval", type=int, default=5, help="Save checkpoint every N epochs")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint path")

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device: {device}")
    print(f"[*] Output dir: {args.output_dir}")
    os.makedirs(args.output_dir, exist_ok=True)

    # Save args
    with open(os.path.join(args.output_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "tb"))

    # Reproducibility (optional)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    # ------------------------------------------------------------------
    # Datasets
    # ------------------------------------------------------------------
    print("[*] Loading datasets...")
    train_ds = DFC19Dataset(
        root=args.data_root,
        split="train",
        process_res=args.process_res,
        augment=True,
        crop_size=args.crop_size,
    )
    val_ds = DFC19Dataset(
        root=args.data_root,
        split="val",
        process_res=args.process_res,
        augment=False,
        crop_size=args.crop_size,
    )
    print(f"    Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    print(f"[*] Loading model: {args.model_name} ...")
    model = DepthAnything3.from_pretrained(args.model_name)
    model = model.to(device)

    # Optionally freeze backbone
    if args.freeze_backbone:
        print("[*] Freezing backbone (DINOv2).")
        for param in model.model.backbone.parameters():
            param.requires_grad = False

    # Print param counts
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    Total params: {total_params:,}  |  Trainable: {trainable_params:,}")

    # ------------------------------------------------------------------
    # Optimizer & Scheduler
    # ------------------------------------------------------------------
    # Separate head params if multiplier != 1
    if args.lr_head_multiplier != 1.0:
        backbone_params = []
        head_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "head" in name or "scratch" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)
        param_groups = [
            {"params": backbone_params, "lr": args.lr},
            {"params": head_params, "lr": args.lr * args.lr_head_multiplier},
        ]
        print(f"[*] Using differential LR: backbone={args.lr}, head={args.lr * args.lr_head_multiplier}")
    else:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr}]

    optimizer = optim.AdamW(param_groups, weight_decay=args.weight_decay)

    if args.scheduler == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)
    elif args.scheduler == "step":
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.epochs // 3, gamma=0.5)
    else:
        scheduler = None

    scaler = GradScaler() if args.amp else None

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------
    start_epoch = 1
    best_mae = float("inf")
    if args.resume:
        print(f"[*] Resuming from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None and "scheduler" in checkpoint and checkpoint["scheduler"] is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if scaler is not None and "scaler" in checkpoint and checkpoint["scaler"] is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint.get("epoch", 1) + 1
        best_mae = checkpoint.get("best_mae", float("inf"))
        print(f"    Resumed at epoch {start_epoch}")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    print("[*] Starting training...")
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        # Warmup LR for first epochs
        if epoch <= args.warmup_epochs and args.scheduler != "none":
            warmup_lr = args.lr * (epoch / args.warmup_epochs)
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr
            print(f"    Warmup LR: {warmup_lr:.2e}")

        train_loss, train_metrics = train_one_epoch(
            model, train_loader, optimizer, scaler, device, epoch, args, writer
        )

        print(
            f"[Epoch {epoch}/{args.epochs}] Train Loss: {train_loss:.4f}  "
            f"MAE: {train_metrics['mae']:.3f}  RMSE: {train_metrics['rmse']:.3f}  "
            f"REL: {train_metrics['rel']:.3f}"
        )

        # Validation
        if epoch % args.val_interval == 0:
            val_loss, val_metrics = validate(model, val_loader, device, epoch, args, writer)
            print(
                f"[Epoch {epoch}/{args.epochs}] Val   Loss: {val_loss:.4f}  "
                f"MAE: {val_metrics['mae']:.3f}  RMSE: {val_metrics['rmse']:.3f}  "
                f"REL: {val_metrics['rel']:.3f}"
            )

            # Save best
            if val_metrics["mae"] < best_mae:
                best_mae = val_metrics["mae"]
                best_path = os.path.join(args.output_dir, "best_model.pth")
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict() if scheduler else None,
                        "scaler": scaler.state_dict() if scaler else None,
                        "best_mae": best_mae,
                        "args": vars(args),
                    },
                    best_path,
                )
                print(f"    [*] Saved best model (MAE={best_mae:.3f}) -> {best_path}")

        # Scheduler step (skip during warmup)
        if scheduler is not None and epoch > args.warmup_epochs:
            scheduler.step()
            current_lrs = [pg["lr"] for pg in optimizer.param_groups]
            print(f"    LR: {current_lrs}")

        # Periodic checkpoint
        if epoch % args.save_interval == 0:
            ckpt_path = os.path.join(args.output_dir, f"checkpoint_epoch_{epoch}.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler else None,
                    "scaler": scaler.state_dict() if scaler else None,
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
