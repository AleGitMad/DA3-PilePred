#!/usr/bin/env python3
"""Jointly train nDSM on DFC19 and the WV3 GeoJSON dataset."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from depth_anything_3.api import DepthAnything3
from dataset.dfc_dataset import DFCDataset
from dataset.wv3_geojson_dataset import WV3GeoJSONDataset
from util.loss_dsm import L1GradientLoss
from util.metric_dsm import eval_depth


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", required=True)
    p.add_argument("--geojson", required=True)
    p.add_argument("--rgb_stats", required=True)
    p.add_argument("--output_dir", default="./checkpoints/da3_ndsm_geojson")
    p.add_argument("--extra_dataset_weight", type=float, default=0.5)
    p.add_argument(
        "--sampling_mode",
        choices=("shuffle", "weighted"),
        default="shuffle",
        help="shuffle uses every concatenated sample once per epoch; weighted samples with replacement",
    )
    p.add_argument("--process_res", type=int, default=1024)
    p.add_argument("--crop_size", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--model_name", default="da3metric-large-ndsm")
    p.add_argument("--max_depth", type=float, default=80.0)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lr_head_multiplier", type=float, default=1.0)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--grad_weight", type=float, default=0.25)
    p.add_argument("--grad_scales", type=int, default=4)
    p.add_argument("--warmup_epochs", type=int, default=0)
    p.add_argument("--freeze_backbone", action="store_true")
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no_amp", dest="amp", action="store_false")
    p.add_argument("--early_stop_patience", type=int, default=0)
    p.add_argument("--save_weights_only", action="store_true")
    p.add_argument("--log_interval", type=int, default=50)
    p.add_argument("--log_img_interval", type=int, default=200)
    p.add_argument("--val_interval", type=int, default=1)
    p.add_argument("--save_interval", type=int, default=5)
    p.add_argument("--resume", default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])


def colorize(value: torch.Tensor, vmin: float = 0.0, vmax: float | None = None) -> torch.Tensor:
    array = value.detach().float().cpu().numpy()
    vmax = float(array.max()) if vmax is None else vmax
    if vmax - vmin > 1e-6:
        array = np.clip((array - vmin) / (vmax - vmin), 0.0, 1.0)
    else:
        array = np.zeros_like(array)
    return torch.from_numpy(plt.get_cmap("turbo")(array)[..., :3]).permute(2, 0, 1).float()


def add_visuals(writer, prefix, rgb, target, prediction, valid, step):
    mean = IMAGENET_MEAN.to(rgb.device).view(3, 1, 1)
    std = IMAGENET_STD.to(rgb.device).view(3, 1, 1)
    image = (rgb[0] * std + mean).clamp(0, 1).cpu()
    gt = target[0].detach().clone()
    pred = prediction[0].detach()
    mask = valid[0].detach()
    gt[~mask] = 0.0
    vmax = max(float(gt.max()), float(pred.max()), 1e-6)
    difference = (pred - target[0]).abs()
    difference[~mask] = 0.0
    writer.add_image(f"{prefix}/1_rgb", image, step)
    writer.add_image(f"{prefix}/2_ndsm_gt", colorize(gt, 0.0, vmax), step)
    writer.add_image(f"{prefix}/3_ndsm_pred", colorize(pred, 0.0, vmax), step)
    writer.add_image(f"{prefix}/4_ndsm_diff", colorize(difference, 0.0, max(float(difference.max()), 1e-6)), step)


def load_model(args, device):
    model = DepthAnything3(model_name=args.model_name).to(device)
    try:
        pretrained = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE")
        source = pretrained.model.da3_metric if hasattr(pretrained.model, "da3_metric") else pretrained.model
        destination = model.model.state_dict()
        for key, value in source.state_dict().items():
            if key in destination and destination[key].shape == value.shape:
                destination[key] = value.clone()
        model.model.load_state_dict(destination)
    except Exception as exc:
        print(f"[!] Could not load official pretrained weights: {exc}")
    if args.freeze_backbone:
        for parameter in model.model.backbone.parameters():
            parameter.requires_grad = False
    return model


@torch.no_grad()
def init_head_bias(model, datasets, max_depth: float, weights=(0.5, 0.5), num_samples=100):
    """Set the sigmoid head bias near the weighted mean training target."""
    total = 0.0
    count = 0.0
    for dataset, dataset_weight in zip(datasets, weights):
        local_total = 0.0
        local_count = 0
        for index in range(min(num_samples, len(dataset))):
            sample = dataset[index]
            valid = sample["valid_mask"]
            if valid.any():
                local_total += sample["ndsm"][valid].sum().item()
                local_count += valid.sum().item()
        if local_count:
            total += dataset_weight * local_total / local_count
            count += dataset_weight

    if count == 0:
        print("[!] No valid pixels found for head bias initialization")
        return
    mean_depth = total / count
    probability = float(np.clip(mean_depth / max_depth, 0.001, 0.999))
    bias = float(np.log(probability / (1.0 - probability)))
    last_conv = model.model.head.scratch.output_conv2[-1]
    if last_conv.bias is not None:
        last_conv.bias.fill_(bias)
    print(f"[*] Head bias initialized to {bias:.4f} (weighted mean target={mean_depth:.3f}m)")


def run_epoch(model, loader, optimizer, scheduler, criterion, device, args, train, scaler, amp_dtype, writer, epoch, prefix):
    model.train(train)
    totals = {k: 0.0 for k in ("loss", "MAE", "rmse", "s1", "delta1")}
    count = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch_index, batch in enumerate(tqdm(loader, desc=f"{prefix} epoch {epoch}")):
            rgb = batch["rgb"].to(device, non_blocking=True)
            rgb_input = rgb.unsqueeze(1)
            target = batch["ndsm"].to(device, non_blocking=True)
            valid = batch["valid_mask"].to(device, non_blocking=True)
            with autocast(dtype=amp_dtype, enabled=args.amp):
                pred = model.model(rgb_input)["ndsm"].squeeze(1) * args.max_depth
                loss = criterion(pred, target, valid)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                scheduler.step()
            metrics = eval_depth(pred, target, valid)
            totals["loss"] += loss.item()
            for key in ("MAE", "rmse", "s1", "delta1"):
                totals[key] += metrics[key]
            count += 1
            if writer is not None and train and batch_index % args.log_interval == 0:
                step = (epoch - 1) * len(loader) + batch_index
                writer.add_scalar("train/loss", loss.item(), step)
                for key in ("MAE", "rmse", "s1", "delta1"):
                    writer.add_scalar(f"train/{key}", metrics[key], step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
            if writer is not None and train and batch_index % args.log_img_interval == 0:
                add_visuals(writer, "train_vis", rgb, target, pred, valid,
                            (epoch - 1) * len(loader) + batch_index)

        if writer is not None and not train and count:
            add_visuals(writer, f"{prefix}_vis", rgb, target, pred, valid, epoch)
            for key, value in totals.items():
                writer.add_scalar(f"{prefix}/{key}", value / count, epoch)
    return {key: value / max(count, 1) for key, value in totals.items()}


def main() -> None:
    args = arguments()
    if not 0 <= args.extra_dataset_weight <= 1:
        raise SystemExit("extra_dataset_weight must be between 0 and 1")
    if args.val_interval < 1 or args.save_interval < 1:
        raise SystemExit("val_interval and save_interval must be positive")
    if args.crop_size <= 0:
        args.crop_size = None
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    (output / "args.json").write_text(json.dumps(vars(args), indent=2))
    writer = SummaryWriter(log_dir=output / "tb")

    dfc_train = DFCDataset(args.data_root, "train", args.process_res, True, args.crop_size, args.max_depth)
    dfc_val = DFCDataset(args.data_root, "val", args.process_res, False, args.crop_size, args.max_depth)
    wv3_train = WV3GeoJSONDataset(args.geojson, args.rgb_stats, "train", args.process_res, True, args.crop_size, args.max_depth)
    wv3_val = WV3GeoJSONDataset(args.geojson, args.rgb_stats, "val", args.process_res, False, args.crop_size, args.max_depth)
    joint = ConcatDataset([dfc_train, wv3_train])
    n19, nwv3 = len(dfc_train), len(wv3_train)
    sampler = None
    if args.sampling_mode == "weighted":
        weights = [((1 - args.extra_dataset_weight) / n19)] * n19 + [
            (args.extra_dataset_weight / nwv3)
        ] * nwv3
        sampler = WeightedRandomSampler(
            weights,
            num_samples=len(joint),
            replacement=True,
            generator=torch.Generator().manual_seed(args.seed),
        )
    common = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True,
                  persistent_workers=args.num_workers > 0,
                  prefetch_factor=4 if args.num_workers > 0 else None)
    train_loader_args = {"drop_last": False}
    if sampler is None:
        train_loader_args["shuffle"] = True
    else:
        train_loader_args["sampler"] = sampler
        train_loader_args["drop_last"] = True
    train_loader = DataLoader(joint, **train_loader_args, **common)
    val19_loader = DataLoader(dfc_val, shuffle=False, drop_last=False, **common)
    valwv3_loader = DataLoader(wv3_val, shuffle=False, drop_last=False, **common)
    print(f"DFC19 train/val: {n19}/{len(dfc_val)} | WV3 train/val: {nwv3}/{len(wv3_val)}")
    if args.sampling_mode == "shuffle":
        print("Sampling: shuffle without replacement (every sample is seen once per epoch)")
    else:
        print(f"Sampling: weighted with replacement (WV3 weight={args.extra_dataset_weight:.3f})")

    model = load_model(args, device)
    backbone, head = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (backbone if "backbone" in name else head).append(parameter)
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": args.lr},
                                   {"params": head, "lr": args.lr * args.lr_head_multiplier}],
                                  weight_decay=args.weight_decay)
    total_iters = max(1, args.epochs * len(train_loader))
    warmup_iters = args.warmup_epochs * len(train_loader)
    if warmup_iters > 0:
        if warmup_iters >= total_iters:
            raise SystemExit("warmup_epochs must be smaller than epochs")
        scheduler = SequentialLR(
            optimizer,
            schedulers=[
                LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_iters),
                CosineAnnealingLR(optimizer, T_max=total_iters - warmup_iters),
            ],
            milestones=[warmup_iters],
        )
        print(f"[*] LR schedule: {args.warmup_epochs} warmup epoch(s) + cosine decay")
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=total_iters)
    if not args.resume:
        init_head_bias(
            model,
            (dfc_train, wv3_train),
            args.max_depth,
            weights=(1 - args.extra_dataset_weight, args.extra_dataset_weight),
        )
    else:
        print("[*] Skipping head bias initialization while resuming")
    criterion = L1GradientLoss(args.grad_weight, args.grad_scales).to(device)
    use_bf16 = args.amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if args.amp else torch.float32)
    scaler = GradScaler(enabled=args.amp and not use_bf16)
    best = float("inf"); start = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            model.load_state_dict(checkpoint["model"]); optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint.get("scheduler", scheduler.state_dict()))
            if checkpoint.get("scaler") is not None and scaler.is_enabled():
                scaler.load_state_dict(checkpoint["scaler"])
            start = checkpoint.get("epoch", 0) + 1; best = checkpoint.get("best_mae", best)
        else:
            model.load_state_dict(checkpoint)

    stale = 0
    for epoch in range(start, args.epochs + 1):
        started = time.time()
        train_metrics = run_epoch(
            model, train_loader, optimizer, scheduler, criterion, device, args,
            True, scaler, amp_dtype, writer, epoch, "train",
        )
        print(f"Epoch {epoch}: train MAE={train_metrics['MAE']:.3f} ({time.time()-started:.1f}s)")
        if epoch % args.val_interval == 0:
            m19 = run_epoch(
                model, val19_loader, optimizer, scheduler, criterion, device, args,
                False, scaler, amp_dtype, writer, epoch, "val_dfc19",
            )
            mwv3 = run_epoch(
                model, valwv3_loader, optimizer, scheduler, criterion, device, args,
                False, scaler, amp_dtype, writer, epoch, "val_wv3",
            )
            score = (1 - args.extra_dataset_weight) * m19["MAE"] + args.extra_dataset_weight * mwv3["MAE"]
            print(f"Epoch {epoch}: DFC19 MAE={m19['MAE']:.3f} | WV3 MAE={mwv3['MAE']:.3f} | joint={score:.3f}")
            writer.add_scalar("val/joint_mae", score, epoch)
            if score < best:
                best = score; stale = 0
                if args.save_weights_only:
                    torch.save(model.state_dict(), output / "best_weights.pth")
                else:
                    torch.save({
                        "epoch": epoch, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                        "scheduler": scheduler.state_dict(), "best_mae": best,
                        "args": vars(args),
                    }, output / "best_model.pth")
                print(f"[*] Saved best model (joint MAE={best:.3f})")
            else:
                stale += 1
                print(f"No improvement for {stale} validation(s) (best={best:.3f})")

            if args.early_stop_patience and stale >= args.early_stop_patience:
                print(f"Early stopping after {stale} validation(s) without improvement")
                break

        if epoch % args.save_interval == 0:
            if not args.save_weights_only:
                torch.save({
                    "epoch": epoch, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                    "scheduler": scheduler.state_dict(), "best_mae": best,
                    "args": vars(args),
                }, output / f"checkpoint_epoch_{epoch}.pth")
                print(f"[*] Saved checkpoint epoch {epoch}")
        writer.flush()
    writer.close()


if __name__ == "__main__":
    main()
