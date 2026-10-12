#!/usr/bin/env python3
"""Evaluate a trained nDSM checkpoint on the GeoJSON test split."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
from PIL import Image
from torch.cuda.amp import autocast
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from depth_anything_3.api import DepthAnything3
from dataset.wv3_geojson_dataset import WV3GeoJSONDataset
from train_ndsm_geojson import (
    IMAGENET_MEAN, IMAGENET_STD, METRIC_KEYS, colorize_signed,
)
from util.metric_dsm import eval_depth


DEFAULT_CHECKPOINT = "/data/waste/volume-estimation/output/da3metric/geojson_joint/ft/best_model.pth"
DEFAULT_GEOJSON = "/data/waste/volume-estimation/dataset/processed/dataset_split.geojson"
DEFAULT_STATS = "/data/waste/volume-estimation/dataset/processed/wv3_rgb_stats.json"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--geojson", default=DEFAULT_GEOJSON)
    p.add_argument("--rgb_stats", default=DEFAULT_STATS)
    p.add_argument("--output_dir", default="/data/waste/volume-estimation/output/da3metric/geojson_joint/test_split")
    p.add_argument("--split", default="test")
    p.add_argument("--process_res", type=int, default=1024)
    p.add_argument("--max_depth", type=float, default=80.0)
    p.add_argument("--vis_min_depth", type=float, default=-50.0)
    p.add_argument("--vis_max_depth", type=float, default=80.0)
    p.add_argument("--vis_log_scale", type=float, default=0.5)
    p.add_argument("--model_name", default="da3metric-large-ndsm")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--rank_count", type=int, default=20,
                   help="Number of best/worst images to include in the MAE rankings")
    p.add_argument("--no_amp", action="store_true")
    return p.parse_args()


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("._") or "sample"


def save_color(value, path, vmin, vmax, log_scale, valid=None):
    color = colorize_signed(torch.as_tensor(value), vmin, vmax, log_scale)
    arr = (color.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    if valid is not None:
        arr[~valid] = 0
    Image.fromarray(arr).save(path)


def color_array(value, vmin, vmax, log_scale, valid=None):
    color = colorize_signed(torch.as_tensor(value), vmin, vmax, log_scale)
    arr = (color.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    if valid is not None:
        arr[~valid] = 0
    return arr


def save_comparison_group(sides, path, args):
    """Save one L/R montage; each side contains RGB, GT, prediction and residual."""
    from PIL import ImageDraw

    residual_limit = max(abs(args.vis_min_depth), abs(args.vis_max_depth))
    rendered = []
    for side, rgb, gt, pred, valid in sides:
        panels = [
            ("RGB", (rgb.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)),
            ("GT (m)", color_array(gt, args.vis_min_depth, args.vis_max_depth,
                                    args.vis_log_scale, valid)),
            # Show the model output everywhere, including pixels where GT is nodata.
            ("Prediction (m; nodata included)",
             color_array(pred, args.vis_min_depth, args.vis_max_depth,
                         args.vis_log_scale)),
            (f"Difference (m), fixed ±{residual_limit:g}",
             color_array(pred - gt, -residual_limit, residual_limit,
                         args.vis_log_scale, valid)),
        ]
        rendered.append((side, panels))
    height, width = rendered[0][1][0][1].shape[:2]
    columns = 4
    rows = len(rendered)
    header = 30
    row_gap = 30 if rows > 1 else 0
    canvas = Image.new("RGB", (width * columns, height * rows + header + row_gap), "white")
    draw = ImageDraw.Draw(canvas)
    for row, (side, panels) in enumerate(rendered):
        for column, (label, image) in enumerate(panels):
            x = column * width
            y = header + row * (height + row_gap)
            canvas.paste(Image.fromarray(image), (x, y))
            label_y = 8 if row == 0 else header + height + 8
            draw.text((x + 8, label_y), f"{side} — {label}", fill="black")
    canvas.save(path)


def main():
    args = parse_args()
    if not args.vis_min_depth < 0 < args.vis_max_depth or args.vis_log_scale <= 0:
        raise SystemExit("Visualization range must contain zero and log scale must be positive")
    out = Path(args.output_dir)
    if args.rank_count < 1:
        raise SystemExit("rank_count must be positive")
    (out / "comparison").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = WV3GeoJSONDataset(args.geojson, args.rgb_stats, args.split,
                             args.process_res, False, None, args.max_depth)
    loader = torch.utils.data.DataLoader(data, batch_size=1, shuffle=False,
                                         num_workers=args.num_workers)
    model = DepthAnything3(model_name=args.model_name).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    weights = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(weights)
    model.eval()
    amp_enabled = device.type == "cuda" and not args.no_amp
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    print(f"Loading checkpoint: {args.checkpoint}", flush=True)
    rows = []
    pending_pairs = {}
    # Per-pixel weighted aggregate sums avoid retaining all test rasters in RAM.
    pixel_sums = {key: 0.0 for key in METRIC_KEYS}
    pixel_count = 0
    mean = IMAGENET_MEAN.view(3, 1, 1)
    std = IMAGENET_STD.view(3, 1, 1)
    with torch.inference_mode():
        for batch in tqdm(loader, total=len(data), desc="Testing", unit="patch"):
            rgb = batch["rgb"].to(device)
            target = batch["ndsm"].to(device)
            valid = batch["valid_mask"].to(device).bool()
            with autocast(dtype=amp_dtype, enabled=amp_enabled):
                pred = model.model(rgb.unsqueeze(1))["ndsm"].squeeze(1) * args.max_depth
            pred = pred.float()
            metrics = eval_depth(pred, target, valid)
            name = safe_name(batch["name"][0])
            mask = valid[0].cpu().numpy()
            gt_np = target[0].float().cpu().numpy()
            pr_np = pred[0].cpu().numpy()
            rgb_np = (rgb[0].cpu() * std + mean).clamp(0, 1)
            # Pair matching L/R samples (e.g. patch_004835_L/R) into one
            # composite. Other identifiers are emitted as a single-side file.
            match = re.match(r"^(.*)_([LR])$", name)
            if match:
                pair_key, side = match.groups()
                pair = pending_pairs.setdefault(pair_key, {})
                pair[side] = (side, rgb_np, gt_np, pr_np, mask)
                if "L" in pair and "R" in pair:
                    save_comparison_group([pair["L"], pair["R"]],
                                          out / "comparison" / f"{pair_key}.png", args)
                    del pending_pairs[pair_key]
            else:
                save_comparison_group([(name, rgb_np, gt_np, pr_np, mask)],
                                      out / "comparison" / f"{name}.png", args)
            n_valid = int(mask.sum())
            rows.append({"name": name, **metrics, "valid_pixels": n_valid})
            pixel_count += n_valid
            for key in METRIC_KEYS:
                # RMSE must be combined via its squared value.
                pixel_sums[key] += (metrics[key] ** 2 if key == "rmse" else metrics[key]) * n_valid

    # Keep any unpaired L/R sample visible too.
    for pair_key, pair in pending_pairs.items():
        sides = [pair[side] for side in ("L", "R") if side in pair]
        save_comparison_group(sides, out / "comparison" / f"{pair_key}.png", args)

    if not rows:
        raise RuntimeError("No test samples were evaluated")
    with (out / "per_image_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["name", *METRIC_KEYS, "valid_pixels"])
        writer.writeheader(); writer.writerows(rows)
    global_metrics = {key: pixel_sums[key] / max(pixel_count, 1) for key in METRIC_KEYS}
    global_metrics["rmse"] = float(np.sqrt(global_metrics["rmse"]))
    ranked = sorted(rows, key=lambda r: r["MAE"])
    best, worst = ranked[:args.rank_count], list(reversed(ranked[-args.rank_count:]))
    for title, ranking in (("best", best), ("worst", worst)):
        with (out / f"{title}_by_mae.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["rank", "name", *METRIC_KEYS, "valid_pixels"])
            writer.writeheader()
            writer.writerows({"rank": i, **row} for i, row in enumerate(ranking, 1))
    summary = {"checkpoint": args.checkpoint, "split": args.split, "sample_count": len(rows),
               "valid_pixel_count": pixel_count,
               "pixel_weighted_metrics": global_metrics,
               "mean_per_image_metrics": {k: float(np.mean([r[k] for r in rows])) for k in METRIC_KEYS},
               "ranking_count": args.rank_count,
               "best_by_MAE": best[0], "worst_by_MAE": worst[0]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
