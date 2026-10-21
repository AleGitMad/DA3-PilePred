#!/usr/bin/env python3
"""Evaluate the DBGT-added TL model on the new GeoJSON test split."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from contextlib import ExitStack
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import rasterio
import torch
from PIL import Image, ImageDraw
from rasterio.windows import from_bounds
from torch.cuda.amp import autocast
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dataset.wv3_geojson_dataset import WV3GeoJSONDataset
from depth_anything_3.api import DepthAnything3
from train_ndsm_geojson import IMAGENET_MEAN, IMAGENET_STD, colorize_signed
from util.metric_dsm import eval_depth


DEFAULT_CHECKPOINT = (
    "/data/waste/volume-estimation/output/da3metric/"
    "geojson_joint_dbgt_added/tl/best_weights.pth"
)
DEFAULT_GEOJSON = (
    "/data/waste/volume-estimation/dataset/processed_dbgt_added/"
    "dataset_dual_split.geojson"
)
DEFAULT_STATS = (
    "/data/waste/volume-estimation/dataset/processed_dbgt_added/"
    "wv3_rgb_stats.json"
)
DEFAULT_OUTPUT = (
    "/data/waste/volume-estimation/output/da3metric/"
    "geojson_joint_dbgt_added/tl/test_split"
)
DEFAULT_SOURCE_ROOT = "/data/waste/volume-estimation/bistereo"
METRIC_KEYS = (
    "MAE",
    "rmse",
    "signed_s1",
    "signed_delta1",
    "protected_s1",
    "protected_delta1",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--geojson", default=DEFAULT_GEOJSON)
    parser.add_argument("--rgb_stats", default=DEFAULT_STATS)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--source_layer",
        type=int,
        default=None,
        help=(
            "Only evaluate patches containing this value in the survey's "
            "ndsm/dbgt_added/mosaic_source.tif (for example 5 or 6)."
        ),
    )
    parser.add_argument(
        "--source_root",
        default=DEFAULT_SOURCE_ROOT,
        help="Directory containing <survey_id>/ndsm/dbgt_added/mosaic_source.tif.",
    )
    parser.add_argument("--process_res", type=int, default=1024)
    parser.add_argument("--min_depth", type=float, default=-50.0)
    parser.add_argument("--max_depth", type=float, default=80.0)
    parser.add_argument("--vis_min_depth", type=float, default=-50.0)
    parser.add_argument("--vis_max_depth", type=float, default=80.0)
    parser.add_argument("--vis_log_scale", type=float, default=0.5)
    parser.add_argument("--model_name", default="da3metric-large-ndsm")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument(
        "--rank_count",
        type=int,
        default=20,
        help="Number of best and worst samples included in the MAE rankings.",
    )
    parser.add_argument(
        "--no_comparisons",
        action="store_true",
        help="Do not save the L/R comparison PNG files.",
    )
    parser.add_argument("--no_amp", action="store_true")
    return parser.parse_args()


def safe_name(name: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("._") or "sample"


def to_uint8(color: torch.Tensor) -> np.ndarray:
    return (
        (color.permute(1, 2, 0).numpy() * 255.0)
        .round()
        .clip(0, 255)
        .astype(np.uint8)
    )


def signed_color_array(value: np.ndarray, valid: np.ndarray | None, args) -> np.ndarray:
    color = colorize_signed(
        torch.as_tensor(value),
        args.vis_min_depth,
        args.vis_max_depth,
        args.vis_log_scale,
    )
    array = to_uint8(color)
    if valid is not None:
        array[~valid] = 0
    return array


def error_color_array(value: np.ndarray, valid: np.ndarray) -> np.ndarray:
    limit = max(float(np.max(value[valid])) if valid.any() else 0.0, 1e-6)
    normalized = np.clip(value / limit, 0.0, 1.0)
    color = matplotlib.colormaps["turbo"](normalized)[..., :3]
    array = (color * 255.0).round().astype(np.uint8)
    array[~valid] = 0
    return array


def save_comparison_group(sides: list[tuple], path: Path, args) -> None:
    """Save one L/R montage with RGB, target, prediction and residual."""
    rendered = []
    for side, rgb, target, prediction, valid in sides:
        residual = np.abs(prediction - target)
        panels = [
            (
                "RGB",
                (rgb.permute(1, 2, 0).numpy() * 255.0)
                .round()
                .clip(0, 255)
                .astype(np.uint8),
            ),
            ("GT nDSM (m)", signed_color_array(target, valid, args)),
            (
                "Predicted nDSM (m; nodata included)",
                signed_color_array(prediction, None, args),
            ),
            ("Absolute error (per-image scale)", error_color_array(residual, valid)),
        ]
        rendered.append((side, panels))

    height, width = rendered[0][1][0][1].shape[:2]
    header = 30
    row_gap = 30 if len(rendered) > 1 else 0
    canvas = Image.new(
        "RGB",
        (width * 4, height * len(rendered) + header + row_gap),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for row, (side, panels) in enumerate(rendered):
        for column, (label, image) in enumerate(panels):
            x = column * width
            y = header + row * (height + row_gap)
            canvas.paste(Image.fromarray(image), (x, y))
            label_y = 8 if row == 0 else header + height + 8
            draw.text((x + 8, label_y), f"{side} — {label}", fill="black")
    canvas.save(path)


def validate_args(args: argparse.Namespace) -> None:
    for label in ("checkpoint", "geojson", "rgb_stats"):
        path = Path(getattr(args, label))
        if not path.is_file():
            raise SystemExit(f"{label} not found: {path}")
    if args.min_depth >= args.max_depth:
        raise SystemExit("min_depth must be smaller than max_depth")
    if not args.vis_min_depth < 0.0 < args.vis_max_depth:
        raise SystemExit("visualization depth range must contain zero")
    if args.vis_log_scale <= 0.0:
        raise SystemExit("vis_log_scale must be positive")
    if args.rank_count < 1:
        raise SystemExit("rank_count must be positive")


def filter_by_source_layer(
    dataset: WV3GeoJSONDataset,
    source_layer: int,
    source_root: str | Path,
) -> tuple[int, int]:
    """Keep samples whose nDSM footprint contains the requested source value."""
    source_root = Path(source_root)
    selected = []
    patch_matches: dict[tuple[str, str], bool] = {}
    source_paths = {
        sample.get("survey_id"): source_root
        / str(sample.get("survey_id"))
        / "ndsm"
        / "dbgt_added"
        / "mosaic_source.tif"
        for sample in dataset.samples
    }
    missing = [path for path in source_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Source-layer raster not found: {missing[0]}")

    with ExitStack() as stack:
        sources = {
            survey: stack.enter_context(rasterio.open(path))
            for survey, path in source_paths.items()
        }
        for sample in tqdm(dataset.samples, desc="Filtering source layer", unit="view"):
            survey = sample.get("survey_id")
            relative_ndsm = sample["ndsm_path"]
            key = (str(survey), relative_ndsm)
            matches = patch_matches.get(key)
            if matches is None:
                ndsm_path = dataset.geojson_path.parent / relative_ndsm
                with rasterio.open(ndsm_path) as patch:
                    source = sources[survey]
                    if patch.crs != source.crs:
                        raise RuntimeError(
                            f"CRS mismatch between {ndsm_path} ({patch.crs}) and "
                            f"{source.name} ({source.crs})"
                        )
                    window = from_bounds(*patch.bounds, transform=source.transform)
                    window = window.round_offsets().round_lengths()
                    values = source.read(1, window=window, boundless=True)
                matches = bool(np.any(values == source_layer))
                patch_matches[key] = matches
            if matches:
                selected.append(sample)

    dataset.samples = selected
    if not selected:
        raise RuntimeError(
            f"No samples from {dataset.geojson_path.name} contain source layer "
            f"{source_layer}"
        )
    matched_patches = sum(patch_matches.values())
    return len(selected), matched_patches


def main() -> None:
    args = parse_args()
    validate_args(args)
    output = Path(args.output_dir)
    if args.source_layer is not None:
        output = output / f"source_layer_{args.source_layer}"
    output.mkdir(parents=True, exist_ok=True)
    comparison_dir = output / "comparison"
    if not args.no_comparisons:
        comparison_dir.mkdir(parents=True, exist_ok=True)
    (output / "test_args.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = WV3GeoJSONDataset(
        geojson_path=args.geojson,
        stats_path=args.rgb_stats,
        split=args.split,
        process_res=args.process_res,
        augment=False,
        crop_size=None,
        max_depth=args.max_depth,
        min_depth=args.min_depth,
    )
    original_sample_count = len(dataset)
    matched_patch_count = None
    if args.source_layer is not None:
        _, matched_patch_count = filter_by_source_layer(
            dataset, args.source_layer, args.source_root
        )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    model = DepthAnything3(model_name=args.model_name).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    weights = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )
    model.load_state_dict(weights)
    model.eval()

    amp_enabled = device.type == "cuda" and not args.no_amp
    amp_dtype = (
        torch.bfloat16
        if amp_enabled and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    print(f"Checkpoint: {args.checkpoint}", flush=True)
    print(f"Dataset: {args.geojson} ({args.split}: {len(dataset)} samples)", flush=True)
    print(f"RGB statistics: {args.rgb_stats}", flush=True)
    if args.source_layer is not None:
        print(
            f"Source layer {args.source_layer}: {len(dataset)}/"
            f"{original_sample_count} views ({matched_patch_count} patches)",
            flush=True,
        )

    rows = []
    pending_pairs = {}
    pixel_sums = {key: 0.0 for key in METRIC_KEYS}
    pixel_count = 0
    mean = IMAGENET_MEAN.view(3, 1, 1)
    std = IMAGENET_STD.view(3, 1, 1)

    with torch.inference_mode():
        for batch in tqdm(loader, total=len(dataset), desc="Testing", unit="view"):
            rgb = batch["rgb"].to(device, non_blocking=True)
            target = batch["ndsm"].to(device, non_blocking=True)
            valid = batch["valid_mask"].to(device, non_blocking=True).bool()
            with autocast(dtype=amp_dtype, enabled=amp_enabled):
                prediction = (
                    model.model(rgb.unsqueeze(1))["ndsm"].squeeze(1)
                    * args.max_depth
                )
            prediction = prediction.float()
            metrics = eval_depth(prediction, target, valid)
            name = safe_name(batch["name"][0])
            valid_pixels = int(valid.sum().item())
            rows.append({"name": name, **metrics, "valid_pixels": valid_pixels})
            pixel_count += valid_pixels
            for key in METRIC_KEYS:
                value = metrics[key] ** 2 if key == "rmse" else metrics[key]
                pixel_sums[key] += value * valid_pixels

            if not args.no_comparisons:
                mask = valid[0].cpu().numpy()
                target_np = target[0].float().cpu().numpy()
                prediction_np = prediction[0].cpu().numpy()
                rgb_cpu = (rgb[0].cpu() * std + mean).clamp(0, 1)
                match = re.match(r"^(.*)_([LR])$", name)
                if match:
                    pair_key, side = match.groups()
                    pair = pending_pairs.setdefault(pair_key, {})
                    pair[side] = (
                        side,
                        rgb_cpu,
                        target_np,
                        prediction_np,
                        mask,
                    )
                    if "L" in pair and "R" in pair:
                        save_comparison_group(
                            [pair["L"], pair["R"]],
                            comparison_dir / f"{pair_key}.png",
                            args,
                        )
                        del pending_pairs[pair_key]
                else:
                    save_comparison_group(
                        [(name, rgb_cpu, target_np, prediction_np, mask)],
                        comparison_dir / f"{name}.png",
                        args,
                    )

    for pair_key, pair in pending_pairs.items():
        sides = [pair[side] for side in ("L", "R") if side in pair]
        save_comparison_group(sides, comparison_dir / f"{pair_key}.png", args)

    if not rows:
        raise RuntimeError("No test samples were evaluated")

    with (output / "per_image_metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["name", *METRIC_KEYS, "valid_pixels"]
        )
        writer.writeheader()
        writer.writerows(rows)

    global_metrics = {
        key: pixel_sums[key] / max(pixel_count, 1) for key in METRIC_KEYS
    }
    global_metrics["rmse"] = float(np.sqrt(global_metrics["rmse"]))
    ranked = sorted(rows, key=lambda row: row["MAE"])
    ranking_count = min(args.rank_count, len(ranked))
    best = ranked[:ranking_count]
    worst = list(reversed(ranked[-ranking_count:]))
    for title, ranking in (("best", best), ("worst", worst)):
        with (output / f"{title}_by_mae.csv").open("w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["rank", "name", *METRIC_KEYS, "valid_pixels"],
            )
            writer.writeheader()
            writer.writerows(
                {"rank": index, **row}
                for index, row in enumerate(ranking, start=1)
            )

    summary = {
        "checkpoint": args.checkpoint,
        "geojson": args.geojson,
        "rgb_stats": args.rgb_stats,
        "split": args.split,
        "source_layer": args.source_layer,
        "source_root": args.source_root if args.source_layer is not None else None,
        "unfiltered_sample_count": original_sample_count,
        "matched_patch_count": matched_patch_count,
        "sample_count": len(rows),
        "valid_pixel_count": pixel_count,
        "pixel_weighted_metrics": global_metrics,
        "mean_per_image_metrics": {
            key: float(np.mean([row[key] for row in rows])) for key in METRIC_KEYS
        },
        "ranking_count": ranking_count,
        "best_by_MAE": best[0],
        "worst_by_MAE": worst[0],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
