#!/usr/bin/env python3
"""Test the current sigmoid nDSM model on the five drone surveys.

This uses the corrected geospatial preparation and real-context tiling from
``test_drone_surveys_20261008.py``. To match the current training pipeline, GT
is shifted to zero independently in every inference patch, predictions use the
sigmoid head, and the metrics reproduce the current ``util/metric_dsm.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import test_drone_surveys_20261008 as base  # noqa: E402
from depth_anything_3.api import DepthAnything3  # noqa: E402


CHECKPOINT = Path(
    "/data/waste/volume-estimation/output/da3metric/geojson_joint/ft/best_model.pth"
)
DEFAULT_OUTPUT = Path(
    "/data/waste/volume-estimation/output/da3metric/geojson_joint/drone_test_current"
)
MODEL_NAME = "da3metric-large-ndsm"
MAX_DEPTH = 80.0
PROCESS_RES = 1024
PATCH_OVERLAP = 126


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--ellipsoid-dtm",
        type=Path,
        default=base.ELLIPSOID_DTM_PATH,
        help="DTM used by surveys 1_ through 3_",
    )
    parser.add_argument(
        "--orthometric-dtm",
        type=Path,
        default=base.ORTHOMETRIC_DTM_PATH,
        help="DTM used by surveys 4_ and 5_",
    )
    parser.add_argument("--process-res", type=int, default=PROCESS_RES)
    parser.add_argument("--patch-overlap", type=int, default=PATCH_OVERLAP)
    parser.add_argument("--footprint-max-side", type=int, default=base.FOOTPRINT_MAX_SIDE)
    parser.add_argument(
        "--rgb-normalization",
        choices=("dtype", "robust"),
        default="robust",
        help="dtype scales uint8 RGB by 255; robust applies a per-survey 2-98%% stretch",
    )
    parser.add_argument("--device", default=None, help="cuda, cuda:1, cpu, or automatic")
    parser.add_argument("--surveys", nargs="+", default=[s.name for s in base.SURVEYS])
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def current_eval_depth(
    pred: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
    """Exact NumPy equivalent of the current util/metric_dsm.py."""
    if pred.shape != target.shape or valid.shape != pred.shape:
        raise ValueError("pred, target and valid must have identical shapes")
    pred_masked = pred.copy()
    target_masked = target.copy()
    pred_masked[~valid] = 0.0
    target_masked[~valid] = 0.0

    valid_pred = pred[valid] + 1e-6
    valid_target = target[valid] + 1e-6
    if valid_pred.size:
        threshold = np.maximum(valid_target / valid_pred, valid_pred / valid_target)
        s1 = float(np.mean(threshold < 1.1))
        delta1 = float(np.mean(threshold < 1.25))
        valid_diff = valid_pred - valid_target
        valid_mae = float(np.mean(np.abs(valid_diff)))
        valid_rmse = float(np.sqrt(np.mean(valid_diff**2)))
    else:
        s1 = delta1 = valid_mae = valid_rmse = 0.0

    diff = pred_masked - target_masked
    return {
        "s1": s1,
        "delta1": delta1,
        "MAE": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        # Supplementary valid-only values make the masked-denominator effect
        # in the current training metric explicit.
        "valid_MAE": valid_mae,
        "valid_rmse": valid_rmse,
    }


def load_sigmoid_model(checkpoint: Path, device: torch.device) -> DepthAnything3:
    model = DepthAnything3(model_name=MODEL_NAME)
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = (
        checkpoint_data["model"]
        if isinstance(checkpoint_data, dict) and "model" in checkpoint_data
        else checkpoint_data
    )
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={len(missing)}, unexpected={len(unexpected)}"
        )
    head = getattr(model.model, "head", None)
    if head is None or not hasattr(head, "activation"):
        raise RuntimeError("Could not locate the DA3 nDSM head activation")
    head.activation = "sigmoid"
    model.to(device).eval()
    return model


def patchwise_training_target(
    raw_target: np.ndarray,
    raw_valid: np.ndarray,
    process_res: int,
    overlap: int,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Apply the current loader's min-to-zero transform independently per tile."""
    height, width = raw_target.shape
    patch = (process_res // base.MODEL_PATCH_SIZE) * base.MODEL_PATCH_SIZE
    starts_y = base.window_starts(height, patch, overlap)
    starts_x = base.window_starts(width, patch, overlap)
    tile_weight = base.blend_window(patch)
    target_sum = np.zeros((height, width), dtype=np.float32)
    target_weight = np.zeros((height, width), dtype=np.float32)
    shifts: list[float] = []

    for top in starts_y:
        for left in starts_x:
            tile = raw_target[top : top + patch, left : left + patch]
            tile_valid = raw_valid[top : top + patch, left : left + patch].copy()
            # Both current datasets reject raw values <= -50 before shifting.
            tile_valid &= tile > -50.0
            if not np.any(tile_valid):
                continue
            minimum = float(np.min(tile[tile_valid]))
            shifts.append(minimum)
            shifted = tile - minimum
            tile_valid &= shifted <= MAX_DEPTH
            weights = tile_weight * tile_valid
            shifted = np.where(tile_valid, shifted, 0.0)
            target_sum[top : top + patch, left : left + patch] += shifted * weights
            target_weight[top : top + patch, left : left + patch] += weights

    target = np.zeros_like(target_sum)
    valid = target_weight > 0
    np.divide(target_sum, target_weight, out=target, where=valid)
    return target, valid, shifts


def save_comparison(
    rgb: np.ndarray,
    pred: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    metrics: dict[str, float],
    path: Path,
    survey_name: str,
) -> None:
    residual = pred - target
    values = np.concatenate([pred[valid], target[valid]])
    depth_max = max(float(np.percentile(values, 99)), 1.0)
    residual_limit = max(float(np.percentile(np.abs(residual[valid]), 99)), 1.0)
    fig, axes = plt.subplots(1, 4, figsize=(22, 6), dpi=150)
    axes[0].imshow(np.moveaxis(rgb, 0, -1))
    axes[0].set_title("Satellite crop")
    for axis, data, title, cmap, vmin, vmax in (
        (axes[1], pred, "Sigmoid prediction", "turbo", 0.0, depth_max),
        (axes[2], target, "Patchwise min-shifted GT", "turbo", 0.0, depth_max),
        (
            axes[3],
            residual,
            "Prediction - GT",
            "coolwarm",
            -residual_limit,
            residual_limit,
        ),
    ):
        axis.imshow(np.ma.array(data, mask=~valid), cmap=cmap, vmin=vmin, vmax=vmax)
        axis.set_title(title)
    for axis in axes:
        axis.set_axis_off()
    fig.suptitle(
        f"Survey {survey_name}\n"
        f"MAE(training)={metrics['MAE']:.3f} m | "
        f"MAE(valid)={metrics['valid_MAE']:.3f} m | "
        f"RMSE(valid)={metrics['valid_rmse']:.3f} m | "
        f"s1={metrics['s1']:.3f} | delta1={metrics['delta1']:.3f}"
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    patch = (args.process_res // base.MODEL_PATCH_SIZE) * base.MODEL_PATCH_SIZE
    if args.process_res < base.MODEL_PATCH_SIZE:
        raise SystemExit("process-res must be at least 14")
    if not 0 < args.patch_overlap < patch:
        raise SystemExit(f"patch-overlap must be between 1 and {patch - 1}")

    surveys = {survey.name: survey for survey in base.SURVEYS}
    unknown = [name for name in args.surveys if name not in surveys]
    if unknown:
        raise SystemExit(f"Unknown surveys: {', '.join(unknown)}")
    dtms = {
        "ellipsoid": args.ellipsoid_dtm,
        "orthometric": args.orthometric_dtm,
    }
    required_paths = [args.checkpoint]
    required_paths.extend(dtms[surveys[name].dtm_kind] for name in args.surveys)
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = load_sigmoid_model(args.checkpoint, device)
    rows = []
    comparison_paths: list[Path] = []
    cumulative_pred = []
    cumulative_target = []
    cumulative_valid = []

    # prepare_survey needs these compatibility fields. A zero override is used
    # because current training removes vertical offsets via min-to-zero.
    preparation_args = argparse.Namespace(
        process_res=args.process_res,
        patch_overlap=args.patch_overlap,
        footprint_max_side=args.footprint_max_side,
        rgb_normalization=args.rgb_normalization,
        dtm_correction=0.0,
        filter_training_range=False,
    )

    for name in args.surveys:
        survey = surveys[name]
        print(f"[{name}] preparing geospatial crop", flush=True)
        rgb, raw_target, raw_valid, grid = base.prepare_survey(
            survey,
            dtms[survey.dtm_kind],
            preparation_args,
        )
        target, valid, shifts = patchwise_training_target(
            raw_target,
            raw_valid,
            args.process_res,
            args.patch_overlap,
        )
        if not np.any(valid):
            raise RuntimeError(f"No valid current-training GT for survey {name}")

        print(f"[{name}] running sigmoid inference on {grid['width']}x{grid['height']}", flush=True)
        pred, _ = base.infer_tiles(
            model,
            rgb,
            device,
            args.process_res,
            args.patch_overlap,
            not args.no_amp,
        )
        metrics = current_eval_depth(pred, target, valid)
        view = base.crop_to_valid(valid)
        rgb_view = rgb[:, view[0], view[1]]
        pred_view = pred[view]
        target_view = target[view]
        valid_view = valid[view]

        out = args.output_dir / f"survey_{base.safe_name(name)}"
        out.mkdir(parents=True, exist_ok=True)
        values = np.concatenate([pred_view[valid_view], target_view[valid_view]])
        depth_max = max(float(np.percentile(values, 99)), 1.0)
        base.save_raster_png(
            pred_view,
            out / "prediction.png",
            valid_view,
            cmap="turbo",
            vmin=0.0,
            vmax=depth_max,
        )
        base.save_raster_png(
            target_view,
            out / "ground_truth.png",
            valid_view,
            cmap="turbo",
            vmin=0.0,
            vmax=depth_max,
        )
        residual = pred_view - target_view
        residual_limit = max(
            float(np.percentile(np.abs(residual[valid_view]), 99)), 1.0
        )
        base.save_raster_png(
            residual,
            out / "difference_heatmap.png",
            valid_view,
            cmap="coolwarm",
            vmin=-residual_limit,
            vmax=residual_limit,
        )
        comparison = out / "comparison.png"
        save_comparison(
            rgb_view,
            pred_view,
            target_view,
            valid_view,
            metrics,
            comparison,
            name,
        )
        base.save_patch_layout(
            rgb,
            valid,
            out / "patch_layout.png",
            args.process_res,
            args.patch_overlap,
        )
        comparison_paths.append(comparison)

        pred_values = pred[valid]
        target_values = target[valid]
        record = {
            "survey": name,
            **grid,
            "model_activation": "sigmoid",
            "target_transform": "per_patch_valid_min_to_zero",
            "target_patch_minimum_min": float(min(shifts)),
            "target_patch_minimum_max": float(max(shifts)),
            "prediction_min": float(pred_values.min()),
            "prediction_median": float(np.median(pred_values)),
            "prediction_max": float(pred_values.max()),
            "target_min": float(target_values.min()),
            "target_median": float(np.median(target_values)),
            "target_max": float(target_values.max()),
            **metrics,
        }
        (out / "metrics.json").write_text(json.dumps(record, indent=2))
        rows.append(record)
        cumulative_pred.append(pred.ravel())
        cumulative_target.append(target.ravel())
        cumulative_valid.append(valid.ravel())

    pred_all = np.concatenate(cumulative_pred)
    target_all = np.concatenate(cumulative_target)
    valid_all = np.concatenate(cumulative_valid)
    cumulative_metrics = current_eval_depth(pred_all, target_all, valid_all)
    cumulative_dir = args.output_dir / "cumulative"
    cumulative_dir.mkdir(exist_ok=True)
    summary = {
        "checkpoint": str(args.checkpoint),
        "model_activation": "sigmoid",
        "max_depth": MAX_DEPTH,
        "process_res": args.process_res,
        "model_patch_size": patch,
        "patch_overlap": args.patch_overlap,
        "rgb_normalization": args.rgb_normalization,
        "target_transform": "per_patch_valid_min_to_zero",
        "dtms": {kind: str(path) for kind, path in dtms.items()},
        "survey_count": len(rows),
        "valid_pixel_count": int(valid_all.sum()),
        "total_pixel_count": int(valid_all.size),
        "metrics": cumulative_metrics,
        "per_survey": rows,
    }
    (cumulative_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    with (cumulative_dir / "metrics_by_survey.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    base.make_contact_sheet(comparison_paths, cumulative_dir / "comparison_all_surveys.png")
    plt.figure(figsize=(10, 6), dpi=150)
    plt.hist(pred_all[valid_all] - target_all[valid_all], bins=100, color="#4472c4")
    plt.xlabel("Prediction - GT [m]")
    plt.ylabel("Valid pixels")
    plt.title("Cumulative valid-pixel residual distribution")
    plt.tight_layout()
    plt.savefig(cumulative_dir / "residual_distribution.png", facecolor="white")
    plt.close()
    (args.output_dir / "run_config.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    print(json.dumps(cumulative_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
