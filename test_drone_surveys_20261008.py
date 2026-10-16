#!/usr/bin/env python3
"""Test the 2026-10-08 nDSM model on the drone survey rasters.

The satellite image is cropped to the valid footprint of the corresponding
drone DSM, reprojected on a common grid, tiled into overlapping DA3 patches,
and blended back together. The ground truth is computed with a survey-specific
DTM and vertical correction as::

    drone DSM - compatible DTM + survey correction

Each survey uses a DTM with a compatible vertical datum. The metric
implementation below intentionally matches the historical
``util/metric_dsm.py`` used by the 2026-10-08 training checkpoint, rather than
the current working-tree implementation.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from PIL import Image, ImageDraw
from rasterio.enums import ColorInterp
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.features import geometry_mask, shapes
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject
from shapely.geometry import mapping, shape
from shapely.ops import unary_union
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from depth_anything_3.api import DepthAnything3  # noqa: E402


CHECKPOINT = Path(
    "/data/waste/volume-estimation/output/da3metric/geojson_joint_20261008/ft/best_model.pth"
)
DRONE_ROOT = Path("/data/waste/volume-estimation/dataset/droni")
ELLIPSOID_DTM_PATH = Path("/data/waste/volume-estimation/dtm/ellipsoid.tif")
ORTHOMETRIC_DTM_PATH = Path("/data/waste/volume-estimation/dtm/HRDTM5m.tif")
DEFAULT_OUTPUT = Path(
    "/data/waste/volume-estimation/output/da3metric/geojson_joint_20261008/drone_test_corrected"
)

MODEL_NAME = "da3metric-large-ndsm"
MAX_DEPTH = 80.0
PROCESS_RES = 1024
MODEL_PATCH_SIZE = 14
PATCH_OVERLAP = 126
FOOTPRINT_MAX_SIDE = 2000
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class Survey:
    name: str
    dsm: Path
    satellite: Path
    satellite_bands: tuple[int, int, int] = (1, 2, 3)
    tolerant_dsm: bool = False
    dtm_kind: str = "ellipsoid"
    dtm_correction: float = 0.0


SURVEYS = (
    Survey(
        "1_",
        DRONE_ROOT / "1_" / "mortara.tif",
        DRONE_ROOT / "1_" / "Pansharpen_20250729_AOI_PV_2.tif",
        dtm_correction=1.375,
    ),
    Survey(
        "2_",
        DRONE_ROOT / "2_" / "rilievo13.tif",
        DRONE_ROOT / "2_" / "PNEO3_202304161025090_PS_RGB.tif",
        dtm_correction=0.375,
    ),
    Survey(
        "3_",
        DRONE_ROOT / "3_" / "chiuduno.tif",
        DRONE_ROOT / "3_" / "PNEO4_202306251021093_PS_RGB.tif",
        dtm_correction=-1.625,
    ),
    Survey(
        "4_",
        DRONE_ROOT / "4_" / "205_Ghisalba_GTM_rev01_dsm.tif",
        DRONE_ROOT / "3_" / "PNEO4_202306251021093_PS_RGB.tif",
        dtm_kind="orthometric",
        dtm_correction=-0.625,
    ),
    Survey(
        "5_",
        DRONE_ROOT / "5_" / "241029_GHISALBA_ATEg1_rev01_dsm.tif",
        DRONE_ROOT / "5_" / "WV3_BERGAMO2_20240813_RGB_30cm_8bit_ARPA.tif",
        tolerant_dsm=True,
        dtm_kind="orthometric",
        dtm_correction=-0.625,
    ),
)


def historical_eval_depth(
    pred: np.ndarray, target: np.ndarray, valid: np.ndarray
) -> dict[str, float]:
    """NumPy equivalent of metric_dsm.py at commit 888fc9f."""
    if pred.shape != target.shape or valid.shape != pred.shape:
        raise ValueError("pred, target and valid must have identical shapes")

    eps = 1e-6
    valid_pred = pred[valid]
    valid_target = target[valid]
    if not valid_pred.size:
        return {
            "signed_s1": 0.0,
            "signed_delta1": 0.0,
            "protected_s1": 0.0,
            "protected_delta1": 0.0,
            "MAE": 0.0,
            "rmse": 0.0,
        }

    abs_pred = np.abs(valid_pred)
    abs_target = np.abs(valid_target)
    same_sign = np.sign(valid_pred) == np.sign(valid_target)
    ratio = np.maximum(
        abs_target / np.maximum(abs_pred, eps),
        abs_pred / np.maximum(abs_target, eps),
    )
    signed_s1 = np.mean(same_sign & (ratio < 1.10))
    signed_delta1 = np.mean(same_sign & (ratio < 1.25))

    near_zero = abs_target < 0.5
    correct_near_zero = near_zero & (np.abs(valid_pred - valid_target) < 0.5)
    protected_s1 = np.mean(
        correct_near_zero | ((~near_zero) & same_sign & (ratio < 1.10))
    )
    protected_delta1 = np.mean(
        correct_near_zero | ((~near_zero) & same_sign & (ratio < 1.25))
    )
    diff = valid_pred - valid_target
    return {
        "signed_s1": float(signed_s1),
        "signed_delta1": float(signed_delta1),
        "protected_s1": float(protected_s1),
        "protected_delta1": float(protected_delta1),
        "MAE": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument(
        "--dtm",
        "--ellipsoid-dtm",
        dest="ellipsoid_dtm",
        type=Path,
        default=ELLIPSOID_DTM_PATH,
        help="Ellipsoidal DTM used by surveys 1_ through 3_",
    )
    parser.add_argument(
        "--orthometric-dtm",
        type=Path,
        default=ORTHOMETRIC_DTM_PATH,
        help="Orthometric DTM used by surveys 4_ and 5_",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--process-res", type=int, default=PROCESS_RES)
    parser.add_argument("--patch-overlap", type=int, default=PATCH_OVERLAP)
    parser.add_argument(
        "--dtm-correction",
        type=float,
        default=None,
        help="Override every survey-specific vertical correction with one value",
    )
    parser.add_argument("--footprint-max-side", type=int, default=FOOTPRINT_MAX_SIDE)
    parser.add_argument(
        "--rgb-normalization",
        choices=("dtype", "robust"),
        default="robust",
        help="dtype scales uint8 RGB by 255; robust applies a per-survey 2-98%% stretch",
    )
    parser.add_argument(
        "--filter-training-range",
        action="store_true",
        help="Exclude GT outside (-50, 80] m; by default all finite GT is evaluated",
    )
    parser.add_argument("--device", default=None, help="cuda, cpu, or automatic")
    parser.add_argument("--surveys", nargs="+", default=[s.name for s in SURVEYS])
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "survey"


def extract_valid_footprint(src: rasterio.DatasetReader, max_side: int):
    """Polygonize a reduced valid-mask; tolerate unreadable DSM strips."""
    scale = max(1.0, max(src.width, src.height) / max_side)
    width = max(1, int(np.ceil(src.width / scale)))
    height = max(1, int(np.ceil(src.height / scale)))
    valid = read_mask_reduced_tolerant(src, height, width)
    if not np.any(valid):
        raise RuntimeError(f"No valid pixels in DSM {src.name}")

    reduced_transform = src.transform * Affine.scale(src.width / width, src.height / height)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Setting the shape on a NumPy array")
        polygons = [
            shape(geometry)
            for geometry, value in shapes(
                valid.astype(np.uint8), mask=valid, connectivity=8, transform=reduced_transform
            )
            if value == 1
        ]
    footprint = unary_union(polygons)
    if not footprint.is_valid:
        footprint = footprint.buffer(0)
    if footprint.is_empty:
        raise RuntimeError(f"Could not construct DSM footprint for {src.name}")
    return footprint


def read_mask_reduced_tolerant(src, height: int, width: int) -> np.ndarray:
    result = np.zeros((height, width), dtype=bool)
    bad_rows: list[int] = []

    def read_rows(first: int, last: int) -> None:
        src_first = int(np.floor(first * src.height / height))
        src_last = min(src.height, max(src_first + 1, int(np.ceil(last * src.height / height))))
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Setting the shape on a NumPy array")
                block = src.read_masks(
                    1,
                    window=rasterio.windows.Window(0, src_first, src.width, src_last - src_first),
                    out_shape=(last - first, width),
                    resampling=Resampling.nearest,
                ) > 0
            result[first:last] = block
        except RasterioIOError:
            if last - first == 1:
                bad_rows.append(src_first)
            else:
                middle = first + (last - first) // 2
                read_rows(first, middle)
                read_rows(middle, last)

    for first in range(0, height, 64):
        read_rows(first, min(height, first + 64))
    if bad_rows:
        print(f"  warning: ignored {len(bad_rows)} unreadable DSM rows")
    return result


def inference_grid(
    bounds,
    native_resolution: float,
    patch: int,
    overlap: int,
):
    """Build a centered grid exactly covered by regularly spaced patches."""
    left, bottom, right, top = bounds
    resolution = native_resolution
    footprint_width = max(1, int(np.ceil((right - left) / resolution)))
    footprint_height = max(1, int(np.ceil((top - bottom) / resolution)))
    stride = patch - overlap

    def covered_size(required: int) -> int:
        if required <= patch:
            return patch
        steps = int(np.ceil((required - patch) / stride))
        return patch + steps * stride

    width = covered_size(footprint_width)
    height = covered_size(footprint_height)
    center_x = (left + right) / 2.0
    center_y = (bottom + top) / 2.0
    grid_left = center_x - width * resolution / 2.0
    grid_top = center_y + height * resolution / 2.0
    transform = from_origin(grid_left, grid_top, resolution, resolution)
    return (
        width,
        height,
        resolution,
        transform,
        footprint_width,
        footprint_height,
    )


def read_on_grid(
    src: rasterio.DatasetReader,
    bands: tuple[int, ...],
    dst_crs,
    transform,
    width: int,
    height: int,
    resampling: Resampling,
) -> np.ndarray:
    output = np.full((len(bands), height, width), np.nan, dtype=np.float32)
    for destination, band in zip(output, bands):
        kwargs = dict(
            source=rasterio.band(src, band),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=resampling,
            init_dest_nodata=True,
            num_threads=2,
            warp_mem_limit=256,
        )
        nodata = src.nodatavals[band - 1]
        if nodata is not None:
            kwargs["src_nodata"] = nodata
        reproject(**kwargs)
    return output


def read_dsm_on_grid_tolerant(src, transform, width: int, height: int) -> np.ndarray:
    """Read a DSM by output rows, isolating corrupt source strips if needed."""
    output = np.full((height, width), np.nan, dtype=np.float32)
    bad_rows = 0
    destination_window = rasterio.windows.from_bounds(*src.bounds, transform=transform)
    # Keep every requested cell strictly inside the source raster. This avoids
    # Rasterio's boundless VRT, which cannot recover cleanly after a corrupt
    # TIFF strip raises an IReadBlock error.
    first_row = max(0, int(np.ceil(destination_window.row_off)))
    last_row = min(
        height,
        int(np.floor(destination_window.row_off + destination_window.height)),
    )
    first_column = max(0, int(np.ceil(destination_window.col_off)))
    last_column = min(
        width,
        int(np.floor(destination_window.col_off + destination_window.width)),
    )
    if first_row >= last_row or first_column >= last_column:
        return output

    def read_rows(first: int, last: int) -> None:
        nonlocal bad_rows
        left, top = transform * (first_column, first)
        right, bottom = transform * (last_column, last)
        window = rasterio.windows.from_bounds(
            min(left, right), min(bottom, top), max(left, right), max(bottom, top), transform=src.transform
        )
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Setting the shape on a NumPy array")
                data = src.read(
                    1,
                    window=window,
                    out_shape=(last - first, last_column - first_column),
                    resampling=Resampling.bilinear,
                    masked=True,
                )
            output[first:last, first_column:last_column] = (
                data.astype(np.float32).filled(np.nan)
            )
        except RasterioIOError:
            if last - first == 1:
                bad_rows += 1
            else:
                middle = first + (last - first) // 2
                read_rows(first, middle)
                read_rows(middle, last)

    for first in range(first_row, last_row, 64):
        read_rows(first, min(last_row, first + 64))
    if bad_rows:
        print(f"  warning: ignored {bad_rows} unreadable DSM rows while resampling")
    return output


def normalize_rgb(
    rgb: np.ndarray,
    valid: np.ndarray,
    mode: str,
    source_dtype: str,
) -> np.ndarray:
    result = np.zeros_like(rgb, dtype=np.float32)
    if mode == "dtype":
        dtype = np.dtype(source_dtype)
        if not np.issubdtype(dtype, np.integer):
            raise ValueError(
                f"dtype normalization requires integer RGB data, got {source_dtype}"
            )
        result = np.clip(rgb / float(np.iinfo(dtype).max), 0.0, 1.0)
    elif mode == "robust":
        for channel in range(3):
            values = rgb[channel][valid]
            if not values.size:
                continue
            low, high = np.percentile(values, [2, 98])
            result[channel] = np.clip(
                (rgb[channel] - low) / max(high - low, 1e-6), 0.0, 1.0
            )
    else:
        raise ValueError(f"Unknown RGB normalization: {mode}")
    result[:, ~valid] = 0.0
    return result


def window_starts(length: int, patch: int, overlap: int) -> list[int]:
    if length <= patch:
        return [0]
    stride = patch - overlap
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def blend_window(size: int) -> np.ndarray:
    # A strictly positive tapered window avoids holes at tile boundaries.
    axis = np.hanning(size).astype(np.float32)
    axis = np.maximum(axis, 0.05)
    return np.outer(axis, axis).astype(np.float32)


def load_model(checkpoint: Path, device: torch.device) -> DepthAnything3:
    # Load the full training checkpoint on CPU: it also contains optimizer
    # state, which must not consume GPU memory during evaluation.
    model = DepthAnything3(model_name=MODEL_NAME)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state["model"] if isinstance(state, dict) and "model" in state else state
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={len(missing)}, unexpected={len(unexpected)}")

    # The current config is sigmoid, but this test must use the requested
    # linear output while preserving the checkpoint weights.
    head = getattr(model.model, "head", None)
    if head is None or not hasattr(head, "activation"):
        raise RuntimeError("Could not locate the DA3 nDSM head activation")
    head.activation = "linear"
    model.to(device).eval()
    return model


@torch.inference_mode()
def infer_tiles(
    model: DepthAnything3,
    rgb: np.ndarray,
    device: torch.device,
    process_res: int,
    overlap: int,
    use_amp: bool,
) -> tuple[np.ndarray, np.ndarray]:
    _, height, width = rgb.shape
    patch = (process_res // MODEL_PATCH_SIZE) * MODEL_PATCH_SIZE
    if not 0 < overlap < patch:
        raise ValueError(f"patch overlap must be in [1, {patch - 1}]")
    if height < patch or width < patch:
        raise ValueError(
            f"Inference grid {(height, width)} is smaller than patch {(patch, patch)}"
        )
    starts_y = window_starts(height, patch, overlap)
    starts_x = window_starts(width, patch, overlap)
    stride = patch - overlap
    if any(b - a != stride for a, b in zip(starts_y, starts_y[1:])) or any(
        b - a != stride for a, b in zip(starts_x, starts_x[1:])
    ):
        raise RuntimeError("Inference grid is not aligned to the requested patch stride")
    prediction = np.zeros((height, width), dtype=np.float32)
    weights = np.zeros_like(prediction)
    tile_weight = blend_window(patch)
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    mean = torch.as_tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.as_tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    for top in tqdm(starts_y, desc="  patches", leave=False):
        for left in starts_x:
            tile = rgb[:, top : top + patch, left : left + patch]
            tensor = torch.from_numpy(tile.copy()).unsqueeze(0).to(device)
            tensor = (tensor - mean) / std
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
                output = model.model(tensor.unsqueeze(1))["ndsm"].squeeze().float()
            pred = output.detach().cpu().numpy() * MAX_DEPTH
            if pred.shape != (patch, patch):
                raise RuntimeError(f"Model returned {pred.shape}, expected {(patch, patch)}")
            prediction[top : top + patch, left : left + patch] += pred * tile_weight
            weights[top : top + patch, left : left + patch] += tile_weight

    return prediction / np.maximum(weights, 1e-6), weights


def prepare_survey(survey: Survey, dtm_path: Path, args: argparse.Namespace):
    patch = (args.process_res // MODEL_PATCH_SIZE) * MODEL_PATCH_SIZE
    with rasterio.open(survey.dsm) as dsm:
        if dsm.crs is None:
            raise RuntimeError(f"DSM has no CRS: {survey.dsm}")
        footprint = extract_valid_footprint(dsm, args.footprint_max_side)
        dsm_crs = dsm.crs
        native_resolution = max(abs(dsm.transform.a), abs(dsm.transform.e))

    with rasterio.open(survey.satellite) as sat:
        if sat.crs is None:
            raise RuntimeError(f"Satellite raster has no CRS: {survey.satellite}")
        sat_resolution = max(np.hypot(sat.transform.a, sat.transform.d), np.hypot(sat.transform.b, sat.transform.e))
        (
            width,
            height,
            resolution,
            transform,
            footprint_width,
            footprint_height,
        ) = inference_grid(
            footprint.bounds,
            max(native_resolution, sat_resolution),
            patch,
            args.patch_overlap,
        )
        satellite_data = read_on_grid(
            sat,
            survey.satellite_bands,
            dsm_crs,
            transform,
            width,
            height,
            Resampling.bilinear,
        )
        source_dtype = sat.dtypes[survey.satellite_bands[0] - 1]
        if any(sat.dtypes[band - 1] != source_dtype for band in survey.satellite_bands):
            raise RuntimeError(f"RGB bands have different dtypes in {survey.satellite}")
        alpha_bands = [
            index + 1
            for index, interpretation in enumerate(sat.colorinterp)
            if interpretation == ColorInterp.alpha
        ]
        if alpha_bands:
            alpha = read_on_grid(
                sat,
                (alpha_bands[0],),
                dsm_crs,
                transform,
                width,
                height,
                Resampling.nearest,
            )[0]
            satellite_valid = np.isfinite(alpha) & (alpha > 0)
        else:
            satellite_valid = np.ones((height, width), dtype=bool)

    with rasterio.open(survey.dsm) as dsm, rasterio.open(dtm_path) as dtm:
        if survey.tolerant_dsm:
            drone = read_dsm_on_grid_tolerant(dsm, transform, width, height)
        else:
            try:
                drone = read_on_grid(
                    dsm,
                    (1,),
                    dsm_crs,
                    transform,
                    width,
                    height,
                    Resampling.bilinear,
                )[0]
            except RasterioIOError:
                drone = read_dsm_on_grid_tolerant(dsm, transform, width, height)
        terrain = read_on_grid(dtm, (1,), dsm_crs, transform, width, height, Resampling.bilinear)[0]

    inside = geometry_mask([mapping(footprint)], out_shape=(height, width), transform=transform, invert=True)
    satellite_valid &= inside & np.all(np.isfinite(satellite_data), axis=0)
    drone_valid = inside & np.isfinite(drone) & np.isfinite(terrain)
    correction = (
        survey.dtm_correction
        if args.dtm_correction is None
        else args.dtm_correction
    )
    ground_truth = drone - terrain + correction
    target_valid = (ground_truth > -50.0) & (ground_truth <= MAX_DEPTH)
    finite_valid = satellite_valid & drone_valid
    outside_training_range = finite_valid & ~target_valid
    valid = finite_valid & target_valid if args.filter_training_range else finite_valid
    if not np.any(valid):
        raise RuntimeError(f"No common valid pixels for survey {survey.name}")

    satellite_data = normalize_rgb(
        satellite_data,
        satellite_valid,
        args.rgb_normalization,
        source_dtype,
    )
    ground_truth[~valid] = 0.0
    satellite_data[:, ~satellite_valid] = 0.0
    return satellite_data, ground_truth.astype(np.float32), valid, {
        "width": width,
        "height": height,
        "footprint_width": footprint_width,
        "footprint_height": footprint_height,
        "resolution_m": resolution,
        "crs": str(dsm_crs),
        "valid_pixels": int(valid.sum()),
        "drone_min": float(np.nanmin(drone[drone_valid])),
        "drone_max": float(np.nanmax(drone[drone_valid])),
        "dtm_correction_m": correction,
        "pixels_outside_training_range": int(outside_training_range.sum()),
        "training_range_filter_applied": args.filter_training_range,
        "dtm_path": str(dtm_path),
        "vertical_datum": survey.dtm_kind,
        "rgb_normalization": args.rgb_normalization,
        "rgb_source_dtype": source_dtype,
    }


def save_raster_png(array: np.ndarray, path: Path, valid: np.ndarray, *, cmap: str, vmin: float, vmax: float) -> None:
    shown = np.ma.array(array, mask=~valid)
    fig, axis = plt.subplots(figsize=(9, 7), dpi=150)
    image = axis.imshow(shown, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    axis.set_axis_off()
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout(pad=0.2)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def crop_to_valid(valid: np.ndarray) -> tuple[slice, slice]:
    rows, columns = np.nonzero(valid)
    if not rows.size:
        raise ValueError("Cannot crop an empty validity mask")
    return (
        slice(int(rows.min()), int(rows.max()) + 1),
        slice(int(columns.min()), int(columns.max()) + 1),
    )


def save_comparison(
    rgb,
    pred,
    gt,
    valid,
    path: Path,
    title: str,
    dtm_correction: float,
    metrics: dict[str, float],
) -> None:
    residual = pred - gt
    finite_values = np.concatenate([pred[valid], gt[valid]])
    depth_limit = max(float(np.percentile(np.abs(finite_values), 99)), 1.0)
    depth_vmin = -depth_limit if np.min(finite_values) < 0 else 0.0
    residual_limit = max(float(np.percentile(np.abs(residual[valid]), 99)), 1.0)
    fig, axes = plt.subplots(1, 4, figsize=(22, 6), dpi=150)
    axes[0].imshow(np.moveaxis(rgb, 0, -1)); axes[0].set_title("Satellite crop")
    for axis, data, name, cmap, limit in (
        (axes[1], pred, "Prediction (linear)", "turbo", depth_limit),
        (
            axes[2],
            gt,
            f"Drone DSM - DTM + {dtm_correction:g} m",
            "turbo",
            depth_limit,
        ),
        (axes[3], residual, "Prediction - GT", "coolwarm", residual_limit),
    ):
        shown = np.ma.array(data, mask=~valid)
        axis.imshow(
            shown,
            cmap=cmap,
            vmin=(
                -limit
                if cmap == "coolwarm"
                else depth_vmin
            ),
            vmax=limit,
        )
        axis.set_title(name)
    for axis in axes:
        axis.set_axis_off()
    metric_text = (
        f"MAE={metrics['MAE']:.3f} m | RMSE={metrics['rmse']:.3f} m | "
        f"signed δ1.10={metrics['signed_s1']:.3f} | "
        f"signed δ1.25={metrics['signed_delta1']:.3f}"
    )
    fig.suptitle(f"{title}\n{metric_text}")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_patch_layout(
    rgb: np.ndarray,
    valid: np.ndarray,
    output: Path,
    process_res: int,
    overlap: int,
) -> None:
    """Save the satellite crop with the inference tile boundaries overlaid."""
    _, height, width = rgb.shape
    patch = (process_res // MODEL_PATCH_SIZE) * MODEL_PATCH_SIZE
    starts_y = window_starts(height, patch, overlap)
    starts_x = window_starts(width, patch, overlap)
    preview = np.moveaxis(rgb, 0, -1)
    scale = min(1.0, 2000.0 / max(height, width))
    preview_h = max(1, round(height * scale))
    preview_w = max(1, round(width * scale))
    image = Image.fromarray((np.clip(preview, 0, 1) * 255).astype(np.uint8))
    image = image.resize((preview_w, preview_h), Image.Resampling.LANCZOS)
    mask_image = Image.fromarray(valid.astype(np.uint8) * 255).resize(
        (preview_w, preview_h), Image.Resampling.NEAREST
    )
    mask = np.asarray(mask_image) > 0
    interior = mask.copy()
    interior[1:, :] &= mask[:-1, :]
    interior[:-1, :] &= mask[1:, :]
    interior[:, 1:] &= mask[:, :-1]
    interior[:, :-1] &= mask[:, 1:]
    boundary = mask & ~interior
    image_array = np.asarray(image).copy()
    image_array[boundary] = (0, 255, 255)
    image = Image.fromarray(image_array)
    draw = ImageDraw.Draw(image)
    line_width = max(1, round(2 * scale))
    for top in starts_y:
        for left in starts_x:
            right = min(left + patch, width) - 1
            bottom = min(top + patch, height) - 1
            draw.rectangle(
                (
                    round(left * scale),
                    round(top * scale),
                    round(right * scale),
                    round(bottom * scale),
                ),
                outline=(255, 255, 0),
                width=line_width,
            )
    image.save(output)


def make_contact_sheet(paths: list[Path], output: Path) -> None:
    images = []
    for path in paths:
        with Image.open(path) as source:
            images.append(source.convert("RGB"))
    if not images:
        return
    thumb_w = 900
    thumbs = []
    for image in images:
        thumb_h = max(1, round(image.height * thumb_w / image.width))
        thumbs.append(image.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS))
    canvas = Image.new("RGB", (thumb_w, sum(image.height for image in thumbs)), "white")
    y = 0
    for image in thumbs:
        canvas.paste(image, (0, y)); y += image.height
    canvas.save(output)


def main() -> None:
    args = parse_args()
    if args.process_res < MODEL_PATCH_SIZE:
        raise SystemExit("process-res must be at least 14")
    effective_patch_size = (args.process_res // MODEL_PATCH_SIZE) * MODEL_PATCH_SIZE
    if not 0 < args.patch_overlap < effective_patch_size:
        raise SystemExit(
            f"patch-overlap must be between 1 and {effective_patch_size - 1}"
        )
    selected = {survey.name: survey for survey in SURVEYS}
    unknown = [name for name in args.surveys if name not in selected]
    if unknown:
        raise SystemExit(f"Unknown surveys: {', '.join(unknown)}; choices: {', '.join(selected)}")
    required_dtm_kinds = {selected[name].dtm_kind for name in args.surveys}
    dtm_paths = {
        "ellipsoid": args.ellipsoid_dtm,
        "orthometric": args.orthometric_dtm,
    }
    for path in (
        args.checkpoint,
        *(dtm_paths[kind] for kind in required_dtm_kinds),
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.checkpoint, device)
    summary_rows = []
    comparison_paths = []
    cumulative_pred = []
    cumulative_gt = []

    for name in args.surveys:
        survey = selected[name]
        for path in (survey.dsm, survey.satellite):
            if not path.is_file():
                raise FileNotFoundError(path)
        print(f"[{name}] preparing geospatial crop", flush=True)
        survey_dtm = dtm_paths[survey.dtm_kind]
        rgb, gt, valid, grid_info = prepare_survey(survey, survey_dtm, args)
        print(f"[{name}] running inference on {grid_info['width']}x{grid_info['height']}", flush=True)
        pred, _ = infer_tiles(model, rgb, device, args.process_res, args.patch_overlap, not args.no_amp)
        metrics = historical_eval_depth(pred, gt, valid)
        view = crop_to_valid(valid)
        rgb_view = rgb[:, view[0], view[1]]
        pred_view = pred[view]
        gt_view = gt[view]
        valid_view = valid[view]

        out = args.output_dir / f"survey_{safe_name(name)}"
        out.mkdir(parents=True, exist_ok=True)
        depth_values = np.concatenate([pred_view[valid_view], gt_view[valid_view]])
        depth_limit = max(float(np.percentile(np.abs(depth_values), 99)), 1.0)
        depth_vmin = -depth_limit if np.min(depth_values) < 0 else 0.0
        save_raster_png(
            pred_view,
            out / "prediction.png",
            valid_view,
            cmap="turbo",
            vmin=depth_vmin,
            vmax=depth_limit,
        )
        save_raster_png(
            gt_view,
            out / "ground_truth.png",
            valid_view,
            cmap="turbo",
            vmin=depth_vmin,
            vmax=depth_limit,
        )
        residual = pred_view - gt_view
        residual_limit = max(
            float(np.percentile(np.abs(residual[valid_view]), 99)), 1.0
        )
        save_raster_png(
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
            gt_view,
            valid_view,
            comparison,
            f"Survey {name}",
            grid_info["dtm_correction_m"],
            metrics,
        )
        save_patch_layout(
            rgb,
            valid,
            out / "patch_layout.png",
            args.process_res,
            args.patch_overlap,
        )
        comparison_paths.append(comparison)

        prediction_values = pred[valid]
        target_values = gt[valid]
        record = {
            "survey": name,
            **grid_info,
            "prediction_min": float(prediction_values.min()),
            "prediction_median": float(np.median(prediction_values)),
            "prediction_max": float(prediction_values.max()),
            "target_min": float(target_values.min()),
            "target_median": float(np.median(target_values)),
            "target_max": float(target_values.max()),
            **metrics,
        }
        (out / "metrics.json").write_text(json.dumps(record, indent=2))
        summary_rows.append(record)
        cumulative_pred.append(pred[valid])
        cumulative_gt.append(gt[valid])

    if not summary_rows:
        raise RuntimeError("No surveys selected")
    pred_all = np.concatenate(cumulative_pred)
    gt_all = np.concatenate(cumulative_gt)
    valid_all = np.ones(pred_all.shape, dtype=bool)
    cumulative_metrics = historical_eval_depth(pred_all, gt_all, valid_all)
    cumulative_dir = args.output_dir / "cumulative"
    cumulative_dir.mkdir(exist_ok=True)
    cumulative = {
        "checkpoint": str(args.checkpoint),
        "dtms": {kind: str(path) for kind, path in dtm_paths.items()},
        "model_activation": "linear",
        "max_depth": MAX_DEPTH,
        "process_res": args.process_res,
        "model_patch_size": effective_patch_size,
        "patch_overlap": args.patch_overlap,
        "rgb_normalization": args.rgb_normalization,
        "training_range_filter_applied": args.filter_training_range,
        "dtm_correction_override_m": args.dtm_correction,
        "dtm_corrections_m": {
            row["survey"]: row["dtm_correction_m"] for row in summary_rows
        },
        "survey_count": len(summary_rows),
        "valid_pixel_count": int(pred_all.size),
        "metrics": cumulative_metrics,
        "per_survey": summary_rows,
    }
    (cumulative_dir / "metrics.json").write_text(json.dumps(cumulative, indent=2))
    with (cumulative_dir / "metrics_by_survey.csv").open("w", newline="") as handle:
        fields = list(summary_rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(summary_rows)
    make_contact_sheet(comparison_paths, cumulative_dir / "comparison_all_surveys.png")
    plt.figure(figsize=(10, 6), dpi=150)
    plt.hist(pred_all - gt_all, bins=100, color="#4472c4", alpha=0.85)
    plt.xlabel("Prediction - GT [m]"); plt.ylabel("Pixels"); plt.title("Cumulative residual distribution")
    plt.tight_layout(); plt.savefig(cumulative_dir / "residual_distribution.png", facecolor="white"); plt.close()
    (args.output_dir / "run_config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print(json.dumps(cumulative_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
