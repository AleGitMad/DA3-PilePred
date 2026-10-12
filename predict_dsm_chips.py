#!/usr/bin/env python3
"""Predict DSM/nDSM for the stereo chips and save visual previews.

The input chips in the Brianza test set can be single-band or multiband TIFFs.
Only three bands can be passed to the RGB DA3 model; multiband files therefore
use the bands selected with ``--bands``.

Example:
    python predict_dsm_chips.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from contextlib import nullcontext
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import colormaps
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from depth_anything_3.api import DepthAnything3


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _read_tiff(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as image:
            return np.asarray(image, dtype=np.float32)
    except Exception as pillow_error:
        try:
            import rasterio

            with rasterio.open(path) as dataset:
                return dataset.read().astype(np.float32)
        except Exception as rasterio_error:
            raise RuntimeError(
                f"Cannot read TIFF {path} with Pillow or rasterio. "
                "Install rasterio for multiband TIFF files."
            ) from rasterio_error


def _normalize_channels(array: np.ndarray) -> np.ndarray:
    """Robustly scale each channel to [0, 1] for display and model input."""
    channels = []
    for channel in np.moveaxis(array, -1, 0):
        channel = np.nan_to_num(channel, nan=0.0, posinf=0.0, neginf=0.0)
        finite_values = channel[np.isfinite(channel)]
        if finite_values.size:
            low, high = np.percentile(finite_values, [2, 98])
            if high > low:
                channel = np.clip((channel - low) / (high - low), 0.0, 1.0)
            else:
                channel = np.zeros_like(channel)
        else:
            channel = np.zeros_like(channel)
        channels.append(channel)
    return np.stack(channels, axis=-1)


def load_chip(path: Path, bands: tuple[int, ...]) -> tuple[torch.Tensor, np.ndarray]:
    """Return an ImageNet-normalized model tensor and an RGB preview array."""
    array = _read_tiff(path)

    if array.ndim == 2:
        rgb = _normalize_channels(array[..., None])
        rgb = np.repeat(rgb, 3, axis=2)
    elif array.ndim == 3:
        # rasterio returns (bands, height, width), Pillow returns (height, width, bands).
        if array.shape[0] <= 16 and array.shape[1] > 64 and array.shape[2] > 64:
            if not bands or min(bands) < 1 or max(bands) > array.shape[0]:
                raise ValueError(f"Requested bands {bands}, but {path} has {array.shape[0]} bands")
            array = np.moveaxis(array[np.asarray(bands) - 1], 0, -1)
        else:
            array = array[..., : max(bands)] if bands else array[..., :3]
            array = array[..., np.asarray(bands) - 1] if bands else array
        rgb = _normalize_channels(array)
        if rgb.shape[2] == 1:
            rgb = np.repeat(rgb, 3, axis=2)
        elif rgb.shape[2] != 3:
            raise ValueError(f"Select exactly 1 or 3 bands, got {len(bands)}")
    else:
        raise ValueError(f"Unsupported image shape for {path}: {array.shape}")

    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float()
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
    preview = np.round(rgb * 255.0).astype(np.uint8)
    return tensor, preview


def resize_for_model(image: torch.Tensor, process_res: int) -> torch.Tensor:
    _, height, width = image.shape
    scale = process_res / max(height, width)
    new_height = max(14, round(height * scale / 14) * 14)
    new_width = max(14, round(width * scale / 14) * 14)
    return F.interpolate(
        image.unsqueeze(0), size=(new_height, new_width), mode="bilinear", align_corners=False
    )


def load_model(checkpoint_path: Path, model_name: str, device: torch.device) -> DepthAnything3:
    model = DepthAnything3(model_name=model_name).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Warning: {len(missing)} missing checkpoint keys")
    if unexpected:
        print(f"Warning: {len(unexpected)} unexpected checkpoint keys")
    model.eval()
    return model


@torch.inference_mode()
def predict(model: DepthAnything3, image: torch.Tensor, process_res: int, max_depth: float,
            device: torch.device) -> np.ndarray:
    input_tensor = resize_for_model(image, process_res).to(device)
    input_tensor = input_tensor.unsqueeze(1)  # (B=1, N=1, C, H, W)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    context = torch.autocast(device_type=device.type, dtype=amp_dtype) if use_amp else nullcontext()
    with context:
        output = model.model(input_tensor)
        prediction = output["ndsm"].squeeze().float().cpu().numpy()
    return prediction * max_depth


def image_from_array(array: np.ndarray, size: tuple[int, int]) -> Image.Image:
    image = Image.fromarray(array, mode="RGB")
    return image.resize(size, Image.Resampling.LANCZOS)


def depth_image(depth: np.ndarray, size: tuple[int, int]) -> Image.Image:
    finite = depth[np.isfinite(depth)]
    if finite.size:
        low, high = np.percentile(finite, [2, 98])
        limit = max(abs(float(low)), abs(float(high)), 1e-6)
    else:
        limit = 1.0

    # Keep zero at the center so negative and positive nDSM values are visible.
    normalized = np.nan_to_num(depth / (2.0 * limit) + 0.5, nan=0.5)
    normalized = np.clip(normalized, 0.0, 1.0)
    rgb = (colormaps["RdBu_r"](normalized)[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB").resize(size, Image.Resampling.LANCZOS)


def make_preview(left: Image.Image, right: Image.Image, left_dsm: Image.Image,
                 right_dsm: Image.Image, output: Path) -> None:
    width, height = left.size
    canvas = Image.new("RGB", (width * 2, height * 2), "white")
    panels = [(left, "left image"), (right, "right image"),
              (left_dsm, "left predicted DSM"), (right_dsm, "right predicted DSM")]
    draw = ImageDraw.Draw(canvas)
    for index, (panel, title) in enumerate(panels):
        x = (index % 2) * width
        y = (index // 2) * height
        canvas.paste(panel, (x, y))
        draw.rectangle((x + 8, y + 8, x + 150, y + 29), fill="black")
        draw.text((x + 12, y + 11), title, fill="white")
    canvas.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chips", type=Path, default=Path(
        "/data/waste/volume-estimation/bistereo/pansharpened/brianza1/test_dataset/chips"
    ))
    parser.add_argument("--checkpoint", type=Path, default=Path(
        "/data/waste/volume-estimation/output/da3metric/ft/best_model.pth"
    ))
    parser.add_argument("--output", type=Path, default=Path("view_results"))
    parser.add_argument("--process-res", type=int, default=1024)
    parser.add_argument("--max-depth", type=float, default=80.0)
    parser.add_argument("--model-name", default="da3metric-large-ndsm")
    parser.add_argument("--bands", default="1,2,3",
                        help="One-based input bands, e.g. 1,2,3 or one band such as 1")
    parser.add_argument("--device", default=None, help="cuda, cpu, or omitted for automatic selection")
    args = parser.parse_args()
    bands = tuple(int(value.strip()) for value in args.bands.split(",") if value.strip())
    if len(bands) not in (1, 3):
        parser.error("--bands must contain exactly one or three comma-separated band numbers")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    args.output.mkdir(parents=True, exist_ok=True)
    pairs_path = args.chips / "pairs.csv"
    if not pairs_path.exists():
        raise FileNotFoundError(f"Missing pair list: {pairs_path}")

    model = load_model(args.checkpoint, args.model_name, device)
    with pairs_path.open(newline="") as handle:
        pairs = list(csv.DictReader(handle))

    for pair in tqdm(pairs, desc="Predicting DSM"):
        pair_id = pair["pair_id"]
        left_tensor, left_array = load_chip(args.chips / pair["left_file"], bands)
        right_tensor, right_array = load_chip(args.chips / pair["right_file"], bands)
        left_prediction = predict(model, left_tensor, args.process_res, args.max_depth, device)
        right_prediction = predict(model, right_tensor, args.process_res, args.max_depth, device)

        preview_size = (left_array.shape[1] // 2, left_array.shape[0] // 2)
        left_view = image_from_array(left_array, preview_size)
        right_view = image_from_array(right_array, preview_size)
        left_depth = depth_image(left_prediction, preview_size)
        right_depth = depth_image(right_prediction, preview_size)
        left_view.save(args.output / f"{pair_id}_left.png")
        right_view.save(args.output / f"{pair_id}_right.png")
        left_depth.save(args.output / f"{pair_id}_dsm_left.png")
        right_depth.save(args.output / f"{pair_id}_dsm_right.png")
        make_preview(left_view, right_view, left_depth, right_depth,
                     args.output / f"{pair_id}_preview.png")

    print(f"Saved previews for {len(pairs)} stereo pairs to {args.output.resolve()}")


if __name__ == "__main__":
    main()
