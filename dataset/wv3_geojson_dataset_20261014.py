from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

PATCH_SIZE = 14
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
RGB_BANDS = (5, 3, 2)


def shift_valid_min_to_zero(
    depth: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Shift valid nDSM values so their minimum is zero."""
    depth = depth.clone()
    if valid_mask.any():
        depth[valid_mask] -= depth[valid_mask].min()
    depth[~valid_mask] = 0.0
    return depth


class WV3GeoJSONDataset(Dataset):
    """RGB/nDSM dataset backed by a split GeoJSON feature collection."""

    def __init__(
        self,
        geojson_path: str | Path,
        stats_path: str | Path,
        split: str = "train",
        process_res: int = 1024,
        augment: bool = False,
        crop_size: int | None = None,
        max_depth: float = 80.0,
        dataset_id: int = 1,
    ):
        self.geojson_path = Path(geojson_path)
        self.process_res = process_res
        self.augment = augment
        self.crop_size = crop_size
        self.max_depth = max_depth
        self.dataset_id = dataset_id
        data = json.loads(self.geojson_path.read_text())
        self.samples = []
        for feature in data["features"]:
            properties = feature["properties"]
            if properties.get("split") != split:
                continue

            # dataset_split.geojson stores the feature identifier at the
            # Feature level, while the previous dataset also had properties.id.
            sample = properties.copy()
            sample["feature_id"] = feature.get("id")
            self.samples.append(sample)
        if not self.samples:
            raise RuntimeError(f"No samples with split={split!r} in {self.geojson_path}")

        stats = json.loads(Path(stats_path).read_text())
        self.rgb_low = np.asarray(stats["percentiles"]["lower"], dtype=np.float32)
        self.rgb_high = np.asarray(stats["percentiles"]["upper"], dtype=np.float32)
        if self.rgb_low.shape != (3,) or self.rgb_high.shape != (3,):
            raise ValueError("RGB statistics must contain three lower and upper values")
        if np.any(self.rgb_high <= self.rgb_low):
            raise ValueError("Every RGB upper percentile must be greater than its lower percentile")
        self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _resize(image: torch.Tensor, size: tuple[int, int], mode: str) -> torch.Tensor:
        kwargs = {} if mode == "nearest" else {"align_corners": False}
        return torch.nn.functional.interpolate(image.unsqueeze(0), size=size, mode=mode, **kwargs).squeeze(0)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image_path = self.geojson_path.parent / sample["image_path"]
        ndsm_path = self.geojson_path.parent / sample["ndsm_path"]
        with rasterio.open(image_path) as src:
            image = src.read(RGB_BANDS).astype(np.float32)
            nodata = src.nodata
        if image.shape[0] != 3:
            raise RuntimeError(f"Expected three RGB bands from {image_path}")
        valid_rgb = np.isfinite(image) & (image != 0)
        if nodata is not None:
            valid_rgb &= image != nodata
        image = np.clip((image - self.rgb_low[:, None, None]) /
                        (self.rgb_high - self.rgb_low)[:, None, None], 0.0, 1.0)
        image[~valid_rgb] = 0.0
        rgb = torch.from_numpy(image)

        with rasterio.open(ndsm_path) as src:
            ndsm = src.read(1).astype(np.float32)
            ndsm_nodata = src.nodata
        valid = np.isfinite(ndsm)
        if ndsm_nodata is not None and not np.isnan(ndsm_nodata):
            valid &= ndsm != ndsm_nodata
        valid &= ndsm > -50.0
        ndsm[~valid] = 0.0
        target = torch.from_numpy(ndsm).unsqueeze(0)
        mask = torch.from_numpy(valid).unsqueeze(0)

        scale = self.process_res / max(rgb.shape[-2:])
        height = max(PATCH_SIZE, round(rgb.shape[-2] * scale / PATCH_SIZE) * PATCH_SIZE)
        width = max(PATCH_SIZE, round(rgb.shape[-1] * scale / PATCH_SIZE) * PATCH_SIZE)
        rgb = self._resize(rgb, (height, width), "bilinear")
        target = self._resize(target, (height, width), "bilinear").squeeze(0)
        mask = self._resize(mask.float(), (height, width), "nearest").squeeze(0).bool()
        target = shift_valid_min_to_zero(target, mask)
        mask &= target <= self.max_depth
        target[~mask] = 0.0
        if self.augment:
            if random.random() > 0.5:
                rgb, target, mask = TF.hflip(rgb), TF.hflip(target), TF.hflip(mask)
            if random.random() > 0.5:
                rgb, target, mask = TF.vflip(rgb), TF.vflip(target), TF.vflip(mask)
            if self.crop_size is not None and height > self.crop_size and width > self.crop_size:
                top = random.randint(0, height - self.crop_size)
                left = random.randint(0, width - self.crop_size)
                rgb = TF.crop(rgb, top, left, self.crop_size, self.crop_size)
                target = TF.crop(target, top, left, self.crop_size, self.crop_size)
                mask = TF.crop(mask, top, left, self.crop_size, self.crop_size)
            rgb = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)(rgb)

        rgb = self.normalize(rgb)

        name = sample.get("sample_id") or sample.get("id") or sample.get("feature_id")
        if name is None:
            raise RuntimeError(f"Sample at index {index} has no identifier")

        return {"rgb": rgb, "ndsm": target, "valid_mask": mask, "name": name}
