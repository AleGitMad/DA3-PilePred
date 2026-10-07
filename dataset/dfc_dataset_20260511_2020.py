import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

PATCH_SIZE = 14
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def normalize_dsm_min_zero(depth, valid_threshold=-50.0, invalid_value=-1.0):
    """Shift a DSM so the minimum valid value becomes 0 (nDSM)."""
    depth = depth.astype(np.float32)
    valid_mask = depth > valid_threshold

    if np.any(valid_mask):
        depth_min = np.min(depth[valid_mask])
        depth[valid_mask] = depth[valid_mask] - depth_min

    depth[~valid_mask] = invalid_value
    return depth


class DFCDataset(Dataset):
    """
    DFC19 / DFC23 dataset for nDSM regression.

    Expects directory layout:
        root/
          train/
            rgb/   -> images (.tif, .tiff, .png, .jpg, .jpeg)
            dsm/   -> DSM images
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
        max_depth: float = 80.0,
        files: list[Path] | None = None,
        dataset_id: int = 0,
    ):
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.process_res = process_res
        self.augment = augment
        self.crop_size = crop_size
        self.max_depth = max_depth
        self.dataset_id = dataset_id

        self.rgb_dir = self.root / split / "rgb"
        self.dsm_dir = self.root / split / "dsm"

        if not self.rgb_dir.exists():
            raise FileNotFoundError(f"RGB dir not found: {self.rgb_dir}")
        if not self.dsm_dir.exists():
            raise FileNotFoundError(f"DSM dir not found: {self.dsm_dir}")

        exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
        if files is not None:
            self.rgb_files = sorted(
                [p for p in files if p.suffix.lower() in exts]
            )
        else:
            self.rgb_files = sorted(
                [p for p in self.rgb_dir.rglob("*") if p.suffix.lower() in exts]
            )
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
            dsm_pil = Image.fromarray(dsm)
            dsm_pil = dsm_pil.resize((new_w, new_h), Image.BILINEAR)
            dsm = np.array(dsm_pil, dtype=np.float32)
        return rgb, dsm

    def _match_dsm_name(self, rgb_path: Path) -> Path | None:
        """DFC19 naming: RGB files often have _RGB suffix that DSM lacks."""
        stem = rgb_path.stem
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

        rgb = Image.open(rgb_path).convert("RGB")
        dsm = Image.open(dsm_path)
        dsm = np.array(dsm).astype(np.float32)

        rgb = self._resize_longest_side(rgb, self.process_res)
        dsm_pil = Image.fromarray(dsm)
        dsm_pil = self._resize_longest_side(dsm_pil, self.process_res)
        dsm = np.array(dsm_pil, dtype=np.float32)

        rgb, dsm = self._make_divisible(rgb, dsm, PATCH_SIZE)

        rgb_t = self.normalize(T.ToTensor()(rgb))

        dsm = np.nan_to_num(dsm, nan=-100.0)
        dsm = normalize_dsm_min_zero(dsm, valid_threshold=-50.0, invalid_value=-1.0)
        dsm_t = torch.from_numpy(dsm)

        valid_mask = (dsm_t >= 0) & (dsm_t <= self.max_depth)

        if self.augment:
            # Unsqeeze dsm/mask to (1, H, W) so all geometric ops receive (C, H, W)
            dsm_t = dsm_t.unsqueeze(0)
            valid_mask = valid_mask.unsqueeze(0)

            # 1. Horizontal flip
            if random.random() > 0.5:
                rgb_t = TF.hflip(rgb_t)
                dsm_t = TF.hflip(dsm_t)
                valid_mask = TF.hflip(valid_mask)

            # 2. Vertical flip (nadir imagery is rotation-invariant)
            if random.random() > 0.5:
                rgb_t = TF.vflip(rgb_t)
                dsm_t = TF.vflip(dsm_t)
                valid_mask = TF.vflip(valid_mask)

            # 3. Random scale jitter (0.9x – 1.1x)
            _, H, W = rgb_t.shape
            scale = random.uniform(0.9, 1.1)
            if abs(scale - 1.0) > 0.01:
                new_h = max(self.crop_size, int(round(H * scale)))
                new_w = max(self.crop_size, int(round(W * scale)))
                rgb_t = TF.resize(
                    rgb_t, [new_h, new_w],
                    interpolation=T.InterpolationMode.BILINEAR,
                    antialias=True,
                )
                dsm_t = TF.resize(
                    dsm_t, [new_h, new_w],
                    interpolation=T.InterpolationMode.BILINEAR,
                )
                valid_mask = TF.resize(
                    valid_mask, [new_h, new_w],
                    interpolation=T.InterpolationMode.NEAREST,
                )

            # 4. Random rotation (±15°)
            angle = random.uniform(-15.0, 15.0)
            rgb_t = TF.rotate(
                rgb_t, angle,
                interpolation=T.InterpolationMode.BILINEAR,
            )
            dsm_t = TF.rotate(
                dsm_t, angle,
                interpolation=T.InterpolationMode.BILINEAR,
            )
            valid_mask = TF.rotate(
                valid_mask, angle,
                interpolation=T.InterpolationMode.NEAREST,
            )

            # 5. Random crop
            _, H, W = rgb_t.shape
            if H > self.crop_size and W > self.crop_size:
                top = random.randint(0, H - self.crop_size)
                left = random.randint(0, W - self.crop_size)
                rgb_t = TF.crop(rgb_t, top, left, self.crop_size, self.crop_size)
                dsm_t = TF.crop(dsm_t, top, left, self.crop_size, self.crop_size)
                valid_mask = TF.crop(
                    valid_mask, top, left, self.crop_size, self.crop_size
                )

            # Squeeze dsm/mask back to (H, W)
            dsm_t = dsm_t.squeeze(0)
            valid_mask = valid_mask.squeeze(0)

            # 6. Color jitter (RGB only)
            jitter = T.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            )
            rgb_t = jitter(rgb_t)

            # 7. Occasional Gaussian blur (10% chance)
            if random.random() < 0.1:
                rgb_t = TF.gaussian_blur(rgb_t, kernel_size=3)

        return {
            "rgb": rgb_t,
            "ndsm": dsm_t,
            "valid_mask": valid_mask,
            "name": rgb_path.stem,
            "dataset_id": self.dataset_id,
        }
