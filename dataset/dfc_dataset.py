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


def shift_valid_min_to_zero(
    depth: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Shift valid elevations so every sample has a minimum height of zero."""
    depth = depth.astype(np.float32, copy=True)
    if np.any(valid_mask):
        depth[valid_mask] -= np.min(depth[valid_mask])
    depth[~valid_mask] = 0.0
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
        crop_size: int | None = None,
        max_depth: float = 80.0,
        files: list[Path] | None = None,
    ):
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.process_res = process_res
        self.augment = augment
        self.crop_size = crop_size
        self.max_depth = max_depth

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
    def _target_size_for_longest_side(
        width: int, height: int, target_size: int
    ) -> tuple[int, int]:
        """Return (width, height) after resizing the longest side."""
        longest = max(width, height)
        if longest == target_size:
            return width, height

        scale = target_size / float(longest)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        return new_w, new_h

    @staticmethod
    def _resize_masked_dsm(
        dsm: np.ndarray,
        valid_mask: np.ndarray,
        size: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Resize DSM without letting invalid/nodata pixels contribute.

        The DSM is resized as a normalized weighted interpolation:

            resize(dsm * valid) / resize(valid)

        Invalid source pixels therefore have zero weight and cannot contaminate
        neighbouring output values. The binary validity mask itself is resized
        with nearest-neighbour interpolation.

        Args:
            dsm: 2D float32 DSM.
            valid_mask: 2D boolean mask aligned with dsm.
            size: output (width, height).

        Returns:
            resized_dsm, resized_valid_mask
        """
        new_w, new_h = size
        h, w = dsm.shape

        if (w, h) == (new_w, new_h):
            out = np.where(valid_mask, dsm, 0.0).astype(np.float32, copy=True)
            return out, valid_mask.astype(bool, copy=True)

        valid_f = valid_mask.astype(np.float32)

        # np.where is important here: it prevents NaN/sentinel nodata values
        # from entering the interpolation numerator.
        dsm_clean = np.where(valid_mask, dsm, 0.0).astype(np.float32)
        numerator = dsm_clean * valid_f

        # Use bilinear interpolation for both numerator and weights.
        # Unlike bicubic/Lanczos, bilinear has non-negative weights, which makes
        # the normalization stable and easy to interpret for masked data.
        numerator_r = np.array(
            Image.fromarray(numerator).resize((new_w, new_h), Image.BILINEAR),
            dtype=np.float32,
        )
        weights_r = np.array(
            Image.fromarray(valid_f).resize((new_w, new_h), Image.BILINEAR),
            dtype=np.float32,
        )

        resized_dsm = np.zeros((new_h, new_w), dtype=np.float32)
        eps = 1e-6
        np.divide(
            numerator_r,
            weights_r,
            out=resized_dsm,
            where=weights_r > eps,
        )

        # Keep validity categorical: no interpolation of True/False labels.
        mask_img = Image.fromarray(valid_mask.astype(np.uint8) * 255)
        resized_valid_mask = (
            np.array(
                mask_img.resize((new_w, new_h), Image.NEAREST),
                dtype=np.uint8,
            )
            > 0
        )

        # A pixel can only be valid if there was valid interpolation support.
        resized_valid_mask &= weights_r > eps
        resized_dsm[~resized_valid_mask] = 0.0

        return resized_dsm, resized_valid_mask

    @staticmethod
    def _nearest_multiple(x: int, p: int) -> int:
        down = (x // p) * p
        up = down + p
        return up if abs(up - x) <= abs(x - down) else down

    def _make_divisible(
        self,
        rgb: Image.Image,
        dsm: np.ndarray,
        valid_mask: np.ndarray,
        patch: int,
    ):
        """Round spatial dims to nearest multiple of patch size."""
        w, h = rgb.size
        new_w = max(1, self._nearest_multiple(w, patch))
        new_h = max(1, self._nearest_multiple(h, patch))

        if new_w != w or new_h != h:
            rgb = rgb.resize((new_w, new_h), Image.BICUBIC)
            dsm, valid_mask = self._resize_masked_dsm(
                dsm,
                valid_mask,
                (new_w, new_h),
            )

        return rgb, dsm, valid_mask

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

        if dsm.ndim != 2:
            raise ValueError(
                f"Expected a single-channel DSM, got shape {dsm.shape} "
                f"for {dsm_path}"
            )

        # IMPORTANT: detect invalid/nodata values BEFORE any interpolation.
        # This preserves the information about which source pixels are valid.
        valid_mask = (
            np.isfinite(dsm)
            & (dsm > -50.0)
        )

        # Resize RGB as before.
        rgb = self._resize_longest_side(rgb, self.process_res)

        # Resize DSM and its validity mask together, excluding invalid pixels
        # from the interpolation weights.
        dsm_h, dsm_w = dsm.shape
        dsm_size = self._target_size_for_longest_side(
            dsm_w,
            dsm_h,
            self.process_res,
        )
        dsm, valid_mask = self._resize_masked_dsm(
            dsm,
            valid_mask,
            dsm_size,
        )

        # Make dimensions compatible with the model patch size, still using
        # mask-aware interpolation for the DSM.
        rgb, dsm, valid_mask = self._make_divisible(
            rgb,
            dsm,
            valid_mask,
            PATCH_SIZE,
        )

        # Convert absolute/signed elevations to non-negative heights. Apply the
        # upper bound after shifting because max_depth is a height limit.
        dsm = shift_valid_min_to_zero(dsm, valid_mask)
        valid_mask &= dsm <= self.max_depth

        # Keep RGB in [0, 1] while applying photometric augmentation.
        rgb_t = T.ToTensor()(rgb)

        # Invalid targets are stored as zero but remain excluded by valid_mask.
        dsm[~valid_mask] = 0.0
        dsm_t = torch.from_numpy(dsm)
        valid_mask = torch.from_numpy(valid_mask)

        if self.augment:
            if random.random() > 0.5:
                rgb_t = TF.hflip(rgb_t)
                dsm_t = TF.hflip(dsm_t)
                valid_mask = TF.hflip(valid_mask)

            if self.crop_size is not None:
                _, H, W = rgb_t.shape
                if H > self.crop_size and W > self.crop_size:
                    top = random.randint(0, H - self.crop_size)
                    left = random.randint(0, W - self.crop_size)
                    rgb_t = TF.crop(rgb_t, top, left, self.crop_size, self.crop_size)
                    dsm_t = TF.crop(dsm_t, top, left, self.crop_size, self.crop_size)
                    valid_mask = TF.crop(
                        valid_mask, top, left, self.crop_size, self.crop_size
                    )

            jitter = T.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            )
            rgb_t = jitter(rgb_t)

        rgb_t = self.normalize(rgb_t)

        return {
            "rgb": rgb_t,
            "ndsm": dsm_t,
            "valid_mask": valid_mask,
            "name": rgb_path.stem,
        }
