#!/usr/bin/env python3
"""Extract a georeferenced patch from a GeoTIFF using another raster's extent.

The reference raster is not read for its pixel values: its bounds are used only
to determine the area to extract.  Pixel values and the native grid of the
source raster are preserved (no resampling is performed).

Example::

    python extract_geotiff_patch.py \
        --output /data/waste/volume-estimation/bistereo/brianza1/ndsm/gcp_verified/\
run-nDSM_0.3_mosaic_local_ground_test_1km_patch.tif
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import rasterio
from rasterio.coords import BoundingBox
from rasterio.errors import WindowError
from rasterio.transform import array_bounds
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds


DEFAULT_SOURCE = Path(
    "/data/waste/volume-estimation/bistereo/brianza1/ndsm/gcp_verified/"
    "run-nDSM_0.3_mosaic.tif"
)
DEFAULT_REFERENCE = Path(
    "/data/waste/volume-estimation/bistereo/brianza1/ndsm/local_ground_test_1km/"
    "run-local-nDSM_0.3_mosaic.tif"
)


def _default_output(source: Path, reference: Path) -> Path:
    return source.with_name(f"{source.stem}_patch_{reference.stem}.tif")


def _bounds_intersection(left: BoundingBox, right: BoundingBox) -> BoundingBox | None:
    intersection = BoundingBox(
        max(left.left, right.left),
        max(left.bottom, right.bottom),
        min(left.right, right.right),
        min(left.top, right.top),
    )
    if intersection.left >= intersection.right or intersection.bottom >= intersection.top:
        return None
    return intersection


def _floor_pixel(value: float) -> int:
    nearest = round(value)
    return nearest if math.isclose(value, nearest, abs_tol=1e-7) else math.floor(value)


def _ceil_pixel(value: float) -> int:
    nearest = round(value)
    return nearest if math.isclose(value, nearest, abs_tol=1e-7) else math.ceil(value)


def extract_patch(source: Path, reference: Path, output: Path) -> Window:
    """Extract *source* over the area covered by *reference* into *output*."""
    with rasterio.open(reference) as reference_dataset:
        if reference_dataset.crs is None:
            raise ValueError(f"Reference raster has no CRS: {reference}")
        reference_crs = reference_dataset.crs
        reference_bounds = BoundingBox(*array_bounds(
            reference_dataset.height,
            reference_dataset.width,
            reference_dataset.transform,
        ))
        reference_bounds_in_source_crs = transform_bounds(
            reference_crs,
            reference_crs,
            reference_bounds.left,
            reference_bounds.bottom,
            reference_bounds.right,
            reference_bounds.top,
        )

    with rasterio.open(source) as source_dataset:
        if source_dataset.crs is None:
            raise ValueError(f"Source raster has no CRS: {source}")

        # Reproject only the four-corner bounding box.  densify gives a safer
        # envelope for geographic/projected CRS transformations.
        reference_bounds_in_source_crs = transform_bounds(
            reference_crs,
            source_dataset.crs,
            *reference_bounds,
            densify_pts=21,
        )
        requested_bounds = BoundingBox(*reference_bounds_in_source_crs)
        source_bounds = BoundingBox(*source_dataset.bounds)
        overlap = _bounds_intersection(source_bounds, requested_bounds)
        if overlap is None:
            raise ValueError(
                "The source and reference rasters do not overlap "
                f"(source={source}, reference={reference})"
            )

        tolerance = max(abs(source_dataset.res[0]), abs(source_dataset.res[1])) * 1e-6
        if (
            overlap.left > requested_bounds.left + tolerance
            or overlap.bottom > requested_bounds.bottom + tolerance
            or overlap.right < requested_bounds.right - tolerance
            or overlap.top < requested_bounds.top - tolerance
        ):
            raise ValueError(
                "The reference extent is not fully covered by the source raster; "
                "refusing to write a partial patch."
            )

        # Convert the requested map bounds to an integer source-pixel window.
        # floor/ceil ensure every source pixel touched by the reference extent
        # is included, without altering/resampling any source value.
        floating_window = from_bounds(
            requested_bounds.left,
            requested_bounds.bottom,
            requested_bounds.right,
            requested_bounds.top,
            transform=source_dataset.transform,
        )
        col0 = max(0, _floor_pixel(floating_window.col_off))
        row0 = max(0, _floor_pixel(floating_window.row_off))
        col1 = min(source_dataset.width, _ceil_pixel(floating_window.col_off + floating_window.width))
        row1 = min(source_dataset.height, _ceil_pixel(floating_window.row_off + floating_window.height))
        window = Window(col0, row0, col1 - col0, row1 - row0)
        if window.width <= 0 or window.height <= 0:
            raise WindowError("The calculated source window is empty")

        data = source_dataset.read(window=window)
        profile = source_dataset.profile.copy()
        profile.update(
            driver="GTiff",
            width=int(window.width),
            height=int(window.height),
            transform=source_dataset.window_transform(window),
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output, "w", **profile) as destination:
            destination.write(data)
            if source_dataset.mask_flag_enums[0]:
                destination.write_mask(source_dataset.read_masks(window=window))

        return window


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help="GeoTIFF containing the values to extract")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE,
                        help="GeoTIFF whose covered area defines the patch")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output GeoTIFF (default: next to source)")
    args = parser.parse_args()
    output = args.output or _default_output(args.source, args.reference)
    window = extract_patch(args.source, args.reference, output)
    print(f"Patch written to: {output}")
    print(f"Source window: col={window.col_off}, row={window.row_off}, "
          f"width={window.width}, height={window.height}")


if __name__ == "__main__":
    main()
