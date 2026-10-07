#!/usr/bin/env python3
"""Compute global RGB percentiles for the WV3 GeoJSON dataset.

The statistics are computed from the train split only and are consumed by
``dataset.wv3_geojson_dataset.WV3GeoJSONDataset``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling


BAND_ORDER_WV3 = ["DB", "B", "G", "Y", "R", "RE", "NIR", "NIR2"]
RGB_BANDS = (5, 3, 2)  # rasterio 1-based indices, returned as R, G, B


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geojson", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-images", type=int, default=None,
        help="Maximum train images sampled across survey clusters (default: all).",
    )
    parser.add_argument(
        "--sample-size", type=int, default=None,
        help="Width and height of the raster read for each image (default: native size).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sample-stride", type=int, default=8,
        help="Deprecated fallback sampling stride; ignored when --sample-size is set.",
    )
    parser.add_argument("--reservoir-size", type=int, default=2_000_000)
    parser.add_argument("--lower-percentile", type=float, default=2.0)
    parser.add_argument("--upper-percentile", type=float, default=98.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (args.max_images is not None and args.max_images < 1) or (
        args.sample_size is not None and args.sample_size < 1
    ) or args.reservoir_size < 1:
        raise SystemExit("max-images, sample-size and reservoir-size must be positive")
    if not 0 <= args.lower_percentile < args.upper_percentile <= 100:
        raise SystemExit("percentiles must satisfy 0 <= lower < upper <= 100")

    data = json.loads(args.geojson.read_text())
    features = [f for f in data["features"] if f["properties"].get("split") == "train"]
    if not features:
        raise RuntimeError("GeoJSON contains no train features")

    # Cluster sampling by survey avoids selecting a sample dominated by one
    # acquisition area. L/R views are treated as separate observations.
    clusters = defaultdict(list)
    for feature in features:
        clusters[feature["properties"].get("survey_id", "unknown")].append(feature)
    rng = np.random.default_rng(args.seed)
    cluster_names = sorted(clusters)
    for name in cluster_names:
        rng.shuffle(clusters[name])
    if args.max_images is not None and args.max_images < len(features):
        selected = []
        remaining = args.max_images
        for index, name in enumerate(cluster_names):
            quota = remaining if index == len(cluster_names) - 1 else round(
                args.max_images * len(clusters[name]) / len(features)
            )
            quota = min(max(quota, 1), len(clusters[name]), remaining)
            selected.extend(clusters[name][:quota])
            remaining -= quota
        features = selected
    print(
        f"Cluster sample: {len(features)} images from "
        f"{len(cluster_names)} survey clusters (seed={args.seed})",
        flush=True,
    )

    samples = [[] for _ in RGB_BANDS]
    counts = [0, 0, 0]

    for number, feature in enumerate(features, 1):
        path = args.geojson.parent / feature["properties"]["image_path"]
        with rasterio.open(path) as src:
            if src.count < max(RGB_BANDS):
                raise RuntimeError(f"{path} has {src.count} bands, expected at least 5")
            if args.sample_size is None:
                image = src.read(RGB_BANDS).astype(np.float32)
            else:
                image = src.read(
                    RGB_BANDS,
                    out_shape=(3, args.sample_size, args.sample_size),
                    resampling=Resampling.nearest,
                ).astype(np.float32)

        for channel, values in enumerate(image):
            values = values[np.isfinite(values) & (values != 0)]
            counts[channel] += values.size
            # Sampling a bounded number per tile avoids a Python loop over
            # hundreds of millions of pixels while retaining global coverage.
            take = min(values.size, 512)
            if values.size > take:
                values = values[rng.choice(values.size, take, replace=False)]
            samples[channel].append(values)
        if number % 100 == 0 or number == len(features):
            print(f"[{number}/{len(features)}] processed", flush=True)

    percentiles = []
    for channel, chunks in enumerate(samples):
        values = np.concatenate(chunks)
        if values.size > args.reservoir_size:
            values = values[rng.choice(values.size, args.reservoir_size, replace=False)]
        if values.size == 0:
            raise RuntimeError(f"No valid pixels found for channel {channel}")
        percentiles.append(np.percentile(values, [args.lower_percentile, args.upper_percentile]).tolist())

    result = {
        "source": str(args.geojson),
        "split": "train",
        "band_order_wv3": BAND_ORDER_WV3,
        "bands_rasterio": list(RGB_BANDS),
        "channel_order": ["R", "G", "B"],
        "percentiles": {
            "lower": [p[0] for p in percentiles],
            "upper": [p[1] for p in percentiles],
        },
        "sample_size": args.sample_size,
        "max_images": args.max_images,
        "sampling": "clustered_by_survey_id",
        "seed": args.seed,
        "reservoir_size": args.reservoir_size,
        "pixel_counts": counts,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved RGB statistics to {args.output}")
    for name, values in zip(result["channel_order"], percentiles):
        print(f"  {name}: p{args.lower_percentile:g}={values[0]:.3f}, p{args.upper_percentile:g}={values[1]:.3f}")


if __name__ == "__main__":
    main()
