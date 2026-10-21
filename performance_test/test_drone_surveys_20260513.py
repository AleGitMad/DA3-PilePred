#!/usr/bin/env python3
"""Test the 2026-05-13 sigmoid nDSM model on the five drone surveys.

This entry point uses the corrected geospatial and tiled evaluation implemented
in ``test_drone_surveys_current.py``, with defaults for the DFC19 TL/FT model.
The evaluation reproduces the training setup: sigmoid output scaled to 80 m,
per-patch minimum-to-zero target normalization, and unsigned ratio metrics
``s1`` (1.10) and ``delta1`` (1.25).
"""

from pathlib import Path

import test_drone_surveys_current as evaluation


evaluation.__doc__ = __doc__
evaluation.CHECKPOINT = Path(
    "/data/waste/volume-estimation/output/da3metric/ft/best_model.pth"
)
evaluation.DEFAULT_OUTPUT = Path(
    "/data/waste/volume-estimation/output/da3metric/drone_test_20260513"
)


if __name__ == "__main__":
    evaluation.main()
