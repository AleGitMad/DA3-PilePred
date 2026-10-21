#!/usr/bin/env python3
"""Test the 2026-05-11 joint DFC19/DFC23 model on the five drone surveys.

This entry point uses the corrected geospatial and tiled evaluation implemented
in ``test_drone_surveys_current.py``, with the settings stored in the joint
training checkpoint. Evaluation uses 518-pixel tiles, sigmoid output scaled to
80 m, per-tile minimum-to-zero target normalization, and the standard ratio
metrics ``s1`` (1.10) and ``delta1`` (1.25).
"""

from pathlib import Path

import test_drone_surveys_current as evaluation


evaluation.__doc__ = __doc__
evaluation.CHECKPOINT = Path(
    "/data/waste/volume-estimation/output/da3metric_joint/20260511_202034/best_model.pth"
)
evaluation.DEFAULT_OUTPUT = Path(
    "/data/waste/volume-estimation/output/da3metric_joint/20260511_202034/drone_test"
)
evaluation.PROCESS_RES = 518


if __name__ == "__main__":
    evaluation.main()
