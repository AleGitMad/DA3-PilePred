#!/usr/bin/env python3
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from depth_anything_3.api import DepthAnything3

model = DepthAnything3(model_name="da3metric-large-ndsm")
print("Checking for complex parameters...")
for name, param in model.named_parameters():
    if param.dtype.is_complex:
        print(f"  COMPLEX: {name} {param.dtype} {param.shape}")
print("Done.")
