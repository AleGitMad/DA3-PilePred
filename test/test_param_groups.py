#!/usr/bin/env python3
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from depth_anything_3.api import DepthAnything3

device = torch.device("cuda")
model = DepthAnything3(model_name="da3metric-large-ndsm").to(device)
model.train()

try:
    pretrained = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE")
    model.model.backbone.load_state_dict(pretrained.model.backbone.state_dict(), strict=True)
except Exception as e:
    print(e)

# Crea param_groups come in train_ndsm.py
backbone_params = []
head_params = []
for name, param in model.named_parameters():
    if not param.requires_grad:
        continue
    if "backbone" in name:
        backbone_params.append(param)
    else:
        head_params.append(param)

param_groups = [
    {"params": backbone_params, "lr": 5e-5},
    {"params": head_params, "lr": 5e-5},
]

# Dummy forward + backward
x = torch.randn(1, 1, 3, 518, 518, device=device)
out = model.model(x)
pred = out["ndsm"].squeeze(1) * 80.0
loss = pred.mean()
loss.backward()

for opt_name, opt_cls, kwargs in [
    ("AdamW", torch.optim.AdamW, {"foreach": False}),
    ("SGD", torch.optim.SGD, {"momentum": 0.9}),
]:
    try:
        opt = opt_cls(param_groups, **kwargs)
        opt.step()
        print(f"{opt_name} with param_groups: OK")
    except RuntimeError as e:
        print(f"{opt_name} with param_groups: FAILED - {e}")
