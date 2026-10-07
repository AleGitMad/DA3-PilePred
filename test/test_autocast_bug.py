#!/usr/bin/env python3
import sys
from pathlib import Path
import torch
from torch.cuda.amp import autocast

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from depth_anything_3.api import DepthAnything3
from dataset.dfc_dataset import DFCDataset
from torch.utils.data import DataLoader

device = torch.device("cuda")
model = DepthAnything3(model_name="da3metric-large-ndsm").to(device)
model.train()

try:
    pretrained = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE")
    model.model.backbone.load_state_dict(pretrained.model.backbone.state_dict(), strict=True)
except Exception as e:
    print(e)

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

ds = DFCDataset(root="/data/waste/volume-estimation/dfc19", split="train", process_res=518, augment=False, crop_size=448, max_depth=80.0)
dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0, pin_memory=True)
batch = next(iter(dl))

rgb = batch["rgb"].to(device, non_blocking=True).unsqueeze(1)
ndsm_gt = batch["ndsm"].to(device, non_blocking=True)
valid = batch["valid_mask"].to(device, non_blocking=True)

with autocast(enabled=False):
    output = model.model(rgb)
    pred = output["ndsm"].squeeze(1) * 80.0
    loss = torch.abs(pred - ndsm_gt)[valid].mean()

loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

for opt_name, opt_cls, kwargs in [
    ("AdamW", torch.optim.AdamW, {"foreach": False}),
    ("SGD", torch.optim.SGD, {"momentum": 0.9}),
]:
    try:
        opt = opt_cls(param_groups, **kwargs)
        opt.step()
        print(f"{opt_name} with autocast(enabled=False): OK")
    except RuntimeError as e:
        print(f"{opt_name} with autocast(enabled=False): FAILED - {e}")
