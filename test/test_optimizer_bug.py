#!/usr/bin/env python3
"""Test rapido per verificare che il fix per zero-predictions funzioni,
e per diagnosticare il bug di PyTorch 2.11 con Adam/AdamW."""

import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from depth_anything_3.api import DepthAnything3
from dataset.dfc_dataset import DFCDataset
from torch.utils.data import DataLoader


def test_adam_bug():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DepthAnything3(model_name="da3metric-large-ndsm")
    model = model.to(device)
    model.train()

    try:
        pretrained = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE")
        model.model.backbone.load_state_dict(pretrained.model.backbone.state_dict(), strict=True)
    except Exception as e:
        print(f"Backbone load failed: {e}")

    ds = DFCDataset(root="/data/waste/volume-estimation/dfc19", split="train", process_res=518, augment=False, crop_size=448, max_depth=80.0)
    dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(dl))
    rgb = batch["rgb"].to(device).unsqueeze(1)
    ndsm = batch["ndsm"].to(device)
    valid = batch["valid_mask"].to(device)

    # Inizializza bias come nel train_ndsm.py
    total = 0.0
    count = 0
    for i in range(min(100, len(ds))):
        s = ds[i]
        total += s["ndsm"][s["valid_mask"]].sum().item()
        count += s["valid_mask"].sum().item()
    mean_depth = total / count
    target_prob = max(0.001, min(0.999, mean_depth / 80.0))
    bias_init = torch.log(torch.tensor(target_prob / (1.0 - target_prob)))
    last_conv = model.model.head.scratch.output_conv2[-1]
    last_conv.bias.data.fill_(bias_init.item())
    print(f"Bias init: {bias_init.item():.4f} (mean_depth={mean_depth:.2f}m)")

    # Forward + backward
    output = model.model(rgb)
    pred = output["ndsm"].squeeze(1) * 80.0
    loss = torch.abs(pred - ndsm)[valid].mean()
    loss.backward()

    print(f"Loss: {loss.item():.4f}")
    print(f"Pred range: [{pred.min():.3f}, {pred.max():.3f}]  mean: {pred.mean():.3f}")

    # Check gradients
    has_inf = False
    has_nan = False
    max_grad = 0.0
    for name, p in model.named_parameters():
        if p.grad is not None:
            if torch.isinf(p.grad).any():
                has_inf = True
                print(f"  INF grad in {name}")
            if torch.isnan(p.grad).any():
                has_nan = True
                print(f"  NaN grad in {name}")
            max_grad = max(max_grad, p.grad.abs().max().item())

    print(f"Max grad abs: {max_grad:.4f}")
    print(f"Has inf: {has_inf}  Has nan: {has_nan}")

    # Test optimizer step with various optimizers
    for opt_name, opt_cls, kwargs in [
        ("AdamW", torch.optim.AdamW, {"foreach": False}),
        ("Adam", torch.optim.Adam, {"foreach": False}),
        ("SGD", torch.optim.SGD, {"momentum": 0.9}),
    ]:
        model_copy = type(model)(model_name="da3metric-large-ndsm")
        model_copy = model_copy.to(device)
        model_copy.train()
        try:
            model_copy.model.backbone.load_state_dict(pretrained.model.backbone.state_dict(), strict=True)
        except:
            pass
        last_conv_copy = model_copy.model.head.scratch.output_conv2[-1]
        last_conv_copy.bias.data.fill_(bias_init.item())

        output = model_copy.model(rgb)
        pred = output["ndsm"].squeeze(1) * 80.0
        loss = torch.abs(pred - ndsm)[valid].mean()
        loss.backward()

        optimizer = opt_cls(model_copy.parameters(), lr=5e-5, **kwargs)
        try:
            optimizer.step()
            print(f"  {opt_name}: OK")
        except RuntimeError as e:
            print(f"  {opt_name}: FAILED - {e}")


if __name__ == "__main__":
    test_adam_bug()
