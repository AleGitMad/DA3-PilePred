#!/usr/bin/env python3
"""
Debug script per verificare l'output del modello da3metric-large-ndsm
prima dell'inizio del training.
"""

import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from depth_anything_3.api import DepthAnything3
from dataset.dfc_dataset import DFCDataset


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device: {device}")

    # Crea il modello
    model = DepthAnything3(model_name="da3metric-large-ndsm")
    model = model.to(device)
    model.train()  # come nel training loop

    # Carica backbone pretrained (se disponibile)
    try:
        pretrained = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE")
        pretrained_backbone = pretrained.model.backbone.state_dict()
        model.model.backbone.load_state_dict(pretrained_backbone, strict=True)
        print("[*] Backbone pretrained caricato.")
    except Exception as e:
        print(f"[!] Backbone pretrained NON caricato: {e}")

    # Crea un mini dataset
    data_root = "/data/waste/volume-estimation/dfc19"
    try:
        ds = DFCDataset(root=data_root, split="train", process_res=518, augment=False, crop_size=448, max_depth=80.0)
        print(f"[*] Dataset creato: {len(ds)} campioni.")
    except Exception as e:
        print(f"[!] Dataset non trovato in {data_root}: {e}")
        return

    # Prendi il primo batch
    batch = ds[0]
    rgb = batch["rgb"].unsqueeze(0).unsqueeze(1).to(device)  # [1,1,3,H,W]
    ndsm_gt = batch["ndsm"]
    valid = batch["valid_mask"]

    print(f"[*] RGB input shape: {rgb.shape}")
    print(f"[*] RGB input range: [{rgb.min():.3f}, {rgb.max():.3f}]")
    print(f"[*] nDSM GT shape: {ndsm_gt.shape}")
    print(f"[*] nDSM GT valid range: [{ndsm_gt[valid].min():.3f}, {ndsm_gt[valid].max():.3f}]")
    print(f"[*] nDSM GT valid mean: {ndsm_gt[valid].mean():.3f}")
    print(f"[*] nDSM GT valid median: {ndsm_gt[valid].median():.3f}")

    # Forward pass
    with torch.no_grad():
        output = model.model(rgb)

    print(f"\n[*] Output keys: {list(output.keys())}")
    pred = output["ndsm"].squeeze(1)  # [1, H, W]
    print(f"[*] Pred shape: {pred.shape}")
    print(f"[*] Pred range: [{pred.min():.6f}, {pred.max():.6f}]")
    print(f"[*] Pred mean: {pred.mean():.6f}")
    print(f"[*] Pred median: {pred.median():.6f}")

    # Verifica se tutti zero
    if pred.max() < 1e-6:
        print("\n[!!!] ATTENZIONE: la predizione è effettivamente tutta zero o vicina a zero!")
    else:
        print(f"\n[*] Predizione NON zero. Valore tipico: {pred.mean().item():.3f}")
        print(f"    Se moltiplichi per max_depth(80): {pred.mean().item() * 80:.3f}m")

    # Statistiche sui logit (prima del sigmoid)
    # Accediamo manualmente all'head per vedere i logit
    head = model.model.head
    feats, _ = model.model.backbone(rgb)
    H, W = rgb.shape[-2], rgb.shape[-1]

    with torch.no_grad():
        # Simuliamo il forward interno dell'head fino ai logit
        B, S, N, C = feats[0][0].shape
        feats_list = [feat[0].reshape(B * S, N, C) for feat in feats]
        resized_feats = []
        for stage_idx, take_idx in enumerate(head.intermediate_layer_idx):
            x = feats_list[take_idx][:, 0:]  # patch_start_idx=0
            x = head.norm(x)
            x = x.permute(0, 2, 1).contiguous().reshape(B * S, C, H // 14, W // 14)
            x = head.projects[stage_idx](x)
            x = head.resize_layers[stage_idx](x)
            resized_feats.append(x)

        fused = head._fuse(resized_feats)
        h_out = int((H // 14) * 14 / head.down_ratio)
        w_out = int((W // 14) * 14 / head.down_ratio)
        fused = head.scratch.output_conv1(fused)
        fused = torch.nn.functional.interpolate(fused, (h_out, w_out), mode="bilinear", align_corners=True)
        feat = fused
        main_logits = head.scratch.output_conv2(feat)

    print(f"\n[*] Logit shape (prima di sigmoid): {main_logits.shape}")
    print(f"[*] Logit range: [{main_logits.min():.3f}, {main_logits.max():.3f}]")
    print(f"[*] Logit mean: {main_logits.mean():.3f}")
    print(f"[*] Logit median: {main_logits.median():.3f}")

    # Stampa info sul bias dell'ultimo layer
    last_conv = head.scratch.output_conv2[-1]
    print(f"\n[*] Bias ultimo layer conv: {last_conv.bias.item():.4f}")
    print(f"[*] Con questo bias, sigmoid(bias) = {torch.sigmoid(last_conv.bias).item():.4f}")
    print(f"[*] Che corrisponde a {torch.sigmoid(last_conv.bias).item() * 80:.2f}m con max_depth=80")


if __name__ == "__main__":
    main()
