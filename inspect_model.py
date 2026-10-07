#!/usr/bin/env python3
"""
Inspect Depth Anything 3 model structure: backbone layers, head layers,
parameter count per layer, trainable vs frozen, etc.

Based on train_ndsm.py model loading.
Usage:
    python inspect_model.py [--model_name da3metric-large-ndsm]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from depth_anything_3.api import DepthAnything3


def fmt(n: int) -> str:
    """Format numbers with commas."""
    return f"{n:,}"


def pct(part: int, total: int) -> str:
    """Percentage string."""
    if total == 0:
        return "0.0%"
    return f"{100 * part / total:.1f}%"


def indent(level: int, s: str) -> str:
    return "  " * level + s


def hr(title: str = "", char: str = "━", width: int = 100) -> str:
    if title:
        side = (width - len(title) - 2) // 2
        return char * side + f" {title} " + char * (width - side - len(title) - 2)
    return char * width


def extract_subtree_params(
    module: torch.nn.Module, prefix: str = ""
) -> dict[str, tuple[int, int]]:
    """
    Returns {layer_name: (param_count, trainable_param_count)} for all
    immediate children, and a special "_self" key for parameters directly
    on this module (e.g. cls_token, pos_embed).
    """
    result = {}
    # Parameters directly attached to this module
    self_total = 0
    self_trainable = 0
    for n, p in module.named_parameters(recurse=False):
        self_total += p.numel()
        if p.requires_grad:
            self_trainable += p.numel()
    if self_total > 0:
        result["_self"] = (self_total, self_trainable)

    # Children
    for child_name, child_module in module.named_children():
        child_key = f"{prefix}{child_name}"
        child_total = sum(p.numel() for p in child_module.parameters())
        child_trainable = sum(p.numel() for p in child_module.parameters() if p.requires_grad)
        if child_total > 0:
            result[child_key] = (child_total, child_trainable)
    return result


def print_layer_tree(
    module: torch.nn.Module,
    name: str,
    depth: int = 0,
    total_model_params: int = 0,
    show_tensors: bool = True,
):
    """Pretty-print a layer tree with param counts."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    frozen = total - trainable

    line = f"{name}  [{fmt(total)} params"
    if trainable != total:
        line += f", {fmt(frozen)} frozen"
    if total_model_params > 0:
        line += f", {pct(total, total_model_params)} of total"
    line += "]"
    print(indent(depth, line))

    if not show_tensors:
        return

    # Direct params (non-child tensors: cls_token, pos_embed, etc.)
    direct_total = 0
    for n, p in module.named_parameters(recurse=False):
        direct_total += p.numel()
        tg = " [T]" if p.requires_grad else " [F]"
        print(indent(depth + 1, f"(param) {n}: {fmt(p.numel())}{tg}  {list(p.shape)}"))

    # Children
    children = list(module.named_children())
    for i, (child_name, child_mod) in enumerate(children):
        is_last = i == len(children) - 1
        prefix = "└─ " if is_last else "├─ "
        print_layer_tree(child_mod, prefix + child_name, depth + 1, total_model_params, show_tensors)


def collect_leaf_layers(
    module: torch.nn.Module, path: str = ""
) -> list[dict]:
    """
    Walk the module tree collecting all leaf modules (those with no children
    that also have children). Used for per-layer param breakdown.
    """
    results = []
    self_params = [(f"{path}{n}", p) for n, p in module.named_parameters(recurse=False)]
    children = list(module.named_children())

    if not children:
        # Leaf module
        total = sum(p.numel() for _, p in self_params)
        trainable = sum(p.numel() for _, p in self_params if p.requires_grad)
        mod_type = type(module).__name__
        results.append({
            "name": path.rstrip("."),
            "type": mod_type,
            "total": total,
            "trainable": trainable,
            "params": [(name, p.numel(), p.requires_grad, list(p.shape)) for name, p in self_params],
        })
    else:
        # Internal node: recurse
        for name, param in self_params:
            results.append({
                "name": f"{path}{name}",
                "type": "Parameter",
                "total": param.numel(),
                "trainable": param.numel() if param.requires_grad else 0,
                "params": [(name, param.numel(), param.requires_grad, list(param.shape))],
            })
        for child_name, child_mod in children:
            results.extend(collect_leaf_layers(child_mod, f"{path}{child_name}."))
    return results


def main():
    parser = argparse.ArgumentParser(description="Inspect DA3 model architecture")
    parser.add_argument(
        "--model_name",
        type=str,
        default="da3metric-large-ndsm",
        help="Model config name",
    )
    parser.add_argument("--detail", type=int, default=2, choices=[0, 1, 2],
                        help="0=summary only, 1=mid detail, 2=full tree with tensor shapes")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device: {device}")
    print(f"[*] Loading model config: {args.model_name} ...")

    model = DepthAnything3(model_name=args.model_name)
    model = model.to(device)
    net = model.model  # DepthAnything3Net

    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    # =========================================================================
    # Print overall info
    # =========================================================================
    print(hr("MODEL SUMMARY"))
    print(f"  Model class:      {type(net).__module__}.{type(net).__name__}")
    print(f"  Config name:      {args.model_name}")
    print(f"  Device:           {device}")
    print(f"  Total params:     {fmt(total_params)}")
    print(f"  Trainable params: {fmt(trainable_params)}")
    print(f"  Frozen params:    {fmt(total_params - trainable_params)}")
    print()

    # =========================================================================
    # Identify backbone and head
    # =========================================================================
    backbone = net.backbone
    head = net.head

    bb_total = sum(p.numel() for p in backbone.parameters())
    bb_trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    hd_total = sum(p.numel() for p in head.parameters())
    hd_trainable = sum(p.numel() for p in head.parameters() if p.requires_grad)

    cam_enc_total = sum(p.numel() for p in net.cam_enc.parameters()) if net.cam_enc else 0
    cam_dec_total = sum(p.numel() for p in net.cam_dec.parameters()) if net.cam_dec else 0
    gs_total = 0
    if net.gs_head:
        gs_total += sum(p.numel() for p in net.gs_head.parameters())
    if net.gs_adapter:
        gs_total += sum(p.numel() for p in net.gs_adapter.parameters())

    print(hr("COMPONENT BREAKDOWN"))
    print(f"  {'Component':<22} {'Total':>12} {'Trainable':>12} {'Frozen':>12} {'%':>8}")
    print(f"  {'-'*22} {'-'*12} {'-'*12} {'-'*12} {'-'*8}")
    for name, tot, tr in [
        ("backbone (DinoV2)", bb_total, bb_trainable),
        ("head (DPT)", hd_total, hd_trainable),
    ]:
        fr = tot - tr
        print(f"  {name:<22} {fmt(tot):>12} {fmt(tr):>12} {fmt(fr):>12} {pct(tot, total_params):>8}")
    if cam_enc_total:
        print(f"  {'cam_enc':<22} {fmt(cam_enc_total):>12}")
    if cam_dec_total:
        print(f"  {'cam_dec':<22} {fmt(cam_dec_total):>12}")
    if gs_total:
        print(f"  {'gs (head+adapter)':<22} {fmt(gs_total):>12}")

    # =========================================================================
    # Backbone details
    # =========================================================================
    backbone_net = backbone.pretrained  # DinoVisionTransformer
    vit_name = backbone.name  # e.g. "vitl"
    vit_depth = backbone_net.n_blocks
    vit_dim = backbone_net.embed_dim
    vit_heads = backbone_net.num_heads
    vit_patch = backbone_net.patch_size
    out_layers = backbone.out_layers

    print()
    print(hr("BACKBONE: DinoV2"))
    print(f"  Variant:          {backbone.name} ({vit_name})")
    print(f"  Transformer depth:{vit_depth} blocks")
    print(f"  Embed dim:        {vit_dim}")
    print(f"  Num heads:        {vit_heads}")
    print(f"  Patch size:       {vit_patch}")
    print(f"  Output layers:    {out_layers}  (1-indexed block indices used by DPT)")
    print(f"  alt_start:        {backbone.alt_start}  (cross-view attention start)")
    print(f"  qknorm_start:     {backbone.qknorm_start}")
    print(f"  rope_start:       {backbone.rope_start}")
    print(f"  cat_token:        {backbone.cat_token}")
    print(f"  Total params:     {fmt(bb_total)}")
    print(f"  Trainable:        {fmt(bb_trainable)}")

    # Break down backbone subgroups
    print()
    print(hr("BACKBONE LAYER TREE"))
    if args.detail >= 2:
        print_layer_tree(backbone_net, "DinoVisionTransformer", depth=0, total_model_params=total_params)
    else:
        # Mid detail: show key groups
        for child_name, child_mod in backbone_net.named_children():
            tot = sum(p.numel() for p in child_mod.parameters())
            tr = sum(p.numel() for p in child_mod.parameters() if p.requires_grad)
            print(f"  {child_name:<20} {fmt(tot):>12} params  ({fmt(tr)} trainable)")

        # Per-block breakdown
        print()
        print(f"  Transformer blocks (x{vit_depth}):")
        for i, blk in enumerate(backbone_net.blocks):
            tot = sum(p.numel() for p in blk.parameters())
            tr = sum(p.numel() for p in blk.parameters() if p.requires_grad)
            marker = " *" if i in out_layers else ""
            print(f"    block[{i:2d}]: {fmt(tot):>12} params  ({fmt(tr)} trainable){marker}")
        if out_layers:
            print(f"  (* = output extracted for DPT head)")

    # =========================================================================
    # Head details
    # =========================================================================
    print()
    print(hr("HEAD: DPT"))
    print(f"  Input dim:        {head.projects[0].in_channels}")
    print(f"  Features:         {head.scratch.refinenet1.resConfUnit2.conv1.out_channels}")
    print(f"  Out channels:     {[p.out_channels for p in head.projects]}")
    print(f"  Output dim:       {head.out_dim}")
    print(f"  Activation:       {head.activation}")
    print(f"  Conf activation:  {head.conf_activation}")
    print(f"  Head name:        {head.head_main}")
    print(f"  Use sky head:     {head.use_sky_head}")
    print(f"  Pos embed:        {head.pos_embed}")
    print(f"  Down ratio:       {head.down_ratio}")
    print(f"  Total params:     {fmt(hd_total)}")
    print(f"  Trainable:        {fmt(hd_trainable)}")

    if args.detail >= 2:
        print()
        print(hr("HEAD LAYER TREE"))
        print_layer_tree(head, "DPT", depth=0, total_model_params=total_params)
    elif args.detail >= 1:
        # Mid-detail head breakdown
        print()
        for child_name, child_mod in head.named_children():
            tot = sum(p.numel() for p in child_mod.parameters())
            tr = sum(p.numel() for p in child_mod.parameters() if p.requires_grad)
            mod_type = type(child_mod).__name__
            print(f"  {child_name:<24} [{mod_type:<20}] {fmt(tot):>12}p ({fmt(tr)} trainable)")
            # Show sub-children
            for sub_name, sub_mod in child_mod.named_children():
                subtot = sum(p.numel() for p in sub_mod.parameters())
                subtr = sum(p.numel() for p in sub_mod.parameters() if p.requires_grad)
                print(f"    {sub_name:<22} {fmt(subtot):>12}p ({fmt(subtr)} trainable)")

    # =========================================================================
    # Full leaf-layer table (detailed param-per-operation breakdown)
    # =========================================================================
    if args.detail >= 1:
        print()
        print(hr("DETAILED LAYER BREAKDOWN (backbone blocks listed separately)"))

        # Collect backbone block details
        print()
        print("  BACKBONE BLOCKS (each ViT block = attention + MLP):")
        for i, blk in enumerate(backbone_net.blocks):
            out_mark = " (output)" if i in out_layers else ""
            layer_children = dict(blk.named_children())
            attn_tot = sum(p.numel() for p in layer_children.get("attn", torch.nn.Module()).parameters()) if "attn" in layer_children else 0
            mlp_tot = sum(p.numel() for p in layer_children.get("mlp", torch.nn.Module()).parameters()) if "mlp" in layer_children else 0
            ls1_tot = sum(p.numel() for p in layer_children.get("ls1", torch.nn.Module()).parameters()) if "ls1" in layer_children else 0
            ls2_tot = sum(p.numel() for p in layer_children.get("ls2", torch.nn.Module()).parameters()) if "ls2" in layer_children else 0
            norm_tot = sum(p.numel() for p in layer_children.get("norm1", torch.nn.Module()).parameters()) if "norm1" in layer_children else 0
            norm2_tot = sum(p.numel() for p in layer_children.get("norm2", torch.nn.Module()).parameters()) if "norm2" in layer_children else 0
            total_block = attn_tot + mlp_tot + ls1_tot + ls2_tot + norm_tot + norm2_tot
            print(
                f"    block[{i:2d}]{out_mark:<10} "
                f"attn={fmt(attn_tot):>11}  "
                f"mlp={fmt(mlp_tot):>11}  "
                f"ls={fmt(ls1_tot+ls2_tot):>8}  "
                f"norm={fmt(norm_tot+norm2_tot):>8}  "
                f"total={fmt(total_block):>11}"
            )

        # Collect all leaf modules for the head
        print()
        print("  HEAD LEAF MODULES:")
        head_leaves = collect_leaf_layers(head, "head.")
        for leaf in head_leaves:
            if leaf["total"] > 0:
                pct_str = f" ({pct(leaf['total'], total_params)})" if total_params > 0 else ""
                print(
                    f"    {leaf['name']:<60} "
                    f"[{leaf['type']:<22}] "
                    f"{fmt(leaf['total']):>12}p"
                    f"{pct_str}"
                )

    # =========================================================================
    # Parameter groups (as defined in train_ndsm.py: backbone vs head)
    # =========================================================================
    print()
    print(hr("GRAD PARAMETER GROUPS (as in train_ndsm.py differential LR)"))
    bb_grad = sum(p.numel() for n, p in net.named_parameters() if p.requires_grad and "backbone" in n)
    hd_grad = sum(p.numel() for n, p in net.named_parameters() if p.requires_grad and "backbone" not in n)
    print(f"  Backbone group:  {fmt(bb_grad)} params")
    print(f"  Head group:      {fmt(hd_grad)} params")
    print(f"  Ratio (head/bb): {hd_grad/bb_grad:.3f}" if bb_grad > 0 else "  Ratio: N/A")
    print()

    print(hr("DONE"))


if __name__ == "__main__":
    main()
