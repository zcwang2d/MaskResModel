# -*- coding: utf-8 -*-
"""Generate grayscale MSRS-detection fused images for extra methods.

Same convention as code/gen_msrs_fused.py: full-convolutional inference at the
native 640x480 resolution, luminance output named <stem>.png.

Supported inputs
  --rule closed_form      training-free rule  F = VIS*(1-0.54*IRn) + IR*0.54*IRn
  --rule closed_form_w:X  same rule with infrared weight X
  --tag T --seeds S...    trained runs  runs/seed<S>_<T>/checkpoints/model_best.pth
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = os.path.join(ROOT, "experiments")
sys.path.insert(0, EXP)
from model_v2 import MaskResModelV2  # noqa: E402

MSRS = os.path.join(ROOT, "data", "MSRS", "detection")
OUT_ROOT = os.path.join(ROOT, "results", "detection_msrs", "fused")


def pairs():
    out = []
    for fn in sorted(os.listdir(os.path.join(MSRS, "ir")), key=lambda s: int(os.path.splitext(s)[0])):
        if not fn.lower().endswith((".png", ".jpg")):
            continue
        stem = os.path.splitext(fn)[0]
        vp = next((os.path.join(MSRS, "vi", stem + e) for e in (".png", ".jpg", ".PNG", ".JPG")
                   if os.path.exists(os.path.join(MSRS, "vi", stem + e))), None)
        if vp is not None:
            out.append((stem, os.path.join(MSRS, "ir", fn), vp))
    return out


def closed_form(ir, vis, w):
    irn = (ir - ir.min()) / (ir.max() - ir.min() + 1e-8)
    a = w * irn
    return vis * (1 - a) + ir * a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--name", default="", help="output folder name (single rule run)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    data = pairs()
    jobs = []
    if args.rule:
        if args.rule.startswith("closed_form_w:"):
            w = float(args.rule.split(":")[1])
            jobs.append((args.name or f"ClosedForm_w{w:g}", ("rule", w)))
        else:
            jobs.append((args.name or "ClosedForm", ("rule", 0.54)))
    for s in args.seeds:
        jobs.append((f"{args.tag}_s{s}", ("model", os.path.join(ROOT, "runs", f"seed{s}_{args.tag}"))))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for name, (kind, payload) in jobs:
        out = os.path.join(OUT_ROOT, name)
        os.makedirs(out, exist_ok=True)
        model = None
        if kind == "model":
            with open(os.path.join(payload, "summary.json"), encoding="utf-8") as f:
                cfg = json.load(f)
            model = MaskResModelV2(cfg["ablation"])
            model.load_state_dict(torch.load(os.path.join(payload, "checkpoints", "model_best.pth"),
                                             map_location=device))
            model.to(device).eval()
        with torch.no_grad():
            for stem, ip, vp in data:
                ir = np.asarray(Image.open(ip).convert("L"), dtype=np.float32) / 255.0
                vis = np.asarray(Image.open(vp).convert("RGB"), dtype=np.float32) / 255.0
                if ir.shape != vis.shape[:2]:
                    vis = np.asarray(Image.fromarray((vis * 255).astype(np.uint8)).resize(
                        (ir.shape[1], ir.shape[0]), Image.BILINEAR), dtype=np.float32) / 255.0
                if kind == "rule":
                    f_gray = closed_form(ir, vis.mean(axis=2), payload)
                else:
                    ir_t = torch.from_numpy(ir)[None, None].to(device)
                    vis_t = torch.from_numpy(vis.transpose(2, 0, 1))[None].to(device)
                    f = model(ir_t, vis_t)[0].squeeze(0).permute(1, 2, 0).cpu().numpy()
                    f_gray = f.mean(axis=2)
                Image.fromarray((np.clip(f_gray, 0, 1) * 255).astype(np.uint8), mode="L").save(
                    os.path.join(out, stem + ".png"))
        print(f"[msrs-gen] {name}: {len(data)} images -> {out}", flush=True)


if __name__ == "__main__":
    main()
