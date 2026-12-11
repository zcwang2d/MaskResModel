# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""
Generate MSRS-detection fused images with trained MaskResModel (full model).

Full-convolutional inference at native 640x480 resolution (no pooling in the
network, so arbitrary input sizes are supported). The trained checkpoints were
produced at 256x256 but the architecture is scale-agnostic; running at native
resolution avoids downsampling-induced loss of small pedestrians/cars, which
matters for the downstream detection evaluation against MSRS official boxes.

Outputs grayscale fused PNGs named <stem>.png into --out, matched by stem to
MSRS detection ir/vi/labels so evaluate_detection.py can consume them.
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import MaskResModel


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--ir-dir", required=True)
    ap.add_argument("--vis-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model = MaskResModel("full")
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    print(f"[msrs] model=full device={device} ckpt={args.checkpoint}")

    names = sorted(f for f in os.listdir(args.ir_dir) if f.lower().endswith((".png", ".jpg")))
    print(f"[msrs] {len(names)} pairs")
    done = 0
    with torch.no_grad():
        for fn in names:
            stem = os.path.splitext(fn)[0]
            ip = os.path.join(args.ir_dir, fn)
            vp_candidates = [os.path.join(args.vis_dir, stem + e) for e in (".png", ".jpg", ".PNG", ".JPG")]
            vp = next((p for p in vp_candidates if os.path.exists(p)), None)
            if vp is None:
                print(f"[msrs] skip {stem}: no visible mate")
                continue

            ir = load_gray(ip)
            vis = load_rgb(vp)
            if ir.shape != vis.shape[:2]:
                vis = np.asarray(Image.fromarray((vis * 255).astype(np.uint8)).resize(
                    (ir.shape[1], ir.shape[0]), Image.BILINEAR), dtype=np.float32) / 255.0

            ir_t = torch.from_numpy(ir).unsqueeze(0).unsqueeze(0).to(device)
            vis_t = torch.from_numpy(vis.transpose(2, 0, 1)).unsqueeze(0).to(device)
            fused, _, _ = model(ir_t, vis_t)
            f_np = fused.squeeze(0).permute(1, 2, 0).cpu().numpy()
            if f_np.shape[2] == 3:
                f_gray = f_np.mean(axis=2)
            else:
                f_gray = f_np[:, :, 0]
            f_u8 = (np.clip(f_gray, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(f_u8, mode="L").save(os.path.join(args.out, stem + ".png"))
            done += 1
            if done % 20 == 0:
                print(f"[msrs] {done}/{len(names)}")
    print(f"[msrs] DONE -> {args.out} ({done} images)")


if __name__ == "__main__":
    main()
