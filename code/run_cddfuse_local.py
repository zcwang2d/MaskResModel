# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""
Run CDDFuse (official pretrained ep119) on the SIVP manuscript's own test
manifests (tno.csv / roadscene_test.csv), identical 256x256 preprocessing,
then score with the SAME 10-metric library used by Table 1 (metrics_fixed.py).

Outputs fused/*.png + summary.json (metrics_mean over METRIC_KEYS) so CDDFuse
is directly comparable with the Ours row.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SCRIPTS = os.path.join(ROOT, "revised_20261120", "scripts")
sys.path.insert(0, SCRIPTS)
from metrics_fixed import calculate_fusion_metrics  # noqa: E402

CDDF = _os.environ.get("TAMFUSE_EXTERNAL_ROOT", str(_REPO_ROOT / "external_detection")) + "/CDDFuse"
sys.path.insert(0, CDDF)
from net import Restormer_Encoder, Restormer_Decoder, BaseFeatureExtraction, DetailFeatureExtraction  # noqa: E402

METRIC_KEYS = ["EN", "SD", "SF", "AG", "SSIM_VIS", "SSIM_IR", "MI", "VIF", "QabF", "SCD"]
SIZE = (256, 256)


def load_gray(path):
    return np.asarray(Image.open(path).convert("L").resize(SIZE, Image.BILINEAR), dtype=np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(CDDF, "models/CDDFuseFULL_11-02-04-39_ep119.pth"))
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    fused_dir = os.path.join(args.out, "fused")
    os.makedirs(fused_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    Encoder = nn.DataParallel(Restormer_Encoder()).to(device)
    Decoder = nn.DataParallel(Restormer_Decoder()).to(device)
    Base = nn.DataParallel(BaseFeatureExtraction(dim=64, num_heads=8)).to(device)
    Detail = nn.DataParallel(DetailFeatureExtraction(num_layers=1)).to(device)
    ck = torch.load(args.ckpt, map_location=device)
    Encoder.load_state_dict(ck["CDDF_Encoder"])
    Decoder.load_state_dict(ck["CDDF_Decoder"])
    Base.load_state_dict(ck["BaseFuseLayer"])
    Detail.load_state_dict(ck["DetailFeatureLayer"] if "DetailFeatureLayer" in ck else ck["DetailFuseLayer"])
    for m in (Encoder, Decoder, Base, Detail):
        m.eval()
    print(f"[cddfuse] loaded {os.path.basename(args.ckpt)} on {device}", flush=True)

    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    per = []
    with torch.no_grad():
        for i, r in enumerate(rows):
            ir = load_gray(r["ir_path"])
            vis = load_gray(r["vis_path"])
            ir_t = torch.FloatTensor(ir[np.newaxis, np.newaxis, ...]).to(device)
            vis_t = torch.FloatTensor(vis[np.newaxis, np.newaxis, ...]).to(device)
            fv_b, fv_d, _ = Encoder(vis_t)
            fi_b, fi_d, _ = Encoder(ir_t)
            fb = Base(fi_b + fv_b)
            fd = Detail(fv_d + fi_d)
            fuse, _ = Decoder(vis_t, fb, fd)
            fuse = (fuse - fuse.min()) / (fuse.max() - fuse.min()).clamp_min(1e-8)
            fi_u8 = np.squeeze((fuse * 255).cpu().numpy()).clip(0, 255).astype(np.uint8)
            Image.fromarray(fi_u8, mode="L").save(os.path.join(fused_dir, r["pair_id"] + ".png"))

            vis_u8 = (vis * 255).astype(np.uint8)
            ir_u8 = (ir * 255).astype(np.uint8)
            per.append(calculate_fusion_metrics(fi_u8, vis_u8, ir_u8))
            if i % 20 == 0:
                print(f"[cddfuse] {i}/{len(rows)} {r['pair_id']}", flush=True)

    means = {}
    for k in METRIC_KEYS:
        vals = [p[k] for p in per if p.get(k) is not None]
        means[k] = round(float(np.mean(vals)), 4) if vals else None
    summary = {"method": "CDDFuse", "manifest": args.manifest,
               "ckpt": os.path.basename(args.ckpt), "n_pairs": len(per),
               "metrics_mean": means}
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per[0].keys()))
        w.writeheader(); w.writerows(per)
    print(f"[cddfuse] DONE -> {args.out}")
    print(f"[cddfuse] means: {means}")


if __name__ == "__main__":
    main()
