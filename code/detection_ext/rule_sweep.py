# -*- coding: utf-8 -*-
"""Training-free rule sweep (optimisation round 20261212).

Rules (per-sample min-max normalisation, grayscale luminance of VIS):
  fixed_w:X    F = VIS*(1 - X*IRn) + IR*(X*IRn)            (X = 0.54 is the manuscript rule)
  dark_w:X     infrared weight X*IRn additionally gated by where the visible
               image is dark:  a = X*IRn*(1 - Vn)

Outputs 256x256 fused images for TNO / RoadScene test with the 10-metric means
(metrics_fixed, same library as Table 1) and 640x480 grayscale MSRS images.
"""
import csv
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from metrics_fixed import calculate_fusion_metrics  # noqa: E402

OUT = os.path.join(ROOT, "results", "rule_sweep")
MSRS = os.path.join(ROOT, "data", "MSRS", "detection")
DATASETS = {"tno": "tno.csv", "roadscene_test": "roadscene_test.csv"}
RULES = {"fixed_w:0.3": ("fixed", 0.3), "fixed_w:0.4": ("fixed", 0.4),
         "fixed_w:0.54": ("fixed", 0.54), "fixed_w:0.7": ("fixed", 0.7),
         "dark_w:0.54": ("dark", 0.54), "dark_w:0.8": ("dark", 0.8),
         "fixed_w:0.85": ("fixed", 0.85), "fixed_w:1.0": ("fixed", 1.0),
         # fixed mix + visible high-pass detail (IR-dominant luminance with VIS texture)
         "lphv_w:0.7_k:1.0": ("lphv", 0.7, 1.0), "lphv_w:0.85_k:1.0": ("lphv", 0.85, 1.0),
         "lphv_w:0.85_k:1.5": ("lphv", 0.85, 1.5),
         "max": ("max", 0.0)}
KEYS = ["EN", "SD", "SF", "AG", "SSIM_VIS", "SSIM_IR", "MI", "VIF", "QabF", "SCD"]


def norm(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def fuse(irg, vis, spec):
    kind, x = spec[0], spec[1]
    if kind == "max":
        return np.maximum(vis, irg[..., None])
    a = x * norm(irg)
    if kind == "dark":
        a = a * (1.0 - norm(vis.mean(axis=2)))
    a3 = a[..., None]
    f = vis * (1 - a3) + irg[..., None] * a3
    if kind == "lphv":
        k = spec[2]
        low = cv2.GaussianBlur(vis, (0, 0), 2.0)
        f = f + k * (vis - low)
    return f


def main():
    only = set(sys.argv[1:])
    summary = {}
    spath = os.path.join(OUT, "rule_sweep_summary.json")
    if os.path.exists(spath):
        summary = json.load(open(spath, encoding="utf-8"))
    for name, spec in RULES.items():
        if only and name not in only:
            continue
        summary[name] = {}
        folder = name.replace(":", "_")
        for ds, csv_name in DATASETS.items():
            fused_dir = os.path.join(OUT, folder, ds, "fused")
            os.makedirs(fused_dir, exist_ok=True)
            per = []
            for row in csv.DictReader(open(os.path.join(ROOT, "data", csv_name), encoding="utf-8")):
                ir = cv2.resize(np.asarray(Image.open(row["ir_path"]).convert("L")), (256, 256))
                vis = cv2.resize(np.asarray(Image.open(row["vis_path"]).convert("RGB")), (256, 256))
                f = np.clip(fuse(ir.astype(np.float32), vis.astype(np.float32), spec),
                            0, 255).astype(np.uint8)
                Image.fromarray(f).save(os.path.join(fused_dir, row["pair_id"] + ".png"))
                per.append(calculate_fusion_metrics(f, vis, ir))
            summary[name][ds] = {k: round(float(np.mean([p[k] for p in per])), 4) for k in KEYS}
        msrs_dir = os.path.join(OUT, folder, "msrs")
        os.makedirs(msrs_dir, exist_ok=True)
        for fn in os.listdir(os.path.join(MSRS, "ir")):
            if not fn.lower().endswith((".png", ".jpg")):
                continue
            stem = os.path.splitext(fn)[0]
            vp = next((os.path.join(MSRS, "vi", stem + e) for e in (".png", ".jpg")
                       if os.path.exists(os.path.join(MSRS, "vi", stem + e))), None)
            if vp is None:
                continue
            ir = np.asarray(Image.open(os.path.join(MSRS, "ir", fn)).convert("L"), dtype=np.float32)
            vis = np.asarray(Image.open(vp).convert("RGB"), dtype=np.float32)
            f = fuse(ir, vis, spec).mean(axis=2)
            Image.fromarray((np.clip(f, 0, 255)).astype(np.uint8), mode="L").save(
                os.path.join(msrs_dir, stem + ".png"))
        print("[sweep]", name, {ds: {k: v for k, v in summary[name][ds].items()
                                     if k in ("SSIM_VIS", "SSIM_IR", "MI", "SD")}
                                for ds in DATASETS}, flush=True)
    json.dump(summary, open(os.path.join(OUT, "rule_sweep_summary.json"), "w", encoding="utf-8"),
              indent=2)
    print("[sweep] written ->", os.path.join(OUT, "rule_sweep_summary.json"))


if __name__ == "__main__":
    main()
