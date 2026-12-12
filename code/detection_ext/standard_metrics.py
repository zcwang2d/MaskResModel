# -*- coding: utf-8 -*-
"""Recompute AG, VIF and Q^AB/F with their reference definitions (20261212).

The three indices of Table 1 were computed with non-standard code (AG from an
OpenCV Sobel call with a much larger gain, VIF a custom approximation clipped
to 1, Q^AB/F a simplified edge ratio). This script recomputes them with the
reference implementations of the ``fusion-metrics`` package (1.4.2, ported
line by line from the MATLAB originals):

  AG   = mean of sqrt((dx^2 + dy^2) / 2), central differences (VIFB definition)
  VIF  = VIF(A,F) + VIF(B,F), pixel-domain multi-scale VIF of Sheikh & Bovik
  Q^AB/F = edge transfer index of Xydeas & Petrovic

Every image is reduced to grayscale with the RGB->gray weights used for the
other metrics (cv2 RGB2GRAY), resized to 256x256 as in Table 1.

Output: results/standard_metrics/standard_metrics.csv (one row per method,
dataset and, for trained models, seed) and standard_metrics_mean.csv
(mean +/- std over seeds).
"""
import csv
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image
import fusion_metrics as fm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "standard_metrics")
DATASETS = {"tno": "tno.csv", "roadscene_test": "roadscene_test.csv"}
BASELINES = ["DWT", "GTF", "DenseFuse", "RFN_Nest", "FusionGAN", "TarDAL", "SeAFusion", "CDDFuse"]
TAGS = ["full", "no_highlight", "lite_ir", "lite_irgrad", "dual_ir", "dual_irgrad",
        "lite", "ab_with_hl", "ab_no_rcm", "ab_no_ltsm", "lw_ir03", "lw_ir12", "lw_bg03", "lw_bg12"]
SEEDS = [42, 36, 66]
RULES = {"closed_form_w0.54": r"results\closed_form\{ds}\fused",
         "rule_max": r"results\rule_sweep\max\{ds}\fused",
         "rule_w0.70": r"results\rule_sweep\fixed_w_0.7\{ds}\fused",
         "rule_w1.00": r"results\rule_sweep\fixed_w_1.0\{ds}\fused"}
SIZE = (256, 256)


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img


def evaluate(fused_dir, rows):
    per = []
    for r in rows:
        p = os.path.join(fused_dir, r["pair_id"] + ".png")
        if not os.path.exists(p):
            continue
        f = gray(cv2.resize(np.asarray(Image.open(p).convert("RGB")), SIZE))
        ir = cv2.resize(np.asarray(Image.open(r["ir_path"]).convert("L")), SIZE)
        vg = gray(cv2.resize(np.asarray(Image.open(r["vis_path"]).convert("RGB")), SIZE))
        per.append({"AG": fm.AG_VIFB(f), "VIF": fm.VIF_Sheikh(ir, vg, f),
                    "QabF": fm.Q_ABF(ir, vg, f), "Q_VIFF": fm.Q_VIFF(ir, vg, f)})
    if not per:
        return None, 0
    return {k: float(np.mean([x[k] for x in per])) for k in per[0]}, len(per)


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(b, os.path.join(ROOT, "baselines", b, "{ds}", "fused")) for b in BASELINES]
    jobs += [(f"seed{s}_{t}", os.path.join(ROOT, "results", "proposed_multiseed", f"seed{s}_{t}", "{ds}", "fused"))
             for t in TAGS for s in SEEDS]
    jobs += list(RULES.items())
    out_path = os.path.join(OUT, "standard_metrics.csv")
    done = set()
    if os.path.exists(out_path):
        for r in csv.DictReader(open(out_path, encoding="utf-8-sig")):
            done.add((r["method"], r["dataset"]))
    t0 = time.time()
    with open(out_path, "a", newline="", encoding="utf-8-sig") as s:
        w = csv.DictWriter(s, fieldnames=["method", "dataset", "n", "AG", "VIF", "QabF", "Q_VIFF"])
        if not done:
            w.writeheader()
        for name, pattern in jobs:
            for ds, csv_name in DATASETS.items():
                if (name, ds) in done:
                    continue
                rows = list(csv.DictReader(open(os.path.join(ROOT, "data", csv_name), encoding="utf-8")))
                res, n = evaluate(os.path.join(ROOT, pattern.replace("{ds}", ds)), rows)
                if res is None:
                    print(f"[std] skip {name} {ds} (no images)", flush=True)
                    continue
                w.writerow({"method": name, "dataset": ds, "n": n, **{k: round(v, 4) for k, v in res.items()}})
                s.flush()
                print(f"[std] {name:<20} {ds:<14} n={n} AG {res['AG']:.3f} VIF {res['VIF']:.4f} "
                      f"QabF {res['QabF']:.4f} ({time.time() - t0:.0f}s)", flush=True)

    # mean +/- std over seeds
    data = list(csv.DictReader(open(out_path, encoding="utf-8-sig")))
    agg = {}
    for r in data:
        key = r["method"].split("_s", 1)[0] if r["method"].startswith("seed") else r["method"]
        agg.setdefault((key, r["dataset"]), []).append(r)
    with open(os.path.join(OUT, "standard_metrics_mean.csv"), "w", newline="", encoding="utf-8-sig") as s:
        w = csv.writer(s)
        w.writerow(["method", "dataset", "n_seeds", "AG", "AG_std", "VIF", "VIF_std", "QabF", "QabF_std", "Q_VIFF"])
        for (key, ds), rs in sorted(agg.items()):
            col = lambda k: np.array([float(x[k]) for x in rs])
            sd = lambda k: f"{col(k).std(ddof=1):.4f}" if len(rs) > 1 else ""
            w.writerow([key, ds, len(rs), f"{col('AG').mean():.4f}", sd("AG"),
                        f"{col('VIF').mean():.4f}", sd("VIF"),
                        f"{col('QabF').mean():.4f}", sd("QabF"), f"{col('Q_VIFF').mean():.4f}"])
    print("[std] written ->", OUT)


if __name__ == "__main__":
    main()
