# -*- coding: utf-8 -*-
"""Paired significance tests for Table 1 (20261212).

For every baseline and both test sets the script loads the fused images of
the baseline and of the three final-model seeds (seed42/36/66 lite_ir),
computes the ten indices per image with code/metrics_fixed.py (seven
indices) and fusion-metrics 1.4.2 (AG, VIF, Q^AB/F), and compares the mean
over seeds against the baseline with a paired Wilcoxon signed-rank test and
an exact sign test.

The training-free rule is compared the same way; its fused images are those
of results/rule_sweep/closed_form_w0_54.

Output: results/final_20261212/significance.csv (Table 1 of the manuscript).
"""
import csv
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image
import fusion_metrics as fm
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
SCRIPTS = os.path.join(ROOT, "code")
sys.path.insert(0, SCRIPTS)
from metrics_fixed import calculate_fusion_metrics  # noqa: E402

DATASETS = {"tno": "tno.csv", "roadscene_test": "roadscene_test.csv"}
BASELINES = ["DWT", "GTF", "DenseFuse", "RFN_Nest", "FusionGAN", "TarDAL", "SeAFusion", "CDDFuse"]
SEEDS = [42, 36, 66]
TAG = "lite_ir"
METRICS = ["EN", "SD", "SF", "AG", "SSIM_VIS", "SSIM_IR", "MI", "VIF", "QabF", "SCD"]
SIZE = (256, 256)
OUT = os.path.join(RES, "final_20261212", "significance.csv")
OTHERS = {b: os.path.join(ROOT, "baselines", b, "{ds}", "fused") for b in BASELINES}
OTHERS["Closed form"] = os.path.join(ROOT, "results", "closed_form", "{ds}", "fused")


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img


def load(path):
    im = Image.open(path)
    a = np.asarray(im)
    return gray(cv2.resize(a, SIZE))


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pairs = {}
    for ds, csv_name in DATASETS.items():
        rows = list(csv.DictReader(open(os.path.join(ROOT, "data", csv_name), encoding="utf-8")))
        pairs[ds] = {r["pair_id"]: r for r in rows}

    def per_image(fused_dir, ds):
        out = {}
        for pid, r in pairs[ds].items():
            p = os.path.join(fused_dir, pid + ".png")
            if not os.path.exists(p):
                continue
            f = load(p)
            ir = cv2.resize(np.asarray(Image.open(r["ir_path"]).convert("L")), SIZE)
            vg = gray(cv2.resize(np.asarray(Image.open(r["vis_path"]).convert("RGB")), SIZE))
            m = calculate_fusion_metrics(f, vg, ir)
            m.update({"AG": fm.AG_VIFB(f), "VIF": fm.VIF_Sheikh(ir, vg, f), "QabF": fm.Q_ABF(ir, vg, f)})
            out[pid] = m
        return out

    rows_out = []
    done = set()
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT, encoding="utf-8-sig")):
            done.add((r["baseline"], r["dataset"], r["metric"]))
    ours = {}
    for s in SEEDS:
        d = os.path.join(RES, "proposed_multiseed", f"seed{s}_{TAG}", "{ds}", "fused")
        ours[s] = {ds: per_image(os.path.join(ROOT, d.replace("{ds}", ds)), ds) for ds in DATASETS}
    with open(OUT, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["baseline", "dataset", "metric", "n", "ours_mean",
                                           "other_mean", "wins", "losses", "ties",
                                           "p_sign", "p_wilcoxon"])
        if not done:
            w.writeheader()
        for name, pattern in OTHERS.items():
            for ds in DATASETS:
                o = per_image(os.path.join(ROOT, pattern.replace("{ds}", ds)), ds)
                ids = sorted(set(o) & set(ours[SEEDS[0]][ds]))
                if not ids:
                    print("skip", name, ds)
                    continue
                for k in METRICS:
                    if (name, ds, k) in done:
                        continue
                    a = np.array([[float(ours[s][ds][i][k]) for i in ids] for s in SEEDS])   # seeds x images
                    b = np.array([float(o[i][k]) for i in ids])
                    am = a.mean(axis=0)                                                    # per-image mean over seeds
                    diff = am - b
                    wins, losses = int((diff > 1e-8).sum()), int((diff < -1e-8).sum())
                    try:
                        pw = float(stats.wilcoxon(am, b, zero_method="wilcox").pvalue)
                    except Exception:
                        pw = 1.0
                    n = wins + losses
                    ps = min(1.0, 2 * stats.binom.cdf(min(wins, losses), n, 0.5)) if n else 1.0
                    w.writerow({"baseline": name, "dataset": ds, "metric": k, "n": len(ids),
                                "ours_mean": round(float(a.mean()), 4), "other_mean": round(float(b.mean()), 4),
                                "wins": wins, "losses": losses, "ties": len(ids) - n,
                                "p_sign": f"{ps:.3g}", "p_wilcoxon": f"{pw:.3g}"})
                fh.flush()
                print(name, ds, "done", flush=True)
    print("[sig] written ->", OUT)


if __name__ == "__main__":
    main()
