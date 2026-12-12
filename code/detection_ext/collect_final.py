# -*- coding: utf-8 -*-
"""Collect every number that the final manuscript quotes (model = lite_ir).

Reads only files written by the evaluation scripts and writes
results/final_20261212/paper_numbers.json.
"""
import csv
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "final_20261212", "paper_numbers.json")
sys.path.insert(0, os.path.join(ROOT, "code"))
from metrics_fixed import calculate_fusion_metrics  # noqa: E402

SEEDS = [42, 36, 66]
DS = ["tno", "roadscene_test"]
SEVEN = ["EN", "SD", "SF", "SSIM_VIS", "SSIM_IR", "MI", "SCD"]


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img

THREE = ["AG", "VIF", "QabF"]


def seed_metrics(tag, seed):
    """dataset -> metric -> mean over images, for one run; None if the run is missing."""
    run = os.path.join(RES, "proposed_multiseed", f"seed{seed}_{tag}")
    if not os.path.exists(os.path.join(run, "tno", "metrics.csv")):
        return None
    out = {}
    for ds in DS:
        rows = list(csv.DictReader(open(os.path.join(run, ds, "metrics.csv"), encoding="utf-8")))
        out[ds] = {k: float(np.mean([float(r[k]) for r in rows])) for k in SEVEN if k in rows[0]}
        # SCD is not in metrics.csv; recompute it with the same code as final_significance.py
        fused = os.path.join(run, ds, "fused")
        vals = []
        pairs = {r["pair_id"]: r for r in csv.DictReader(
            open(os.path.join(ROOT, "data", ds + ".csv"), encoding="utf-8"))}
        for r in rows:
            p = os.path.join(fused, r["pair_id"] + ".png")
            if not os.path.exists(p) or r["pair_id"] not in pairs:
                continue
            src = pairs[r["pair_id"]]
            f = gray(cv2.resize(np.asarray(Image.open(p).convert("RGB")), (256, 256)))
            ir = cv2.resize(np.asarray(Image.open(src["ir_path"]).convert("L")), (256, 256))
            vg = gray(cv2.resize(np.asarray(Image.open(src["vis_path"]).convert("RGB")), (256, 256)))
            vals.append(calculate_fusion_metrics(f, vg, ir)["SCD"])
        out[ds]["SCD"] = float(np.mean(vals))
    std = {}
    p = os.path.join(RES, "standard_metrics", "standard_metrics.csv")
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        if r["method"] == f"seed{seed}_{tag}":
            std[r["dataset"]] = {k: float(r[k]) for k in THREE}
    if len(std) < 2:
        return None
    for ds in DS:
        out[ds].update(std[ds])
    return out


def aggregate(tag, seeds=SEEDS):
    runs = [seed_metrics(tag, s) for s in seeds]
    runs = [r for r in runs if r]
    if len(runs) != len(seeds):
        return None
    out = {}
    for ds in DS:
        out[ds] = {}
        for k in SEVEN + THREE:
            v = np.array([r[ds][k] for r in runs])
            out[ds][k] = {"mean": round(float(v.mean()), 4),
                          "std": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None}
    return out


def fmt(m, k, dec=None):
    v = m[k]["mean"]
    s = m[k]["std"]
    d = dec if dec is not None else (4 if k in ("SSIM_VIS", "SSIM_IR", "VIF", "QabF") else 3 if k == "MI" else 2)
    txt = f"{v:.{d}f}"
    if s is not None:
        txt += f"±{s:.{d}f}"
    return txt


def main():
    N = {}
    # ---- final model
    N["ours"] = aggregate("lite_ir")
    N["lite_ir_s42"] = aggregate("lite_ir", [42])     # single-seed reference for the loss-weight study
    best = {}
    for s in SEEDS:
        j = json.load(open(os.path.join(ROOT, "runs", f"seed{s}_lite_ir", "summary.json"), encoding="utf-8"))
        best[s] = {"best_epoch": j["best_epoch"], "elapsed_min": round(j["elapsed_sec"] / 60, 1)}
    N["training"] = best
    # ---- ablation and loss-weight study
    for tag in ("lite", "ab_no_rcm", "ab_no_ltsm", "ab_with_hl", "lw_ir03", "lw_ir12", "lw_bg03", "lw_bg12"):
        a = aggregate(tag, SEEDS if tag.startswith("ab_") or tag == "lite" else [42])
        if a:
            N[tag] = a
    # ---- baselines and rules from the significance table (one pipeline for all)
    sig = list(csv.DictReader(open(os.path.join(RES, "final_20261212", "significance.csv"), encoding="utf-8-sig")))
    N["table1"] = {}
    N["p"] = {}
    for r in sig:
        N["table1"].setdefault(r["baseline"], {}).setdefault(r["dataset"], {})[r["metric"]] = float(r["other_mean"])
        N["p"].setdefault(r["baseline"], {}).setdefault(r["dataset"], {})[r["metric"]] = {
            "p_sign": r["p_sign"], "p_wilcoxon": r["p_wilcoxon"], "ours_mean": float(r["ours_mean"])}
    N["ours_sig"] = {ds: {} for ds in DS}
    for r in sig:
        N["ours_sig"][r["dataset"]][r["metric"]] = float(r["ours_mean"])
    # ---- detection
    det = json.load(open(os.path.join(RES, "detection_msrs", "detection_results_final.json"), encoding="utf-8"))["results"]
    N["detection"] = {k: {"mAP50_95": round(v["mAP50_95"], 4), "mAP50": round(v["mAP50"], 4),
                          "person_AP50": round(v["per_class"]["person"]["AP50"], 4),
                          "car_AP50": round(v["per_class"]["car"]["AP50"], 4)} for k, v in det.items()}
    ours = [det[f"lite_ir_s{s}"] for s in SEEDS]
    N["detection"]["TAMFuse"] = {
        "mAP50_95": round(float(np.mean([v["mAP50_95"] for v in ours])), 4),
        "mAP50_95_std": round(float(np.std([v["mAP50_95"] for v in ours], ddof=1)), 4),
        "mAP50": round(float(np.mean([v["mAP50"] for v in ours])), 4),
        "mAP50_std": round(float(np.std([v["mAP50"] for v in ours], ddof=1)), 4),
        "person_AP50": round(float(np.mean([v["per_class"]["person"]["AP50"] for v in ours])), 4),
        "car_AP50": round(float(np.mean([v["per_class"]["car"]["AP50"] for v in ours])), 4)}
    # ---- efficiency
    eff = os.path.join(RES, "final_20261212", "efficiency_final.json")
    if os.path.exists(eff):
        N["efficiency"] = json.load(open(eff, encoding="utf-8"))
    # ---- supplementary study
    sup = os.path.join(RES, "final_20261212", "supp_study.json")
    if os.path.exists(sup):
        N["supp"] = json.load(open(sup, encoding="utf-8"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(N, open(OUT, "w", encoding="utf-8"), indent=2)
    done = [k for k in ("lite", "ab_no_rcm", "ab_no_ltsm", "ab_with_hl", "lw_ir03", "lw_ir12", "lw_bg03", "lw_bg12")
            if k in N]
    print("[collect] variants ready:", done)
    print("[collect] missing:", [k for k in ("lite", "ab_no_rcm", "ab_no_ltsm", "ab_with_hl", "lw_ir03", "lw_ir12",
                                             "lw_bg03", "lw_bg12") if k not in N])
    print("[collect] training:", best)
    if "efficiency" in N:
        print("[collect] efficiency:", N["efficiency"])


if __name__ == "__main__":
    main()
