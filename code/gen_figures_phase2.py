# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""
gen_figures_phase2.py — build all paper figures from real experiment outputs.

Figures written into ../figures/:
  fig_qual_tno.png    qualitative comparison, 3 TNO scenes x 8 rows
  fig_qual_road.png   qualitative comparison, 3 RoadScene scenes x 8 rows
  fig_mask_res.png    mask / residual visualization (1 TNO + 1 Road scene)
  fig_ablation.png    ablation visual comparison (2 scenes x 7 rows)
  fig_loss.png        training loss curves (5 variants, log scale)
  fig_efficiency.png  params / FLOPs / CPU-time bar charts
"""
import csv
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = str(_REPO_ROOT)
BASELINES = os.path.join(ROOT, "baselines")
PROPOSED = os.path.join(ROOT, "results", "proposed")
DATA = os.path.join(ROOT, "data")
RUNS = os.path.join(ROOT, "runs")
METRICS = os.path.join(ROOT, "metrics")
FIG = os.path.join(ROOT, "figures")
ROAD_IR = _os.environ.get("ROADSCENE_ROOT", str(_REPO_ROOT / "datasets" / "RoadScene-master"))
ROAD_VIS = _os.environ.get("ROADSCENE_ROOT", str(_REPO_ROOT / "datasets" / "RoadScene-master"))

BASELINE_METHODS = ["DWT", "GTF", "DenseFuse", "RFN_Nest", "FusionGAN", "TarDAL"]
VARIANTS = ["full", "no_afhs", "no_rcm", "no_ltsm", "no_multi"]
DISPLAY = {"DWT": "DWT", "GTF": "GTF", "DenseFuse": "DenseFuse",
           "RFN_Nest": "RFN-Nest", "FusionGAN": "FusionGAN", "TarDAL": "TarDAL",
           "full": "Ours"}

TNO_SCENES = ["tno_2_men_in_front_of_house", "tno_sandpath", "tno_Marne_11"]
ROAD_SCENES = ["FLIR_05893", "FLIR_04726", "FLIR_04702"]

TNO_SHORT = {"tno_2_men_in_front_of_house": "Scene 1",
             "tno_sandpath": "Scene 2",
             "tno_Marne_11": "Scene 3"}


def short_name(sid):
    return TNO_SHORT.get(sid, sid.split("_", 1)[1] if sid.startswith("tno_") else sid)


def imread_any(path, gray=False):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    img = np.asarray(Image.open(path))
    if gray and img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img


def show(ax, img):
    if img.ndim == 2:
        ax.imshow(img, cmap="gray")
    else:
        ax.imshow(img)


CANVAS = 384


def to_canvas(img, size=CANVAS, pad=0.0):
    """Resize to fit *size* keeping the aspect ratio, then letterbox to a
    size x size canvas so every sub-figure occupies the same display area
    without distortion."""
    h, w = img.shape[:2]
    scale = min(size / float(w), size / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    if img.ndim == 2:
        r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        c = np.full((size, size), pad, dtype=r.dtype)
        y0, x0 = (size - nh) // 2, (size - nw) // 2
        c[y0:y0 + nh, x0:x0 + nw] = r
        return c
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    c = np.full((size, size, img.shape[2]), pad, dtype=r.dtype)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    c[y0:y0 + nh, x0:x0 + nw] = r
    return c


def safe_pick(scenes, available):
    picked = [s for s in scenes if s in available]
    if len(picked) < 3:
        for s in available:
            if s not in picked:
                picked.append(s)
            if len(picked) == 3:
                break
    return picked[:3]


def fused_files(folder):
    return {os.path.splitext(f)[0]: os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.endswith(".png") and not f.endswith("_mask.png") and not f.endswith("_res.png")}


def build_qualitative(dataset, scenes, out_name):
    rows = ["IR", "VIS"] + [DISPLAY[m] for m in BASELINE_METHODS] + ["Ours"]
    n_scenes = len(scenes)
    fig, axes = plt.subplots(n_scenes, len(rows), figsize=(2.0 * len(rows), 1.55 * n_scenes))
    axes = np.array(axes).reshape(n_scenes, len(rows))
    for r, sid in enumerate(scenes):
        for c, label in enumerate(rows):
            ax = axes[r][c]
            if label == "IR":
                p = os.path.join(DATA, "tno_png", f"{sid}_ir.png") if dataset == "tno" \
                    else os.path.join(ROAD_IR, f"{sid}.png")
                img = to_canvas(imread_any(p, gray=True))
                ax.imshow(img, cmap="gray")
            elif label == "VIS":
                p = os.path.join(DATA, "tno_png", f"{sid}_vis.png") if dataset == "tno" \
                    else os.path.join(ROAD_VIS, f"{sid}.jpg")
                show(ax, to_canvas(imread_any(p)))
            elif label == "Ours":
                p = os.path.join(PROPOSED, "full", dataset, "fused", f"{sid}.png")
                show(ax, to_canvas(imread_any(p)))
            else:
                m = [k for k, v in DISPLAY.items() if v == label][0]
                p = os.path.join(BASELINES, m, dataset, "fused", f"{sid}.png")
                show(ax, to_canvas(imread_any(p)))
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(short_name(sid), fontsize=13)
            if r == 0:
                ax.set_title(label, fontsize=12.5)
    plt.tight_layout()
    out = os.path.join(FIG, out_name)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig] wrote {out}")


def build_mask_res(dataset, scenes, out_name):
    labels = ["IR", "VIS", "Mask", "Residual", "Fused"]
    n_scenes = len(scenes)
    fig, axes = plt.subplots(n_scenes, len(labels), figsize=(2.1 * len(labels), 2.6 * n_scenes))
    axes = np.array(axes).reshape(n_scenes, len(labels))
    for r, sid in enumerate(scenes):
        for c, label in enumerate(labels):
            ax = axes[r][c]
            if label == "IR":
                p = os.path.join(DATA, "tno_png", f"{sid}_ir.png") if dataset == "tno" \
                    else os.path.join(ROAD_IR, f"{sid}.png")
                ax.imshow(to_canvas(imread_any(p, gray=True)), cmap="gray")
            elif label == "VIS":
                p = os.path.join(DATA, "tno_png", f"{sid}_vis.png") if dataset == "tno" \
                    else os.path.join(ROAD_VIS, f"{sid}.jpg")
                show(ax, to_canvas(imread_any(p)))
            elif label == "Mask":
                p = os.path.join(PROPOSED, "full", dataset, "fused", f"{sid}_mask.png")
                show(ax, to_canvas(imread_any(p)))
            elif label == "Residual":
                p = os.path.join(PROPOSED, "full", dataset, "fused", f"{sid}_res.png")
                show(ax, to_canvas(imread_any(p)))
            else:
                p = os.path.join(PROPOSED, "full", dataset, "fused", f"{sid}.png")
                show(ax, to_canvas(imread_any(p)))
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(short_name(sid), fontsize=13)
            if r == 0:
                ax.set_title(label, fontsize=12.5)
    plt.tight_layout()
    out = os.path.join(FIG, out_name)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig] wrote {out}")


def build_ablation(dataset, scenes, out_name):
    rows = ["IR", "VIS", "no multi-loss", "no RCEM", "no LTSM", "no AFHS", "Ours (full)"]
    var_map = {"no multi-loss": "no_multi", "no RCEM": "no_rcm",
               "no LTSM": "no_ltsm", "no AFHS": "no_afhs"}
    n_scenes = len(scenes)
    fig, axes = plt.subplots(len(rows), n_scenes, figsize=(2.1 * n_scenes, 1.7 * len(rows)))
    axes = np.array(axes).reshape(len(rows), n_scenes)
    for r, label in enumerate(rows):
        for c, sid in enumerate(scenes):
            ax = axes[r][c]
            if label == "IR":
                p = os.path.join(DATA, "tno_png", f"{sid}_ir.png") if dataset == "tno" \
                    else os.path.join(ROAD_IR, f"{sid}.png")
                ax.imshow(to_canvas(imread_any(p, gray=True)), cmap="gray")
            elif label == "VIS":
                p = os.path.join(DATA, "tno_png", f"{sid}_vis.png") if dataset == "tno" \
                    else os.path.join(ROAD_VIS, f"{sid}.jpg")
                show(ax, to_canvas(imread_any(p)))
            elif label == "Ours (full)":
                p = os.path.join(PROPOSED, "full", dataset, "fused", f"{sid}.png")
                show(ax, to_canvas(imread_any(p)))
            else:
                p = os.path.join(PROPOSED, var_map[label], dataset, "fused", f"{sid}.png")
                show(ax, to_canvas(imread_any(p)))
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label, fontsize=13)
            if r == 0:
                ax.set_title(short_name(sid), fontsize=12.5)
    plt.tight_layout()
    out = os.path.join(FIG, out_name)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig] wrote {out}")


def build_loss_curves(out_name):
    plt.figure(figsize=(6.5, 4.2))
    for v in VARIANTS:
        log = os.path.join(RUNS, v, "train_log.jsonl")
        if not os.path.exists(log):
            continue
        ep, loss = [], []
        with open(log, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                ep.append(d["epoch"]); loss.append(d["loss"])
        plt.plot(ep, loss, label=DISPLAY.get(v, v), lw=1.6)
    plt.yscale("log")
    plt.xlabel("Epoch", fontsize=13)
    plt.ylabel("Total loss (log)", fontsize=13)
    plt.legend(fontsize=11.5, loc="center left", bbox_to_anchor=(1.01, 0.5), framealpha=0.95)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(FIG, out_name)
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[fig] wrote {out}")


def load_eff():
    eff = {}
    bpath = os.path.join(METRICS, "efficiency_baselines.csv")
    if os.path.exists(bpath):
        for row in csv.DictReader(open(bpath, encoding="utf-8")):
            eff[row["method"]] = row
    ppath = os.path.join(METRICS, "efficiency_proposed.csv")
    if os.path.exists(ppath):
        for row in csv.DictReader(open(ppath, encoding="utf-8")):
            eff[row["method"]] = row
    return eff


def build_efficiency(out_name):
    eff = load_eff()
    # baseline timing (TNO side) from baselines_summary
    with open(os.path.join(METRICS, "baselines_summary.json"), encoding="utf-8") as f:
        bs = json.load(f)["methods"]
    names = ["DWT", "GTF", "DenseFuse", "RFN_Nest", "FusionGAN", "TarDAL", "Ours"]
    # real-image CPU timing (TNO) for Ours from eval summary
    with open(os.path.join(PROPOSED, "full", "tno", "summary.json"), encoding="utf-8") as f:
        ours_eval = json.load(f)
    ours_time_ms = ours_eval["inference_ms_mean"]
    params, flops, times = [], [], []
    for n in names:
        if n == "Ours":
            r = eff.get("Ours-full", {})
            params.append(float(r.get("params_M", 0) or 0))
            flops.append(float(r.get("flops_G", 0) or 0))
            times.append(ours_time_ms)
        else:
            r = eff.get(n, {})
            params.append(float(r.get("params_M", 0) or 0))
            fl = r.get("flops_G")
            try:
                flops.append(float(fl) if fl not in (None, "", "null", "n/a") else 0.0)
            except (TypeError, ValueError):
                flops.append(0.0)
            t = bs.get(n, {}).get("time_ms", {}).get("tno", {})
            times.append(t.get("mean", 0.0))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    disp = [DISPLAY.get(n, n) for n in names]
    for ax, data, title, unit in zip(axes, [params, flops, times],
                                     ["Parameters (M)", "FLOPs (G)", "CPU time (ms)"],
                                     ["M", "G", "ms"]):
        colors = ["#7f8c8d"] * (len(names) - 1) + ["#c0392b"]
        bars = ax.bar(range(len(names)), data, color=colors)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(disp, fontsize=11, rotation=25, ha="right")
        ax.set_title(title, fontsize=13.5)
        ax.grid(alpha=0.3, axis="y")
        ax.set_ylim(0, max(data) * 1.15)
        for b, v in zip(bars, data):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}" if v >= 1 else f"{v:.3f}",
                        ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    out = os.path.join(FIG, out_name)
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[fig] wrote {out}")




def build_scatter(out_name):
    """Complexity-latency-quality trade-off: params (M) vs CPU time (ms), bubble = TNO MI.
    Premium 'Pareto' style figure."""
    eff = load_eff()
    with open(os.path.join(METRICS, "baselines_summary.json"), encoding="utf-8") as f:
        bs = json.load(f)["methods"]
    with open(os.path.join(PROPOSED, "full", "tno", "summary.json"), encoding="utf-8") as f:
        ours_eval = json.load(f)
    # TNO MI per method
    mi = {}
    with open(os.path.join(METRICS, "all_metrics_tno.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mi[row["method"]] = float(row["MI"])

    names = ["DWT", "GTF", "DenseFuse", "RFN_Nest", "FusionGAN", "TarDAL", "Ours"]
    pts = []
    for n in names:
        if n == "Ours":
            r = eff.get("Ours-full", {})
            params = float(r.get("params_M", 0) or 0)
            t = ours_eval["inference_ms_mean"]
        else:
            r = eff.get(n, {})
            params = float(r.get("params_M", 0) or 0)
            t = bs.get(n, {}).get("time_ms", {}).get("tno", {}).get("mean", 0.0)
        pts.append((n, params, t, mi.get("Ours-full" if n == "Ours" else n, 0.0)))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    colors = {n: "#7f8c8d" for n in names}
    colors["Ours"] = "#c0392b"
    sizes = {n: 90.0 for n in names}
    sizes["Ours"] = 220.0

    # (a) params vs latency
    ax = axes[0]
    for n, pa, t, m in pts:
        ax.scatter(pa, t, s=sizes[n] + 4 * m * 40, color=colors[n],
                   alpha=0.85, edgecolor="black", linewidth=1.0, zorder=3)
        off = (0.08, 0.06)
        ax.annotate(n, (pa, t), textcoords="offset points", xytext=(7, 6),
                    fontsize=11, color="black")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Parameters (M, log)", fontsize=12.5)
    ax.set_ylabel("CPU time per 256x256 pair (ms, log)", fontsize=12.5)
    ax.set_title("(a) Complexity vs. latency", fontsize=13)
    ax.grid(alpha=0.35, ls="--", lw=0.6)
    ax.set_xlim(0.04, 60); ax.set_ylim(80, 3000)
    ax.axvspan(0.04, 0.6, color="#c0392b", alpha=0.06)
    ax.text(0.05, 900, "lightweight", fontsize=10.5, color="#8b1a1a", style="italic")

    # (b) params vs MI
    ax = axes[1]
    for n, pa, t, m in pts:
        ax.scatter(pa, m, s=sizes[n], color=colors[n],
                   alpha=0.85, edgecolor="black", linewidth=1.0, zorder=3)
        ax.annotate(n, (pa, m), textcoords="offset points", xytext=(7, 6),
                    fontsize=11, color="black")
    ax.set_xscale("log")
    ax.set_xlabel("Parameters (M, log)", fontsize=12.5)
    ax.set_ylabel("Mutual information (TNO)", fontsize=12.5)
    ax.set_title("(b) Complexity vs. information", fontsize=13)
    ax.grid(alpha=0.35, ls="--", lw=0.6)
    ax.set_xlim(0.04, 60); ax.set_ylim(2.0, 3.6)
    ax.axvspan(0.04, 0.6, color="#c0392b", alpha=0.06)
    ax.text(0.05, 2.1, "lightweight", fontsize=10.5, color="#8b1a1a", style="italic")

    plt.tight_layout()
    out = os.path.join(FIG, out_name)
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"[fig] wrote {out} (scatter)")


def main():
    os.makedirs(FIG, exist_ok=True)

    # qualitative comparisons
    build_qualitative("tno", safe_pick(TNO_SCENES, fused_files(os.path.join(PROPOSED, "full", "tno", "fused"))), "fig_qual_tno.png")
    build_qualitative("roadscene_test", safe_pick(ROAD_SCENES, fused_files(os.path.join(PROPOSED, "full", "roadscene_test", "fused"))), "fig_qual_road.png")

    # mask / residual
    build_mask_res("tno", safe_pick(TNO_SCENES[:2], fused_files(os.path.join(PROPOSED, "full", "tno", "fused")))[:2], "fig_mask_res.png")

    # ablation visual
    build_ablation("tno", safe_pick(TNO_SCENES[:3], fused_files(os.path.join(PROPOSED, "full", "tno", "fused")))[:3], "fig_ablation_tno.png")
    build_ablation("roadscene_test", safe_pick(ROAD_SCENES[:3], fused_files(os.path.join(PROPOSED, "full", "roadscene_test", "fused")))[:3], "fig_ablation_road.png")

    build_loss_curves("fig_loss.png")
    build_efficiency("fig_efficiency.png")
    build_scatter("fig_scatter.png")
    print("[fig] ALL_FIGURES_DONE")


if __name__ == "__main__":
    main()
