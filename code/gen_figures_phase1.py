# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""
Phase-1 publication figures for the IR-visible fusion SCI paper.

Outputs (all 300 dpi, Times/serif):
  figures/arch_diagram.png    - MaskResModel architecture (matplotlib boxes/arrows)
  figures/dataset_samples.png - real IR|VIS pairs from tno.csv / roadscene_train.csv
  figures/lr_probe.png        - lr-probe loss curves from report/probe_log.txt

Run:
  D:\\software\\conda\\envs\\papers08\\python.exe gen_figures_phase1.py
"""
import os, re, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

ROOT = str(_REPO_ROOT)
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

# ------------------------------------------------------------------ style spec
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.linewidth": 1.0,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 100,
    "savefig.dpi": 300,
})

# IEEE-friendly colorblind-safe palette
C_IR   = "#1f3b73"   # deep blue  (LTSM / IR)
C_VIS  = "#2e7d32"   # green      (VIS / RCEM)
C_FUSE = "#b8431a"   # burnt orange (fusion output)
C_AFHS = "#6a3d9a"   # purple     (learnable hyper-params)
C_GREY = "#555555"

# ============================================================ 1. ARCH DIAGRAM
def box(ax, x, y, w, h, text, fc, ec="black", fs=9.0, tc="black", lw=1.1, style="round,pad=0.02,rounding_size=0.08"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=style,
                       fc=fc, ec=ec, lw=lw, mutation_aspect=1.0, zorder=2)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=fs, color=tc, zorder=3, wrap=True)

def arrow(ax, p0, p1, color="black", lw=1.3, style="-|>", ls="-"):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=12,
                        color=color, lw=lw, linestyle=ls, zorder=1,
                        shrinkA=0, shrinkB=0)
    ax.add_patch(a)

def arch_diagram():
    # Premium architecture diagram: card modules (colored title bar, light
    # body, soft shadow), channel-width bars, hand-drawn icons, shape labels.
    import math
    fig, ax = plt.subplots(figsize=(16.4, 10.2))
    ax.set_xlim(0, 17.0); ax.set_ylim(0, 10.6); ax.axis("off")

    EC = "#333333"
    C_IR_D  = "#1F3B73"   # LTSM / IR deep blue
    C_VIS_D = "#2E7D32"   # VIS / RCEM green
    C_FUS_D = "#B8431A"   # fusion orange
    C_AF_D  = "#5B3A8E"   # AFHS purple
    C_LOSS_D= "#5D4037"   # loss brown

    def card(ax, x, y, w, h, title, tcol, bcol, fs_title=12.5, title_h=0.55):
        ax.add_patch(FancyBboxPatch((x + 0.05, y - 0.05), w, h,
                     boxstyle="round,pad=0.03,rounding_size=0.12",
                     fc="black", ec="none", alpha=0.10, zorder=0))
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.03,rounding_size=0.12",
                     fc=bcol, ec=EC, lw=1.3, zorder=1))
        ax.add_patch(FancyBboxPatch((x + 0.02, y + h - title_h), w - 0.04,
                     title_h - 0.04,
                     boxstyle="round,pad=0.03,rounding_size=0.10",
                     fc=tcol, ec="none", zorder=2))
        ax.text(x + w/2, y + h - title_h/2 - 0.02, title,
                ha="center", va="center", fontsize=fs_title, color="white",
                weight="bold", zorder=3)

    def small(ax, x, y, w, h, s, fs=9.5, fc="white", tc="#333333", ec="#999999"):
        box(ax, x, y, w, h, s, fc, ec=ec, fs=fs, tc=tc, lw=1.0)

    def cbar(ax, x0, y, ch_list, color, w_min=0.30, k=0.105, hgt=0.72, gap=0.14):
        for ch in ch_list:
            w = w_min + k * math.sqrt(ch)
            ax.add_patch(FancyBboxPatch((x0, y - hgt/2), w, hgt,
                         boxstyle="round,pad=0.02,rounding_size=0.06",
                         fc=color, ec="none", zorder=2))
            ax.text(x0 + w/2, y, str(ch), ha="center", va="center",
                    fontsize=10.5, color="white", weight="bold", zorder=3)
            x0 += w + gap

    def icon_ir(ax, cx, cy, color="#C05621"):
        ax.add_patch(plt.Circle((cx, cy), 0.15, fc=color, ec="white",
                                lw=1.4, zorder=3))
        for a in range(0, 360, 45):
            r0, r1 = 0.20, 0.30
            ax.plot([cx + r0*math.cos(math.radians(a)),
                     cx + r1*math.cos(math.radians(a))],
                    [cy + r0*math.sin(math.radians(a)),
                     cy + r1*math.sin(math.radians(a))],
                    color=color, lw=1.4, zorder=3)

    def icon_vis(ax, cx, cy, color="#2E7D32"):
        ax.add_patch(FancyBboxPatch((cx - 0.30, cy - 0.16), 0.60, 0.32,
                     boxstyle="round,pad=0.02,rounding_size=0.05",
                     fc=color, ec="white", lw=1.4, zorder=3))
        ax.add_patch(plt.Circle((cx + 0.03, cy), 0.10, fc="white",
                                ec=color, lw=1.4, zorder=4))
        ax.add_patch(FancyBboxPatch((cx - 0.17, cy + 0.16), 0.15, 0.05,
                     boxstyle="round,pad=0.01,rounding_size=0.02",
                     fc=color, ec="none", zorder=3))

    # ================= inputs (left) =================
    box(ax, 0.25, 7.40, 1.75, 1.25, "", "#FCF1EA", ec=EC, fs=10)
    icon_ir(ax, 1.125, 8.25)
    ax.text(1.125, 7.94, "IR", ha="center", va="center", fontsize=13,
            weight="bold", color=C_FUS_D, zorder=3)
    ax.text(1.125, 7.60, "(H\u00d7W\u00d71)", ha="center", va="center",
            fontsize=9.5, color="#555555", zorder=3)
    box(ax, 0.25, 3.75, 1.75, 1.25, "", "#EDF6EE", ec=EC, fs=10)
    icon_vis(ax, 1.125, 4.60)
    ax.text(1.125, 4.29, "VIS", ha="center", va="center", fontsize=13,
            weight="bold", color=C_VIS_D, zorder=3)
    ax.text(1.125, 3.95, "(H\u00d7W\u00d73)", ha="center", va="center",
            fontsize=9.5, color="#555555", zorder=3)

    # ================= upper row: LTSM =================
    card(ax, 2.9, 6.7, 5.7, 2.95, "LTSM  temperature-aware mask subnet",
         C_IR_D, "#EEF3FA")
    cbar(ax, 3.15, 8.05, [1, 64, 128, 64, 1], "#2A4D9E")
    ax.text(5.75, 7.28, "all 3\u00d73, pad=1, ReLU after Conv1\u20133",
            ha="center", va="center", fontsize=8.5, color="#555555", zorder=3)
    ax.text(5.75, 6.92, "no pooling, output spatial size unchanged",
            ha="center", va="center", fontsize=8.5, color="#555555", zorder=3)
    arrow(ax, (2.0, 8.0), (2.9, 8.0), lw=1.8)
    ax.text(2.45, 8.18, "(H\u00d7W\u00d71)", ha="center", va="bottom",
            fontsize=8.5, color="#555555", zorder=3)

    small(ax, 9.35, 7.60, 1.8, 0.72, "tanh(\u00b7)\u00b70.45+0.5", fs=9.5,
          tc=C_IR_D, ec="#8FA6C9")
    arrow(ax, (8.6, 8.0), (9.35, 7.96), lw=1.6)
    card(ax, 11.7, 7.35, 1.75, 1.15, "", C_IR_D, "#E8F0FC", fs_title=10)
    ax.add_patch(FancyBboxPatch((12.05, 8.16), 0.20, 0.20,
                 boxstyle="round,pad=0.02,rounding_size=0.04",
                 fc="#1F3B73", ec="#1F3B73", lw=1.0, zorder=3))
    ax.add_patch(FancyBboxPatch((12.28, 7.93), 0.20, 0.20,
                 boxstyle="round,pad=0.02,rounding_size=0.04",
                 fc="white", ec="#1F3B73", lw=1.0, zorder=3))
    ax.text(12.85, 8.14, "mask", ha="center", va="center", fontsize=11.5,
            weight="bold", color=C_IR_D, zorder=3)
    ax.text(12.85, 7.72, "(H\u00d7W\u00d71)", ha="center", va="center",
            fontsize=9.5, color="#555555", zorder=3)
    arrow(ax, (11.15, 7.96), (11.7, 7.96), lw=1.6)

    # ================= lower row: RCEM =================
    small(ax, 2.6, 3.85, 1.5, 0.85, "concat\n[VIS; mask]", fs=9, ec="#8FA6C9")
    arrow(ax, (2.0, 4.28), (2.6, 4.28), lw=1.8)
    ax.text(2.30, 4.46, "(H\u00d7W\u00d73)", ha="center", va="bottom",
            fontsize=8.5, color="#555555", zorder=3)
    card(ax, 4.4, 3.0, 5.7, 2.95, "RCEM  mask-guided residual subnet",
         C_VIS_D, "#EDF6EE")
    cbar(ax, 4.65, 4.35, [4, 64, 128, 64, 3], "#2E7D32")
    ax.text(7.25, 3.60, "all 3\u00d73, pad=1, ReLU after Conv1\u20133",
            ha="center", va="center", fontsize=8.5, color="#555555", zorder=3)
    arrow(ax, (4.1, 4.28), (4.4, 4.28), lw=1.6)
    ax.text(4.25, 4.46, "4 ch", ha="center", va="bottom",
            fontsize=8.5, color="#555555", zorder=3)

    # mask -> concat (short dashed routing)
    arrow(ax, (12.575, 7.35), (12.575, 6.15), lw=1.1, ls="--")
    arrow(ax, (12.575, 6.15), (3.35, 6.15), lw=1.1, ls="--")
    arrow(ax, (3.35, 6.15), (3.35, 4.70), lw=1.1, ls="--")
    ax.text(7.9, 6.28, "mask", ha="center", va="center", fontsize=8.5,
            color="#555555", style="italic", zorder=3)

    # residual path: x mask -> sigma(w_r) -> res
    small(ax, 10.4, 3.65, 0.95, 0.7, "\u00d7mask", fs=9.5, tc=C_VIS_D)
    arrow(ax, (10.1, 4.0), (10.4, 4.0), lw=1.6)
    small(ax, 11.45, 3.65, 1.0, 0.7, "\u03c3(w_r)", fs=9.5, tc=C_VIS_D)
    arrow(ax, (11.35, 4.0), (11.45, 4.0), lw=1.4)
    box(ax, 12.55, 3.5, 1.4, 1.0, "", "#EDF6EE", ec=EC, fs=10)
    ax.text(13.25, 3.98, "res", ha="center", va="center", fontsize=11.5,
            weight="bold", color=C_VIS_D, zorder=3)
    ax.text(13.25, 3.62, "(H\u00d7W\u00d73)", ha="center", va="center",
            fontsize=9.5, color="#555555", zorder=3)
    arrow(ax, (12.45, 4.0), (12.55, 4.0), lw=1.4)

    # ================= right fusion column =================
    box(ax, 14.5, 6.2, 1.95, 0.85, "", "#FBEFE4", ec=EC, fs=10)
    ax.text(15.475, 6.62, "base = VIS + res", ha="center", va="center",
            fontsize=9.5, weight="bold", color=C_FUS_D, zorder=3)
    arrow(ax, (13.25, 4.5), (13.25, 6.2), lw=1.2, ls="--")
    arrow(ax, (13.25, 6.2), (14.5, 6.2), lw=1.2, ls="--")
    ax.text(13.62, 5.62, "res", ha="center", va="center", fontsize=8.5,
            color="#555555", style="italic", zorder=3)

    card(ax, 14.0, 3.6, 2.75, 2.35,
         "AFHS  adaptive fusion and\nhighlight suppression",
         C_AF_D, "#F3EEF9", fs_title=10.0, title_h=0.78)
    ax.text(15.375, 4.95, "w_r \u00b7 w_ir \u00b7 \u03b8", ha="center",
            va="center", fontsize=10.5, weight="bold", color=C_AF_D, zorder=3)
    ax.text(15.375, 4.55, "three end-to-end learnable scalars", ha="center",
            va="center", fontsize=8.5, color="#555555", zorder=3)
    ax.text(15.375, 4.15, "init  0.10  0.15  0.85", ha="center",
            va="center", fontsize=8.5, color="#555555", zorder=3)
    arrow(ax, (15.475, 6.2), (15.475, 5.95), lw=1.6)

    box(ax, 14.5, 1.5, 1.95, 1.05, "", "#B8431A", ec=EC, fs=10)
    ax.text(15.475, 1.95, "fused", ha="center", va="center", fontsize=12.5,
            weight="bold", color="white", zorder=3)
    ax.text(15.475, 1.62, "(H\u00d7W\u00d73)", ha="center", va="center",
            fontsize=9.5, color="white", zorder=3)
    arrow(ax, (15.475, 3.6), (15.475, 2.55), lw=1.6)

    # IR broadcast -> AFHS (top route, dashed)
    arrow(ax, (1.1, 8.65), (1.1, 9.9), lw=1.0, ls="--")
    arrow(ax, (1.1, 9.9), (15.35, 9.9), lw=1.0, ls="--")
    arrow(ax, (15.35, 9.9), (15.35, 5.95), lw=1.0, ls="--")
    ax.text(8.0, 10.08, "IR broadcast to 3 channels  (IR$_{3ch}$)",
            ha="center", va="center", fontsize=8.5, color="#555555",
            style="italic", zorder=3)

    # ================= loss (bottom) =================
    card(ax, 0.25, 0.35, 11.6, 1.25, "Multi-constraint loss (end-to-end supervision)",
         C_LOSS_D, "#FBF1E2", fs_title=11.5)
    items = [("L_mask", "#D9C7B8"), ("0.4\u00b7L_res", "#E6D3C0"),
             ("0.6\u00b7L_bg", "#EBDCCB"), ("0.01\u00b7L_range", "#EFE3D3"),
             ("0.005\u00b7L_reg", "#F2E8DA")]
    x0 = 0.55
    for txt, col in items:
        w = 0.55 + 0.55 * len(txt.replace("\\u00b7", "").replace("\u00b7", ""))
        box(ax, x0, 0.78, w, 0.5, txt, col, ec="#B08B6E", fs=8.5, tc="#5D4037")
        x0 += w + 0.16
    arrow(ax, (4.0, 1.6), (4.0, 3.0), lw=1.1, ls="--")
    arrow(ax, (9.0, 1.6), (9.0, 3.0), lw=1.1, ls="--")

    out = os.path.join(FIG, "arch_diagram.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[arch]", out)

def dataset_samples():
    # pick representative scenes (deterministic, real files on disk)
    tno_picks = ["tno_2_men_in_front_of_house", "tno_helicopter",
                 "tno_man_in_doorway", "tno_NT1_fountain"]
    road_picks = ["FLIR_08284", "FLIR_04269", "FLIR_00060", "FLIR_08865"]

    def read_csv(p):
        rows = {}
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows[r["pair_id"]] = (r["ir_path"], r["vis_path"])
        return rows

    tno = read_csv(os.path.join(ROOT, "data", "tno.csv"))
    road = read_csv(os.path.join(ROOT, "data", "roadscene_train.csv"))

    # fallback: if a picked id missing, take first available
    tno_rows = []
    for pid in tno_picks:
        if pid in tno: tno_rows.append((pid, tno[pid]))
    while len(tno_rows) < 4:
        for k, v in tno.items():
            if k not in [r[0] for r in tno_rows]:
                tno_rows.append((k, v)); break
    road_rows = []
    for pid in road_picks:
        if pid in road: road_rows.append((pid, road[pid]))
    while len(road_rows) < 3:
        for k, v in road.items():
            if k not in [r[0] for r in road_rows]:
                road_rows.append((k, v)); break

    def to_canvas(img, size=384, pad=0):
        """Resize to fit *size* keeping the aspect ratio, then letterbox to a
        size x size canvas so every sub-figure occupies the same display area."""
        w, h = img.size
        scale = min(size / float(w), size / float(h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = img.resize((nw, nh), Image.LANCZOS)
        canvas = Image.new(img.mode, (size, size), pad)
        canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
        return canvas

    def load_pair(ir_p, vis_p):
        ir = Image.open(ir_p).convert("L")
        vis = Image.open(vis_p).convert("RGB")
        return to_canvas(ir), to_canvas(vis)

    all_rows = [("TNO", r) for r in tno_rows] + [("RoadScene", r) for r in road_rows]
    # compact grid: 4 cols = [TNO_IR, TNO_VIS, Road_IR, Road_VIS]
    n_tno = len(tno_rows); n_road = len(road_rows)
    n_rows = max(n_tno, n_road)
    fig, axes = plt.subplots(n_rows, 4, figsize=(11.5, 2.5*n_rows))
    if n_rows == 1: axes = axes[None, :]
    for i in range(n_rows):
        if i < n_tno:
            pid, (ir_p, vis_p) = tno_rows[i]
            ir, vis = load_pair(ir_p, vis_p)
            axes[i,0].imshow(np.asarray(ir), cmap="gray")
            axes[i,1].imshow(np.asarray(vis))
            axes[i,0].set_title(("IR  " + pid).replace("_", "\n", 1).replace("_", " "), fontsize=11.5)
            axes[i,1].set_title("VIS", fontsize=11.5)
        else:
            for j in (0,1):
                axes[i,j].axis("off")
        if i < n_road:
            pid, (ir_p, vis_p) = road_rows[i]
            ir, vis = load_pair(ir_p, vis_p)
            axes[i,2].imshow(np.asarray(ir), cmap="gray")
            axes[i,3].imshow(np.asarray(vis))
            axes[i,2].set_title(("IR  " + pid).replace("_", "\n", 1).replace("_", " "), fontsize=11.5)
            axes[i,3].set_title("VIS", fontsize=11.5)
        else:
            for j in (2,3):
                axes[i,j].axis("off")
        for j in range(4):
            axes[i,j].set_xticks([]); axes[i,j].set_yticks([])
            for s in axes[i,j].spines.values(): s.set_edgecolor("#888888")
    # group headers as figure-level text (do not overwrite row-1 panel titles)
    fig.text(0.255, 0.985, "TNO dataset   (IR | VIS)",
             ha="center", va="top", fontsize=13, weight="bold")
    fig.text(0.755, 0.985, "RoadScene dataset   (IR | VIS)",
             ha="center", va="top", fontsize=13, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out = os.path.join(FIG, "dataset_samples.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[data]", out, "rows:", [r[0] for r in all_rows])

# ============================================================ 3. LR PROBE
def lr_probe():
    log = os.path.join(ROOT, "report", "probe_log.txt")
    data = {}   # lr -> list of (ep, loss)
    pat = re.compile(r"lr\s+([\d.eE+-]+)\s+ep\s+(\d+)\s+loss\s+([\d.]+)")
    with open(log, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pat.search(line)
            if m:
                lr = float(m.group(1)); ep = int(m.group(2)); loss = float(m.group(3))
                data.setdefault(lr, []).append((ep, loss))
    for lr in data:
        data[lr].sort()

    style = {
        5e-6:  ("#9e9e9e", "o", r"$5\times10^{-6}$"),
        5e-5:  ("#1f77b4", "s", r"$5\times10^{-5}$"),
        1e-4:  ("#d62728", "D", r"$1\times10^{-4}$  (selected)"),
        3e-4:  ("#2ca02c", "^", r"$3\times10^{-4}$"),
    }
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for lr in sorted(data):
        eps = [e for e,_ in data[lr]]; losses = [l for _,l in data[lr]]
        color, mk, lab = style.get(lr, ("black", "o", str(lr)))
        lw = 2.4 if abs(lr-1e-4) < 1e-12 else 1.6
        ax.plot(eps, losses, color=color, marker=mk, ms=5.5, lw=lw,
                label=lab, markeredgecolor="white", markeredgewidth=0.6)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss")
    ax.set_xticks(range(8))
    ax.grid(True, ls="--", lw=0.5, alpha=0.6)
    ax.legend(fontsize=12)
    ax.legend(loc="upper right", frameon=True, edgecolor="#bbbbbb")
    ax.set_title("Learning-rate probe (8 epochs each)", fontsize=12)
    # annotation: why 1e-4
    ax.annotate(r"$10^{-4}$: fast drop, then stable plateau;"
                "\n" r"$3\times10^{-4}$ oscillates (ep4 up-tick)",
                xy=(4, 0.093), xytext=(0.3, 0.16),
                fontsize=8.6, color="#333333",
                arrowprops=dict(arrowstyle="->", color="#666666", lw=0.9))
    out = os.path.join(FIG, "lr_probe.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("[lr]", out, "lrs=", list(data.keys()))

if __name__ == "__main__":
    arch_diagram()
    dataset_samples()
    lr_probe()
    print("DONE")
