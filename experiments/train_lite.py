# -*- coding: utf-8 -*-
"""
Training entry for the highlight-free "lite" variants (optimisation round 20261212).

Protocol: held-out validation split cut by seed,
validation-loss model selection, flip augmentation, Adam 1e-4, cosine schedule,
100 epochs, 256x256. The architecture is MaskResModelV2("no_highlight") and the
objective is LiteLoss with command-line weights, so existing inference scripts
(eval_run.py, gen_msrs_ext.py) load the runs without changes.

  python train_lite.py --variant lite_ir --seed 42 --out runs/seed42_lite_ir
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")
import sys
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

from model_v2 import MaskResModelV2  # noqa: E402
from loss_lite import LiteLoss  # noqa: E402
from dataset import IRVISDataset  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# variant name -> LiteLoss weights
VARIANTS = {
    # rule-equivalent learned model: mask fidelity + background fidelity, residual ~ 0
    "lite": dict(w_mask=1.0, w_bg=0.6, w_ir=0.0, w_res=0.05, w_ssim_vis=0.0, w_grad_vis=0.0),
    # + global visible SSIM
    "lite_vis": dict(w_mask=1.0, w_bg=0.6, w_ir=0.0, w_res=0.05, w_ssim_vis=0.3, w_grad_vis=0.0),
    # + symmetric infrared fidelity in the mask region
    "lite_ir": dict(w_mask=1.0, w_bg=0.6, w_ir=0.6, w_res=0.05, w_ssim_vis=0.0, w_grad_vis=0.0),
    # infrared fidelity + visible gradient transfer (IR luminance + VIS detail in the mask region)
    "lite_irgrad": dict(w_mask=1.0, w_bg=0.6, w_ir=0.6, w_res=0.05, w_ssim_vis=0.0, w_grad_vis=0.3),
    # ---- ablations of the final model (lite_ir objective, architecture switches) ----
    # "ablation" selects the MaskResModelV2 switch; it is removed before LiteLoss(**w)
    "ab_no_rcm": dict(ablation="no_rcm", w_mask=1.0, w_bg=0.6, w_ir=0.6, w_res=0.05,
                      w_ssim_vis=0.0, w_grad_vis=0.0),
    "ab_no_ltsm": dict(ablation="no_ltsm", w_mask=1.0, w_bg=0.6, w_ir=0.6, w_res=0.05,
                       w_ssim_vis=0.0, w_grad_vis=0.0),
    "ab_with_hl": dict(ablation="full", w_mask=1.0, w_bg=0.6, w_ir=0.6, w_res=0.05,
                       w_ssim_vis=0.0, w_grad_vis=0.0),
    # ---- loss-weight study of the final objective (single seed) ----
    "lw_ir03": dict(w_mask=1.0, w_bg=0.6, w_ir=0.3, w_res=0.05, w_ssim_vis=0.0, w_grad_vis=0.0),
    "lw_ir12": dict(w_mask=1.0, w_bg=0.6, w_ir=1.2, w_res=0.05, w_ssim_vis=0.0, w_grad_vis=0.0),
    "lw_bg03": dict(w_mask=1.0, w_bg=0.3, w_ir=0.6, w_res=0.05, w_ssim_vis=0.0, w_grad_vis=0.0),
    "lw_bg12": dict(w_mask=1.0, w_bg=1.2, w_ir=0.6, w_res=0.05, w_ssim_vis=0.0, w_grad_vis=0.0),
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "ir_path", "vis_path", "rule"])
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def evaluate_val(model, criterion, loader, device):
    model.eval()
    tot, n = 0.0, 0
    for ir, vis in loader:
        ir, vis = ir.to(device), vis.to(device)
        fused, mask, res = model(ir, vis)
        loss = criterion(ir, vis, mask, res, fused)[0]
        tot += loss.item()
        n += 1
    model.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="lite", choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    if args.device == "cuda":
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_dir = os.path.join(args.out, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # deterministic train/validation split
    rng = random.Random(args.seed)
    rows = read_rows(os.path.join(DATA, "roadscene_train.csv"))
    rng.shuffle(rows)
    n_val = max(1, int(round(len(rows) * args.val_ratio)))
    val_rows, train_rows = rows[:n_val], rows[n_val:]
    train_csv = os.path.join(args.out, "train_split.csv")
    write_rows(train_rows, train_csv)
    write_rows(val_rows, os.path.join(args.out, "val_split.csv"))

    train_ds = IRVISDataset(train_csv, augment=True)
    train_ds._rng = random.Random(args.seed)
    val_ds = IRVISDataset(os.path.join(args.out, "val_split.csv"), augment=False)
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=0, generator=g)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    weights = {k: v for k, v in VARIANTS[args.variant].items() if k != "ablation"}
    arch_ablation = VARIANTS[args.variant].get("ablation", "no_highlight")
    model = MaskResModelV2(arch_ablation).to(device)
    model_name = "v2"
    criterion = LiteLoss(**weights).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_metric, best_epoch = float("inf"), None
    logf = open(os.path.join(args.out, "train_log.jsonl"), "a", encoding="utf-8")
    t_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        total, n = 0.0, 0
        for ir, vis in train_loader:
            ir, vis = ir.to(device), vis.to(device)
            fused, mask, res = model(ir, vis)
            loss = criterion(ir, vis, mask, res, fused)[0]
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            total += loss.item()
            n += 1
        scheduler.step()
        train_loss = total / n
        val_loss = evaluate_val(model, criterion, val_loader, device)
        logf.write(json.dumps({"epoch": epoch, "train_loss": round(train_loss, 6),
                               "val_loss": round(val_loss, 6)}) + "\n")
        logf.flush()
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"[lite:{args.variant} s{args.seed}] ep {epoch:03d} train {train_loss:.5f} "
                  f"val {val_loss:.5f} ({time.time() - t_start:.0f}s)", flush=True)
        if val_loss < best_metric:
            best_metric, best_epoch = val_loss, epoch
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "model_best.pth"))
    logf.close()

    summary = {
        "ablation": arch_ablation,
        "model": model_name, "variant": args.variant, "loss": "LiteLoss",
        "loss_weights": weights, "seed": args.seed, "epochs": args.epochs, "lr": args.lr,
        "batch": args.batch, "select_by": "val", "n_train": len(train_rows),
        "n_val": len(val_rows), "augment": True, "img_size": "256x256", "device": str(device),
        "best_epoch": best_epoch, "best_metric": best_metric,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[lite] DONE -> {args.out} | best_epoch {best_epoch} val {best_metric:.5f}")


if __name__ == "__main__":
    main()
