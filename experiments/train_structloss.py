# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""
Structural-loss variant training entry (revised_20261120).

Identical protocol to ``train_multi_seed.py`` (held-out validation split,
validation-loss model selection, deterministic seed split), but the objective
is ``MaskResLossV2`` = original objective + gradient/SSIM structural fidelity.
Architecture and ablation set are unchanged.

  python train_structloss.py --ablation full --seed 42 --epochs 100 \
      --out ../runs/seed42_structloss --select-by val
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = str(_REPO_ROOT / "code")
import sys
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

from model_v2 import MaskResModelV2, ABLATIONS  # noqa: E402
from loss_v2 import MaskResLossV2  # noqa: E402
from dataset import IRVISDataset  # noqa: E402

DATA = str(_REPO_ROOT / "data")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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
        loss, *_ = criterion(ir, vis, mask, res, fused)
        tot += loss.item()
        n += 1
    model.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", default="full", choices=list(ABLATIONS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-csv", default=os.path.join(DATA, "roadscene_train.csv"))
    ap.add_argument("--val-csv", default="")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--select-by", choices=["val", "train"], default="val")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--w-grad", type=float, default=0.15)
    ap.add_argument("--w-ssim", type=float, default=0.15)
    ap.add_argument("--ssim-side", choices=["both", "ir"], default="both")
    ap.add_argument("--resume", action="store_true")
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

    all_rows = read_rows(args.train_csv)
    if args.val_csv:
        val_rows = read_rows(args.val_csv)
        train_rows = all_rows
        train_csv_out = args.train_csv
    else:
        rng = random.Random(args.seed)
        rows = all_rows[:]
        rng.shuffle(rows)
        n_val = max(1, int(round(len(rows) * args.val_ratio)))
        val_rows, train_rows = rows[:n_val], rows[n_val:]
        train_csv_out = os.path.join(args.out, "train_split.csv")
        write_rows(train_rows, train_csv_out)
        write_rows(val_rows, os.path.join(args.out, "val_split.csv"))

    train_ds = IRVISDataset(train_csv_out, augment=True)
    train_ds._rng = random.Random(args.seed)
    val_csv = args.val_csv if args.val_csv else os.path.join(args.out, "val_split.csv")
    val_ds = IRVISDataset(val_csv, augment=False)

    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=0, generator=g)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    model = MaskResModelV2(args.ablation).to(device)
    criterion = MaskResLossV2(args.ablation, w_grad=args.w_grad,
                              w_ssim=args.w_ssim,
                              ssim_side=args.ssim_side).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    start_epoch = 0
    if args.resume:
        model.load_state_dict(torch.load(os.path.join(ckpt_dir, "model_last.pth"),
                                         map_location="cpu"))
        if os.path.exists(os.path.join(args.out, "state.json")):
            with open(os.path.join(args.out, "state.json"), encoding="utf-8") as f:
                start_epoch = json.load(f)["epoch"] + 1

    log_path = os.path.join(args.out, "train_log.jsonl")
    logf = open(log_path, "a", encoding="utf-8")
    best_metric = float("inf")
    best_epoch = None
    t_start = time.time()
    rec = {}

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total, n = 0.0, 0
        for ir, vis in train_loader:
            ir, vis = ir.to(device), vis.to(device)
            fused, mask, res = model(ir, vis)
            loss, lm, lr_, lb, rr, rre = criterion(ir, vis, mask, res, fused)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            total += loss.item()
            n += 1
        scheduler.step()

        train_loss = total / n
        val_loss = evaluate_val(model, criterion, val_loader, device)
        metric = val_loss if args.select_by == "val" else train_loss

        rec = {"epoch": epoch, "train_loss": round(train_loss, 6),
               "val_loss": round(val_loss, 6), "select_metric": round(metric, 6),
               "lr": optimizer.param_groups[0]["lr"],
               "elapsed_sec": round(time.time() - t_start, 1)}
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(f"[train] ep {epoch:03d} train {train_loss:.5f} val {val_loss:.5f} "
              f"({args.select_by} {metric:.5f})")

        torch.save(model.state_dict(), os.path.join(ckpt_dir, "model_last.pth"))
        if metric < best_metric:
            best_metric = metric
            best_epoch = epoch
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "model_best.pth"))
            with open(os.path.join(args.out, "best.json"), "w", encoding="utf-8") as f:
                json.dump({"epoch": epoch, "metric": metric, "select_by": args.select_by}, f)

        with open(os.path.join(args.out, "state.json"), "w", encoding="utf-8") as f:
            json.dump({"epoch": epoch}, f)

    logf.close()

    summary = {
        "ablation": args.ablation, "seed": args.seed, "epochs": args.epochs,
        "lr": args.lr, "batch": args.batch, "threads": args.threads,
        "select_by": args.select_by, "n_train": len(train_rows), "n_val": len(val_rows),
        "train_csv": train_csv_out, "val_csv": val_csv, "augment": True,
        "img_size": "256x256", "device": str(device),
        "best_epoch": best_epoch, "best_metric": best_metric,
        "final_train_loss": round(rec["train_loss"], 6),
        "final_val_loss": round(rec["val_loss"], 6),
        "w_grad": args.w_grad, "w_ssim": args.w_ssim,
        "ssim_side": args.ssim_side,
        "objective": "MaskResLossV2 (base + gradient + SSIM structural)",
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[train] DONE -> {args.out} | best_epoch {best_epoch} "
          f"{args.select_by} {best_metric:.5f}")


if __name__ == "__main__":
    main()
