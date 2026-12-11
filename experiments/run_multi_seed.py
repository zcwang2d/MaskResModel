# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""
Sequential multi-seed driver (revised_20261120).

Runs train_multi_seed.py once per seed, one process at a time (CPU-bound).
This driver only schedules training; it does not start a run by itself.
Invoke after deciding the epochs / selection metric.

  python run_multi_seed.py --ablation full --seeds 42 36 66 --epochs 100
  python run_multi_seed.py --ablation no_highlight --seeds 42 36 66
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "train_multi_seed.py")
ROOT = str(_REPO_ROOT)
RUNS = os.path.join(ROOT, "runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", default="full")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 36, 66])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--select-by", choices=["val", "train"], default="val")
    ap.add_argument("--tag", default="", help="output tag; defaults to ablation")
    args = ap.parse_args()

    tag = args.tag or args.ablation
    os.makedirs(RUNS, exist_ok=True)
    results = []

    for seed in args.seeds:
        out = os.path.join(RUNS, f"seed{seed}_{tag}")
        cmd = [sys.executable, TRAIN, "--ablation", args.ablation, "--seed", str(seed),
               "--epochs", str(args.epochs), "--lr", str(args.lr),
               "--batch", str(args.batch), "--threads", str(args.threads),
               "--select-by", args.select_by, "--out", out]
        print("[driver] launching:", " ".join(cmd))
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
        ok = proc.returncode == 0
        results.append({"seed": seed, "out": out, "ok": ok,
                        "elapsed_sec": round(time.time() - t0, 1)})
        if not ok:
            print("[driver] STDOUT:\n", proc.stdout)
            print("[driver] STDERR:\n", proc.stderr)

    with open(os.path.join(RUNS, "multi_seed_driver.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    failed = [r["seed"] for r in results if not r["ok"]]
    print("[driver] done. failed seeds:", failed if failed else "none")


if __name__ == "__main__":
    main()
