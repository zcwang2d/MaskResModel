# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""
Structural-loss experiment driver (revised_20261120).

Sequential chain for the MaskResLossV2 variant:
  1. train_structloss.py  — one subprocess per seed, validation-loss selection
  2. eval_fusion.py       — TNO + RoadScene test inference, core 6 metrics
  3. collect_multi_seed.py — aggregate per-seed mean +/- std

Outputs (kept separate from the baseline full-model runs):
  runs/seed<N>_structloss/
  results/proposed_multiseed/seed<N>_structloss/{tno,roadscene_test}/
  results/multi_seed_summary/structloss.json / .csv

  python run_structloss.py --seeds 42 36 66 --epochs 100
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = str(_REPO_ROOT)
CODE = os.path.join(ROOT, "code")
TRAIN = os.path.join(HERE, "train_structloss.py")
EVAL = os.path.join(ROOT, "code", "eval_fusion.py")
COLLECT = os.path.join(HERE, "collect_multi_seed.py")
DATA = os.path.join(ROOT, "data")
RUNS = os.path.join(ROOT, "runs")
EVAL_ROOT = os.path.join(ROOT, "results", "proposed_multiseed")
SUMMARY_ROOT = os.path.join(ROOT, "results", "multi_seed_summary")

DATASETS = [("tno", "tno.csv"), ("roadscene_test", "roadscene_test.csv")]


def run(cmd, env_extra=None):
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    print("[struct] $ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env)
    return proc.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 36, 66])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--select-by", choices=["val", "train"], default="val")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--w-grad", type=float, default=0.15)
    ap.add_argument("--w-ssim", type=float, default=0.15)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    tag = "structloss"
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(EVAL_ROOT, exist_ok=True)
    env_py = {"PYTHONPATH": CODE}
    failed = []

    for seed in args.seeds:
        run_dir = os.path.join(RUNS, f"seed{seed}_{tag}")
        print(f"\n===== seed {seed} [structloss] =====", flush=True)

        if not args.skip_train:
            cmd = [sys.executable, TRAIN, "--ablation", "full",
                   "--seed", str(seed), "--epochs", str(args.epochs),
                   "--lr", str(args.lr), "--batch", str(args.batch),
                   "--threads", str(args.threads), "--select-by", args.select_by,
                   "--device", args.device, "--w-grad", str(args.w_grad),
                   "--w-ssim", str(args.w_ssim), "--out", run_dir]
            if not run(cmd):
                failed.append({"seed": seed, "stage": "train"})
                continue

        if not args.skip_eval:
            for ds_name, ds_csv in DATASETS:
                out_dir = os.path.join(EVAL_ROOT, f"seed{seed}_{tag}", ds_name)
                ecmd = [sys.executable, EVAL, "--run", run_dir,
                        "--manifest", os.path.join(DATA, ds_csv),
                        "--out", out_dir, "--threads", str(args.threads),
                        "--device", args.device]
                if not run(ecmd, env_extra=env_py):
                    failed.append({"seed": seed, "stage": f"eval:{ds_name}"})

    print("\n===== aggregate multi-seed summary =====", flush=True)
    ccmd = [sys.executable, COLLECT, "--eval-root", EVAL_ROOT,
            "--out", os.path.join(SUMMARY_ROOT, tag)]
    if not run(ccmd):
        failed.append({"stage": "collect"})

    report = {"tag": tag, "seeds": args.seeds, "failed": failed,
              "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(SUMMARY_ROOT, f"{tag}_driver.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if failed:
        print("[struct] FAILED stages:", failed)
        sys.exit(1)
    print("[struct] ALL DONE ->", os.path.join(SUMMARY_ROOT, tag))


if __name__ == "__main__":
    main()
