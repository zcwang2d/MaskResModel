# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""
Low-weight, IR-only-SSIM structural-loss driver (revised_20261120).

Same protocol as ``run_structloss.py``, but the structural terms are weakened
and the SSIM constraint targets only the IR side:
  * w_grad  = 0.05  (gradient mismatch, IR + VIS)
  * w_ssim  = 0.05  (SSIM mismatch, IR only; VIS SSIM dropped)

Outputs are kept separate from the baseline and the 0.15 structloss run:
  runs/seed<N>_structloss_lw/
  results/proposed_multiseed/seed<N>_structloss_lw/{tno,roadscene_test}/
  results/multi_seed_summary/structloss_lw_driver.json

  python run_structloss_lw.py --seeds 42 36 66 --epochs 100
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
TAG = "structloss_lw"


def run(cmd, env_extra=None):
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    print("[lw] $ " + " ".join(cmd), flush=True)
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
    ap.add_argument("--w-grad", type=float, default=0.05)
    ap.add_argument("--w-ssim", type=float, default=0.05)
    ap.add_argument("--ssim-side", choices=["both", "ir"], default="ir")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(EVAL_ROOT, exist_ok=True)
    env_py = {"PYTHONPATH": CODE}
    failed = []

    for seed in args.seeds:
        run_dir = os.path.join(RUNS, f"seed{seed}_{TAG}")
        print(f"\n===== seed {seed} [{TAG}] =====", flush=True)

        if not args.skip_train:
            cmd = [sys.executable, TRAIN, "--ablation", "full",
                   "--seed", str(seed), "--epochs", str(args.epochs),
                   "--lr", str(args.lr), "--batch", str(args.batch),
                   "--threads", str(args.threads), "--select-by", args.select_by,
                   "--device", args.device, "--w-grad", str(args.w_grad),
                   "--w-ssim", str(args.w_ssim), "--ssim-side", args.ssim_side,
                   "--out", run_dir]
            if not run(cmd):
                failed.append({"seed": seed, "stage": "train"})
                continue

        if not args.skip_eval:
            for ds_name, ds_csv in DATASETS:
                out_dir = os.path.join(EVAL_ROOT, f"seed{seed}_{TAG}", ds_name)
                ecmd = [sys.executable, EVAL, "--run", run_dir,
                        "--manifest", os.path.join(DATA, ds_csv),
                        "--out", out_dir, "--threads", str(args.threads),
                        "--device", args.device]
                if not run(ecmd, env_extra=env_py):
                    failed.append({"seed": seed, "stage": f"eval:{ds_name}"})

    report = {"tag": TAG, "seeds": args.seeds,
              "w_grad": args.w_grad, "w_ssim": args.w_ssim,
              "ssim_side": args.ssim_side, "failed": failed,
              "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(SUMMARY_ROOT, f"{TAG}_driver.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if failed:
        print("[lw] FAILED stages:", failed)
        sys.exit(1)
    print("[lw] ALL DONE ->", os.path.join(SUMMARY_ROOT, TAG))


if __name__ == "__main__":
    main()
