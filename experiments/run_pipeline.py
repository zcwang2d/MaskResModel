# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""
One-shot pipeline: multi-seed training -> test-set evaluation -> mean +/- std.

Chains the existing entry points without reimplementing any model or metric:
  1. train_multi_seed.py   (one subprocess per seed, CPU-bound, sequential)
  2. eval_fusion.py         (TNO + RoadScene test inference, 6 core metrics)
  3. collect_multi_seed.py  (aggregate per-seed means into mean +/- std)

Outputs
-------
  runs/seed<N>_<tag>/                       checkpoints + train log + summary
  results/proposed_multiseed/seed<N>_<tag>/{tno,roadscene_test}/
  results/multi_seed_summary/<tag>.csv / .json

Examples
--------
  # full model, three seeds, 100 epochs (the reviewer-requested protocol)
  python run_pipeline.py --ablation full --seeds 42 36 66 --epochs 100

  # ablation variant
  python run_pipeline.py --ablation no_highlight --seeds 42 36 66 --epochs 100

  # reuse existing checkpoints, only re-evaluate and aggregate
  python run_pipeline.py --skip-train

Notes
-----
* CPU-bound: do not launch two pipelines concurrently on the same host.
* No metric is imputed; seeds whose run failed are reported and excluded.
* The 10-metric bundle (AG/VIF/QabF/SCD) is added afterwards by the
  per-image significance pipeline; this driver only reproduces the training
  and core-metric evaluation chain.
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
TRAIN = os.path.join(HERE, "train_multi_seed.py")
EVAL = os.path.join(ROOT, "code", "eval_fusion.py")
COLLECT = os.path.join(HERE, "collect_multi_seed.py")
DATA = os.path.join(ROOT, "data")
RUNS = os.path.join(ROOT, "runs")
EVAL_ROOT = os.path.join(ROOT, "results", "proposed_multiseed")
SUMMARY_ROOT = os.path.join(ROOT, "results", "multi_seed_summary")

DATASETS = [("tno", "tno.csv"), ("roadscene_test", "roadscene_test.csv")]


def run(cmd, env_extra=None):
    """Run a subprocess inheriting console output; return True on success."""
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    print("[pipeline] $ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env)
    return proc.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", default="full",
                    choices=["full", "no_afhs", "no_rcm", "no_ltsm",
                             "no_multi", "no_highlight"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 36, 66])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--select-by", choices=["val", "train"], default="val")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--tag", default="", help="output tag; defaults to ablation")
    ap.add_argument("--skip-train", action="store_true",
                    help="reuse existing checkpoints; skip training")
    ap.add_argument("--skip-eval", action="store_true",
                    help="skip test-set evaluation (aggregate only)")
    args = ap.parse_args()

    tag = args.tag or args.ablation
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(EVAL_ROOT, exist_ok=True)

    env_py = {"PYTHONPATH": CODE}
    failed = []

    for seed in args.seeds:
        run_dir = os.path.join(RUNS, f"seed{seed}_{tag}")
        print(f"\n===== seed {seed} [{args.ablation}] =====", flush=True)

        # 1. training
        if not args.skip_train:
            cmd = [sys.executable, TRAIN, "--ablation", args.ablation,
                   "--seed", str(seed), "--epochs", str(args.epochs),
                   "--lr", str(args.lr), "--batch", str(args.batch),
                   "--threads", str(args.threads), "--select-by", args.select_by,
                   "--device", args.device, "--out", run_dir]
        else:
            cmd = None
        if cmd and not run(cmd):
            failed.append({"seed": seed, "stage": "train"})
            continue

        # 2. evaluation on both test sets
        if not args.skip_eval:
            for ds_name, ds_csv in DATASETS:
                out_dir = os.path.join(EVAL_ROOT, f"seed{seed}_{tag}", ds_name)
                ecmd = [sys.executable, EVAL, "--run", run_dir,
                        "--manifest", os.path.join(DATA, ds_csv),
                        "--out", out_dir, "--threads", str(args.threads),
                        "--device", args.device]
                if not run(ecmd, env_extra=env_py):
                    failed.append({"seed": seed, "stage": f"eval:{ds_name}"})

    # 3. aggregate mean +/- std
    print("\n===== aggregate multi-seed summary =====", flush=True)
    ccmd = [sys.executable, COLLECT, "--eval-root", EVAL_ROOT,
            "--out", os.path.join(SUMMARY_ROOT, tag)]
    if not run(ccmd):
        failed.append({"stage": "collect"})

    report = {"ablation": args.ablation, "tag": tag, "seeds": args.seeds,
              "failed": failed, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(SUMMARY_ROOT, f"{tag}_driver.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if failed:
        print("[pipeline] FAILED stages:", failed)
        sys.exit(1)
    print("[pipeline] ALL DONE ->", os.path.join(SUMMARY_ROOT, tag))


if __name__ == "__main__":
    main()
