# -*- coding: utf-8 -*-
"""
Driver for the highlight-free "lite" variants (optimisation round 20261212).

For every variant and seed: train_lite.py -> eval_run.py on TNO and RoadScene
test; the mean and standard deviation over seeds are written to
results/lite_summary/<variant>_<dataset>.csv.
Two training processes share the GPU; each run is deterministic given its seed.

  python run_lite.py --variants lite_ir --seeds 42 36 66
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, "code")
RUNS = os.path.join(ROOT, "runs")
EVAL_ROOT = os.path.join(ROOT, "results", "proposed_multiseed")
SUMMARY_ROOT = os.path.join(ROOT, "results", "lite_summary")
DATASETS = [("tno", "tno.csv"), ("roadscene_test", "roadscene_test.csv")]


def run(cmd):
    print("[lite] $ " + " ".join(cmd[1:]), flush=True)
    p = subprocess.run(cmd, env=dict(os.environ, PYTHONPATH=CODE),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       encoding="utf-8", errors="replace")
    tail = "\n".join((p.stdout or "").strip().splitlines()[-2:])
    print(tail, flush=True)
    return p.returncode == 0


def one(variant, seed, epochs):
    run_dir = os.path.join(RUNS, f"seed{seed}_{variant}")
    ok = run([sys.executable, os.path.join(HERE, "train_lite.py"), "--variant", variant,
              "--seed", str(seed), "--epochs", str(epochs), "--out", run_dir])
    for ds, csv_name in DATASETS:
        ok &= run([sys.executable, os.path.join(HERE, "eval_run.py"), "--run", run_dir,
                   "--manifest", os.path.join(ROOT, "data", csv_name),
                   "--out", os.path.join(EVAL_ROOT, f"seed{seed}_{variant}", ds)])
    return ok


def aggregate(variant, ds, seeds):
    """Mean and standard deviation over seeds of the per-image metrics."""
    import csv
    import numpy as np
    rows = {}
    for s in seeds:
        f = os.path.join(EVAL_ROOT, f"seed{s}_{variant}", ds, "metrics.csv")
        if not os.path.exists(f):
            continue
        for r in csv.DictReader(open(f, encoding="utf-8")):
            rows.setdefault(r["pair_id"], []).append({k: float(v) for k, v in r.items() if k != "pair_id"})
    if not rows:
        return
    keys = list(next(iter(rows.values()))[0])
    out = os.path.join(SUMMARY_ROOT, f"{variant}_{ds}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "std", "n_seeds"])
        for k in keys:
            vals = np.array([d[k] for v in rows.values() for d in v])
            w.writerow([k, round(float(vals.mean()), 4), round(float(vals.std()), 4), len(seeds)])
    print("[lite] summary ->", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["lite_ir"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 36, 66])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    jobs = [(v, s) for s in args.seeds for v in args.variants]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(lambda j: one(j[0], j[1], args.epochs), jobs))
    failed = [f"{v}_s{s}" for (v, s), ok in zip(jobs, results) if not ok]
    os.makedirs(SUMMARY_ROOT, exist_ok=True)
    for v in args.variants:
        for ds, _ in DATASETS:
            aggregate(v, ds, args.seeds)
    json.dump({"variants": args.variants, "seeds": args.seeds, "epochs": args.epochs,
               "failed": failed, "elapsed_min": round((time.time() - t0) / 60, 1),
               "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(SUMMARY_ROOT, "lite_driver.json"), "w"), indent=2)
    print("[lite] ALL DONE failed=", failed, flush=True)


if __name__ == "__main__":
    main()
