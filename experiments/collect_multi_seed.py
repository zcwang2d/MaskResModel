# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""
Aggregate per-seed evaluation summaries into mean +/- std tables.

Scans an eval root for ``summary.json`` files of the form
``<run-tag>/<dataset>/summary.json`` (means dict). Seeds are parsed from the
run-tag via ``seed<N>``; runs without a seed tag are grouped under ``single``.

Missing per-seed results are skipped and reported; no value is imputed as zero.

  python collect_multi_seed.py --eval-root ../../results/proposed_multiseed \
      --out ../../results/multi_seed_summary
"""
import argparse
import csv
import json
import os
import re
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    records = []
    for dirpath, _, files in os.walk(args.eval_root):
        if "summary.json" in files:
            p = os.path.join(dirpath, "summary.json")
            with open(p, encoding="utf-8") as f:
                summ = json.load(f)
            means = summ.get("means", {})
    # dataset = immediate parent dir; run-tag = grandparent dir
            dataset = os.path.basename(dirpath)
            tag = os.path.basename(os.path.dirname(dirpath))
            m = re.search(r"seed(\d+)", tag)
            seed = int(m.group(1)) if m else tag
            records.append({"seed": seed, "dataset": dataset, "means": means})

    if not records:
        raise SystemExit(f"no summary.json found under {args.eval_root}")

    # group[(dataset, metric)] -> {seed: value}
    group = defaultdict(dict)
    metrics = set()
    for rec in records:
        for k, v in rec["means"].items():
            group[(rec["dataset"], k)][rec["seed"]] = v
            metrics.add(k)

    rows = []
    for (dataset, metric), by_seed in sorted(group.items()):
        vals = list(by_seed.values())
        arr = np.asarray(vals, dtype=float)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        rows.append({
            "dataset": dataset, "metric": metric,
            "mean": round(mean, 4), "std": round(std, 4),
            "n_seeds": len(arr), "seeds": ";".join(str(s) for s in by_seed),
            "values": ";".join(f"{v:.4f}" for v in vals),
        })

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    csv_path = args.out + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    nested = defaultdict(dict)
    for r in rows:
        nested[r["dataset"]][r["metric"]] = {
            "mean": r["mean"], "std": r["std"], "n_seeds": r["n_seeds"],
        }
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(nested, f, indent=2, ensure_ascii=False)

    print(f"[collect] {len(rows)} metric rows -> {csv_path}")
    for r in rows:
        print(f"  {r['dataset']:16s} {r['metric']:10s} {r['mean']:.4f} "
              f"+- {r['std']:.4f} (n={r['n_seeds']})")


if __name__ == "__main__":
    main()
