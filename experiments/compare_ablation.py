# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""
Compare the full model against the no_highlight ablation from aggregated
multi-seed summary CSVs produced by ``collect_multi_seed.py``.

All six reported metrics are higher-is-better (EN/SD/SF/SSIM_VIS/SSIM_IR/MI).
The comparison is read-only: it does not retrain or re-evaluate anything.

  python compare_ablation.py \
      --full  ../../results/multi_seed_summary/full.csv \
      --ablation ../../results/multi_seed_summary/no_highlight.csv \
      --out   ../../results/multi_seed_summary/full_vs_no_highlight.csv
"""
import argparse
import csv
import os


def load(csv_path):
    out = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[(row["dataset"], row["metric"])] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--ablation", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    full = load(args.full)
    abl = load(args.ablation)
    keys = sorted(set(full) & set(abl))
    if not keys:
        raise SystemExit("no shared dataset/metric rows between the two CSVs")

    rows = []
    for dataset, metric in keys:
        fr, ar = full[(dataset, metric)], abl[(dataset, metric)]
        fm, fs = float(fr["mean"]), float(fr["std"])
        am, ast = float(ar["mean"]), float(ar["std"])
        delta = fm - am  # full - ablation; >0 favors full
        winner = "full" if delta > 0 else ("ablation" if delta < 0 else "tie")
        rows.append({
            "dataset": dataset,
            "metric": metric,
            "full_mean": round(fm, 4),
            "full_std": round(fs, 4),
            "ablation_mean": round(am, 4),
            "ablation_std": round(ast, 4),
            "delta_full_minus_ablation": round(delta, 4),
            "better_side": winner,
        })

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"[compare] {len(rows)} rows -> {args.out}")
    for r in rows:
        print(f"  {r['dataset']:16s} {r['metric']:10s} "
              f"full {r['full_mean']:.4f} vs abl {r['ablation_mean']:.4f} "
              f"(delta {r['delta_full_minus_ablation']:+.4f}, {r['better_side']})")


if __name__ == "__main__":
    main()
