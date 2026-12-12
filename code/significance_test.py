# -*- coding: utf-8 -*-
"""
Significance tests for per-image fusion metrics (addresses Reviewer 1/2:
the 32/54 and 17/40 win rates are not significant without a test).

Two tests are provided:
  * Wilcoxon signed-rank test  (paired, non-parametric; scipy.stats.wilcoxon)
  * Exact sign test            (binomial test on paired wins/losses)

Input: two equal-length lists of per-image metric values (method A vs B).
Output: p-values for both tests, plus win/tie/loss counts.

Usage (after per-image metric CSVs are available):
  python significance_test.py --a per_image_ours.csv --b per_image_tardal.csv \
      --metric SSIM_VIS
"""
import argparse
import csv
import sys

import numpy as np

try:
    from scipy import stats
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


def load_column(path, metric):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return np.array([float(r[metric]) for r in rows])


def sign_test(a, b):
    """Exact two-sided binomial sign test on paired differences."""
    diff = a - b
    wins = int(np.sum(diff > 1e-8))
    losses = int(np.sum(diff < -1e-8))
    ties = int(len(diff) - wins - losses)
    n = wins + losses
    if n == 0:
        p = 1.0
    else:
        # two-sided binomial: probability of observing <= min(wins,losses)
        k = min(wins, losses)
        p = 2.0 * float(stats.binom.cdf(k, n, 0.5)) if _HAS_SCIPY else float("nan")
        p = min(p, 1.0)
    return {"wins": wins, "losses": losses, "ties": ties, "p_sign": p}


def wilcoxon(a, b):
    if not _HAS_SCIPY:
        return {"p_wilcoxon": None, "note": "scipy unavailable"}
    diff = a - b
    if np.allclose(diff, 0):
        return {"p_wilcoxon": 1.0, "note": "all ties"}
    try:
        res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        return {"p_wilcoxon": float(res.pvalue), "note": "ok"}
    except Exception as e:
        return {"p_wilcoxon": None, "note": f"wilcoxon failed: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", help="per-image CSV for method A (proposed)")
    ap.add_argument("--b", help="per-image CSV for method B (baseline)")
    ap.add_argument("--metric", required=True, help="metric column to compare")
    args = ap.parse_args()

    a = load_column(args.a, args.metric)
    b = load_column(args.b, args.metric)
    assert len(a) == len(b), "length mismatch"

    st = sign_test(a, b)
    wx = wilcoxon(a, b)
    print(f"metric={args.metric} n={len(a)}")
    print(f"  sign test : wins={st['wins']} losses={st['losses']} ties={st['ties']} p={st['p_sign']:.4f}")
    print(f"  wilcoxon  : p={wx['p_wilcoxon']} {wx.get('note','')}")


if __name__ == "__main__":
    main()
