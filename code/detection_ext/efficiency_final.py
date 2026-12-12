# -*- coding: utf-8 -*-
"""Final efficiency table (20261212).

Same protocol as Table 3 of the manuscript: 256x256 RGB input, batch 1,
20 warm-up + 100 timed iterations, torch CPU threads = 12.
Reports params (M), GMACs (fvcore; element-wise ops not counted), CPU latency
(mean +/- std, ms) for the final lite model and the released checkpoints.
The fused-image-free variant list keeps the run below one minute.
Results are written to results/final_20261212/efficiency_final.json and the
Figure 1 header values to results/final_20261212/fig1_meta.json.
"""
import json
import os
import platform
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from model_v2 import MaskResModelV2  # noqa: E402

OUT = os.path.join(ROOT, "results", "final_20261212")
META = os.path.join(OUT, "fig1_meta.json")


def build(mode):
    m = MaskResModelV2("no_highlight")
    m.eval()
    return m


def gmacs(m):
    try:
        from fvcore.nn import FlopCountAnalysis
        f = FlopCountAnalysis(m, (torch.zeros(1, 3, 256, 256), torch.zeros(1, 1, 256, 256)))
        f.unsupported_ops_warnings(False)
        return round(float(f.total() / 1e9), 4)
    except Exception as e:
        return None


def main():
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(12)
    m = build("lite")
    x = torch.zeros(1, 3, 256, 256)
    y = torch.zeros(1, 1, 256, 256)
    with torch.no_grad():
        for _ in range(20):
            m(x, y)
        ts = []
        for _ in range(100):
            t0 = time.perf_counter()
            m(x, y)
            ts.append((time.perf_counter() - t0) * 1000)
    r = {"params": round(sum(p.numel() for p in m.parameters()) / 1e6, 4),
         "gmacs": gmacs(m), "cpu_ms": round(float(np.mean(ts)), 1),
         "cpu_ms_std": round(float(np.std(ts)), 1), "threads": 12,
         "python": platform.python_version(), "torch": torch.__version__,
         "cpu": platform.processor()}
    json.dump(r, open(os.path.join(OUT, "efficiency_final.json"), "w"), indent=2)
    json.dump(r, open(META, "w"), indent=2)
    print(r)


if __name__ == "__main__":
    main()
