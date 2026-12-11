# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""
Efficiency benchmark at native resolution (revised_20261120).

Measures per-image latency (mean/std), FPS, parameter count, FLOPs and peak
resident memory on the host CPU. This replaces any informal 256x256-only claim;
real embedded/edge-device timing still must be measured on the target hardware
and is left as a documented follow-up.

  python benchmark_efficiency.py --run ../runs/full \
      --image-ir <ir.png> --image-vis <vis.jpg> --runs 50 --out ../results/efficiency
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = str(_REPO_ROOT / "code")
import sys
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

from model_v2 import MaskResModelV2  # noqa: E402


def load_image_pair(ir_path, vis_path):
    ir = np.asarray(Image.open(ir_path).convert("L"))
    vis = np.asarray(Image.open(vis_path).convert("RGB"))
    ir_t = torch.from_numpy((ir / 255.0).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    vis_t = torch.from_numpy((vis / 255.0).astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    return ir_t, vis_t, (ir.shape[1], ir.shape[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training run with summary.json + checkpoints")
    ap.add_argument("--image-ir", required=True)
    ap.add_argument("--image-vis", required=True)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)

    with open(os.path.join(args.run, "summary.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    model = MaskResModelV2(cfg["ablation"])
    model.load_state_dict(torch.load(os.path.join(args.run, "checkpoints", "model_best.pth"),
                                     map_location="cpu"))
    model.eval()

    ir_t, vis_t, (w, h) = load_image_pair(args.image_ir, args.image_vis)

    # parameter count
    n_params = sum(p.numel() for p in model.parameters())

    # FLOPs (MACs) via thop
    try:
        from thop import profile
        macs, _ = profile(model, inputs=(ir_t, vis_t), verbose=False)
        gflops = round(2 * macs / 1e9, 4)
    except Exception as e:  # pragma: no cover - FLOPs are best-effort
        gflops = None
        print(f"[bench] FLOPs skipped: {e}")

    # warmup
    with torch.no_grad():
        for _ in range(args.warmup):
            model(ir_t, vis_t)

    lat = []
    with torch.no_grad():
        for _ in range(args.runs):
            t0 = time.perf_counter()
            model(ir_t, vis_t)
            lat.append(time.perf_counter() - t0)

    lat = np.asarray(lat) * 1000.0
    mean_ms = float(np.mean(lat))
    std_ms = float(np.std(lat, ddof=1)) if len(lat) > 1 else 0.0

    peak_rss_mb = None
    try:
        import psutil
        peak_rss_mb = round(psutil.Process().memory_info().peak_wset / (1024 ** 2), 2)
    except Exception as e:  # pragma: no cover
        print(f"[bench] peak memory skipped: {e}")

    result = {
        "run": args.run, "ablation": cfg["ablation"], "device": "cpu",
        "resolution": {"width": w, "height": h},
        "params": int(n_params), "params_M": round(n_params / 1e6, 4),
        "gflops": gflops,
        "latency_ms_mean": round(mean_ms, 3), "latency_ms_std": round(std_ms, 3),
        "fps": round(1000.0 / mean_ms, 3) if mean_ms > 0 else None,
        "peak_rss_mb": peak_rss_mb, "n_runs": args.runs, "warmup": args.warmup,
        "note": "Host CPU only. Target embedded/edge device timing must be measured "
                "on hardware before any deployment claim.",
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print("[bench] DONE:", json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
