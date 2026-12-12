# -*- coding: utf-8 -*-
"""
Generic inference + metrics for a training run folder (optimisation round 20261212).

Same outputs as code/eval_fusion.py (fused/*.png, metrics.csv, summary.json),
for a MaskResModelV2 run.

  python eval_run.py --run runs/seed42_lite_ir --manifest data/tno.csv --out OUT
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

from config import IMG_SIZE  # noqa: E402
from metrics import calculate_fusion_metrics  # noqa: E402
from imgio import imread_gray, imread_rgb, imwrite  # noqa: E402
from model_v2 import MaskResModelV2  # noqa: E402


def load_model(run, device):
    with open(os.path.join(run, "summary.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    model = MaskResModelV2(cfg["ablation"])
    model.load_state_dict(torch.load(os.path.join(run, "checkpoints", "model_best.pth"),
                                     map_location=device))
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(os.path.join(args.out, "fused"), exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.run, device)
    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    timing, results = [], []
    with torch.no_grad():
        for i, r in enumerate(rows):
            ir = cv2.resize(imread_gray(r["ir_path"]), IMG_SIZE)
            vis = cv2.resize(imread_rgb(r["vis_path"]), IMG_SIZE)
            ir_t = torch.from_numpy((ir / 255.0).astype(np.float32))[None, None].to(device)
            vis_t = torch.from_numpy((vis / 255.0).astype(np.float32)).permute(2, 0, 1)[None].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            fused, _, _ = model(ir_t, vis_t)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timing.append(time.perf_counter() - t0)
            f_u8 = (np.clip(fused.squeeze(0).permute(1, 2, 0).cpu().numpy(), 0, 1) * 255).astype(np.uint8)
            imwrite(os.path.join(args.out, "fused", f"{r['pair_id']}.png"), f_u8)
            results.append({"pair_id": r["pair_id"], **calculate_fusion_metrics(f_u8, vis, ir)})
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    keys = ["EN", "SD", "SF", "SSIM_VIS", "SSIM_IR", "MI"]
    summary = {"run": args.run, "manifest": args.manifest, "n_pairs": len(results),
               "device": str(device),
               "means": {k: round(float(np.mean([x[k] for x in results])), 4) for k in keys},
               "inference_ms_mean": round(float(np.mean(timing)) * 1000, 3),
               "inference_ms_std": round(float(np.std(timing)) * 1000, 3)}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8"), indent=2)
    print(f"[eval-run] DONE -> {args.out} | {summary['means']}", flush=True)


if __name__ == "__main__":
    main()
