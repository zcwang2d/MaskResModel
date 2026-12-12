# -*- coding: utf-8 -*-
"""Supplementary studies for the final model (lite_ir), 20261212.

1. learned fusion scalars sigma(w_r), beta = sigma(w_ir) of the three seeds;
2. mean weighted value and share of each loss term on the two test sets;
3. inference-stage sensitivity of the fusion metrics to sigma(w_r) and beta
   (trained weights fixed, one scalar overridden at a time).

Output: results/final_20261212/supp_study.json
"""
import csv
import json
import os
import sys

import cv2
import numpy as np
import torch
import fusion_metrics as fm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = os.path.join(ROOT, "experiments")
CODE = os.path.join(ROOT, "code")
for p in (EXP, CODE):
    sys.path.insert(0, p)
from model_v2 import MaskResModelV2  # noqa: E402
from loss_lite import LiteLoss  # noqa: E402
from metrics_fixed import calculate_fusion_metrics  # noqa: E402
from config import IMG_SIZE  # noqa: E402
from imgio import imread_gray, imread_rgb  # noqa: E402

OUT = os.path.join(ROOT, "results", "final_20261212", "supp_study.json")
DATASETS = {"tno": "tno.csv", "roadscene_test": "roadscene_test.csv"}
W = {"w_mask": 1.0, "w_bg": 0.6, "w_ir": 0.6, "w_res": 0.05}


def load(seed):
    m = MaskResModelV2("no_highlight")
    m.load_state_dict(torch.load(os.path.join(ROOT, "runs", f"seed{seed}_lite_ir", "checkpoints",
                                              "model_best.pth"), map_location="cpu"))
    return m.eval()


def pairs(ds):
    out = []
    for r in csv.DictReader(open(os.path.join(ROOT, "data", DATASETS[ds]), encoding="utf-8")):
        ir = cv2.resize(imread_gray(r["ir_path"]), IMG_SIZE)
        vis = cv2.resize(imread_rgb(r["vis_path"]), IMG_SIZE)
        out.append((torch.from_numpy((ir / 255.0).astype(np.float32))[None, None],
                    torch.from_numpy((vis / 255.0).astype(np.float32).transpose(2, 0, 1)[None]),
                    ir, vis))
    return out


def metrics(f_u8, ir, vis):
    g = cv2.cvtColor(f_u8, cv2.COLOR_RGB2GRAY)
    m = calculate_fusion_metrics(f_u8, vis, ir)
    return {"EN": m["EN"], "SD": m["SD"], "MI": m["MI"], "SSIM_VIS": m["SSIM_VIS"], "SSIM_IR": m["SSIM_IR"],
            "VIF": fm.VIF_Sheikh(ir, cv2.cvtColor(vis, cv2.COLOR_RGB2GRAY), g),
            "Qabf": fm.Q_ABF(ir, cv2.cvtColor(vis, cv2.COLOR_RGB2GRAY), g)}


def main():
    torch.set_num_threads(4)
    res = {"scalars": {}, "loss_terms": {}, "sensitivity": {}}
    models = {}
    for s in (42, 36, 66):
        models[s] = load(s)
        res["scalars"][f"seed{s}"] = {"sigma_wr": round(float(torch.sigmoid(models[s].res_w)), 4),
                                      "beta": round(float(torch.sigmoid(models[s].ir_w)), 4)}
    model = models[42]
    crit = LiteLoss(**W)
    data = {ds: pairs(ds) for ds in DATASETS}
    with torch.no_grad():
        # 2. loss-term shares
        for ds, ps in data.items():
            acc = {k: [] for k in W}
            for ir_t, vis_t, _, _ in ps:
                f, m, r = model(ir_t, vis_t)
                _, l_mask, reg, l_bg, l_ir, _ = crit(ir_t, vis_t, m, r, f)
                for k, v in (("w_mask", l_mask), ("w_bg", l_bg), ("w_ir", l_ir), ("w_res", reg)):
                    acc[k].append(float(v) * W[k])
            mean = {k: float(np.mean(v)) for k, v in acc.items()}
            tot = sum(mean.values())
            res["loss_terms"][ds] = {"weighted_mean": {k: round(v, 6) for k, v in mean.items()},
                                     "share": {k: round(100 * v / tot, 1) for k, v in mean.items()}}
            print("[supp] loss terms", ds, res["loss_terms"][ds]["share"], flush=True)
        # 3. sensitivity
        base_wr, base_ir = float(model.res_w), float(model.ir_w)
        for ds, ps in data.items():
            for name, param, values in (("sigma_wr", "res_w", [0.10, 0.30, 0.50, 0.70, 0.90]),
                                        ("beta", "ir_w", [0.20, 0.35, 0.50, 0.65, 0.80])):
                rows = []
                for v in values:
                    setattr(model, param, torch.nn.Parameter(torch.logit(torch.tensor(float(v)))))
                    ms = []
                    for ir_t, vis_t, ir, vis in ps:
                        f, _, _ = model(ir_t, vis_t)
                        f_u8 = (f[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        ms.append(metrics(f_u8, ir, vis))
                    rows.append({"value": v, **{k: round(float(np.mean([x[k] for x in ms])), 4) for k in ms[0]}})
                    print("[supp]", ds, name, rows[-1], flush=True)
                res["sensitivity"].setdefault(ds, {})[name] = {"trained": round(float(torch.sigmoid(
                    torch.tensor(base_wr if param == "res_w" else base_ir))), 4), "rows": rows}
                setattr(model, param, torch.nn.Parameter(torch.tensor(base_wr if param == "res_w" else base_ir)))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=2)
    print("[supp] written ->", OUT, res["scalars"])


if __name__ == "__main__":
    main()
