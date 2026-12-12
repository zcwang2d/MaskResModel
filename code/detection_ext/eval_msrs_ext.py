# -*- coding: utf-8 -*-
"""Labeled MSRS detection evaluation (COCO boxes, YOLOv8n, mAP) for extra methods.

Detector, weights and inference parameters are identical to
code/eval_msrs_detection.py (imgsz 640, conf 0.001, iou 0.7, max_det 300,
classes person/bicycle/car, no fine-tuning). All methods of one run share the
same detector process, so the numbers are internally consistent.

  python eval_msrs_ext.py --methods ClosedForm TAMFuse_s42 ...
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import ultralytics
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "results", "detection_msrs")
FUSED = os.path.join(OUT_DIR, "fused")
WEIGHTS = os.path.join(ROOT, "data", "yolov8n.pt")
GT = os.path.join(ROOT, "data", "msrs_detection_coco.json")
MSRS = os.path.join(ROOT, "data", "MSRS", "detection")
OLD_FUSED = os.path.join(ROOT, "results", "legacy_fused")
PARAMETERS = {"imgsz": 640, "conf": 0.001, "iou": 0.7, "max_det": 300}
CLASS_NAMES = {1: "person", 2: "bicycle", 3: "car"}
EXTERNAL = {"Visible": os.path.join(MSRS, "vi"), "Infrared": os.path.join(MSRS, "ir"),
            "CDDFuse": os.path.join(OLD_FUSED, "CDDFuse"), "LegacyFull": os.path.join(OLD_FUSED, "Ours")}
_SWEEP = os.path.join(ROOT, "results", "rule_sweep")
if os.path.isdir(_SWEEP):
    for _d in os.listdir(_SWEEP):
        if os.path.isdir(os.path.join(_SWEEP, _d, "msrs")):
            EXTERNAL["rule_" + _d] = os.path.join(_SWEEP, _d, "msrs")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as s:
        for b in iter(lambda: s.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def category_ap(ev, k, thr=None):
    p = ev.eval["precision"]
    v = p[:, :, k, 0, -1] if thr is None else p[thr, :, k, 0, -1]
    v = v[v > -1]
    return float(np.mean(v)) if v.size else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--out", default="detection_results.json")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    gt = json.load(open(GT, encoding="utf-8"))
    ids = [im["id"] for im in gt["images"]]
    names = {im["id"]: im["file_name"] for im in gt["images"]}
    coco_gt = COCO(GT)
    model = YOLO(WEIGHTS)
    results = {}
    for m in args.methods:
        folder = EXTERNAL.get(m, os.path.join(FUSED, m))
        preds = []
        t0 = time.time()
        for i in ids:
            path = os.path.join(folder, names[i])
            if not os.path.exists(path):
                sys.exit(f"missing {path}")
            with Image.open(path) as im:
                image = im.convert("RGB")
            r = model.predict(source=image, device=args.device, verbose=False, save=False, **PARAMETERS)[0]
            boxes = r.boxes.xyxy.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy().astype(int)
            scores = r.boxes.conf.cpu().numpy()
            for box, c, s in zip(boxes, classes, scores):
                if c not in (0, 1, 2):
                    continue
                x1, y1, x2, y2 = map(float, box)
                preds.append({"image_id": i, "category_id": int(c) + 1,
                              "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
        dt = coco_gt.loadRes(preds)
        ev = COCOeval(coco_gt, dt, "bbox")
        ev.params.imgIds = ids
        ev.params.catIds = list(CLASS_NAMES)
        ev.params.maxDets = [1, 10, 100]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        per = {}
        for k, (cid, nm) in enumerate(CLASS_NAMES.items()):
            per[nm] = {"AP50_95": category_ap(ev, k), "AP50": category_ap(ev, k, 0)}
        results[m] = {"mAP50_95": float(ev.stats[0]), "mAP50": float(ev.stats[1]),
                      "mAP75": float(ev.stats[2]), "per_class": per, "predictions": len(preds)}
        print(f"[msrs-eval] {m}: mAP50-95 {ev.stats[0]:.4f} mAP50 {ev.stats[1]:.4f} "
              f"personAP50 {per['person']['AP50']:.4f} carAP50 {per['car']['AP50']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    out = os.path.join(OUT_DIR, args.out)
    json.dump({"protocol": "Identical to eval_msrs_detection.py: COCO-pretrained YOLOv8n, no "
                           "fine-tuning, grayscale fused luminance as RGB input",
               "ultralytics_version": ultralytics.__version__,
               "weights_sha256": sha256(WEIGHTS), "parameters": PARAMETERS, "device": args.device,
               "images": len(ids), "annotations": len(gt["annotations"]),
               "results": results}, open(out, "w", encoding="utf-8"), indent=2)
    with open(out.replace(".json", ".csv"), "w", newline="", encoding="utf-8") as s:
        w = csv.writer(s)
        w.writerow(["Method", "mAP50_95", "mAP50", "mAP75", "Person_AP50", "Car_AP50",
                    "Person_AP50_95", "Car_AP50_95"])
        for m, r in results.items():
            w.writerow([m, r["mAP50_95"], r["mAP50"], r["mAP75"], r["per_class"]["person"]["AP50"],
                        r["per_class"]["car"]["AP50"], r["per_class"]["person"]["AP50_95"],
                        r["per_class"]["car"]["AP50_95"]])
    print("[msrs-eval] written ->", out)


if __name__ == "__main__":
    main()
