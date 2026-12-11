# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""
Detection evaluation with independent ground-truth boxes (revised_20261120).

Responds to reviewer concern that the previous detection claim relied on
pseudo-labels without independent annotation. This script computes precision,
recall and mAP@0.5 for three channels side by side: fused, IR-only, VIS-only,
against one shared hand-annotated GT set.

Inputs
------
--gt-csv       annotation CSV: pair_id,class,x1,y1,x2,y2 (pixel coords on the
               original image; see gt_annotation_template.csv)
--detector     trained detector weights (Ultralytics YOLO .pt)
--fused-dir / --ir-dir / --vis-dir  image folders matched by pair_id stem

The script fails loudly if GT or detector weights are missing; it never
invents detection numbers.

  python eval_detection.py --gt-csv gt_annotation_template.csv \
      --detector yolov8n.pt --fused-dir <fused> --ir-dir <ir> --vis-dir <vis> \
      --out ../results/detection
"""
import argparse
import csv
import json
import os

import numpy as np
from PIL import Image


def load_gt(path):
    gt = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            gt.setdefault(row["pair_id"], []).append(
                (row["class"].strip(),
                 float(row["x1"]), float(row["y1"]),
                 float(row["x2"]), float(row["y2"])))
    return gt


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / (ua + 1e-8)


def average_precision(scores, tp, n_gt):
    """VOC-style 11-point interpolated AP."""
    if n_gt == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores))
    tp = np.asarray(tp)[order]
    fp = 1 - tp
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / n_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-8)
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        mask = recall >= t
        p = precision[mask].max() if mask.any() else 0.0
        ap += p / 11.0
    return float(ap)


def evaluate(gt, preds):
    """Return P, R, mAP@0.5 and per-class AP for one channel."""
    classes = sorted({c for boxes in gt.values() for c, *_ in boxes})
    tp_total = fp_total = fn_total = 0
    ap_per_class = {}

    for cls in classes:
        gt_cls = {pid: [b for b in boxes if b[0] == cls] for pid, boxes in gt.items()}
        n_gt = sum(len(v) for v in gt_cls.values())
        scores, tp_flags = [], []
        for pid, gboxes in gt_cls.items():
            used = set()
            for pcls, conf, *pb in preds.get(pid, []):
                if pcls != cls:
                    continue
                best_iou, best_j = 0.0, -1
                for j, g in enumerate(gboxes):
                    v = iou(pb, g[1:])
                    if v > best_iou:
                        best_iou, best_j = v, j
                if best_iou >= 0.5 and best_j not in used:
                    used.add(best_j)
                    tp_flags.append(1)
                else:
                    tp_flags.append(0)
                scores.append(conf)
        n_pred = len(tp_flags)
    # match totals
        matched = sum(tp_flags)
        tp_total += matched
        fp_total += n_pred - matched
        fn_total += n_gt - matched
        ap_per_class[cls] = average_precision(scores, tp_flags, n_gt)

    precision = tp_total / max(tp_total + fp_total, 1)
    recall = tp_total / max(tp_total + fn_total, 1)
    mAP = float(np.mean(list(ap_per_class.values()))) if ap_per_class else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "mAP50": round(mAP, 4), "tp": tp_total, "fp": fp_total, "fn": fn_total,
            "n_gt": fn_total + tp_total, "ap_per_class": {k: round(v, 4) for k, v in ap_per_class.items()}}


def list_images(folder):
    out = {}
    if not folder or not os.path.isdir(folder):
        return out
    for fn in os.listdir(folder):
        if fn.lower().endswith((".png", ".jpg", ".jpeg")):
            out[os.path.splitext(fn)[0]] = os.path.join(folder, fn)
    return out


def run_channel(name, img_dir, gt, detector, conf):
    images = list_images(img_dir)
    if not images:
        print(f"[detect] {name}: no images under {img_dir}")
        return None
    preds = {}
    for pid, path in images.items():
        frame = np.asarray(Image.open(path).convert("RGB"))
        results = detector.predict(frame, conf=conf, verbose=False)
        boxes = results[0].boxes
        preds[pid] = []
        if boxes is not None and len(boxes):
            for xyxy, c, cf in zip(boxes.xyxy.cpu().numpy(),
                                   boxes.cls.cpu().numpy(),
                                   boxes.conf.cpu().numpy()):
                preds[pid].append((str(int(c)), float(cf), *[float(x) for x in xyxy]))
    metrics = evaluate(gt, preds)
    print(f"[detect] {name}: P={metrics['precision']:.4f} "
          f"R={metrics['recall']:.4f} mAP@0.5={metrics['mAP50']:.4f}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-csv", required=True)
    ap.add_argument("--detector", required=True, help="YOLO .pt weights")
    ap.add_argument("--fused-dir", default="")
    ap.add_argument("--ir-dir", default="")
    ap.add_argument("--vis-dir", default="")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if not os.path.exists(args.gt_csv):
        raise SystemExit(f"GT annotation CSV not found: {args.gt_csv}")
    if not os.path.exists(args.detector):
        raise SystemExit(f"detector weights not found: {args.detector}")

    gt = load_gt(args.gt_csv)
    if not gt:
        raise SystemExit("GT CSV contains no annotation rows.")

    from ultralytics import YOLO
    detector = YOLO(args.detector)

    channels = {"fused": args.fused_dir, "ir_only": args.ir_dir, "vis_only": args.vis_dir}
    results = {}
    for name, folder in channels.items():
        m = run_channel(name, folder, gt, detector, args.conf)
        if m is not None:
            results[name] = m

    if not results:
        raise SystemExit("no channel produced predictions; check image folders.")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    with open(args.out + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["channel", "precision", "recall", "mAP50", "tp", "fp", "fn", "n_gt"])
        for name, m in results.items():
            w.writerow([name, m["precision"], m["recall"], m["mAP50"],
                        m["tp"], m["fp"], m["fn"], m["n_gt"]])
    print(f"[detect] DONE -> {args.out}.json / .csv")


if __name__ == "__main__":
    main()
