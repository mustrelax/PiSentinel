"""Detection accuracy by object size (R2, Reviewer 1).

Evaluates the deployed weights on a YOLO-format split (images/ + labels/, class 0 = drone)
at the deployment operating point (320 px input, confidence 0.25, NMS IoU 0.45) and reports,
for drone boxes binned by their width at the 640-px sensor width of the node,
recall at IoU >= 0.5, precision and AP@50 (all-point interpolation; as in COCO, a true
positive is counted in the bin of its ground-truth box, a false positive in the bin of
its own width).

Usage:  python3 paper/analysis/r2/size_eval.py --data <split dir> --out size_out
                [--model weights/pisentinel_v3_yolo11n-p2_320.pt]
"""
import argparse
import json
from pathlib import Path

import numpy as np

BINS = [(0, 24), (24, 32), (32, 48), (48, 10_000)]
NAMES = ["< 24 px", "24-32 px", "32-48 px", ">= 48 px"]
SENSOR_W = 640.0


def iou(a, b):
    xx1, yy1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    xx2, yy2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter + 1e-12)


def ap(scores, tp, n_gt):
    if n_gt == 0:
        return float("nan")
    o = np.argsort(-np.asarray(scores))
    tp = np.asarray(tp, float)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def main():
    root = Path(__file__).resolve().parents[3]
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--data", required=True, nargs="+", help="one or more split dirs")
    ap_.add_argument("--gt-drone-class", type=int, default=0, help="drone class id in the labels")
    ap_.add_argument("--out", default="size_out")
    ap_.add_argument("--model", default=str(root / "weights" / "pisentinel_v3_yolo11n-p2_320.pt"))
    ap_.add_argument("--conf", type=float, default=0.25)
    ap_.add_argument("--eval-conf", type=float, default=0.001, help="confidence floor for AP")
    a = ap_.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model, task="detect")
    imgs = sorted(p for d in a.data for p in (Path(d) / "images").glob("*")
                  if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    gt_w, matched_at = [], []                       # per GT drone box: width (sensor px), matched?
    det_w, det_s, det_tp = [], [], []               # per drone detection
    for p in imgs:
        lab = p.parent.parent / "labels" / (p.stem + ".txt")
        g = np.loadtxt(lab, ndmin=2) if lab.exists() and lab.stat().st_size else np.zeros((0, 5))
        r = model(str(p), verbose=False, conf=a.eval_conf, iou=0.45, imgsz=320)[0]
        H, W = r.orig_shape
        g = g[g[:, 0] == a.gt_drone_class] if len(g) else g
        gb = np.stack([(g[:, 1] - g[:, 3] / 2) * W, (g[:, 2] - g[:, 4] / 2) * H,
                       (g[:, 1] + g[:, 3] / 2) * W, (g[:, 2] + g[:, 4] / 2) * H], 1) if len(g) else np.zeros((0, 4))
        scale = SENSOR_W / W                         # widths expressed at the node's sensor resolution
        b = r.boxes
        keep = (b.cls.cpu().numpy().astype(int) == 0) if len(b) else np.zeros(0, bool)
        db = b.xyxy.cpu().numpy()[keep] if len(b) else np.zeros((0, 4))
        ds = b.conf.cpu().numpy()[keep] if len(b) else np.zeros(0)
        o = np.argsort(-ds)
        db, ds = db[o], ds[o]
        used = np.zeros(len(gb), bool)
        best_conf_match = np.full(len(gb), -1.0)
        for d, s in zip(db, ds):
            tp = 0
            if len(gb):
                ious = iou(d, gb)
                ious[used] = -1
                j = int(np.argmax(ious))
                if ious[j] >= 0.5:
                    used[j] = True
                    tp = 1
                    best_conf_match[j] = s
            # COCO-style: a true positive belongs to the size bin of its ground-truth box,
            # an unmatched detection to the bin of its own width
            w_ref = (gb[j, 2] - gb[j, 0]) if tp else (d[2] - d[0])
            det_w.append(w_ref * scale)
            det_s.append(float(s))
            det_tp.append(tp)
        for k in range(len(gb)):
            gt_w.append((gb[k, 2] - gb[k, 0]) * scale)
            matched_at.append(float(best_conf_match[k]))
    gt_w, matched_at = np.array(gt_w), np.array(matched_at)
    det_w, det_s, det_tp = np.array(det_w), np.array(det_s), np.array(det_tp)
    res = {"images": len(imgs), "gt_drones": int(len(gt_w)), "conf": a.conf, "bins": {}}
    for (lo, hi), name in zip(BINS, NAMES):
        gm = (gt_w >= lo) & (gt_w < hi)
        dm = (det_w >= lo) & (det_w < hi)
        dmc = dm & (det_s >= a.conf)
        res["bins"][name] = {
            "gt": int(gm.sum()),
            "recall_at_conf": float((matched_at[gm] >= a.conf).mean()) if gm.any() else None,
            "precision_at_conf": float(det_tp[dmc].mean()) if dmc.any() else None,
            "ap50": ap(det_s[dm], det_tp[dm], int(gm.sum())),
        }
    allc = det_s >= a.conf
    res["all"] = {"recall_at_conf": float((matched_at >= a.conf).mean()),
                  "precision_at_conf": float(det_tp[allc].mean()) if allc.any() else None,
                  "ap50": ap(det_s, det_tp, len(gt_w))}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "size_raw.npz", gt_w=gt_w, matched_at=matched_at, det_w=det_w, det_s=det_s, det_tp=det_tp)
    res["gt_width_percentiles"] = {q: float(np.percentile(gt_w, q)) for q in (5, 25, 50, 75, 95)}
    (out / "size_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
