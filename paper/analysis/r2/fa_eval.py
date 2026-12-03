"""False alarms on video that contains no UAV (R2, Reviewer 1).

Runs the deployed detector (same weights, 320 px input, confidence 0.25) and the release
tracker (drone class only, TRACK_CLASS_IDS) on one video or on every video of a folder.
Each video is processed with a fresh tracker.  Counted per hour of video:
  - drone-class detections and frames with at least one drone detection,
  - confirmed drone tracks (a confirmed track is what the pan-tilt can lock onto),
  - detections of the non-UAV classes (bird, airplane, helicopter).
Every confirmed track is saved as an image crop for inspection.  If the file names carry a
class tag (e.g. V_BIRD_012.mp4 of the multi-sensor drone detection dataset), results are
also broken down by that tag.

Usage, from the repository root:
  python paper/analysis/r2/fa_eval.py --video sky.mp4 --out fa_out
  python paper/analysis/r2/fa_eval.py --video-dir <folder with .mp4> --out fa_out \
          [--model weights/pisentinel_v3_yolo11n-p2_320.pt]
"""
import argparse
import contextlib
import io
import json
import sys
import types
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

pkg = types.ModuleType("tracking")              # avoid tracking/__init__ (camera stack)
pkg.__path__ = [str(ROOT / "tracking")]
sys.modules["tracking"] = pkg
import tracking.track as track_mod  # noqa: E402
from tracking.multi_tracker import MultiObjectTracker  # noqa: E402

CLOCK = types.SimpleNamespace(t=0.0)
track_mod.time = types.SimpleNamespace(monotonic=lambda: CLOCK.t)
CLASSES = {0: "drone", 1: "bird", 2: "airplane", 3: "helicopter"}


def tag_of(path):
    parts = Path(path).stem.split("_")
    return parts[1].lower() if len(parts) >= 3 else "all"


def fit_frame(frame, keep_aspect):
    W, H = config.FRAME_WIDTH, config.FRAME_HEIGHT
    if frame.shape[1] == W and frame.shape[0] == H:
        return frame
    if not keep_aspect:
        return cv2.resize(frame, (W, H))
    s = min(W / frame.shape[1], H / frame.shape[0])
    f = cv2.resize(frame, (round(frame.shape[1] * s), round(frame.shape[0] * s)))
    top = (H - f.shape[0]) // 2
    left = (W - f.shape[1]) // 2
    return cv2.copyMakeBorder(f, top, H - f.shape[0] - top, left, W - f.shape[1] - left,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def run_video(path, model, conf, out, fps_override=0, keep_aspect=False):
    cap = cv2.VideoCapture(str(path))
    fps = fps_override or cap.get(cv2.CAP_PROP_FPS) or 30.0
    mot = MultiObjectTracker()
    CLOCK.t = 0.0
    n = 0
    det = defaultdict(int)
    frames_with_drone = 0
    confirmed = []
    seen = set()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = fit_frame(frame, keep_aspect)
        n += 1
        CLOCK.t = n / fps
        r = model(frame, verbose=False, conf=conf, imgsz=320)[0]
        boxes = r.boxes.xyxy.cpu().numpy().astype(int).tolist() if len(r.boxes) else []
        confs = r.boxes.conf.cpu().numpy().tolist() if len(r.boxes) else []
        cls = r.boxes.cls.cpu().numpy().astype(int).tolist() if len(r.boxes) else []
        for c in cls:
            det[CLASSES.get(c, str(c))] += 1
        drone = [(b, s) for b, s, c in zip(boxes, confs, cls) if c in (config.TRACK_CLASS_IDS or [0])]
        frames_with_drone += int(bool(drone))
        with contextlib.redirect_stdout(io.StringIO()):
            mot.update([b for b, _ in drone], [s for _, s in drone])
        for t in mot.tracks:
            if t.state == t.CONFIRMED and t.track_id not in seen:
                seen.add(t.track_id)
                x1, y1, x2, y2 = [int(v) for v in t.get_predicted_box()]
                pad = 30
                crop = frame[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
                name = f"{Path(path).stem}_track{t.track_id:03d}_t{CLOCK.t:05.1f}s.png"
                if crop.size:
                    cv2.imwrite(str(out / "crops" / name), crop)
                confirmed.append({"video": Path(path).name, "t_s": round(CLOCK.t, 1), "crop": name})
    return {"frames": n, "seconds": n / fps, "detections": dict(det),
            "frames_with_drone": frames_with_drone, "confirmed": confirmed}


def summarise(rs):
    s = sum(r["seconds"] for r in rs)
    h = s / 3600 if s else float("nan")
    det = defaultdict(int)
    for r in rs:
        for k, v in r["detections"].items():
            det[k] += v
    conf = sum(len(r["confirmed"]) for r in rs)
    fwd = sum(r["frames_with_drone"] for r in rs)
    frames = sum(r["frames"] for r in rs)
    return {"videos": len(rs), "minutes": s / 60, "frames": frames,
            "detections_by_class": dict(det),
            "frames_with_drone_detection": fwd,
            "frac_frames_with_drone_detection": fwd / frames if frames else None,
            "videos_with_confirmed_track": sum(bool(r["confirmed"]) for r in rs),
            "confirmed_drone_tracks": conf,
            "per_hour": {"drone_detections": det.get("drone", 0) / h,
                         "confirmed_drone_tracks": conf / h}}


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--video")
    g.add_argument("--video-dir")
    ap.add_argument("--out", default="fa_out")
    ap.add_argument("--model", default=str(ROOT / "weights" / "pisentinel_v3_yolo11n-p2_320.pt"))
    ap.add_argument("--conf", type=float, default=config.SEARCH_CONF_THRESHOLD)
    ap.add_argument("--fps", type=float, default=0, help="override the video frame rate")
    ap.add_argument("--keep-aspect", action="store_true",
                    help="scale to the node frame size keeping the aspect ratio (black bars)")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model, task="detect")
    out = Path(a.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    vids = [Path(a.video)] if a.video else sorted(Path(a.video_dir).glob("*.mp4"))
    per = {}
    for i, v in enumerate(vids):
        per[v.name] = run_video(v, model, a.conf, out, a.fps, a.keep_aspect)
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(vids)} videos", flush=True)
    by_tag = defaultdict(list)
    for name, r in per.items():
        by_tag[tag_of(name)].append(r)
    res = {"model": Path(a.model).name, "conf": a.conf, "imgsz": 320,
           "all": summarise(list(per.values())),
           "by_tag": {k: summarise(v) for k, v in sorted(by_tag.items())},
           "confirmed_tracks": [c for r in per.values() for c in r["confirmed"]],
           "per_video": {k: {kk: vv for kk, vv in r.items() if kk != "confirmed"} | {"confirmed": len(r["confirmed"])}
                         for k, r in per.items()}}
    (out / "fa_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"all": res["all"], "by_tag": res["by_tag"]}, indent=1))


if __name__ == "__main__":
    main()
