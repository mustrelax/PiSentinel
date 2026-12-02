"""False alarms per hour on recordings that contain no UAV (R2, Reviewer 1).

Runs the deployed detector (same weights, 320 px input, confidence 0.25) and the release
tracker on a video recorded with the node camera, and counts
  - drone-class detections and frames with at least one drone detection,
  - confirmed drone tracks (a confirmed track is what the pan-tilt can lock onto),
  - detections of the non-UAV classes (bird, airplane, helicopter),
per hour of video.  Every confirmed track is saved as an image crop so that the recording can
be checked for real UAVs (a recording that contains UAVs is not a negative sequence).

Usage (on the Pi or a PC with ultralytics installed), from the repository root:
  python3 paper/analysis/r2/fa_eval.py --video sky.mp4 --out fa_out \
          [--model models/pisentinelv3n320_p2_ncnn_model] [--fps 30]
"""
import argparse
import contextlib
import io
import json
import sys
import types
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="fa_out")
    ap.add_argument("--model", default=str(ROOT / config.MODEL_PATH))
    ap.add_argument("--conf", type=float, default=config.SEARCH_CONF_THRESHOLD)
    ap.add_argument("--fps", type=float, default=0, help="override the video frame rate")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model, task="detect")
    out = Path(a.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    fps = a.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    mot = MultiObjectTracker()
    n = 0
    det_by_class = {0: 0, 1: 0, 2: 0, 3: 0}
    frames_with_drone = 0
    confirmed = {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[1] != config.FRAME_WIDTH or frame.shape[0] != config.FRAME_HEIGHT:
            frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
        n += 1
        CLOCK.t = n / fps
        r = model(frame, verbose=False, conf=a.conf, imgsz=320)[0]
        boxes = r.boxes.xyxy.cpu().numpy().astype(int).tolist() if len(r.boxes) else []
        confs = r.boxes.conf.cpu().numpy().tolist() if len(r.boxes) else []
        cls = r.boxes.cls.cpu().numpy().astype(int).tolist() if len(r.boxes) else []
        for c in cls:
            det_by_class[c] = det_by_class.get(c, 0) + 1
        drone = [(b, s) for b, s, c in zip(boxes, confs, cls) if c == 0]
        frames_with_drone += int(bool(drone))
        with contextlib.redirect_stdout(io.StringIO()):
            mot.update([b for b, _ in drone], [s for _, s in drone])
        for t in mot.tracks:
            if t.state == t.CONFIRMED and t.track_id not in confirmed:
                x1, y1, x2, y2 = [int(v) for v in t.get_predicted_box()]
                pad = 30
                crop = frame[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
                name = f"track{t.track_id:04d}_t{CLOCK.t:08.1f}s.png"
                if crop.size:
                    cv2.imwrite(str(out / "crops" / name), crop)
                confirmed[t.track_id] = {"t_s": round(CLOCK.t, 1), "crop": name}
        if n % (int(fps) * 60) == 0:
            print(f"{n / fps / 60:.0f} min: {len(confirmed)} confirmed drone tracks", flush=True)
    hours = n / fps / 3600
    res = {"video": a.video, "frames": n, "fps": fps, "hours": hours, "conf": a.conf,
           "drone_detections": det_by_class[0], "frames_with_drone_detection": frames_with_drone,
           "detections_by_class": {"drone": det_by_class[0], "bird": det_by_class[1],
                                   "airplane": det_by_class[2], "helicopter": det_by_class[3]},
           "confirmed_drone_tracks": len(confirmed),
           "per_hour": {"drone_detections": det_by_class[0] / hours if hours else None,
                        "frames_with_drone_detection": frames_with_drone / hours if hours else None,
                        "confirmed_drone_tracks": len(confirmed) / hours if hours else None},
           "confirmed_tracks": confirmed}
    (out / "fa_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "confirmed_tracks"}, indent=1))


if __name__ == "__main__":
    main()
