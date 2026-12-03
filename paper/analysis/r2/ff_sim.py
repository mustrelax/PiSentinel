"""PID with and without velocity feed-forward in the closed-loop pan-tilt simulation (R2).

Uses the numerical replica of the released control law, the released tracker and the camera
/ detection model of closed_loop.py, with a single UAV on scripted trajectories and known truth:
  sweep    sinusoidal azimuth sweep (amplitude 30 deg), peak angular rates 5, 10, 15, 20 deg/s
  reversal constant-rate legs (8 or 15 deg/s) with abrupt direction reversals every 3-5 s
Each condition is run with K_ff = 0.85 (released) and K_ff = 0 on the same 20 trajectories and
detection noise.  Delay profiles: 1 frame without latency compensation (direct camera), and 6 frames (200 ms)
with the 200-ms predict-ahead of the deployed simulation-fed profile.

Metrics from the true target position in the image: median / 95th-percentile error, fraction
of frames with the target inside the 40-px dead zone, fraction of frames with the target
outside the image (loss), and for reversals the time until the error is back below 40 px.

Usage: python -I ff_sim.py <R1 tracker_ablation dir> <PiSentinel root> <out dir> [n_seeds]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
N_SEEDS = int(sys.argv[4]) if len(sys.argv) > 4 else 20
sys.argv = sys.argv[:4] + ["1"]
import closed_loop as CL  # noqa: E402

C, TRK, cfg = CL.C, CL.TRK, CL.cfg
CL.K = 1                                          # single UAV for detect()
W, H, RHO, FPS = CL.W, CL.H, CL.RHO, CL.FPS
OUT = Path(sys.argv[3])
T = 900


def trajectory(kind, rate, rng):
    t = np.arange(T) / FPS
    el = 90 + 4 * np.sin(2 * np.pi * t / rng.uniform(12, 18) + rng.uniform(0, 6.28))
    if kind == "sweep":
        A = 30.0
        w = rate / A                                  # peak rate = A * w (rad -> deg/s)
        az = 90 + A * np.sin(w * t + rng.uniform(0, 6.28))
        rev = []
    else:
        az = np.zeros(T)
        az[0] = 90 + rng.uniform(-5, 5)
        s = rng.choice([-1, 1])
        nxt = int(rng.uniform(3, 5) * FPS)
        rev = []
        for i in range(1, T):
            if i == nxt:
                s = -s
                rev.append(i)
                nxt = i + int(rng.uniform(3, 5) * FPS)
            az[i] = az[i - 1] + s * rate / FPS
    return az, el, rev


def run(kind, rate, seed, kff, delay, comp_s=0.0):
    rng = np.random.default_rng(seed)
    az, el, rev = trajectory(kind, rate, rng)
    size = rng.uniform(14, 20)
    det_rng = np.random.default_rng(seed + 7)
    cfg.FF_GAIN_PAN = cfg.FF_GAIN_TILT = kff
    pan, tilt = az[0], el[0]
    cmd = np.array([pan, tilt])
    ctrl = CL.Controller()
    C.CLOCK.t = 0.0
    trk = C.ReleaseTracker(SWARM_MODE_ENABLED=True, LATENCY_COMPENSATION_ENABLED=False)
    lock = None
    queue = [None] * delay
    err, out = [], []
    for i in range(T):
        ix = W / 2 + RHO * (az[i] - pan)
        iy = H / 2 - RHO * (el[i] - tilt)
        d, _ = CL.detect(det_rng, np.array([ix]), np.array([iy]), np.array([size]))
        err.append(np.hypot(ix - W / 2, iy - H / 2))
        out.append(not (0 <= ix < W and 0 <= iy < H))
        trk.update(d, None, 1 / FPS)
        mot = trk.mot
        conf = [t for t in mot.tracks if t.state == TRK.Track.CONFIRMED]
        ids = {t.track_id: t for t in mot.tracks if t.state in (t.CONFIRMED, t.LOST)}
        fresh = [t for t in conf if t.time_since_update <= cfg.STALE_TRACK_FRAMES]
        stale = lock in ids and (ids[lock].state == ids[lock].LOST
                                 or ids[lock].time_since_update > cfg.STALE_TRACK_FRAMES)
        if lock not in ids or (stale and fresh):
            pool = fresh or conf
            lock = min(pool, key=lambda t: np.hypot(t.kf.x[0] - W / 2, t.kf.x[1] - H / 2)).track_id \
                if pool else None
            ctrl.reset()
        u = None
        if lock is not None:
            t = ids[lock]
            sf = 1.0
            if t.state == t.LOST or t.time_since_update > cfg.STALE_TRACK_FRAMES:
                sf = 0.0 if t.hits < 10 else (0.1 if t.get_average_speed() < 5.0 * FPS else 0.3)
            vx, vy = float(t.kf.x[2]), float(t.kf.x[3])
            # latency compensation of the release: aim at the position predicted comp_s ahead
            u = ctrl.step((float(t.kf.x[0]) + vx * comp_s, float(t.kf.x[1]) + vy * comp_s), (vx, vy),
                          1 / FPS, sf)
        queue.append(u)
        a = queue.pop(0)
        if a is not None:
            cmd = cmd + np.array([a[0], -a[1]])
        pan += 0.5 * (cmd[0] - pan)
        tilt += 0.5 * (cmd[1] - tilt)
    err, out = np.array(err), np.array(out)
    rec = []
    for r in rev:
        seg = err[r:r + int(3 * FPS)]
        above = np.where(seg > 40)[0]
        rec.append((above[-1] + 1) / FPS if len(above) else 0.0)
    return {"median_px": float(np.median(err)), "p95_px": float(np.percentile(err, 95)),
            "rms_px": float(np.sqrt(np.mean(np.minimum(err, 400) ** 2))),
            "within40": float((err <= 40).mean()), "lost_frac": float(out.mean()),
            "recovery_s": float(np.mean(rec)) if rec else None}


def main():
    conds = [("sweep", r) for r in (5, 10, 15, 20)] + [("reversal", r) for r in (8, 15)]
    res = []
    summary = {}
    # (loop delay in frames, latency-compensation horizon in s): direct camera without
    # compensation; simulation-fed profile of the deployed system (200 ms delay, 200 ms ahead)
    for delay, comp in ((1, 0.0), (2, 0.0), (3, 0.0)):
        for kind, rate in conds:
            key = f"{kind}_{rate}dps_delay{delay}"
            rows = {}
            for kff in (0.85, 0.0):
                rows[kff] = [run(kind, rate, 7000 + s, kff, delay, comp) for s in range(N_SEEDS)]
                for s, r in enumerate(rows[kff]):
                    res.append({"cond": key, "kff": kff, "seed": s, **r})
            e = {}
            for m in ("median_px", "p95_px", "rms_px", "within40", "lost_frac", "recovery_s"):
                a = np.array([r[m] for r in rows[0.85]], float)
                b = np.array([r[m] for r in rows[0.0]], float)
                if np.all(np.isnan(a)):
                    continue
                d = a - b
                h = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
                p = float(stats.wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
                e[m] = {"ff": float(a.mean()), "pid": float(b.mean()), "diff": float(d.mean()),
                        "ci95": h, "p": p}
            summary[key] = e
            print(key, {m: (round(v["pid"], 3), round(v["ff"], 3), "p=%.2g" % v["p"]) for m, v in e.items()},
                  flush=True)
    cfg.FF_GAIN_PAN = cfg.FF_GAIN_TILT = 0.85
    (OUT / "ff_sim_raw.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT / "ff_sim_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
