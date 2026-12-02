"""Closed-loop pan-tilt simulation of swarm tracking: single-member lock vs group framing.

World model: K UAVs in angular coordinates (azimuth, elevation; deg).  The group centre
follows a smooth sweep (peak angular speed 6-12 deg/s); member offsets wander slowly
inside a disc of radius `spread` deg and members exchange places.  The camera maps
angles to pixels with the paper's linear model x = 320 + rho (az - pan),
y = 240 - rho (el - tilt), rho = 16.76 px/deg (640 x 480, FOV about 38 x 29 deg).
Detections use the N1 model of the tracker ablation (p_det 0.93, centre noise 1.2 px,
size noise 6 %, false positives Poisson(0.08)/frame).

Both pointing modes use the same release tracker (swarm rules on) and the same control
law as the release controller (gain-scheduled PI(D) on the pixel error, feed-forward
K_ff = 0.85 on the EMA-smoothed velocity, rate limits 1.0/2.5 deg per frame), one frame
of processing delay and a first-order servo lag.  They differ only in the aim point:
  lock   - the locked member (kept while it is tracked; otherwise the confirmed track
           nearest to the image centre is locked), as in the deployed controller;
  group  - centre of the bounding box of the locked member's proximity group
           (tracking/swarm.py), used when the group has >= 3 tracks.

Usage: python -I closed_loop.py <R1 tracker_ablation dir> <PiSentinel root> <out dir> [n_seeds]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

RA, S, TRK = C.setup(*sys.argv[1:4])
OUT = Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
N_SEEDS = int(sys.argv[4]) if len(sys.argv) > 4 else 20
cfg = TRK.config
swarm = __import__("tracking.swarm", fromlist=["find_groups", "group_of"])

W, H, RHO, FPS = 640, 480, 16.76, 30.0
T = 900                                 # 30 s
K = 5


def world(rng, spread):
    t = np.arange(T) / FPS
    A_az, A_el = rng.uniform(25, 40), rng.uniform(5, 10)
    P_az, P_el = rng.uniform(18, 26), rng.uniform(14, 22)
    ph = rng.uniform(0, 2 * np.pi, 2)
    caz = 90 + A_az * np.sin(2 * np.pi * t / P_az + ph[0])
    cel = 90 + A_el * np.sin(2 * np.pi * t / P_el + ph[1])
    off = np.zeros((T, K, 2))
    base = rng.uniform(-1, 1, (K, 2))
    base = base / np.maximum(1, np.linalg.norm(base, axis=1, keepdims=True)) * spread
    cur = base.copy()
    vel = np.zeros((K, 2))
    for i in range(T):
        vel = 0.97 * vel + rng.normal(0, 0.004 * spread, (K, 2))
        cur = cur + vel
        r = np.linalg.norm(cur, axis=1, keepdims=True)
        cur = np.where(r > spread, cur / r * spread, cur)    # stay inside the disc
        vel = np.where(r > spread, -0.5 * vel, vel)
        off[i] = cur
    az = caz[:, None] + off[:, :, 0]
    el = cel[:, None] + off[:, :, 1]
    sizes = rng.uniform(12, 18, K)
    return az, el, sizes


def detect(rng, ix, iy, sizes):
    rows, gt = [], []
    for k in range(K):
        s, cx, cy = sizes[k], ix[k], iy[k]
        if not (s / 2 <= cx <= W - s / 2 and s / 2 <= cy <= H - s / 2):
            continue
        gt.append((k, cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2))
        if rng.random() > 0.93:
            continue
        conf = float(np.clip(rng.beta(8, 2.5), 0.23, 0.99))
        ex, ey = rng.normal(0, 1.2, 2)
        ww, hh = s * (1 + rng.normal(0, 0.06)), s * (1 + rng.normal(0, 0.06))
        rows.append((cx + ex - ww / 2, cy + ey - hh / 2, cx + ex + ww / 2, cy + ey + hh / 2, conf))
    for _ in range(rng.poisson(0.08)):
        s = rng.uniform(8, 20)
        x, y = rng.uniform(s, W - s), rng.uniform(s, H - s)
        rows.append((x - s / 2, y - s / 2, x + s / 2, y + s / 2, rng.uniform(0.23, 0.5)))
    return np.array(rows, float).reshape(-1, 5), np.array(gt, float).reshape(-1, 5)


class SimplePID:
    """Same update rule as simple_pid.PID (used by the release controller), with explicit dt:
    P on error, integral of Ki*error*dt, derivative on measurement."""

    def __init__(self, Kp, Ki, Kd, setpoint):
        self.Kp, self.Ki, self.Kd, self.setpoint = Kp, Ki, Kd, setpoint
        self.reset()

    def reset(self):
        self._integral, self._last_input = 0.0, None

    def __call__(self, x, dt):
        e = self.setpoint - x
        d_in = x - (self._last_input if self._last_input is not None else x)
        self._integral += self.Ki * e * dt
        self._last_input = x
        return self.Kp * e + self._integral - self.Kd * d_in / dt


class Controller:
    """Release control law (controller._control_servo) reduced to its numerical core.
    Output in degrees per frame along the image axes (+x right, +y down)."""

    def __init__(self):
        self.pid = [SimplePID(**cfg.PID_PAN, setpoint=W // 2), SimplePID(**cfg.PID_TILT, setpoint=H // 2)]
        self.ff = np.zeros(2)

    def reset(self):
        for p in self.pid:
            p.reset()
        self.ff[:] = 0

    def step(self, aim, vel, dt, speed_factor=1.0):
        sx, sy = int(aim[0]), int(aim[1])
        r = float(np.hypot(sx - W // 2, sy - H // 2))
        if r < cfg.GAIN_SCHEDULE_NEAR:
            kp = cfg.KP_CLOSE
        elif r > cfg.GAIN_SCHEDULE_FAR:
            kp = cfg.KP_FAR
        else:
            u = (r - cfg.GAIN_SCHEDULE_NEAR) / (cfg.GAIN_SCHEDULE_FAR - cfg.GAIN_SCHEDULE_NEAR)
            kp = cfg.KP_CLOSE + u * (cfg.KP_FAR - cfg.KP_CLOSE)
        for p in self.pid:
            p.Kp = kp
        prev_i = [p._integral for p in self.pid]
        if r < cfg.DEAD_ZONE_RADIUS:
            if r < 8.0:
                corr = np.zeros(2)
                self.reset_pid_only()
            else:
                corr = np.array([self.pid[0](sx, dt), self.pid[1](sy, dt)]) * speed_factor * 0.5
        else:
            corr = np.array([self.pid[0](sx, dt), self.pid[1](sy, dt)]) * speed_factor
        self.ff = cfg.FF_SMOOTH_ALPHA * np.asarray(vel, float) + (1 - cfg.FF_SMOOTH_ALPHA) * self.ff
        if np.hypot(*self.ff) > cfg.FF_MIN_SPEED and speed_factor > 0:
            corr = corr - self.ff * dt / RHO * np.array([cfg.FF_GAIN_PAN, cfg.FF_GAIN_TILT]) * speed_factor
        lim = cfg.SERVO_RATE_LIMIT_CLOSE if r < cfg.GAIN_SCHEDULE_NEAR else cfg.SERVO_RATE_LIMIT_FAR
        if np.any(np.abs(corr) > lim):
            for p, i0 in zip(self.pid, prev_i):
                p._integral = i0                             # anti-windup
        corr = np.clip(corr, -lim, lim)
        return -corr                                         # pid output is setpoint - input

    def reset_pid_only(self):
        for p in self.pid:
            p.reset()


def run(seed, spread, mode):
    rng = np.random.default_rng(seed)
    az, el, sizes = world(rng, spread)
    det_rng = np.random.default_rng(seed + 7)
    pan, tilt = az[0].mean(), el[0].mean()                  # start centred on the group
    cmd = np.array([pan, tilt])
    ctrl = Controller()
    C.CLOCK.t = 0.0
    trk = C.ReleaseTracker(SWARM_MODE_ENABLED=True, LATENCY_COMPENSATION_ENABLED=False)
    lock = None
    g_aim = None
    pending = None                                         # one frame of processing delay
    vis, allvis, gts, outs, err = [], [], [], [], []
    for i in range(T):
        ix = W / 2 + RHO * (az[i] - pan)
        iy = H / 2 - RHO * (el[i] - tilt)
        d, g = detect(det_rng, ix, iy, sizes)
        inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        vis.append(inside.mean())
        allvis.append(bool(inside.all()))
        gts.append(g)
        dt = 1 / FPS
        outs.append(trk.update(d, None, dt))
        mot = trk.mot
        conf = [t for t in mot.tracks if t.state == TRK.Track.CONFIRMED]
        ids = {t.track_id: t for t in mot.tracks if t.state in (t.CONFIRMED, t.LOST)}
        # target selection (approximates the re-assessment with LOST penalty of the release):
        # keep the lock while it is observed; if it is lost or coasting and an observed
        # confirmed track exists, switch to the observed track nearest to the image centre
        fresh = [t for t in conf if t.time_since_update <= cfg.STALE_TRACK_FRAMES]
        stale = lock in ids and (ids[lock].state == ids[lock].LOST
                                 or ids[lock].time_since_update > cfg.STALE_TRACK_FRAMES)
        if lock not in ids or (stale and fresh):
            pool = fresh or conf
            lock = min(pool, key=lambda t: np.hypot(t.kf.x[0] - W / 2, t.kf.x[1] - H / 2)).track_id \
                if pool else None
            ctrl.reset()                                     # as on a target switch
            g_aim = None
        u = None
        if lock is not None:
            t = ids[lock]
            aim, vel = (float(t.kf.x[0]), float(t.kf.x[1])), (float(t.kf.x[2]), float(t.kf.x[3]))
            key = None
            if mode == "group":
                grp = swarm.group_of(t, mot.groups)
                if grp is not None and grp.n_fresh >= cfg.SWARM_FRAMING_MIN_MEMBERS:
                    aim, vel = grp.aim, (grp.vx, grp.vy)
                    key = grp.fresh_ids
            if key != g_aim:                                 # aim source changed: no D kick
                for p in ctrl.pid:
                    p._last_input = None
                g_aim = key
            # LOST (coasting) target: reduced authority, as in controller._control_servo
            sf = 1.0
            if key is None and (t.state == t.LOST or t.time_since_update > cfg.STALE_TRACK_FRAMES):
                sf = 0.0 if t.hits < 10 else (0.1 if t.get_average_speed() < 5.0 * FPS else 0.3)
            u = ctrl.step(aim, vel, dt, sf)
        # apply previous frame's command (processing delay), first-order servo lag
        if pending is not None:
            cmd = cmd + np.array([pending[0], -pending[1]])
        pending = u
        pan += 0.5 * (cmd[0] - pan)
        tilt += 0.5 * (cmd[1] - tilt)
        # pointing error of the group centre (bounding-box centre of all members)
        gx = W / 2 + RHO * ((az[i].max() + az[i].min()) / 2 - pan)
        gy = H / 2 - RHO * ((el[i].max() + el[i].min()) / 2 - tilt)
        err.append(np.hypot(gx - W / 2, gy - H / 2))
    seq = {"gt": gts, "occluded": np.zeros((T, K), bool)}
    m = RA.evaluate(seq, outs)
    vis = np.array(vis)
    # member exits: a member leaves the field of view
    return {"visible_frac": float(vis.mean()), "all_visible": float(np.mean(allvis)),
            "min_visible": float(vis.min()),
            "group_centre_err_px": float(np.median(err)), "idf1": m["idf1"], "hota": m["hota"],
            "idsw_per_1k": m["idsw_per_1k"],
            "extent_deg": float(np.median(np.ptp(az, axis=1))),
            "extent_el_deg": float(np.median(np.ptp(el, axis=1)))}


def main():
    res = []
    for spread in (4.0, 7.0, 10.0, 14.0):
        for seed in range(N_SEEDS):
            for mode in ("lock", "group"):
                r = run(5000 + seed, spread, mode)
                r.update({"spread_deg": spread, "seed": seed, "mode": mode})
                res.append(r)
        sub = [r for r in res if r["spread_deg"] == spread]
        for mode in ("lock", "group"):
            s = [r for r in sub if r["mode"] == mode]
            print(f"spread {spread:4.1f}  {mode:5s} visible {np.mean([r['visible_frac'] for r in s]):.3f}"
                  f"  all-visible {np.mean([r['all_visible'] for r in s]):.3f}"
                  f"  IDF1 {np.mean([r['idf1'] for r in s]):.3f}"
                  f"  extent {np.mean([r['extent_deg'] for r in s]):.1f} deg", flush=True)
    (OUT / "swarm_closed_loop_raw.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
