"""R2 hardware measurements: feed-forward on/off, loop latency, glass-to-glass latency,
temperature/throttling and power.  Every input is optional; whatever is given is analysed.

  --ff-on  / --ff-off   pisentinel.log of two runs on the same UE5 trajectory with
                        --ff-gain 0.85 and --ff-gain 0 (several runs: repeat the option)
  --hw-load / --hw-idle hw_monitor.csv under full pipeline load / idle
  --g2g                 CSV with one glass-to-glass reading per row, column delay_ms
  --out                 output directory (JSON summary + figure)

Usage: python3 paper/analysis/r2/hw_analysis.py --ff-on a.log --ff-off b.log --hw-load hw.csv --out hw_out
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RHO = 16.755
SERVO = re.compile(
    r"\[(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+)\].*?\[SERVO\] "
    r"id=(?P<id>\d+) err_px=\((?P<dx>[+-]?[\d.]+),(?P<dy>[+-]?[\d.]+)\) r=(?P<r>[\d.]+) "
    r"pid=\((?P<pid_pan>[+-]?[\d.]+),(?P<pid_tilt>[+-]?[\d.]+)\) "
    r"ff=\((?P<ff_pan>[+-]?[\d.]+),(?P<ff_tilt>[+-]?[\d.]+)\) "
    r"cmd=\((?P<cmd_pan>[+-]?[\d.]+),(?P<cmd_tilt>[+-]?[\d.]+)\) "
    r"ang=\((?P<ang_pan>[\d.]+),(?P<ang_tilt>[\d.]+)\) sat=(?P<sat>\d)")
LAT = re.compile(r"\[LATENCY\] Capture: (?P<capture>[\d.]+)ms \| Inference: (?P<inference>[\d.]+)ms \| "
                 r"Tracker: (?P<tracker>[\d.]+)ms \| Stream: (?P<stream>[\d.]+)ms \| Total: (?P<total>[\d.]+)ms")


def servo(logs):
    rows = []
    for k, log in enumerate(logs):
        for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
            m = SERVO.search(line)
            if m:
                d = {kk: float(v) for kk, v in m.groupdict().items() if kk != "ts"}
                d["run"] = k
                d["ts"] = pd.to_datetime(m.group("ts"), format="%Y-%m-%d %H:%M:%S,%f")
                rows.append(d)
    return pd.DataFrame(rows)


def stats(r):
    r = np.asarray(r, float)
    return {"n": int(len(r)), "median_px": float(np.median(r)), "mean_px": float(r.mean()),
            "p95_px": float(np.percentile(r, 95)), "rms_px": float(np.sqrt((r ** 2).mean())),
            "median_deg": float(np.median(r) / RHO), "p95_deg": float(np.percentile(r, 95) / RHO),
            "frac_within_8px": float((r <= 8).mean()), "frac_within_40px": float((r <= 40).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ff-on", action="append", default=[])
    ap.add_argument("--ff-off", action="append", default=[])
    ap.add_argument("--hw-load")
    ap.add_argument("--hw-idle")
    ap.add_argument("--g2g")
    ap.add_argument("--out", default="hw_out")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    panels = []
    if a.ff_on and a.ff_off:
        on, off = servo(a.ff_on), servo(a.ff_off)
        res["feedforward"] = {
            "ff_on": {**stats(on.r), "sat_frac": float(on.sat.mean()),
                      "mean_abs_ff_deg": float(np.hypot(on.ff_pan, on.ff_tilt).mean()),
                      "mean_abs_pid_deg": float(np.hypot(on.pid_pan, on.pid_tilt).mean())},
            "ff_off": {**stats(off.r), "sat_frac": float(off.sat.mean()),
                       "mean_abs_pid_deg": float(np.hypot(off.pid_pan, off.pid_tilt).mean())},
            "per_run_median_px": {"on": on.groupby("run").r.median().tolist(),
                                  "off": off.groupby("run").r.median().tolist()},
        }
        try:
            from scipy.stats import mannwhitneyu
            res["feedforward"]["mannwhitney_p"] = float(mannwhitneyu(on.r, off.r).pvalue)
        except Exception:
            pass
        panels.append(("ff", on, off))
    lat = []
    for log in a.ff_on + a.ff_off:
        for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
            m = LAT.search(line)
            if m:
                lat.append({k: float(v) for k, v in m.groupdict().items()})
    if lat:
        L = pd.DataFrame(lat)
        res["loop_latency_ms"] = {c: {"median": float(L[c].median()), "p95": float(L[c].quantile(.95))}
                                  for c in L.columns}
    for key, path in (("load", a.hw_load), ("idle", a.hw_idle)):
        if not path:
            continue
        h = pd.read_csv(path)
        thr = h.throttled_hex.dropna().astype(str).apply(lambda s: int(s, 16))
        res[f"hw_{key}"] = {
            "duration_min": len(h) * 1.0 / 60, "temp_c_start": float(h.temp_c.iloc[:10].mean()),
            "temp_c_max": float(h.temp_c.max()), "temp_c_last10min_mean": float(h.temp_c.iloc[-600:].mean()),
            "arm_mhz_min": float(h.arm_mhz.min()), "cpu_load_pct_mean": float(h.cpu_load_pct.mean()),
            "pmic_power_w_mean": float(h.pmic_power_w.mean()), "pmic_power_w_p95": float(h.pmic_power_w.quantile(.95)),
            "throttled_now_any": bool(((thr & 0xF) != 0).any()),
            "throttled_since_boot_flags": hex(int(thr.iloc[-1])) if len(thr) else None,
        }
        if key == "load":
            panels.append(("hw", h, None))
    if a.g2g:
        g = pd.read_csv(a.g2g)
        d = g.delay_ms.astype(float)
        res["glass_to_glass_ms"] = {"n": int(len(d)), "median": float(d.median()), "mean": float(d.mean()),
                                    "min": float(d.min()), "max": float(d.max()), "p90": float(d.quantile(.9))}
    (out / "hw_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    if panels:
        fig, axs = plt.subplots(1, len(panels), figsize=(3.7 * len(panels), 2.7))
        axs = np.atleast_1d(axs)
        for ax, (kind, x, y) in zip(axs, panels):
            if kind == "ff":
                for d, lab, c in ((y, "PID only ($K_{ff}=0$)", "#7f7f7f"), (x, "PID + feed-forward", "#c0392b")):
                    r = np.sort(d.r.values)
                    ax.plot(r, np.arange(1, len(r) + 1) / len(r), color=c, lw=1.3, label=lab)
                ax.set_xscale("log")
                ax.set_xlabel("Tracking error $r$ [px] (log)")
                ax.set_ylabel("Empirical CDF")
                ax.set_title("(a) Same UE5 trajectory")
                ax.legend(frameon=False, loc="lower right", fontsize=7)
                ax.grid(alpha=0.3, which="both")
            else:
                t = np.arange(len(x)) / 60
                ax.plot(t, x.temp_c, color="#c0392b", lw=1)
                ax.set_xlabel("Time [min]")
                ax.set_ylabel("SoC temperature [°C]", color="#c0392b")
                ax2 = ax.twinx()
                ax2.plot(t, x.pmic_power_w.rolling(10, min_periods=1).mean(), color="#2a6fb0", lw=0.8)
                ax2.set_ylabel("PMIC power estimate [W]", color="#2a6fb0")
                ax.set_title("(b) Full pipeline, continuous run")
                ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "fig_hw.png", dpi=300)


if __name__ == "__main__":
    main()
