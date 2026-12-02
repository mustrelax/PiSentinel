"""Does the gain of the confidence-scaled R come from the confidence or from a smaller mean R?
Compares, with swarm mode on, confidence-scaled R (R0 = 2) with constant R for several R0
on the frozen N1 detections (confidence independent of the box error).
Usage: python -I r_check.py <R1 tracker_ablation dir> <PiSentinel root> <out dir>"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

RA, S, TRK = C.setup(*sys.argv[1:4])
OUT = Path(sys.argv[3])
V = {"conf-scaled R, R0=2": dict(KF_CONF_SCALED_R=True, KF_R0=2.0)}
for r0 in (2.0, 1.6, 1.2, 0.8):
    V[f"constant R, R0={r0:g}"] = dict(KF_CONF_SCALED_R=False, KF_R0=r0)
res = {k: [] for k in V}
for scen in S.SCENARIOS:
    for seed in range(10):
        seq = S.make_sequence(scen, 1000 * (1 + S.SCENARIOS.index(scen)) + seed, "N1")
        for name, ov in V.items():
            C.CLOCK.t = 0.0
            trk = C.ReleaseTracker(SWARM_MODE_ENABLED=True, **ov)
            out = [trk.update(d, None, dt) for d, dt in zip(seq["dets"], seq["dt"])]
            res[name].append(RA.evaluate(seq, out)["idf1"])
    print(scen, "done", flush=True)
ref = np.array(res["conf-scaled R, R0=2"])
summary = {}
for name, v in res.items():
    v = np.array(v)
    d = v - ref
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    p = float(stats.wilcoxon(v, ref).pvalue) if np.any(d != 0) else 1.0
    summary[name] = {"idf1": float(v.mean()), "diff_vs_conf_scaled": float(d.mean()), "ci95": float(h),
                     "wilcoxon_p": p}
    print(f"{name:24s} IDF1 {v.mean():.3f}  diff {d.mean():+.4f} +- {h:.4f}  p={p:.3g}")
(OUT / "r_check.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
