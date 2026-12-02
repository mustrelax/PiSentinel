"""Summary of fusion_robustness.js output.
Usage: python -I summarize_fusion.py <fusion_robustness.json> <out dir>"""
import json
import sys
from pathlib import Path

import numpy as np

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
d = json.loads(RAW.read_text(encoding="utf-8"))
WIN = {"base": (20, 40), "drop3s": (20, 26), "drop10s": (20, 33), "disconnect": (20, 33),
       "loss30": (20, 40), "reid": (25, 30), "reid_nolost": (25, 30), "swap": (31, 41), "swap1s": (31, 36)}
LABEL = {"base": "all reports delivered", "drop3s": "node B silent 3 s", "drop10s": "node B silent 10 s",
         "disconnect": "node B disconnect 10 s, new track ids", "loss30": "30 % random report loss",
         "reid": "node B re-creates a track (new id), LOST delivered",
         "reid_nolost": "node B re-creates a track (new id), LOST not delivered", "swap": "node B swaps the ids of UAVs 1/2 (persistent)",
         "swap1s": "node B swaps the ids of UAVs 1/2 for 1 s"}
summary = {"n_seeds": d["n_seeds"], "window_s": WIN, "label": LABEL, "scenarios": {}}
for sc, check in [(s, c) for s in d["scenarios"] for c in (False, True)]:
    runs = [r for r in d["results"] if r["sc"] == sc and r["check"] == check]
    lo, hi = WIN[sc]
    err_all, err_win, err_win12, missed, ghosts, contam, dual, gid_changes, recov = [], [], [], [], [], [], [], [], []
    for r in runs:
        tk = r["ticks"]
        prev = [None, None, None]
        ch = 0
        for x in tk:
            for i in range(3):
                g = x["gid"][i]
                if g is not None and prev[i] is not None and g != prev[i]:
                    ch += 1
                if g is not None:
                    prev[i] = g
            e = [v for v in x["err"] if v is not None]
            err_all += e
            if lo <= x["t"] < hi:
                err_win += e
                err_win12 += [v for v in x["err"][:2] if v is not None]
                missed.append(sum(v is None for v in x["err"]))
                ghosts.append(x["n_globals"] - sum(v is not None for v in x["err"]))
                contam.append(bool(x["contaminated"]))
                dual.append(np.mean([c >= 2 for c in x["ncontrib"]]))
        gid_changes.append(ch / 3)
        # recovery: first time after the event window start at which all three UAVs are matched
        # with >= 2 contributors and stay so for 2 s
        ok = [(x["t"], all(c >= 2 for c in x["ncontrib"]) and all(v is not None for v in x["err"])) for x in tk]
        t_rec = None
        for i, (t, good) in enumerate(ok):
            if t < lo + (3 if sc in ("drop3s",) else 10 if sc in ("drop10s", "disconnect") else 0):
                continue
            if all(g for _, g in ok[i:i + 10]):
                t_rec = t
                break
        start = {"drop3s": 23, "drop10s": 30, "disconnect": 30}.get(sc)
        if start is not None:
            recov.append(None if t_rec is None else t_rec - start)
    rec = [v for v in recov if v is not None]
    summary["scenarios"][f"{sc}|{'check' if check else 'nocheck'}"] = {
        "detaches_per_run": float(np.mean([r["detaches"] for r in runs])),
        "median_err_all_m": float(np.median(err_all)), "p90_err_all_m": float(np.percentile(err_all, 90)),
        "median_err_window_m": float(np.median(err_win)), "p90_err_window_m": float(np.percentile(err_win, 90)),
        "p90_err_window_uav12_m": float(np.percentile(err_win12, 90)),
        "missed_per_tick_window": float(np.mean(missed)), "ghost_globals_per_tick_window": float(np.mean(ghosts)),
        "contaminated_tick_frac_window": float(np.mean(contam)), "dual_source_frac_window": float(np.mean(dual)),
        "global_id_changes_per_uav": float(np.mean(gid_changes)),
        "recovery_to_dual_source_s_median": float(np.median(rec)) if rec else None,
        "recovered_runs": f"{len(rec)}/{len(recov)}" if recov else None,
    }
(OUT / "fusion_robustness_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
rows = ["scenario|consistency,median err (window) m,p90 err (window) m,dual-source frac,ghost globals/tick,"
        "contaminated ticks,global-id changes/UAV,recovery s,detaches/run"]
for sc, s in summary["scenarios"].items():
    rows.append(f"{sc},{s['median_err_window_m']:.1f},{s['p90_err_window_m']:.1f},{s['dual_source_frac_window']:.2f},"
                f"{s['ghost_globals_per_tick_window']:.2f},{s['contaminated_tick_frac_window']:.2f},"
                f"{s['global_id_changes_per_uav']:.2f},{s['recovery_to_dual_source_s_median']},{s['detaches_per_run']:.2f}")
(OUT / "fusion_robustness_table.csv").write_text("\n".join(rows), encoding="utf-8")
print("\n".join(rows))
