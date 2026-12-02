"""Summaries, tables and figure for the R2 swarm-mode evaluation.
Usage: python -I summarize_swarm.py <run dir with tracker_r2_raw.json, swarm_closed_loop_raw.json>
                                    <R1 raw json> <out dir>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "legend.fontsize": 7,
                     "axes.titlesize": 9, "savefig.dpi": 300})
RUN, R1RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
SCEN = ["crossing", "swarm", "occlusion", "egomotion", "maneuver"]


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return [float(x.mean()), float(h)]


# ------------------------------------------------------------ open-loop tracker comparison
raw = json.loads((RUN / "tracker_r2_raw.json").read_text(encoding="utf-8"))
df = pd.DataFrame(raw["results"])
r1 = pd.DataFrame(json.loads(R1RAW.read_text(encoding="utf-8"))["results"])
# the swarm-off variant must reproduce the R1 "unit-corrected" (released) tracker exactly
a = df[df.tracker == "PiSentinel (R1 release)"].sort_values(["scenario", "seed"]).idf1.values
b = r1[(r1.tracker == "PiSentinel full (unit-corrected)") & (r1.noise == "N1")] \
    .sort_values(["scenario", "seed"]).idf1.values
same_as_r1 = bool(np.allclose(a, b))

ORDER = ["PiSentinel (R1 release)", "PiSentinel (R2 release)", "R2 with confidence-scaled R",
         "R2 without swarm mode", "R2 swarm mode without merge veto", "R2 swarm mode without centre gate", "SORT", "ByteTrack", "OC-SORT", "BoT-SORT (CMC, no ReID)"]
summ = {"swarm_off_equals_r1_release": same_as_r1, "baseline_check": raw["baseline_check"],
        "overall": {}, "per_scenario_idf1": {}, "per_scenario_hota": {}, "paired": {}}
rows = []
for tr in ORDER:
    g = df[df.tracker == tr]
    o = {m: ci(g[m]) for m in ("hota", "idf1", "idsw_per_1k", "frag_per_1k", "mota")}
    o["occ_recovery"] = float(g.occ_recovered.sum() / max(1, g.occ_events.sum()))
    o["ms_per_frame"] = float(g.ms_per_frame.mean())
    summ["overall"][tr] = o
    summ["per_scenario_idf1"][tr] = {s: ci(g[g.scenario == s].idf1) for s in SCEN}
    summ["per_scenario_hota"][tr] = {s: ci(g[g.scenario == s].hota) for s in SCEN}
    rows.append([tr] + [f"{summ['per_scenario_idf1'][tr][s][0]:.3f}" for s in SCEN] +
                [f"{o['idf1'][0]:.3f}", f"{o['hota'][0]:.3f}", f"{o['idsw_per_1k'][0]:.1f}",
                 f"{o['ms_per_frame']:.2f}"])
pd.DataFrame(rows, columns=["tracker"] + SCEN + ["IDF1", "HOTA", "IDSW/1k", "ms/frame"]) \
    .to_csv(OUT / "tracker_r2_table.csv", index=False)


def paired(x, y, metric="idf1", scen=None):
    d = df if scen is None else df[df.scenario == scen]
    xa = d[d.tracker == x].sort_values(["scenario", "seed"])[metric].values
    ya = d[d.tracker == y].sort_values(["scenario", "seed"])[metric].values
    m, h = ci(xa - ya)
    p = float(stats.wilcoxon(xa, ya).pvalue) if np.any(xa != ya) else 1.0
    return {"mean_diff": m, "ci95": h, "wilcoxon_p": p, "n": int(len(xa))}


R2 = "PiSentinel (R2 release)"
summ["paired"]["r2_vs_r1_all"] = paired(R2, "PiSentinel (R1 release)")
summ["paired"]["swarm_on_vs_off_all"] = paired(R2, "R2 without swarm mode")
for s in SCEN:
    summ["paired"][f"swarm_on_vs_off_{s}"] = paired(R2, "R2 without swarm mode", scen=s)
summ["paired"]["r2_vs_bytetrack_swarm"] = paired(R2, "ByteTrack", scen="swarm")
summ["paired"]["r2_vs_bytetrack_crossing"] = paired(R2, "ByteTrack", scen="crossing")
summ["paired"]["confR_vs_fixedR"] = paired("R2 with confidence-scaled R", R2)
summ["paired"]["noveto_vs_full"] = paired("R2 swarm mode without merge veto", R2)
summ["paired"]["nogate_vs_full"] = paired("R2 swarm mode without centre gate", R2)

# ------------------------------------------------------------ closed loop
cl = pd.DataFrame(json.loads((RUN / "swarm_closed_loop_raw.json").read_text(encoding="utf-8")))
summ["closed_loop"] = {}
for sp in sorted(cl.spread_deg.unique()):
    e = {}
    for mode in ("lock", "group"):
        g = cl[(cl.spread_deg == sp) & (cl["mode"] == mode)]
        e[mode] = {m: ci(g[m]) for m in ("visible_frac", "all_visible", "idf1", "hota",
                                          "idsw_per_1k", "group_centre_err_px")}
        e["extent_az_deg"] = float(g.extent_deg.median())
        e["extent_el_deg"] = float(g.extent_el_deg.median())
    for m in ("all_visible", "visible_frac", "idf1"):
        x = cl[(cl.spread_deg == sp) & (cl["mode"] == "group")].sort_values("seed")[m].values
        y = cl[(cl.spread_deg == sp) & (cl["mode"] == "lock")].sort_values("seed")[m].values
        e[f"paired_{m}"] = {"mean_diff": ci(x - y)[0], "ci95": ci(x - y)[1],
                            "wilcoxon_p": float(stats.wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0}
    summ["closed_loop"][f"{sp:g}"] = e
(OUT / "swarm_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")

# ------------------------------------------------------------ figure
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.35, 1]})
show = [("R2 without swarm mode", "PiSentinel, swarm mode off", "#7f7f7f", "s"),
        ("PiSentinel (R2 release)", "PiSentinel, swarm mode on", "#c0392b", "o"),
        ("SORT", "SORT", "#9b9b9b", "v"), ("ByteTrack", "ByteTrack", "#2a6fb0", "^"),
        ("OC-SORT", "OC-SORT", "#3a8f4f", "D"), ("BoT-SORT (CMC, no ReID)", "BoT-SORT (CMC)", "#8e44ad", "P")]
x = np.arange(len(SCEN))
off = np.linspace(-0.3, 0.3, len(show))
ax = axs[0]
for i, (tr, lab, c, mk) in enumerate(show):
    m = [summ["per_scenario_idf1"][tr][s][0] for s in SCEN]
    h = [summ["per_scenario_idf1"][tr][s][1] for s in SCEN]
    ax.errorbar(x + off[i], m, yerr=h, fmt=mk, color=c, ms=3.8, capsize=2, lw=0.8, label=lab)
ax.set_xticks(x)
ax.set_xticklabels(["Crossing", "Swarm (5)", "Occlusion", "Ego-\nmotion", "Manoeu-\nvre"])
ax.set_ylabel("IDF1 (mean ± 95% CI, 10 seq.)")
ax.set_ylim(0, 1.02)
ax.grid(axis="y", alpha=0.3)
ax.set_title("(a) Frozen detections, open loop")
ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.5)
ax = axs[1]
sps = sorted(cl.spread_deg.unique())
ext = [summ["closed_loop"][f"{s:g}"]["extent_el_deg"] for s in sps]
for mode, lab, c, mk in (("lock", "single-UAV lock", "#7f7f7f", "s"), ("group", "group framing", "#c0392b", "o")):
    m = [summ["closed_loop"][f"{s:g}"][mode]["all_visible"][0] for s in sps]
    h = [summ["closed_loop"][f"{s:g}"][mode]["all_visible"][1] for s in sps]
    ax.errorbar(ext, m, yerr=h, fmt=mk + "-", color=c, ms=4, capsize=2, lw=1, label=lab)
ax.axvline(480 / 16.76, color="k", ls=":", lw=0.8)
ax.text(480 / 16.76 - 0.4, 0.05, "vertical FOV", rotation=90, ha="right", va="bottom", fontsize=6.5)
ax.set_xlabel("Median vertical extent of the swarm [deg]")
ax.set_ylabel("Frames with all 5 UAVs in view")
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.3)
ax.set_title("(b) Closed-loop pan-tilt, 20 runs per point")
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "fig_swarm_mode.png", bbox_inches="tight")
print(json.dumps({k: summ[k] for k in ("swarm_off_equals_r1_release", "paired")}, indent=1))
print(pd.read_csv(OUT / "tracker_r2_table.csv").to_string(index=False))
print(json.dumps(summ["closed_loop"], indent=1)[:4000])
