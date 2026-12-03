"""Table and figure for the feed-forward simulation (ff_sim.py output).
Usage: python -I summarize_ff.py <dir with ff_sim_raw.json> <out dir>"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "legend.fontsize": 7,
                     "axes.titlesize": 9, "savefig.dpi": 300})
IN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
raw = json.loads((IN / "ff_sim_raw.json").read_text(encoding="utf-8"))


def get(cond, kff, m):
    rows = sorted((r for r in raw if r["cond"] == cond and r["kff"] == kff), key=lambda r: r["seed"])
    return np.array([r[m] for r in rows], float)


rows = []
for delay in (1, 2, 3):
    for kind, rate in (("sweep", 10), ("sweep", 20), ("reversal", 8), ("reversal", 15)):
        c = f"{kind}_{rate}dps_delay{delay}"
        a, b = get(c, 0.85, "median_px"), get(c, 0.0, "median_px")
        d = a - b
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        p = stats.wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
        w_a, w_b = get(c, 0.85, "within40").mean(), get(c, 0.0, "within40").mean()
        # robust summary: median over runs of the per-run median error
        rows.append({"delay": delay, "kind": kind, "rate": rate,
                     "pid_median_px": float(np.median(b)), "ff_median_px": float(np.median(a)),
                     "paired_diff_px": float(d.mean()), "ci95": float(h), "wilcoxon_p": float(p),
                     "runs_ff_better": int((d < 0).sum()), "n": int(len(d)),
                     "pid_within40": float(w_b), "ff_within40": float(w_a)})
(OUT / "ff_sim_table.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
for r in rows:
    print(f"d{r['delay']} {r['kind']:8s} {r['rate']:2d} dps  PID {r['pid_median_px']:6.2f}  FF {r['ff_median_px']:6.2f}  "
          f"diff {r['paired_diff_px']:+7.2f} +- {r['ci95']:.2f}  p={r['wilcoxon_p']:.2g}  FF better {r['runs_ff_better']}/{r['n']}  "
          f"in40 {r['pid_within40']:.3f}/{r['ff_within40']:.3f}")

fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=True)
rates = (5, 10, 15, 20)
for ax, delay in zip(axs, (1, 2, 3)):
    for kff, lab, col, mk in ((0.0, "PID only", "#7f7f7f", "s"), (0.85, "PID + feed-forward", "#c0392b", "o")):
        med = [np.median(get(f"sweep_{r}dps_delay{delay}", kff, "median_px")) for r in rates]
        lo = [np.percentile(get(f"sweep_{r}dps_delay{delay}", kff, "median_px"), 25) for r in rates]
        hi = [np.percentile(get(f"sweep_{r}dps_delay{delay}", kff, "median_px"), 75) for r in rates]
        off = -0.3 if kff == 0 else 0.3
        ax.errorbar(np.array(rates) + off, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)],
                    fmt=mk + "-", color=col, ms=4, capsize=2, lw=1, label=lab)
    ax.set_title(f"loop delay {delay} frame{'s' if delay > 1 else ''}")
    ax.set_xlabel("Peak angular rate [deg/s]")
    ax.set_xticks(rates)
    ax.grid(alpha=0.3)
axs[0].set_ylabel("Median image-plane error [px]")
axs[0].legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "fig_ff_sim.png", bbox_inches="tight")
