"""R2 tracker comparison on the frozen synthetic detections of R1 (same scenarios, seeds and
N1 detection model), adding PiSentinel with swarm mode and two component ablations.

Baseline trackers (SORT, ByteTrack, OC-SORT, BoT-SORT) are deterministic on the same
detections, so their per-sequence results are taken from the R1 raw file; one sequence
per scenario of SORT is re-run as a consistency check.

Usage: python -I ablation_r2.py <R1 tracker_ablation dir> <PiSentinel root> <out dir> <R1 raw json>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

RA, S, TRK = C.setup(*sys.argv[1:4])
OUT = Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
R1 = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))
N_SEEDS = 10

VARIANTS = {
    "PiSentinel (R1 release)": dict(SWARM_MODE_ENABLED=False, KF_CONF_SCALED_R=True, KF_R0=2.0),
    "PiSentinel (R2 release)": dict(SWARM_MODE_ENABLED=True, KF_CONF_SCALED_R=False),
    "  R2 with confidence-scaled R": dict(SWARM_MODE_ENABLED=True, KF_CONF_SCALED_R=True, KF_R0=2.0),
    "  R2 without swarm mode": dict(SWARM_MODE_ENABLED=False, KF_CONF_SCALED_R=False),
    "  R2 swarm mode without merge veto": dict(SWARM_MODE_ENABLED=True, SWARM_CODETECT_MEMORY=-1),
    "  R2 swarm mode without centre gate": dict(SWARM_MODE_ENABLED=True, SWARM_GATE_SIZE_FACTOR=1e9),
}
DEFAULTS = {k: getattr(TRK.config, k) for k in ("SWARM_MODE_ENABLED", "SWARM_CODETECT_MEMORY",
                                                "SWARM_GATE_SIZE_FACTOR", "KF_CONF_SCALED_R", "KF_R0")}


def make(overrides):
    def f():
        ov = dict(DEFAULTS)
        ov.update(overrides)
        return C.ReleaseTracker(**ov)
    return f


def run(seq, mk, frames=None):
    C.CLOCK.t = 0.0
    trk = mk()
    out, ms = [], []
    for i, (d, dt) in enumerate(zip(seq["dets"], seq["dt"])):
        t0 = time.perf_counter()
        out.append(trk.update(d, frames[i] if frames else None, dt))
        ms.append(1000 * (time.perf_counter() - t0))
    return out, float(np.mean(ms))


def main():
    results = []
    check = []
    for scen in S.SCENARIOS:
        for seed in range(N_SEEDS):
            seq = S.make_sequence(scen, 1000 * (1 + S.SCENARIOS.index(scen)) + seed, "N1")
            for name, ov in VARIANTS.items():
                out, ms = run(seq, make(ov))
                r = RA.evaluate(seq, out)
                r.update({"tracker": name.strip(), "scenario": scen, "seed": seed, "noise": "N1",
                          "ms_per_frame": ms})
                results.append(r)
            if seed == 0:   # consistency check of the reused baseline results
                out, _ = run(seq, lambda: RA.SortTracker())
                new = RA.evaluate(seq, out)["idf1"]
                old = next(x["idf1"] for x in R1["results"] if x["tracker"] == "SORT"
                           and x["scenario"] == scen and x["seed"] == 0 and x["noise"] == "N1")
                check.append({"scenario": scen, "idf1_r1": old, "idf1_rerun": new})
        print(scen, "done", flush=True)
    base = [x for x in R1["results"] if x["noise"] == "N1" and x["tracker"] in
            ("SORT", "ByteTrack", "OC-SORT", "BoT-SORT (CMC, no ReID)")]
    (OUT / "tracker_r2_raw.json").write_text(json.dumps(
        {"baseline_check": check, "results": results + base}, indent=1), encoding="utf-8")
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
