"""Closed-loop design check: group aim point and centre gate (group mode, spreads 7-14 deg).
Usage: python -I cl_variants.py <R1 tracker_ablation dir> <PiSentinel root> <out dir>"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = sys.argv[:4] + ["1"]
import closed_loop as CL  # noqa: E402

cfg = CL.cfg
base = {k: getattr(cfg, k) for k in ("SWARM_GATE_SIZE_FACTOR",)}
V = {"lock": None,
     "bbox": dict(SWARM_AIM="bbox"),
     "contain m40": dict(SWARM_AIM="contain", SWARM_FRAME_MARGIN_PX=40),
     "contain m70": dict(SWARM_AIM="contain", SWARM_FRAME_MARGIN_PX=70)}
for spread in (4.0, 7.0, 10.0, 14.0):
    for name, ov in V.items():
        for k, v in base.items():
            setattr(cfg, k, v)
        for k, v in (ov or {}).items():
            setattr(cfg, k, v)
        rs = [CL.run(5000 + s, spread, "lock" if ov is None else "group") for s in range(4)]
        print(f"spread {spread:4.1f} {name:18s} all-vis {np.mean([r['all_visible'] for r in rs]):.3f}"
              f" IDF1 {np.mean([r['idf1'] for r in rs]):.3f} IDSW/1k {np.mean([r['idsw_per_1k'] for r in rs]):.1f}",
              flush=True)
