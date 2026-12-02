"""Shared helpers for the R2 swarm-mode analyses.

Loads (a) the R1 tracker-ablation harness (scenarios, metrics, baseline trackers) and
(b) the PiSentinel tracker from a source tree, with the tracker's clock replaced by a
simulation clock so that runs are deterministic.

Paths are passed through environment-free arguments by the calling script:
  common.setup(r1_ablation_dir, pisentinel_root)
"""
import contextlib
import importlib
import io
import sys
import types
from pathlib import Path

RA = S = None          # run_ablation module, scenarios module
TRK = None             # namespace with Track, MultiObjectTracker, config of the release tree
CLOCK = types.SimpleNamespace(t=0.0)


def setup(r1_ablation_dir, pisentinel_root, out_dir):
    global RA, S, TRK
    r1 = Path(r1_ablation_dir).resolve()
    root = Path(pisentinel_root).resolve()
    argv = sys.argv
    sys.argv = ["run_ablation.py", str(r1), str(root), str(Path(out_dir).resolve())]
    sys.path.insert(0, str(r1))
    RA = importlib.import_module("run_ablation")
    S = importlib.import_module("scenarios")
    sys.argv = argv
    # load the release tracker without tracking/__init__.py (which imports the camera stack)
    sys.path.insert(0, str(root))
    for k in [k for k in sys.modules if k == "tracking" or k.startswith("tracking.")]:
        del sys.modules[k]
    pkg = types.ModuleType("tracking")
    pkg.__path__ = [str(root / "tracking")]
    sys.modules["tracking"] = pkg
    track = importlib.import_module("tracking.track")
    mt = importlib.import_module("tracking.multi_tracker")
    track.time = types.SimpleNamespace(monotonic=lambda: CLOCK.t)
    cfg = importlib.import_module("config")
    TRK = types.SimpleNamespace(Track=track.Track, MOT=mt.MultiObjectTracker, mt=mt, config=cfg,
                                root=root)
    return RA, S, TRK


class ReleaseTracker:
    """PiSentinel tracker from the release tree; `overrides` sets config attributes."""

    def __init__(self, **overrides):
        self.overrides = overrides
        self._apply()
        self.mot = TRK.MOT()

    def _apply(self):
        for k, v in self.overrides.items():
            setattr(TRK.config, k, v)

    def update(self, dets, frame, dt):
        self._apply()
        CLOCK.t += dt
        boxes = [tuple(d[:4]) for d in dets]
        confs = [float(d[4]) for d in dets]
        with contextlib.redirect_stdout(io.StringIO()):
            self.mot.update(boxes, confs)
        return [(t.track_id, *t.get_predicted_box()) for t in self.mot.tracks
                if t.state == TRK.Track.CONFIRMED and t.time_since_update == 0]
