"""Swarm mode: proximity grouping of tracks and group-level camera pointing.

A *group* is a connected component of the proximity graph of active tracks, in which
two tracks are linked when their centre distance is below

    L = max(SWARM_LINK_PX, SWARM_LINK_SIZE_FACTOR * mean box size).

Groups with at least SWARM_MIN_MEMBERS tracks put the tracker into swarm mode for
those tracks (identity-preserving merge rule, see MultiObjectTracker) and, with at
least SWARM_FRAMING_MIN_MEMBERS members, the pan-tilt controller aims at the centre
of the group's bounding box instead of a single member, so that the whole group is
kept in view (group framing).
"""
import math
from dataclasses import dataclass, field

import config


@dataclass
class Group:
    members: list = field(default_factory=list)   # Track objects
    n_fresh: int = 0                              # members updated within STALE_TRACK_FRAMES
    fresh_ids: frozenset = frozenset()            # their track ids
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 0.0
    y2: float = 0.0
    vx: float = 0.0                               # mean member velocity, px/s
    vy: float = 0.0
    cx: float = 0.0                               # mean member position, px
    cy: float = 0.0

    @property
    def size(self):
        return len(self.members)

    @property
    def aim(self):
        """Aim point: centre of the group's bounding box (keeps the extent symmetric in the
        frame) or, with SWARM_AIM = "centroid", the mean member position."""
        mode = getattr(config, "SWARM_AIM", "contain")
        if mode == "centroid":
            return self.cx, self.cy
        if mode == "contain":
            # Containment: no correction while the group's box lies inside the safe window
            # [m, W-m] x [m, H-m]; otherwise the aim point is offset from the image centre by
            # the shift that would bring the box back inside (centred if it cannot fit).
            m = config.SWARM_FRAME_MARGIN_PX
            return (config.FRAME_WIDTH / 2.0 + _shift(self.x1, self.x2, m, config.FRAME_WIDTH - m),
                    config.FRAME_HEIGHT / 2.0 + _shift(self.y1, self.y2, m, config.FRAME_HEIGHT - m))
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    @property
    def extent(self):
        return self.x2 - self.x1, self.y2 - self.y1

    def fits_in_frame(self, margin=None):
        m = config.SWARM_FRAME_MARGIN_PX if margin is None else margin
        w, h = self.extent
        return w <= config.FRAME_WIDTH - 2 * m and h <= config.FRAME_HEIGHT - 2 * m

    def ids(self):
        return {t.track_id for t in self.members}


def _shift(lo, hi, wlo, whi):
    """Signed shift of the interval [lo, hi] needed to lie inside [wlo, whi]."""
    if hi - lo > whi - wlo:
        return (lo + hi) / 2.0 - (wlo + whi) / 2.0
    if lo < wlo:
        return lo - wlo
    if hi > whi:
        return hi - whi
    return 0.0


def _box(t):
    return t.get_predicted_box()


def find_groups(tracks, min_members=None):
    """Proximity groups of tracks that are CONFIRMED or LOST (coasting)."""
    min_members = config.SWARM_MIN_MEMBERS if min_members is None else min_members
    act = [t for t in tracks if t.state in (t.CONFIRMED, t.LOST)]
    n = len(act)
    if n < min_members:
        return []
    sizes = []
    for t in act:
        x1, y1, x2, y2 = _box(t)
        sizes.append(max(x2 - x1, y2 - y1))
    link = max(config.SWARM_LINK_PX, config.SWARM_LINK_SIZE_FACTOR * (sum(sizes) / n))
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        xi, yi = float(act[i].kf.x[0]), float(act[i].kf.x[1])
        for j in range(i + 1, n):
            xj, yj = float(act[j].kf.x[0]), float(act[j].kf.x[1])
            if math.hypot(xi - xj, yi - yj) < link:
                parent[find(i)] = find(j)
    comps = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(act[i])
    groups = []
    for mem in comps.values():
        if len(mem) < min_members:
            continue
        # extent and velocity from members observed in the last few frames only; coasting
        # members keep the group together but do not move the aim point
        fresh = [t for t in mem if t.time_since_update <= config.STALE_TRACK_FRAMES] or mem
        boxes = [_box(t) for t in fresh]
        g = Group(members=mem, n_fresh=len(fresh) if fresh is not mem else 0,
                  fresh_ids=frozenset(t.track_id for t in fresh),
                  x1=min(b[0] for b in boxes), y1=min(b[1] for b in boxes),
                  x2=max(b[2] for b in boxes), y2=max(b[3] for b in boxes),
                  vx=sum(float(t.kf.x[2]) for t in fresh) / len(fresh),
                  vy=sum(float(t.kf.x[3]) for t in fresh) / len(fresh),
                  cx=sum(float(t.kf.x[0]) for t in fresh) / len(fresh),
                  cy=sum(float(t.kf.x[1]) for t in fresh) / len(fresh))
        groups.append(g)
    return groups


def group_of(track, groups):
    if track is None:
        return None
    for g in groups:
        if track.track_id in g.ids():
            return g
    return None
