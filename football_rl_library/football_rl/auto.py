"""The built-in automated offense, used for every role that is not trained and as the fallback for a trained
role that is not given an action. Tune it with `Config.wr_routes`, `qb_auto` and `ol_auto`.
Receivers just run their route (see `FootballEnv._place_offense`); the QB and OL logic is below.
"""
from __future__ import annotations

import math

import numpy as np

from .state import State


def qb_decision(s: State, cfg) -> tuple | None:
    """None = keep holding the ball, else (receiver_index, lead) to throw to."""
    a = cfg.qb_auto
    if s.thrown:
        return None
    pressured = a.throw_when_pressured and _dist_to_qb(s).min() < a.pressure_radius
    if s.tick < a.hold_ticks and not pressured:
        return None
    if a.target == "open":
        w = int(np.argmax([_separation(s, s.wr0 + w) for w in range(s.n_wr)]))
    elif a.target == "random":
        w = s.auto_target
    else:
        w = int(a.target) % s.n_wr
    return w, a.lead


def ol_targets(s: State, cfg) -> list[int]:
    """Defender index each OL should go after (-1 = stay home). Nearest free rusher, no doubling up."""
    free = {j for j in range(s.n_def) if (s.rusher[j] or cfg.contact.block_anyone) and j not in s.ol_engaged}
    out = []
    for k in range(s.n_ol):
        if s.ol_engaged[k] >= 0 or cfg.ol_auto == "hold" or not free:
            out.append(-1)
            continue
        i = s.ol0 + k
        j = min(free, key=lambda j: math.hypot(*(s.pos[s.d0 + j] - s.pos[i])))
        free.discard(j)
        out.append(j)
    return out


def _dist_to_qb(s: State) -> np.ndarray:
    return np.hypot(s.pos[s.d0:, 0] - s.pos[0, 0], s.pos[s.d0:, 1] - s.pos[0, 1])


def _separation(s: State, i: int) -> float:
    return float(np.hypot(s.pos[s.d0:, 0] - s.pos[i, 0], s.pos[s.d0:, 1] - s.pos[i, 1]).min())
