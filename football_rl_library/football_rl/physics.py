"""Movement, route following, throw targeting, and pass resolution."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import Config
from .state import State

_EPS = 1e-9
try:                                             # the bare ufunc skips np.clip's slow Python wrapper (same result)
    _clip = np._core.umath.clip
except AttributeError:                           # numpy < 2
    try:
        _clip = np.core.umath.clip
    except AttributeError:
        _clip = np.clip


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def integrate(s: State, cfg: Config) -> None:
    """Accelerate `vel` toward `des` (accel-limited), move, clamp to the field. In place."""
    dv = s.des - s.vel
    mag = np.sqrt((dv * dv).sum(axis=1))
    dv *= np.minimum(1.0, cfg.speeds.accel * cfg.dt / np.maximum(mag, _EPS))[:, None]
    s.vel += dv
    s.pos += s.vel * cfg.dt
    f = cfg.field
    _clip(s.pos[:, 0], -f.half_width, f.half_width, out=s.pos[:, 0])
    _clip(s.pos[:, 1], f.y_min, f.y_max, out=s.pos[:, 1])


def seek(s: State, i: int, tx: float, ty: float, speed: float, slow_radius: float = 0.0) -> None:
    """Set desired velocity of player i toward a point (slows inside slow_radius)."""
    dx, dy = tx - s.pos[i, 0], ty - s.pos[i, 1]
    d = math.hypot(dx, dy)
    if d < 1e-6:
        s.des[i] = 0.0
        return
    sp = speed if slow_radius <= 0 else min(speed, speed * d / slow_radius)
    s.des[i, 0], s.des[i, 1] = dx / d * sp, dy / d * sp


def follow_route(s: State, w: int, cfg: Config) -> None:
    """Steer receiver `w` along its route; hold at the final waypoint."""
    i, route, wp = s.wr0 + w, s.route[w], s.route_wp[w]
    if wp >= len(route):
        s.des[i] = 0.0
        return
    if math.hypot(route[wp][0] - s.pos[i, 0], route[wp][1] - s.pos[i, 1]) < 0.5:
        wp += 1
        s.route_wp[w] = wp
        if wp >= len(route):
            s.des[i] = 0.0
            return
    x, y, frac = route[wp]
    seek(s, i, x, y, cfg.speeds.wr * frac, slow_radius=1.0 if wp == len(route) - 1 else 0.0)


def predict_wr(s: State, w: int, T: float, cfg: Config):
    """Where receiver `w` will be in T seconds, following its remaining route (constant
    velocity if it has no route left or is steered by the agent). Returns (x, y, ux, uy)
    with (ux, uy) the unit direction of travel (0, 0 if stopped)."""
    i = s.wr0 + w
    px, py = float(s.pos[i, 0]), float(s.pos[i, 1])
    vx, vy = float(s.vel[i, 0]), float(s.vel[i, 1])
    route, wp = s.route[w], s.route_wp[w]
    if cfg.wr == "move" or wp >= len(route):
        sp = math.hypot(vx, vy)
        ux, uy = (vx / sp, vy / sp) if sp > 0.5 else (0.0, 0.0)
        return px + vx * T, py + vy * T, ux, uy
    rem = T - max(0.0, cfg.speeds.wr * route[wp][2] - math.hypot(vx, vy)) / (2.0 * cfg.speeds.accel)
    ux = uy = 0.0
    while wp < len(route) and rem > 0:
        tx, ty, frac = route[wp]
        sp = cfg.speeds.wr * frac
        d = math.hypot(tx - px, ty - py)
        if d > 1e-6:
            ux, uy = (tx - px) / d, (ty - py) / d
        if d / sp >= rem:
            f = rem * sp / max(d, _EPS)
            return px + (tx - px) * f, py + (ty - py) * f, ux, uy
        rem -= d / sp
        px, py = tx, ty
        wp += 1
    return px, py, (ux if wp < len(route) else 0.0), (uy if wp < len(route) else 0.0)


def predict_throw_target(s: State, w: int, lead: float, cfg: Config):
    """Landing point of a throw to receiver `w`: its predicted position at ball arrival
    (flight time <-> target iterated) plus `lead` yards along its direction of travel."""
    qx, qy = float(s.pos[0, 0]), float(s.pos[0, 1])
    i = s.wr0 + w
    bs = cfg.speeds.ball
    t = math.hypot(s.pos[i, 0] - qx, s.pos[i, 1] - qy) / bs
    tx = ty = 0.0
    for _ in range(cfg.passing.predict_iters):
        x, y, ux, uy = predict_wr(s, w, t, cfg)
        tx, ty = x + lead * ux, y + lead * uy
        t = math.hypot(tx - qx, ty - qy) / bs
    return tx, ty


def in_bounds(x: float, y: float, cfg: Config) -> bool:
    f = cfg.field
    return abs(x) <= f.half_width and f.y_min <= y <= f.y_max


@dataclass
class Outcome:
    kind: str            # catch | incomplete | pbu | int
    yards: float = 0.0
    td: bool = False


def resolve_pass(s: State, rng: np.random.Generator, cfg: Config) -> Outcome:
    """What happens when the ball reaches `s.ball_target`; edit this to change pass-game
    balance. Chain (first matching branch wins; failed rolls fall through):

    1. landing out of bounds                      -> incomplete
    2. d_def < int_radius and d_def < d_wr        -> INT with prob p_int
    3. d_def < pbu_radius                         -> PBU with prob sigmoid(k*(d_wr-d_def)+bias)
    4. d_wr < catch_radius                        -> catch with prob
         p_max*sigmoid(bias - k_wr*d_wr + k_sep*(d_def-d_wr) - k_dist*throw_distance)
    5. otherwise                                  -> incomplete

    d_wr = distance from the landing point to the nearest receiver (OL are ineligible),
    d_def = distance to the nearest defender. Yards = landing y (line of scrimmage is y=0).
    """
    p = cfg.passing
    tx, ty = s.ball_target
    if not in_bounds(tx, ty, cfg):
        return Outcome("incomplete")
    wr = s.pos[s.wr0:s.ol0]
    d_wr = float(np.hypot(wr[:, 0] - tx, wr[:, 1] - ty).min())
    d_def = float(np.hypot(s.pos[s.d0:, 0] - tx, s.pos[s.d0:, 1] - ty).min())
    if d_def < p.int_radius and d_def < d_wr and rng.random() < p.p_int:
        return Outcome("int", yards=ty)
    if d_def < p.pbu_radius and rng.random() < _sigmoid(p.pbu_k * (d_wr - d_def) + p.pbu_bias):
        return Outcome("pbu")
    if d_wr < p.catch_radius:
        dist = s.ball_total_t * cfg.speeds.ball
        pc = p.catch_p_max * _sigmoid(p.catch_bias - p.catch_k_wr * d_wr
                                      + p.catch_k_sep * (d_def - d_wr) - p.catch_k_dist * dist)
        if rng.random() < pc:
            return Outcome("catch", yards=ty, td=ty >= cfg.field.goal_line)
    return Outcome("incomplete")
