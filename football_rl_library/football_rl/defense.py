"""Defensive schemes. Pick one with `Config.defense`; add a custom scheme with a subclass:

    @register_scheme("prevent")
    class Prevent(DefenseScheme):
        def align(self, rng, s): ...   # (n_def, 2) pre-snap positions
        def act(self, s, rng): ...     # write s.des[s.d0:] (desired velocity) and s.rusher

then `Config(defense="prevent")`. A fresh scheme instance is created every play, so
per-play state may live on `self`. Schemes work for any n_def / n_wr.
"""
from __future__ import annotations

import math

import numpy as np

from .config import Config
from .physics import seek
from .state import State

SCHEMES: dict[str, type] = {}


def register_scheme(name: str):
    def deco(cls):
        cls.name = name
        SCHEMES[name] = cls
        return cls
    return deco


def _spread(k: int, half: float) -> list[float]:
    """k x-positions spread evenly over [-half, half]."""
    return [] if k == 0 else [0.0] if k == 1 else [float(x) for x in np.linspace(-half, half, k)]


def zone_landmarks(n: int) -> list[tuple]:
    """Zone spots for n defenders: half deep (y=16), half underneath (y=7), left to right.
    n=4 gives the classic Cover-2 look: flats at +-14, deep halves at +-7."""
    n_deep = (n + 1) // 2
    pts = [(x, 16.0) for x in _spread(n_deep, 7.0)] + [(x, 7.0) for x in _spread(n - n_deep, 14.0)]
    return sorted(pts)


class DefenseScheme:
    name = "base"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.n = cfg.n_def
        self._noise = np.zeros((self.n, 2))
        self._hist = np.zeros((max(cfg.coverage.man_lag_ticks, cfg.coverage.zone_lag_ticks) + 1, cfg.n_wr, 2))
        self._hn = 0

    def align(self, rng: np.random.Generator, s: State) -> np.ndarray:
        raise NotImplementedError

    def reset(self, rng: np.random.Generator, s: State) -> None:
        """Called after alignment; assign roles for the play."""

    def act(self, s: State, rng: np.random.Generator) -> None:
        raise NotImplementedError

    # helpers shared by schemes
    def _jitter(self, rng, pos: np.ndarray) -> np.ndarray:
        n = self.cfg.align_noise
        return pos + rng.normal(0.0, n, size=pos.shape) if n > 0 else pos

    def _drive(self, s: State, j: int, tx: float, ty: float, rusher: bool = False, slow: float = 1.5) -> None:
        i = s.d0 + j
        seek(s, i, tx, ty, self.cfg.speeds.rusher if rusher else self.cfg.speeds.db, slow_radius=slow)
        std, nz, des = self.cfg.coverage.noise_std, self._noise[j], s.des[i]
        des[0] += nz[0] * std
        des[1] += nz[1] * std

    def _hold(self, s: State, j: int) -> None:
        s.des[s.d0 + j] = 0.0

    def _observe(self, s: State) -> None:
        """Record receiver positions so defenders react to where they WERE (reaction lag)."""
        self._hist[1:] = self._hist[:-1]
        self._hist[0] = s.pos[s.wr0:s.ol0]
        self._hn += 1

    def _seen(self, w: int, lag: int):
        k = min(lag, self._hn - 1)
        return self._hist[k, w, 0], self._hist[k, w, 1]

    def _man(self, s: State, j: int, w: int) -> None:
        c = self.cfg.coverage
        x, y = self._seen(w, c.man_lag_ticks)
        self._drive(s, j, x, y + c.man_cushion)

    def _zone(self, s: State, j: int, lm, radius: float) -> None:
        """Attack the nearest receiver within `radius` of landmark `lm`, else sit on it."""
        i = s.d0 + j
        best, bd, bp = -1, 1e9, None
        for w in range(self.cfg.n_wr):
            x, y = self._seen(w, self.cfg.coverage.zone_lag_ticks)
            if math.hypot(x - lm[0], y - lm[1]) < radius:
                dd = math.hypot(x - s.pos[i, 0], y - s.pos[i, 1])
                if dd < bd:
                    best, bd, bp = w, dd, (x, y)
        if best >= 0:
            self._drive(s, j, bp[0], bp[1] + 1.0)
        else:
            self._drive(s, j, lm[0], lm[1])


@register_scheme("man")
class Man(DefenseScheme):
    """Defenders 1..n_wr each trail a receiver (left-to-right pairing); any extra defenders
    play deep zone over the top."""

    def _setup(self, s: State) -> None:
        order = np.argsort(s.pos[s.wr0:s.ol0, 0])                       # receivers left to right
        self.cover = {j: int(order[j]) for j in range(min(self.n, self.cfg.n_wr))}
        extras = [j for j in range(self.n) if j not in self.cover]
        self.hooks = {j: (x, 16.0) for j, x in zip(extras, _spread(len(extras), 7.0))}

    def align(self, rng, s):
        self._setup(s)
        p = np.zeros((self.n, 2))
        for j, w in self.cover.items():
            p[j] = (s.pos[s.wr0 + w, 0], 6.0)
        for j, lm in self.hooks.items():
            p[j] = lm
        return self._jitter(rng, p)

    def reset(self, rng, s):
        self._setup(s)
        s.rusher[:] = False

    def act(self, s, rng):
        rng.standard_normal(out=self._noise)
        self._observe(s)
        s.rusher[:] = False
        if s.tick < self.cfg.coverage.man_react_ticks:
            for j in range(self.n):
                self._hold(s, j)
            return
        for j, w in self.cover.items():
            self._man(s, j, w)
        for j, lm in self.hooks.items():
            self._zone(s, j, lm, self.cfg.coverage.zone_radius)


@register_scheme("zone")
class Zone(DefenseScheme):
    """Everyone sits on a landmark (deep halves + underneath) and attacks receivers who enter it."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.landmarks = zone_landmarks(self.n)

    def align(self, rng, s):
        return self._jitter(rng, np.array(self.landmarks, dtype=float))

    def act(self, s, rng):
        rng.standard_normal(out=self._noise)
        self._observe(s)
        s.rusher[:] = False
        if s.tick < self.cfg.coverage.zone_react_ticks:
            for j in range(self.n):
                self._hold(s, j)
            return
        for j in range(self.n):
            self._zone(s, j, self.landmarks[j], self.cfg.coverage.zone_radius)


@register_scheme("blitz")
class Blitz(Man):
    """The last k defenders (the deep ones, when there are extras) rush the QB; the rest play man.
    k = `Config.blitzers`, or a random 1-2."""

    rush_idx: tuple | None = None

    def _pick(self, rng):
        k = self.cfg.blitzers
        if k is None:
            p = np.asarray(self.cfg.coverage.rush_weights, dtype=float)
            k = 1 + int(rng.choice(len(p), p=p / p.sum()))
        self.rush_idx = tuple(range(self.n - min(k, self.n), self.n))

    def align(self, rng, s):
        pos = super().align(rng, s)
        if self.rush_idx is None:
            self._pick(rng)
        k = len(self.rush_idx)
        xs = _spread(k, 3.0) if k > 1 else [float(rng.choice((-3.0, 3.0)))]
        for j, x in zip(self.rush_idx, xs):                  # visible tell: rushers walk up
            pos[j] = (x, 1.5)
        return pos

    def reset(self, rng, s):
        super().reset(rng, s)
        if self.rush_idx is None:
            self._pick(rng)
        self.aim = rng.normal(0.0, self.cfg.coverage.rush_lateral_noise, size=self.n)

    def act(self, s, rng):
        super().act(s, rng)
        if s.tick < self.cfg.coverage.man_react_ticks:
            return
        for j in self.rush_idx:
            s.rusher[j] = True
            self._drive(s, j, s.pos[0, 0] + self.aim[j], s.pos[0, 1], rusher=True, slow=0.0)


@register_scheme("disguised")
class Disguised(DefenseScheme):
    """Shows a zone shell pre-snap, then plays man or blitz (`coverage.disguise_real`)."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.shell = Zone(cfg)
        w = cfg.coverage.disguise_real
        self._names = list(w)
        self._p = np.array([w[k] for k in self._names], dtype=float)
        self.real: DefenseScheme | None = None

    def align(self, rng, s):
        self.real = SCHEMES[self._names[int(rng.choice(len(self._names), p=self._p / self._p.sum()))]](self.cfg)
        return self.shell.align(rng, s)

    def reset(self, rng, s):
        self.real.reset(rng, s)

    def act(self, s, rng):
        self.real.act(s, rng)


def react_to_ball(s: State, cfg: Config, skip=()) -> None:
    """After a throw (+ reaction_delay), nearby defenders break toward the landing point.
    `skip`: defender indices a trained agent is steering (they decide for themselves)."""
    c = cfg.coverage
    if not s.thrown or s.tick - s.throw_tick < c.reaction_delay:
        return
    tx, ty = s.ball_target
    for j in range(s.n_def):
        if j in skip:
            continue
        i = s.d0 + j
        if math.hypot(s.pos[i, 0] - tx, s.pos[i, 1] - ty) < c.ball_react_radius:
            seek(s, i, tx, ty, cfg.speeds.rusher if s.rusher[j] else cfg.speeds.db, slow_radius=1.0)
