"""Mutable per-episode state. Player index order: QB, WRs, OLs, defenders."""
from __future__ import annotations

import numpy as np


def player_names(n_wr: int, n_ol: int, n_def: int) -> list[str]:
    return (["qb"] + [f"wr{i + 1}" for i in range(n_wr)] + [f"ol{i + 1}" for i in range(n_ol)]
            + [f"d{i + 1}" for i in range(n_def)])


class State:
    def __init__(self, n_wr: int, n_ol: int, n_def: int):
        self.n_wr, self.n_ol, self.n_def = n_wr, n_ol, n_def
        self.wr0, self.ol0, self.d0 = 1, 1 + n_wr, 1 + n_wr + n_ol
        self.n = self.d0 + n_def
        self.pv = np.zeros((self.n, 4))              # [x, y, vx, vy] per player
        self.pos, self.vel = self.pv[:, :2], self.pv[:, 2:]
        self.des = np.zeros((self.n, 2))             # desired velocity this tick
        self.rusher = np.zeros(n_def, dtype=bool)    # set by the defense scheme each tick
        self.reset()

    def reset(self) -> None:
        self.pv[:] = 0.0
        self.des[:] = 0.0
        self.rusher[:] = False
        self.tick = 0
        self.thrown = self.ball_in_flight = False
        self.ball_pos = np.zeros(2)
        self.ball_start = np.zeros(2)
        self.ball_target = np.zeros(2)
        self.ball_total_t = self.ball_t = 0.0
        self.throw_tick = -1
        self.align = np.zeros((self.n_wr, 2))
        self.route: list[list] = [[] for _ in range(self.n_wr)]   # [(x, y, speed_fraction), ...]
        self.route_id = [0] * self.n_wr
        self.route_wp = [0] * self.n_wr                            # current waypoint
        self.auto_target = 0                                       # receiver an auto QB throws to
        self.ol_home = np.zeros((self.n_ol, 2))
        self.ol_assign = [-1] * self.n_ol                          # defender index or -1 (stay home)
        self.ol_engaged = [-1] * self.n_ol                         # defender index or -1
        self.block_ticks = [0] * self.n_ol
        self.ol_cooldown = [0] * self.n_ol
        self.done = False
        self.outcome: str | None = None
        self.yards = 0.0
        self.td = False
        self.scheme_name = ""
        self.routes_run: list[str] = []
        self.events: list = []
