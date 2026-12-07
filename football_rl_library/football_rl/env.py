"""FootballEnv: a single-play 2D football simulator with a gym-like reset/step API.

`state` is one flat float32 array holding the full game state (see `env.layout`).
`env.agents` are the trained roles; every other role is played by the built-in offense.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from . import auto
from .config import Config
from .defense import SCHEMES, react_to_ball
from .physics import follow_route, integrate, predict_throw_target, resolve_pass, seek
from .routes import PLAYBOOK, ROUTES, build_route, route_names
from .state import State, player_names

_Y_CENTER, _Y_SCALE, _V_SCALE = 15.0, 25.0, 10.0     # state normalization
_MAX_FLIGHT = 3.0                                    # seconds; normalizes ball_ttl
_S2 = 0.7071067811865476


class Act(NamedTuple):
    """One entry of an action table. kind: move | throw_wr | throw_away | route | dir | assign."""
    name: str
    kind: str
    a: float = 0.0
    b: float = 0.0


COMPASS = [Act("stay", "dir", 0, 0), Act("N", "dir", 0, 1), Act("NE", "dir", _S2, _S2), Act("E", "dir", 1, 0),
           Act("SE", "dir", _S2, -_S2), Act("S", "dir", 0, -1), Act("SW", "dir", -_S2, -_S2),
           Act("W", "dir", -1, 0), Act("NW", "dir", -_S2, _S2)]


def build_tables(cfg: Config) -> dict[str, list[Act]]:
    """Action table for every role that can be trained. Index 0 is always the harmless no-op."""
    qb = [Act("stay", "move", 0), Act("left", "move", -1), Act("right", "move", 1)]
    for w in range(cfg.n_wr):
        for lead in cfg.passing.lead_options:
            qb.append(Act(f"throw_wr{w + 1}_lead{lead:g}", "throw_wr", w, lead))
    qb.append(Act("throw_away", "throw_away"))
    wr = ([Act(f"route_{n}", "route", i) for i, n in enumerate(route_names())]
          if cfg.wr == "route" else list(COMPASS))
    ol = ([Act("stay_home", "assign", -1)] + [Act(f"block_d{j + 1}", "assign", j) for j in range(cfg.n_def)]
          if cfg.ol == "block" else list(COMPASS))
    t = {}
    if cfg.qb == "learned":
        t["qb"] = qb
    if cfg.wr != "auto":
        t.update({f"wr{w + 1}": wr for w in range(cfg.n_wr)})
    if cfg.ol != "auto":
        t.update({f"ol{k + 1}": ol for k in range(cfg.n_ol)})
    if cfg.df == "move":
        t.update({f"d{j + 1}": list(COMPASS) for j in trained_defenders(cfg)})
    al = cfg.alignment                                # pre-snap alignment agents: action 0 keeps the default spot
    if cfg.wr_align == "learned":
        spots = [Act("keep", "keep")] + [Act(f"x{x:g}_y{y:g}", "spot", x, y) for x in al.x_spots for y in al.wr_y_spots]
        t.update({f"wr{w + 1}_align": spots for w in range(cfg.n_wr)})
    if cfg.df_align == "learned":
        spots = [Act("keep", "keep")] + [Act(f"x{x:g}_y{y:g}", "spot", x, y) for x in al.x_spots for y in al.def_y_spots]
        t.update({f"d{j + 1}_align": spots for j in trained_defenders(cfg)})
    return t


def trained_defenders(cfg: Config) -> list[int]:
    """0-based indices of the defenders `df="move"` / `df_align="learned"` apply to."""
    return list(range(cfg.n_def)) if cfg.df_agents is None else sorted(j - 1 for j in set(cfg.df_agents))


class FootballEnv:
    def __init__(self, cfg: Config | None = None, render_mode: str | None = None):
        self.cfg = (cfg or Config()).validate()
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError("render_mode must be None, 'human' or 'rgb_array'")
        c = self.cfg
        self.render_mode = render_mode
        self.names = player_names(c.n_wr, c.n_ol, c.n_def)
        self.s = State(c.n_wr, c.n_ol, c.n_def)
        self.rng = np.random.default_rng(c.seed)
        self.scheme = None
        self._renderer = None
        self.phase = "play"                          # "off_align" | "def_align" (pre-snap, learned alignment) | "play"
        self._defense_spec = None

        # --- actions
        self._tables = build_tables(c)
        self.agents: list[str] = list(self._tables)
        self.actions: dict[str, list[str]] = {a: [x.name for x in t] for a, t in self._tables.items()}
        self.n_actions: dict[str, int] = {a: len(n) for a, n in self.actions.items()}
        self._trained_d = set(trained_defenders(c)) if c.df == "move" else set()
        self._dec = {a: False for a in self.agents}
        self._manual = {a: False for a in self.agents}
        self._mask_full, self._mask_noop = {}, {}
        for a, n in self.n_actions.items():
            full, noop = np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
            noop[0] = True
            full.flags.writeable = noop.flags.writeable = False
            self._mask_full[a], self._mask_noop[a] = full, noop

        # --- state vector layout
        self.layout: dict[str, slice] = {}
        o = 0

        def add(name, n):
            nonlocal o
            self.layout[name] = slice(o, o + n)
            o += n
        for p in self.names:
            add(f"{p}_pos", 2)
            add(f"{p}_vel", 2)
        add("ball_in_flight", 1)
        add("ball_pos", 2)
        add("ball_target", 2)
        add("ball_ttl", 1)
        add("thrown", 1)
        add("tick_frac", 1)
        for w in range(c.n_wr):
            add(f"wr{w + 1}_route", len(ROUTES))          # one-hot over route_names()
        for k in range(c.n_ol):
            add(f"ol{k + 1}_assign", c.n_def + 1)         # one-hot: [stay_home, d1..dN]
            add(f"ol{k + 1}_engaged", c.n_def + 1)        # one-hot: [none, d1..dN]
        self.state_dim = o
        self._route_at = [self.layout[f"wr{w + 1}_route"].start for w in range(c.n_wr)]
        self._assign_at = [self.layout[f"ol{k + 1}_assign"].start for k in range(c.n_ol)]
        self._engaged_at = [self.layout[f"ol{k + 1}_engaged"].start for k in range(c.n_ol)]
        hw = c.field.half_width
        self._scale = np.array([1 / hw, 1 / _Y_SCALE, 1 / _V_SCALE, 1 / _V_SCALE])
        self._off = np.array([0.0, -_Y_CENTER / _Y_SCALE, 0.0, 0.0])

    # --- public API
    def state(self) -> np.ndarray:
        """The full game state as a fresh 1-D float32 array of length `state_dim`
        (positions/velocities normalized; `env.layout[name]` slices out named parts)."""
        s, L, c = self.s, self.layout, self.cfg
        out = np.zeros(self.state_dim, dtype=np.float32)
        out[:4 * s.n] = (s.pv * self._scale + self._off).ravel()
        hw = c.field.half_width
        out[L["ball_in_flight"]] = s.ball_in_flight
        out[L["thrown"]] = s.thrown
        out[L["tick_frac"]] = s.tick / c.max_ticks
        if s.thrown:
            out[L["ball_pos"]] = (s.ball_pos[0] / hw, (s.ball_pos[1] - _Y_CENTER) / _Y_SCALE)
            out[L["ball_target"]] = (s.ball_target[0] / hw, (s.ball_target[1] - _Y_CENTER) / _Y_SCALE)
            out[L["ball_ttl"]] = max(0.0, s.ball_total_t - s.ball_t) / _MAX_FLIGHT
        for w, at in enumerate(self._route_at):
            out[at + s.route_id[w]] = 1.0
        for k in range(c.n_ol):
            out[self._assign_at[k] + s.ol_assign[k] + 1] = 1.0
            out[self._engaged_at[k] + s.ol_engaged[k] + 1] = 1.0
        return out

    def read(self, name: str, state: np.ndarray | None = None) -> np.ndarray:
        """Named part of a state vector, e.g. env.read("ball_pos") or env.read("qb_vel", saved_state)."""
        return (self.state() if state is None else state)[self.layout[name]]

    def named_state(self, state: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Every named part of a state vector as a dict, e.g. env.named_state()["qb_pos"]."""
        s = self.state() if state is None else state
        return {name: s[sl] for name, sl in self.layout.items()}

    def action_id(self, agent: str, name: str) -> int:
        """Action index for an action name, e.g. env.action_id("qb", "throw_wr1_lead2")."""
        return self.actions[agent].index(name)

    def mask(self, agent: str) -> np.ndarray:
        """Boolean array of legal actions for `agent` (only the no-op when it has no decision)."""
        return self._mask_full[agent] if self._dec[agent] else self._mask_noop[agent]

    def legal_actions(self, agent: str) -> list[int]:
        return [int(i) for i in np.flatnonzero(self.mask(agent))]

    def reset(self, seed: int | None = None, defense=None, routes=None):
        """Start a new play. `defense` / `routes` override the Config for this play only.
        Returns (state, info)."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        s = self.s
        s.reset()
        self._manual = {a: False for a in self.agents}
        self._place_offense(routes)
        self._defense_spec = defense
        self._setup(None)
        return self.state(), self._info(0)

    def step(self, actions=None):
        """Advance `cfg.frame_skip` ticks (cfg.dt seconds each), repeating `actions` on every tick; stops early
        if the play ends. `actions`: {agent: action_index}, or one int if a single role is trained. Roles that
        are missing, or have no decision on a tick (`info["active"]`), are played by the built-in offense, so
        a repeated throw is ignored once the ball is gone.
        Returns (state, reward, terminated, truncated, info)."""
        s = self.s
        if s.done:
            raise RuntimeError("step() called on a finished play; call reset()")
        acts = self._to_dict(actions)
        n_ev = len(s.events)
        if self.phase != "play":                     # pre-snap alignment: no time passes, no reward
            self._apply_alignment(acts)
            return self.state(), 0.0, False, False, self._info(n_ev)
        for _ in range(self.cfg.frame_skip):
            self._tick(acts)
            if s.done:
                break
        reward = self._reward() if s.done else 0.0
        return (self.state(), reward, s.done and s.outcome != "timeout",
                s.done and s.outcome == "timeout", self._info(n_ev, reward))

    def _tick(self, acts: dict) -> None:
        s, cfg = self.s, self.cfg
        self._act_qb(acts)
        if not s.done:                               # a throw-away ends the play immediately
            self._act_wrs(acts)
            self._act_ols(acts)
            self._defense_and_move(acts)
            s.tick += 1
            self._blocking()
            if not s.thrown:
                self._check_sack()
            if s.ball_in_flight and not s.done:
                self._advance_ball()
            if not s.done and s.tick >= cfg.max_ticks:
                self._finish("timeout", 0.0)
        self._compute_decisions()

    def render(self):
        """Draw the current frame (needs pygame). 'human' shows a window; 'rgb_array' returns an image."""
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from .render import Renderer
            self._renderer = Renderer(self.cfg, self.render_mode)
        return self._renderer.draw(self)

    @property
    def renderer(self):
        return self._renderer

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # --- reset helpers
    def _pick_routes(self, spec) -> list[str]:
        spec = self.cfg.wr_routes if spec is None else spec
        n, rng = self.s.n_wr, self.rng
        if isinstance(spec, (list, tuple)):
            names = list(spec)
        elif spec == "random":
            names = [route_names()[int(rng.integers(len(ROUTES)))] for _ in range(n)]
        elif spec == "playbook":
            names = PLAYBOOK[list(PLAYBOOK)[int(rng.integers(len(PLAYBOOK)))]]
        elif spec in PLAYBOOK:
            names = PLAYBOOK[spec]
        else:
            raise ValueError(f"wr_routes {spec!r}: use 'playbook', 'random', one of {list(PLAYBOOK)}, or a list of routes")
        names = [names[i % len(names)] for i in range(n)]
        bad = [r for r in names if r not in ROUTES]
        if bad:
            raise ValueError(f"unknown route(s) {bad}; available: {route_names()}")
        return names

    def _place_offense(self, routes) -> None:
        """Alignment (with optional jitter), OL homes, and each receiver's default route."""
        c, s, rng = self.cfg, self.s, self.rng
        noise, hw = c.align_noise, c.field.half_width
        clip = lambda x: float(np.clip(x + (rng.normal(0, noise) if noise > 0 else 0.0), -hw + 1, hw - 1))
        jit_y = lambda y: y + (rng.normal(0, noise * 0.5) if noise > 0 else 0.0)
        s.pos[0] = (clip(0.0), jit_y(-5.0))
        for w in range(s.n_wr):                      # outside-in: -15, 15, -9, 9, -3, 3
            x = (-1 if w % 2 == 0 else 1) * (15.0 - 6.0 * (w // 2))
            s.pos[s.wr0 + w] = (clip(x), 0.0)
            s.align[w] = s.pos[s.wr0 + w]
        for k in range(s.n_ol):
            s.pos[s.ol0 + k] = (clip((k - (s.n_ol - 1) / 2) * 2.5), jit_y(-1.0))
            s.ol_home[k] = s.pos[s.ol0 + k]
        s.routes_run = self._pick_routes(routes)
        for w, name in enumerate(s.routes_run):
            self._set_route(w, route_names().index(name))

    def _set_route(self, w: int, rid: int) -> None:
        s = self.s
        s.route_id[w] = rid
        s.route[w] = build_route(ROUTES[route_names()[rid]], s.align[w, 0], s.align[w, 1])
        s.route_wp[w] = 0

    def _make_defense(self, defense) -> None:
        """Pick the scheme for this play and put the defenders at its alignment."""
        spec = self.cfg.defense if defense is None else defense
        if spec == "random":
            spec = {k: 1.0 for k in SCHEMES}
        elif isinstance(spec, str):
            spec = {spec: 1.0}
        unknown = [k for k in spec if k not in SCHEMES]
        if unknown:
            raise ValueError(f"unknown defense {unknown}; available: {list(SCHEMES)}")
        p = np.array(list(spec.values()), dtype=float)
        name = list(spec)[int(self.rng.choice(len(p), p=p / p.sum()))]
        self.scheme = SCHEMES[name](self.cfg)
        s = self.s
        s.pos[s.d0:] = self.scheme.align(self.rng, s)
        s.scheme_name = self.scheme.name

    def _setup(self, after: str | None) -> None:
        """Walk the pre-snap sequence: [offense alignment] -> [defense alignment] -> snap.
        `after` is the phase that just finished (None at reset). A phase with learned alignment stops here and
        waits for `step`; with no learned alignment the whole sequence runs straight through (as it always has)."""
        c, s = self.cfg, self.s
        if after is None and c.wr_align == "learned":
            self.phase = "off_align"
            self._compute_decisions()
            return
        if after in (None, "off_align"):
            self._make_defense(self._defense_spec)
            if c.df_align == "learned":
                self.phase = "def_align"
                self._compute_decisions()
                return
        self.scheme.reset(self.rng, s)
        s.auto_target = int(self.rng.integers(s.n_wr))
        s.events.append((0, "snap", {"defense": s.scheme_name, "routes": list(s.routes_run)}))
        self.phase = "play"
        self._compute_decisions()

    def _apply_alignment(self, acts: dict) -> None:
        """Move the players that chose a spot (others keep the default), then go to the next phase."""
        s, hw = self.s, self.cfg.field.half_width
        off = self.phase == "off_align"
        for k in range(s.n_wr if off else s.n_def):
            act = self._chosen(f"wr{k + 1}_align" if off else f"d{k + 1}_align", acts)
            if act is None or act.kind != "spot":
                continue
            x, y = float(np.clip(act.a, -hw + 1, hw - 1)), float(act.b)
            if off:
                s.pos[s.wr0 + k] = s.align[k] = (x, y)
                self._set_route(k, s.route_id[k])    # the route starts from the new spot
            else:
                s.pos[s.d0 + k] = (x, y)
        self._setup(self.phase)

    # --- step helpers
    def _to_dict(self, actions) -> dict:
        if actions is None:
            return {}
        if isinstance(actions, (int, np.integer)):
            if len(self.agents) != 1:
                raise ValueError(f"pass a dict {{agent: action}}; trained agents are {self.agents}")
            acts = {self.agents[0]: actions}
        else:
            acts = actions
        bad = set(acts) - set(self.agents)
        if bad:
            raise ValueError(f"{sorted(bad)} are not trained agents (env.agents = {self.agents}); "
                             "set Config.qb/wr/ol to train them")
        return acts

    def _is_auto(self, role: str, acts: dict) -> bool:
        """True if the built-in offense should play `role` this tick: it is not a trained role, or
        it was not given an action at its last decision (it then stays auto until its next one)."""
        if role not in self._tables:
            return True
        if self._dec[role]:
            self._manual[role] = role in acts
        return not self._manual[role]

    def _chosen(self, role: str, acts: dict) -> Act | None:
        """The table entry an agent chose this tick (None if it has no decision or gave no action)."""
        return self._tables[role][int(acts[role])] if self._dec.get(role) and role in acts else None

    def _compute_decisions(self) -> None:
        s, c, d = self.s, self.cfg, self._dec
        for a in self.agents:
            if s.done:
                d[a] = False
            elif a.endswith("_align"):               # one decision, in its own pre-snap phase
                d[a] = self.phase == ("off_align" if a.startswith("wr") else "def_align")
            elif self.phase != "play":
                d[a] = False
            elif a == "qb":
                d[a] = not s.thrown
            elif a.startswith("wr"):
                d[a] = s.tick == 0 if c.wr == "route" else True
            elif a.startswith("ol"):
                d[a] = s.tick % c.ol_decision_interval == 0 if c.ol == "block" else True
            else:                                    # a defender with compass moves
                d[a] = True

    def _reward(self) -> float:
        s, r = self.s, self.cfg.reward
        if s.outcome == "catch":
            return s.yards / r.yard_scale + (r.td_bonus if s.td else 0.0)
        if s.outcome == "sack":
            return s.yards / r.yard_scale - r.sack_penalty
        if s.outcome == "int":
            return -r.int_penalty
        if s.outcome in ("incomplete", "pbu"):
            return -r.incomplete_penalty
        if s.outcome == "throw_away":
            return -r.throw_away_penalty
        if s.outcome == "timeout" and not s.thrown:
            return -r.no_throw_penalty
        return 0.0

    def _def_reward(self, off: float) -> float:
        """Defense reward: zero-sum with the offense, plus the optional bonuses in `cfg.reward`."""
        s, r = self.s, self.cfg.reward
        bonus = {"sack": r.def_sack_bonus, "int": r.def_int_bonus,
                 "incomplete": r.def_incomplete_bonus, "pbu": r.def_incomplete_bonus}.get(s.outcome, 0.0)
        return -off + bonus if s.done else 0.0

    def _info(self, n_ev: int, reward: float = 0.0) -> dict:
        s = self.s
        team = {"offense": reward, "defense": self._def_reward(reward)}
        return {"phase": self.phase, "team_rewards": team,
                "rewards": {a: team["defense" if a.startswith("d") else "offense"] for a in self.agents},
                "outcome": s.outcome, "yards": s.yards, "td": s.td, "tick": s.tick,
                "defense": s.scheme_name, "routes": list(s.routes_run),
                "active": dict(self._dec), "masks": {a: self.mask(a) for a in self.agents},
                "events": s.events[n_ev:]}

    def _finish(self, outcome: str, yards: float, td: bool = False) -> None:
        s = self.s
        s.done, s.outcome, s.yards, s.td = True, outcome, float(yards), bool(td)
        s.ball_in_flight = False
        s.events.append((s.tick, outcome, {"yards": yards, "td": td}))

    # --- offense
    def _act_qb(self, acts) -> None:
        s, cfg = self.s, self.cfg
        qdx = 0.0
        if self._is_auto("qb", acts):
            pick = auto.qb_decision(s, cfg)
            act = Act("auto_throw", "throw_wr", *pick) if pick else None
        else:
            act = self._chosen("qb", acts)
        if act is not None:
            if act.kind == "move":
                qdx = act.a * cfg.speeds.qb
            elif act.kind == "throw_away":
                s.thrown, s.throw_tick = True, s.tick
                s.events.append((s.tick, "throw", {"target": "away"}))
                self._finish("throw_away", 0.0)
            elif act.kind == "throw_wr":
                self._throw(int(act.a), act.b)
        s.des[0] = (qdx, 0.0)

    def _throw(self, w: int, lead: float) -> None:
        s, cfg = self.s, self.cfg
        tx, ty = predict_throw_target(s, w, lead, cfg)
        sig = cfg.passing.throw_noise_per_yd * math.hypot(tx - s.pos[0, 0], ty - s.pos[0, 1])
        if sig > 0:
            tx += self.rng.normal(0.0, sig)
            ty += self.rng.normal(0.0, sig)
        s.ball_start[:] = s.ball_pos[:] = s.pos[0]
        s.ball_target[:] = (tx, ty)
        s.ball_total_t = max(cfg.dt, math.hypot(tx - s.pos[0, 0], ty - s.pos[0, 1]) / cfg.speeds.ball)
        s.ball_t = 0.0
        s.thrown = s.ball_in_flight = True
        s.throw_tick = s.tick
        s.events.append((s.tick, "throw", {"target": f"wr{w + 1}", "lead": lead, "landing": (float(tx), float(ty))}))

    def _act_wrs(self, acts) -> None:
        s, cfg = self.s, self.cfg
        for w in range(s.n_wr):
            role = f"wr{w + 1}"
            act = None if self._is_auto(role, acts) else self._chosen(role, acts)
            if act is not None and cfg.wr == "move":
                s.des[s.wr0 + w] = (act.a * cfg.speeds.wr, act.b * cfg.speeds.wr)
                continue
            if act is not None:                      # "route": pick a route at the snap
                self._set_route(w, int(act.a))
                s.routes_run[w] = route_names()[int(act.a)]
            follow_route(s, w, cfg)

    def _act_ols(self, acts) -> None:
        s, cfg = self.s, self.cfg
        speed = cfg.speeds.ol
        targets = auto.ol_targets(s, cfg)
        for k in range(s.n_ol):
            role, i = f"ol{k + 1}", s.ol0 + k
            auto_play = self._is_auto(role, acts)
            act = None if auto_play else self._chosen(role, acts)
            if s.ol_engaged[k] >= 0:                 # locked up with a rusher
                s.des[i] = 0.0
            elif act is not None and cfg.ol == "move":
                s.des[i] = (act.a * speed, act.b * speed)
            else:
                if auto_play:
                    s.ol_assign[k] = targets[k]
                elif act is not None:                # "block": (re)assign
                    s.ol_assign[k] = int(act.a)
                j = s.ol_assign[k]
                if j >= 0:
                    seek(s, i, s.pos[s.d0 + j, 0], s.pos[s.d0 + j, 1], speed)
                else:
                    seek(s, i, s.ol_home[k, 0], s.ol_home[k, 1], speed, slow_radius=1.0)

    def _advance_ball(self) -> None:
        s = self.s
        s.ball_t += self.cfg.dt
        f = min(1.0, s.ball_t / s.ball_total_t)
        s.ball_pos[:] = s.ball_start + (s.ball_target - s.ball_start) * f
        if s.ball_t >= s.ball_total_t - 1e-9:
            s.ball_in_flight = False
            out = resolve_pass(s, self.rng, self.cfg)
            s.events.append((s.tick, "pass_resolved", {"outcome": out.kind}))
            self._finish(out.kind, out.yards, out.td)

    # --- defense / contact
    def _defense_and_move(self, acts: dict) -> None:
        s = self.s
        self.scheme.act(s, self.rng)
        steered = self._act_defenders(acts)
        react_to_ball(s, self.cfg, steered)
        for k, j in enumerate(s.ol_engaged):
            if j >= 0:
                s.des[s.d0 + j] = s.vel[s.d0 + j] = 0.0
                s.vel[s.ol0 + k] = 0.0
        integrate(s, self.cfg)

    def _act_defenders(self, acts: dict) -> set:
        """Overwrite the scheme's movement for trained defenders that were given an action. They always rush
        (any defender may be blocked) and move at DB speed. Returns the indices steered by an agent."""
        s, cfg = self.s, self.cfg
        steered = set()
        for j in self._trained_d:
            role = f"d{j + 1}"
            if self._is_auto(role, acts):
                continue
            act = self._chosen(role, acts)
            if act is not None:
                s.des[s.d0 + j] = (act.a * cfg.speeds.db, act.b * cfg.speeds.db)
                s.rusher[j] = True
                steered.add(j)
        return steered

    def _nearest_free_rusher(self, k: int, max_dist: float) -> int:
        s = self.s
        best, bd = -1, max_dist
        for j in range(s.n_def):
            if (s.rusher[j] or self.cfg.contact.block_anyone) and j not in s.ol_engaged:
                d = math.hypot(*(s.pos[s.d0 + j] - s.pos[s.ol0 + k]))
                if d < bd:
                    best, bd = j, d
        return best

    def _blocking(self) -> None:
        s, c = self.s, self.cfg.contact
        for k in range(s.n_ol):
            if s.ol_engaged[k] >= 0:
                s.block_ticks[k] += 1
                if self.rng.random() < c.p_shed or s.block_ticks[k] >= c.block_hold_ticks:
                    s.events.append((s.tick, "block_shed", {"ol": k + 1, "defender": s.ol_engaged[k] + 1}))
                    s.ol_engaged[k] = -1
                    s.ol_cooldown[k] = c.reengage_delay
            elif s.ol_cooldown[k] > 0:
                s.ol_cooldown[k] -= 1
            else:
                j = self._nearest_free_rusher(k, c.block_radius)
                if j >= 0:
                    s.ol_engaged[k], s.block_ticks[k] = j, 0
                    s.vel[s.d0 + j] = s.vel[s.ol0 + k] = 0.0
                    s.events.append((s.tick, "block_engaged", {"ol": k + 1, "defender": j + 1}))

    def _check_sack(self) -> None:
        s = self.s
        d = np.hypot(s.pos[s.d0:, 0] - s.pos[0, 0], s.pos[s.d0:, 1] - s.pos[0, 1])
        if d.min() < self.cfg.contact.tackle_radius:
            self._finish("sack", float(s.pos[0, 1]))
        elif s.tick >= self.cfg.contact.pocket_ticks:
            s.events.append((s.tick, "pocket_collapse", {}))
            self._finish("sack", float(s.pos[0, 1]))


def make(cfg: Config | None = None, render_mode: str | None = None, **settings) -> FootballEnv:
    """Build an env. `make(n_wr=3, defense="zone")` is shorthand for FootballEnv(Config(n_wr=3, defense="zone"))."""
    if cfg is not None and settings:
        raise ValueError("pass either a Config or keyword settings, not both")
    return FootballEnv(cfg or Config(**settings), render_mode)
