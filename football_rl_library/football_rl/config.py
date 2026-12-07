"""Every setting for football_rl lives in this one file.

    import football_rl as fb
    env = fb.make(n_wr=3, n_def=5, defense="zone", wr="auto", wr_routes=["post", "go", "slant"])

`make(**kwargs)` just builds a `Config(**kwargs)`; a Config can also be edited directly:

    cfg = fb.Config(); cfg.speeds.wr = 9.0; cfg.max_ticks = 100; env = fb.FootballEnv(cfg)

The top of `Config` holds the settings most often changed; the nested dataclasses
above it hold the physics / balance numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field as _field


# --- physics / balance
@dataclass
class FieldCfg:
    width: float = 53.3          # sideline to sideline, centered at x=0
    y_min: float = -10.0         # playable region (line of scrimmage is y=0)
    y_max: float = 40.0
    goal_line: float = 30.0      # a catch at y >= goal_line is a TD

    @property
    def half_width(self) -> float:
        return self.width / 2.0


@dataclass
class SpeedCfg:  # yards / second
    wr: float = 8.5
    db: float = 8.0
    rusher: float = 4.5          # effective speed of a pass rusher
    ol: float = 6.0
    qb: float = 2.5              # lateral only (slower than the rusher, so he can be run down)
    ball: float = 20.0
    accel: float = 30.0          # yd/s^2 velocity change limit (all players)


@dataclass
class PassCfg:
    """Used by `physics.resolve_pass`."""
    lead_options: tuple = (0.0, 2.0, 4.0)   # QB throw choices: yards ahead of the receiver
    int_radius: float = 1.2      # a defender this close to the landing point can intercept
    p_int: float = 0.40
    pbu_radius: float = 1.8      # ... or break the pass up
    pbu_k: float = 1.0
    pbu_bias: float = -0.5
    catch_radius: float = 3.6    # a receiver this close to the landing point can catch
    catch_bias: float = 2.3      # p = p_max * sigmoid(bias - k_wr*d_wr + k_sep*(d_def-d_wr) - k_dist*dist)
    catch_k_wr: float = 1.0
    catch_k_sep: float = 0.6
    catch_p_max: float = 0.97
    catch_k_dist: float = 0.05
    throw_noise_per_yd: float = 0.06   # landing error std per axis, per yard thrown
    predict_iters: int = 4


@dataclass
class ContactCfg:
    tackle_radius: float = 1.2   # defender this close to the QB (pre-throw) = sack
    block_radius: float = 2.0    # an OL engages a rusher inside this
    p_shed: float = 0.15         # per-tick chance the rusher sheds the block
    block_hold_ticks: int = 30   # forced shed after this many ticks
    reengage_delay: int = 8      # OL cannot engage for this many ticks after a shed
    pocket_ticks: int = 35       # QB is sacked if still holding the ball at this tick
    block_anyone: bool = False   # True: an OL may engage ANY defender, not only scheme-flagged rushers
                                 # (defenders you train with `df="move"` can always be engaged and always rush)


@dataclass
class CoverageCfg:
    """Defense behaviour numbers (the scheme itself is chosen with `Config.defense`)."""
    man_cushion: float = 2.5     # man defender aims this far downfield of the receiver
    man_lag_ticks: int = 3       # defenders track where the receiver was this many ticks ago
    zone_lag_ticks: int = 2
    man_react_ticks: int = 3     # man/blitz defenders hold this many ticks after the snap
    zone_react_ticks: int = 2
    noise_std: float = 0.8       # gaussian noise on defender desired velocity (yd/s)
    zone_radius: float = 8.0     # receiver inside this of a landmark gets attacked
    rush_weights: tuple = (0.5, 0.5)         # blitz with no `blitzers` set: P(1 rusher), P(2)
    rush_lateral_noise: float = 1.0
    disguise_real: dict = _field(default_factory=lambda: {"man": 0.4, "blitz": 0.6})
    reaction_delay: int = 5      # ticks after a throw before defenders break on the ball
    ball_react_radius: float = 14.0


@dataclass
class RewardCfg:
    """Team reward, paid when the play ends (0 on every other tick)."""
    yard_scale: float = 10.0     # catch: yards / yard_scale; sack: QB depth / yard_scale (negative)
    td_bonus: float = 1.0
    int_penalty: float = 1.5
    sack_penalty: float = 0.0         # extra amount subtracted on a sack (on top of the yardage loss)
    incomplete_penalty: float = 0.0   # subtracted on an incomplete pass or pass breakup (reward -= this)
    no_throw_penalty: float = 0.0     # subtracted if time expires before the QB throws
    throw_away_penalty: float = 0.0   # subtracted when the QB throws the ball away
    # Defense reward is zero-sum (minus the offense reward) plus these optional bonuses, paid at the play end:
    def_sack_bonus: float = 0.0
    def_int_bonus: float = 0.0
    def_incomplete_bonus: float = 0.0   # incomplete pass or pass breakup


@dataclass
class QBAuto:
    """How an automated QB plays (used when `Config.qb == "auto"`, or for a learned QB
    that is not given an action)."""
    target: str | int = "open"   # "open" = most separation | "random" (per play) | receiver index
    hold_ticks: int = 16         # wait this long before throwing
    lead: float = 2.0            # yards ahead of the receiver
    throw_when_pressured: bool = True
    pressure_radius: float = 1.8


@dataclass
class AlignCfg:
    """Spots a player can choose when alignment is learned (`wr_align` / `df_align` = "learned").
    Action 0 is always 'keep' (the default alignment); the rest are the grid x_spots x y_spots."""
    x_spots: tuple = (-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0)
    wr_y_spots: tuple = (0.0, -1.0)                       # on the line / off the line
    def_y_spots: tuple = (1.5, 4.0, 7.0, 12.0, 16.0, 20.0)


# --- the main config
@dataclass
class Config:
    # ---- players on each side (the QB is always 1)
    n_wr: int = 2                # receivers, 1..6
    n_ol: int = 1                # blockers, 0..5
    n_def: int = 4               # defenders, 1..11

    # ---- defense: "man" | "zone" | "blitz" | "disguised" | "random" | {"man": .5, "zone": .5}
    #      (add a custom one with `@register_scheme` in football_rl/defense.py)
    defense: str | dict = "random"
    blitzers: int | None = None  # blitz only: fixed number of rushers (None = random 1-2)

    # ---- who is trained?  Anything "auto" is played by the built-in offense.
    qb: str = "learned"          # "learned" | "auto"
    wr: str = "auto"             # "auto" (runs its route) | "route" (picks a route at the snap) | "move" (steers every tick)
    ol: str = "auto"             # "auto" | "block" (picks a defender to block) | "move" (steers every tick)
    df: str = "auto"             # "auto" (built-in `defense` scheme) | "move" (each defender d1..dN steers every tick)
    df_agents: list | None = None   # defenders (1-based) that `df="move"` / `df_align="learned"` apply to; None = all
                                    # (the others stay with the scheme)

    # ---- learned pre-snap alignment (independent of wr / df). Offense aligns first, then the defense sees it.
    #      Adds agents wr1_align.. / d1_align.. that each get ONE decision before the snap (see env.phase).
    wr_align: str = "auto"       # "auto" | "learned" (receivers choose their alignment spot)
    df_align: str = "scheme"     # "scheme" (the scheme's alignment) | "learned" (defenders choose their spot)

    # ---- how the automated offense plays
    wr_routes: str | list = "playbook"   # "playbook" (random play) | "random" | a play name | ["slant", "post", ...]
    qb_auto: QBAuto = _field(default_factory=QBAuto)
    ol_auto: str = "block"       # "block" (pick up rushers) | "hold" (stay home; only engage rushers who come close)

    # ---- episode
    max_ticks: int = 80
    dt: float = 0.1
    frame_skip: int = 1          # ticks per env.step(): the action is repeated this many ticks (1 = decide every tick)
    seed: int | None = None
    align_noise: float = 0.5     # random jitter on pre-snap alignment (0 = deterministic formation)
    ol_decision_interval: int = 5   # "block" mode: ticks between OL re-assignments

    # ---- physics / balance
    field: FieldCfg = _field(default_factory=FieldCfg)
    speeds: SpeedCfg = _field(default_factory=SpeedCfg)
    passing: PassCfg = _field(default_factory=PassCfg)
    contact: ContactCfg = _field(default_factory=ContactCfg)
    coverage: CoverageCfg = _field(default_factory=CoverageCfg)
    reward: RewardCfg = _field(default_factory=RewardCfg)
    alignment: AlignCfg = _field(default_factory=AlignCfg)

    def validate(self) -> "Config":
        def check(ok, msg):
            if not ok:
                raise ValueError(msg)
        check(isinstance(self.frame_skip, int) and self.frame_skip >= 1, "frame_skip must be an integer >= 1")
        check(1 <= self.n_wr <= 6, "n_wr must be 1..6")
        check(0 <= self.n_ol <= 5, "n_ol must be 0..5")
        check(1 <= self.n_def <= 11, "n_def must be 1..11")
        check(self.qb in ("learned", "auto"), "qb must be 'learned' or 'auto'")
        check(self.wr in ("auto", "route", "move"), "wr must be 'auto', 'route' or 'move'")
        check(self.ol in ("auto", "block", "move"), "ol must be 'auto', 'block' or 'move'")
        check(self.ol == "auto" or self.n_ol > 0, "ol='block'/'move' needs n_ol >= 1")
        check(self.ol_auto in ("block", "hold"), "ol_auto must be 'block' or 'hold'")
        check(self.qb_auto.target in ("open", "random") or isinstance(self.qb_auto.target, int),
              "qb_auto.target must be 'open', 'random' or a receiver index")
        check(self.df in ("auto", "move"), "df must be 'auto' or 'move'")
        check(self.wr_align in ("auto", "learned"), "wr_align must be 'auto' or 'learned'")
        check(self.df_align in ("scheme", "learned"), "df_align must be 'scheme' or 'learned'")
        check(self.df_agents is None or (len(self.df_agents) > 0 and all(
            isinstance(j, int) and 1 <= j <= self.n_def for j in self.df_agents)),
            "df_agents must be None or a non-empty list of defender numbers 1..n_def")
        check(self.blitzers is None or 1 <= self.blitzers <= self.n_def, "blitzers must be 1..n_def")
        return self
