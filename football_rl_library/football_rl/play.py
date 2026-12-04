"""Running policies (a model, the built-in offense, or a human) and watching the game.
Nothing here imports torch / tensorflow.

A policy is any `fn(state, mask) -> action_index`; for several trained roles pass
`{"qb": fn, "wr1": fn2, ...}`. Roles without a policy are played by the built-in offense.
"""
from __future__ import annotations

import random
from collections import deque
from typing import Callable, NamedTuple

import numpy as np


# --- transitions
class Transition(NamedTuple):
    """One decision of one agent. `k` ticks passed since its previous decision; `reward` already folds in
    the ticks in between, so bootstrap with `gamma**k`."""
    agent: str
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool               # True only for a real play end (a timeout is not `done`: keep bootstrapping)
    mask: np.ndarray         # legal actions at `state`
    next_mask: np.ndarray    # legal actions at `next_state`
    k: int


class ReplayBuffer:
    """Fixed-size FIFO store of Transitions, kept separately per agent."""

    def __init__(self, capacity: int = 100_000):
        self.capacity = capacity
        self._data: dict[str, deque] = {}

    def add(self, t: Transition) -> None:
        self._data.setdefault(t.agent, deque(maxlen=self.capacity)).append(t)

    def __len__(self) -> int:
        return sum(len(d) for d in self._data.values())

    def sample(self, batch_size: int, agent: str | None = None) -> dict[str, np.ndarray]:
        """Random batch as stacked arrays: state, action, reward, next_state, done, mask, next_mask, k."""
        if agent is None:
            if len(self._data) != 1:
                raise ValueError(f"several agents stored ({list(self._data)}); pass agent=")
            agent = next(iter(self._data))
        d = self._data[agent]
        batch = random.sample(list(d), min(batch_size, len(d)))
        f = lambda name, dtype: np.array([getattr(t, name) for t in batch], dtype=dtype)
        return {"state": f("state", np.float32), "action": f("action", np.int64), "reward": f("reward", np.float32),
                "next_state": f("next_state", np.float32), "done": f("done", np.float32),
                "mask": f("mask", bool), "next_mask": f("next_mask", bool), "k": f("k", np.int64)}


# --- policies
def random_policy(seed: int | None = None) -> Callable:
    """Uniformly random legal action."""
    rng = np.random.default_rng(seed)
    return lambda state, mask: int(rng.choice(np.flatnonzero(mask)))


def model_policy(model: Callable, sample: bool = False, seed: int | None = None) -> Callable:
    """Wrap a model into a policy. `model(state) -> 1-D array of scores` (logits, probabilities, values...,
    one per action). Illegal actions are masked out, and outputs beyond the agent's action count (a shared
    model padded to the largest action set) are ignored. Picks the highest score, or with `sample=True`
    samples from softmax(scores)."""
    rng = np.random.default_rng(seed)

    def policy(state, mask):
        scores = np.array(model(state), dtype=np.float64)[:len(mask)]
        scores[~mask] = -np.inf
        if not sample:
            return int(scores.argmax())
        p = np.exp(scores - scores.max())
        return int(rng.choice(len(p), p=p / p.sum()))
    return policy


def q_policy(q_fn: Callable) -> Callable:
    """Greedy policy from `q_fn(state) -> 1-D array of Q-values`. Illegal actions are masked out, and
    outputs beyond the agent's action count (a shared net padded to the largest action set) are ignored."""
    def policy(state, mask):
        q = np.array(q_fn(state), dtype=np.float64)[:len(mask)]
        q[~mask] = -np.inf
        return int(q.argmax())
    return policy


# --- the driver
def run(env, policy=None, mode: str = "model", episodes: int = 1, epsilon: float = 0.0,
        buffer: ReplayBuffer | None = None, gamma: float = 0.99, render: bool = False,
        seed: int | None = None, **reset_kwargs) -> list[dict]:
    """Play `episodes` plays and return one summary dict per play (outcome, yards, td, reward, ticks, defense).

    mode "model": trained roles are driven by `policy` (with `epsilon` random exploration).
    mode "auto":  the built-in offense plays everything (no policy needed).
    mode "human": a human controls the QB with the keyboard (needs pygame; Left/Right move, 1-9 throw to that
                  receiver, 0 or T throw away, Esc quit, Space pause). Other trained roles use `policy` if given.
    If `buffer` is given, every decision made by `policy` / a human is stored as a Transition (one decision
    per `env.step`, so `k` and `gamma` count steps, i.e. frame_skip ticks each).
    Extra keyword arguments (defense=..., routes=...) go to `env.reset`.
    """
    if mode not in ("model", "auto", "human"):
        raise ValueError("mode must be 'model', 'auto' or 'human'")
    if mode == "human" and "qb" not in env.agents:
        raise ValueError("human mode needs Config(qb='learned')")
    pols = _policies(env, policy) if mode != "auto" else {}
    if mode == "model" and not pols:
        raise ValueError("mode='model' needs a policy")
    render = render or mode == "human"
    if render and env.render_mode is None:
        env.render_mode = "human"
    keys = _HumanQB(env) if mode == "human" else None
    rng = np.random.default_rng(seed)
    results = []
    for ep in range(episodes):
        state, info = env.reset(seed=seed if ep == 0 else None, **reset_kwargs)
        if render:
            env.render()
        pending: dict[str, list] = {}               # agent -> [state, action, mask, reward, k]
        total, done = 0.0, False
        while not done:
            acts = {}
            for ag in env.agents:
                if not info["active"][ag]:
                    continue
                mask = info["masks"][ag]
                if keys is not None and ag == "qb":
                    a = keys.action()
                elif ag in pols:
                    a = int(rng.choice(np.flatnonzero(mask))) if rng.random() < epsilon else pols[ag](state, mask)
                else:
                    continue                        # built-in offense plays this role
                acts[ag] = a
                if buffer is not None:
                    if ag in pending:
                        buffer.add(_close(ag, pending.pop(ag), state, mask, False))
                    pending[ag] = [state, a, mask, 0.0, 0]
            state, reward, terminated, truncated, info = env.step(acts)
            done = terminated or truncated
            total += reward
            for p in pending.values():
                p[3] += gamma ** p[4] * reward
                p[4] += 1
            if render:
                env.render()
                if env.renderer.quit_requested:
                    env.close()
                    return results
                if env.renderer.reset_requested:
                    env.renderer.reset_requested = False
                    break
        for ag, p in pending.items():
            buffer.add(_close(ag, p, state, info["masks"][ag], terminated))
        results.append({"outcome": info["outcome"], "yards": info["yards"], "td": info["td"], "reward": total,
                        "ticks": info["tick"], "defense": info["defense"]})
        if mode == "human":
            print(info["defense"], info["outcome"], round(info["yards"], 1))
            for _ in range(12):                     # linger on the final frame
                env.render()
    return results


def play_human(env, episodes: int = 10, policy=None, **kw) -> list[dict]:
    """Play the QB in a window (needs pygame and a QB that is a trained role)."""
    return run(env, policy, mode="human", episodes=episodes, **kw)


def watch(env, policy=None, episodes: int = 10, **kw) -> list[dict]:
    """Watch a policy play in a window (needs pygame). Without a policy, watch the built-in offense."""
    return run(env, policy, mode="model" if policy is not None else "auto", episodes=episodes, render=True, **kw)


def _policies(env, policy) -> dict:
    if policy is None:
        return {}
    if isinstance(policy, dict):
        bad = set(policy) - set(env.agents)
        if bad:
            raise ValueError(f"no such trained agents {sorted(bad)}; env.agents = {env.agents}")
        return policy
    return {a: policy for a in env.agents}


def _close(agent, p, next_state, next_mask, done) -> Transition:
    state, action, mask, reward, k = p
    return Transition(agent, state, action, float(reward), next_state, bool(done), mask, next_mask, k)


class _HumanQB:
    """Keyboard -> QB action index (pygame)."""

    def __init__(self, env):
        import pygame
        self.pg, self.names = pygame, env.actions["qb"]
        leads = env.cfg.passing.lead_options
        lead = leads[len(leads) // 2]
        self.keys = {getattr(pygame, f"K_{w + 1}"): f"throw_wr{w + 1}_lead{lead:g}" for w in range(min(9, env.cfg.n_wr))}
        self.keys.update({pygame.K_0: "throw_away", pygame.K_t: "throw_away"})

    def action(self) -> int:
        pg, pending = self.pg, None
        for e in pg.event.get(pg.KEYDOWN):
            if e.key in self.keys:
                pending = self.keys[e.key]
            else:
                pg.event.post(e)                    # let the renderer see Esc / Space / H
        if pending:
            return self.names.index(pending)
        held = pg.key.get_pressed()
        return self.names.index("left" if held[pg.K_LEFT] else "right" if held[pg.K_RIGHT] else "stay")


class _HumanQB:
    """Keyboard -> QB action index (pygame)."""

    def __init__(self, env):
        import pygame
        self.pg, self.names = pygame, env.actions["qb"]
        leads = env.cfg.passing.lead_options
        lead = leads[len(leads) // 2]
        self.keys = {getattr(pygame, f"K_{w + 1}"): f"throw_wr{w + 1}_lead{lead:g}" for w in range(min(9, env.cfg.n_wr))}
        self.keys.update({pygame.K_0: "throw_away", pygame.K_t: "throw_away"})

    def action(self) -> int:
        pg, pending = self.pg, None
        for e in pg.event.get(pg.KEYDOWN):
            if e.key in self.keys:
                pending = self.keys[e.key]
            else:
                pg.event.post(e)                    # let the renderer see Esc / Space / H
        if pending:
            return self.names.index(pending)
        held = pg.key.get_pressed()
        return self.names.index("left" if held[pg.K_LEFT] else "right" if held[pg.K_RIGHT] else "stay")
