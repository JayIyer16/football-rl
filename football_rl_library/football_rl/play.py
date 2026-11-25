"""Running policies (a model, the built-in offense, or a human) and watching the game.
Nothing here imports torch / tensorflow.

A policy is any `fn(state, mask) -> action_index`; for several trained roles pass
`{"qb": fn, "wr1": fn2, ...}`. Roles without a policy are played by the built-in offense.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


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


# --- the driver
def run(env, policy=None, mode: str = "model", episodes: int = 1, render: bool = False,
        seed: int | None = None, **reset_kwargs) -> list[dict]:
    """Play `episodes` plays and return one summary dict per play (outcome, yards, td, reward, ticks, defense).

    mode "model": trained roles are driven by `policy`.
    mode "auto":  the built-in offense plays everything (no policy needed).
    mode "human": a human controls the QB with the keyboard (needs pygame; Left/Right move, 1-9 throw to that
                  receiver, 0 or T throw away, Esc quit, Space pause). Other trained roles use `policy` if given.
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
    results = []
    for ep in range(episodes):
        state, info = env.reset(seed=seed if ep == 0 else None, **reset_kwargs)
        if render:
            env.render()
        total, done = 0.0, False
        while not done:
            acts = {}
            for ag in env.agents:
                if not info["active"][ag]:
                    continue
                if keys is not None and ag == "qb":
                    acts[ag] = keys.action()
                elif ag in pols:
                    acts[ag] = pols[ag](state, info["masks"][ag])
            state, reward, terminated, truncated, info = env.step(acts)
            done = terminated or truncated
            total += reward
            if render:
                env.render()
                if env.renderer.quit_requested:
                    env.close()
                    return results
                if env.renderer.reset_requested:
                    env.renderer.reset_requested = False
                    break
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
