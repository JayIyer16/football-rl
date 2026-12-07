# football_rl

A small, fast, configurable 2D football passing-play environment for reinforcement learning.
One play is one episode. It needs only numpy (pygame is optional, for watching or playing) and works
with any framework.

```
pip install -e ".[render]"
```

```python
import football_rl as fb

env = fb.make(n_wr=3, n_ol=2, n_def=5, defense="zone", wr_routes=["post", "go", "slant"])
state, info = env.reset()                        # state: one flat float32 array with the full game
env.actions["qb"]                                # ['stay', 'left', 'right', 'throw_wr1_lead0', ...]
state, reward, terminated, truncated, info = env.step({"qb": 4})
```

- **Configure everything in one place:** players per side, the defense scheme, which roles are controlled and
  which the built-in offense plays, and how that offense plays. All settings are in
  [`football_rl/config.py`](football_rl/config.py) and can be passed to `fb.make(...)`.
- **Read the game:** `env.state()` is the full state, `env.actions[agent]` lists the actions, and
  `env.legal_actions(agent)` gives the legal ones.
- **Drive it with a model:** `fb.run(env, fb.model_policy(model_fn))`, where `model_fn(state)` returns one score per action.
- **See it:** `fb.watch(env, policy)` shows a model or the built-in offense, `fb.play_human(env)` lets a human play the QB.

## Guides
- [Install and import](docs/INSTALL.md)
- [Play: human, random, watch the built-in offense](docs/PLAY.md)
- [Connect a model: input state, output actions, visualization](docs/MODEL.md)
- [Train the defense, learned alignment, self-play](docs/DEFENSE.md)

Examples are in [`examples/`](examples). Run the tests with `pip install -e ".[test]" && pytest`.

## Layout
`config.py` settings · `env.py` the environment · `defense.py` defensive schemes · `auto.py` built-in QB/OL ·
`routes.py` routes and playbook · `physics.py` movement, throws, catch/interception rules ·
`play.py` `run`, `watch`, `play_human`, policies · `render.py` pygame window.
