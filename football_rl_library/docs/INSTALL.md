# Installing and importing football_rl

Use this guide to add `football_rl` to another project. The other guides cover [playing it](PLAY.md) and [connecting a model](MODEL.md).

## Requirements
- Python 3.10 or newer
- `numpy` (installed automatically)
- `pygame`, only for a window (watching or human play)
- An ML framework, only if a model is used. The library never imports TensorFlow or PyTorch.

## Install

**From GitHub**
```bash
pip install "git+https://github.com/JayIyer16/football-rl.git"
pip install "football_rl[render] @ git+https://github.com/JayIyer16/football-rl.git"   # with pygame
```

**From a local clone** (editable, so changes to the library show up immediately):
```bash
git clone https://github.com/JayIyer16/football-rl.git
cd football-rl
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[render,test]"
```

Extras: `render` installs pygame and `test` installs pytest.

As a dependency of another project, add this to its `requirements.txt` or `pyproject.toml`:
```
football_rl @ git+https://github.com/JayIyer16/football-rl.git
```

## Check it works
```bash
python -c "import football_rl as fb; env = fb.make(); s, info = env.reset(); print(s.shape, env.agents)"
```
This prints something like `(72,) ['qb']`. To run the test suite, run `pytest` from the repo root.

## The import surface
Everything is available from the top-level package:
```python
import football_rl as fb

fb.make(**settings)          # build an environment (shorthand for FootballEnv(Config(**settings)))
fb.Config, fb.QBAuto         # all settings (football_rl/config.py)
fb.FootballEnv               # the environment class
fb.run                       # play plays with a model / the built-in offense / a human
fb.watch, fb.play_human      # visualize a model, the built-in offense, or play interactively
fb.model_policy, fb.random_policy
fb.register_scheme, fb.DefenseScheme    # write a custom defense
fb.ROUTES, fb.PLAYBOOK, fb.Route        # routes and plays
```

## Minimal usage in a project
```python
import football_rl as fb

env = fb.make(n_wr=3, defense="zone", seed=0)
state, info = env.reset()
while True:
    action = int(env.legal_actions("qb")[0])
    state, reward, terminated, truncated, info = env.step({"qb": action})
    if terminated or truncated:
        break
print(info["outcome"], info["yards"])
```

## Rendering on a machine without a display
Set `SDL_VIDEODRIVER=dummy` and use `render_mode="rgb_array"`. `env.render()` then returns an `(H, W, 3)` uint8 image, so frames can be saved or make videos without a window.

## Troubleshooting
| Problem | Fix |
|---|---|
| `ModuleNotFoundError: football_rl` | Install it into the same environment Python runs from, for example `.venv/bin/python -m pip install ...`. |
| `ModuleNotFoundError: pygame` | `pip install pygame`, or install the `render` extra. |
| `ValueError: ... needs n_ol >= 1` | `ol="block"` or `"move"` needs at least one OL. Set `n_ol` or use `ol="auto"`. |
| `step()` raises "not trained agents" | An action was passed for a role that is automatic. Set `wr="route"` or `ol="block"` to train it, and check `env.agents`. |
| `step()` raises "finished play" | Call `env.reset()` after `terminated` or `truncated`. |
