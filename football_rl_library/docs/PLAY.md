# Playing and watching: human, random and automatic

This guide covers running the environment without a model: watching the built-in offense, playing the QB, and running random actions. To connect a model, see [MODEL.md](MODEL.md). For installation, see [INSTALL.md](INSTALL.md).

The window features need pygame (`pip install pygame`).

## 1. How a game is set up
The environment is built in one line. Every setting lives in `football_rl/config.py` and can be passed as a keyword to `fb.make(...)`:

```python
import football_rl as fb

env = fb.make(
    n_wr=3, n_ol=2, n_def=5,               # players on each side (the QB is always 1)
    defense="zone",                        # "man" | "zone" | "blitz" | "disguised" | "random" | {"man": .5, "zone": .5}
    qb="auto", wr="auto", ol="auto",       # who is controlled; "auto" = built-in offense
    wr_routes=["post", "go", "slant"],     # how automatic receivers play
    seed=0,
)
```

### Settings reference
| Setting | Values | Meaning |
|---|---|---|
| `n_wr` / `n_ol` / `n_def` | 1-6 / 0-5 / 1-11 | Receivers, blockers, defenders |
| `defense` | scheme name, `"random"`, or a weight dict | Defense for each play. Override one play with `env.reset(defense="man")`. |
| `blitzers` | int or `None` | Blitz only: fixed number of rushers (`None` = 1 or 2 at random) |
| `qb` | `"learned"` / `"auto"` | Is the QB a trained agent or built-in? |
| `wr` | `"auto"` / `"route"` / `"move"` | Receivers run their route / pick a route at the snap / steer every tick |
| `ol` | `"auto"` / `"block"` / `"move"` | Blockers pick up rushers / choose a defender to block / steer every tick |
| `wr_routes` | `"playbook"`, `"random"`, a play name, or a list like `["slant", "post"]` | The route of each automatic receiver (a list is cycled across receivers) |
| `qb_auto` | `fb.QBAuto(target, hold_ticks, lead, throw_when_pressured, pressure_radius)` | How an automatic QB plays (see below) |
| `ol_auto` | `"block"` / `"hold"` | Pick up rushers, or stay home until one gets close |
| `max_ticks`, `dt` | 80, 0.1 | Play length in ticks, and seconds per tick |
| `align_noise` | 0.5 | Random jitter on pre-snap positions (0 = fixed formation) |

Available plays: `slant_go`, `go_go`, `curl_flat`, `out_dig`, `post_corner`, `comeback_slant`. Available routes: `go`, `slant`, `out`, `in`, `curl`, `post`, `corner`, `flat`, `comeback`, `hitch`, `drag`. Custom routes and plays can be added with `fb.ROUTES["name"] = fb.Route([(x, y), ...])` and `fb.PLAYBOOK["play"] = ("route1", "route2")`.

### Tuning the automatic QB
```python
env = fb.make(
    qb="auto",
    qb_auto=fb.QBAuto(
        target="open",              # "open" = receiver with most separation | "random" | a receiver index (0, 1, ...)
        hold_ticks=16,              # wait this many ticks (1 tick = 0.1 s) before throwing
        lead=2.0,                   # yards ahead of the receiver
        throw_when_pressured=True,  # throw early if a defender gets within pressure_radius
    ),
)
```

## 2. Modes explained
There are two separate kinds of "mode".

- **Role modes** (`qb=`, `wr=`, `ol=` in `fb.make`) decide **who is a trained agent** and what kind of action it chooses. This is set when the environment is built.
- **Run modes** (`mode=` in `fb.run`) decide **who supplies the actions** when plays are run: a model, the built-in offense, or a human.

### Role modes: what each setting means
Every offensive role is either **automatic** (the built-in offense plays it) or **trained** (it appears in `env.agents`, and actions are sent for it). The setting also fixes what the action is and how often it is chosen.

| Setting | In `env.agents`? | What the action chooses | How often it's chosen |
|---|---|---|---|
| `qb="auto"` | no | nothing: the built-in QB holds, then throws (see `qb_auto`) | n/a |
| `qb="learned"` (default) | `qb` | move left/right/stay, throw to receiver k with a lead, or throw away | every tick until the ball is thrown |
| `wr="auto"` (default) | no | nothing: receivers run `wr_routes` | n/a |
| `wr="route"` | `wr1`, `wr2`, ... | **which route to run** (one action per route) | once, at the snap (tick 0); the receiver then runs it by itself |
| `wr="move"` | `wr1`, `wr2`, ... | **which direction to run** (9 compass directions) | every tick |
| `ol="auto"` (default) | no | nothing: blockers pick up rushers (or hold, with `ol_auto="hold"`) | n/a |
| `ol="block"` | `ol1`, `ol2`, ... | **which defender to block**, or stay home | every 5 ticks (`ol_decision_interval`) |
| `ol="move"` | `ol1`, `ol2`, ... | **which direction to run** (9 compass directions) | every tick |

Things to know:
- `"route"` and `"block"` are **high-level** choices: the choice is made once and the player carries it out. `"move"` is **low-level** steering, so there are many more decisions per play and it is harder to learn.
- Each receiver and blocker is its own agent (`wr1`, `wr2`, `ol1`, ...) with its own action.
- With `wr="route"`, the route shown in `info["routes"]` at reset is the default from `wr_routes`. A route action sent at tick 0 replaces the default; if none is sent, the default is run.
- `env.agents` lists the agents that actions are supplied for:
  ```python
  env = fb.make(n_wr=2, n_ol=1, wr="route", ol="block")
  env.agents       # ['qb', 'wr1', 'wr2', 'ol1']
  env.actions["wr1"][:3]   # ['route_go', 'route_slant', 'route_out']
  ```

### Inactive agents and missing actions
Not every agent has a decision every tick. `info["active"]` says who does, and `env.legal_actions(agent)` returns only `[0]` (a no-op) for an agent that doesn't, so every agent can be asked for a legal action and the environment ignores the ones that don't count.

If a trained agent is left out of the actions sent when it has a decision, the built-in offense plays that role.

### Run modes: who supplies the actions
| `fb.run(...)` | Who acts | Needs |
|---|---|---|
| `mode="auto"` | the built-in offense plays everything, including roles marked as trained | nothing |
| `mode="model"` (default) | the policy plays the trained roles; roles without a policy are automatic | a `policy` (a function, or a dict per agent) |
| `mode="human"` | a human controls the QB with the keyboard; other trained roles use `policy` if given, else automatic | `qb="learned"` and pygame |

A random policy is just a model: `fb.run(env, fb.random_policy())`.

### Which combination to use
| Goal | Build with | Run with |
|---|---|---|
| Watch the built-in offense | `fb.make(render_mode="human")` | `fb.run(env, mode="auto", render=True)` |
| Play the QB interactively | `fb.make(render_mode="human")` | `fb.run(env, mode="human")` |
| Random QB, automatic receivers | `fb.make()` | `fb.run(env, fb.random_policy())` |
| Random QB and random receivers (pick routes) | `fb.make(wr="route")` | `fb.run(env, fb.random_policy())` |
| Random everything (QB, receivers, blockers) | `fb.make(wr="move", ol="move")` | `fb.run(env, fb.random_policy())` |
| Automatic QB, random receivers | `fb.make(qb="auto", wr="route")` | `fb.run(env, fb.random_policy())` |
| Drive the QB with a model | `fb.make()` | `fb.run(env, fb.model_policy(model_fn))`, see [MODEL.md](MODEL.md) |

A single policy passed to `fb.run` is used for **every** trained role. To give different roles different behavior, pass a dict: `fb.run(env, {"qb": qb_policy, "wr1": fb.random_policy(1)})`; roles missing from the dict are automatic.

## 3. Watch the built-in offense (`examples/watch_auto.py`)
```python
import football_rl as fb

env = fb.make(n_wr=3, n_ol=3, n_def=6, defense="random", qb="auto", wr_routes="random", render_mode="human")
fb.run(env, mode="auto", episodes=20, render=True)
```
Run it with `python examples/watch_auto.py`.

Window controls: **Space** pause, **→** single-step while paused, **R** skip to the next play, **+ / -** speed, **H** toggle the HUD, **Esc** quit.

The window shows: yellow circle = QB, colored circles = WRs (with dotted route lines), orange squares = OL, red triangles = defenders, white X = where the pass will land. An orange line shows a block in progress.

`run` returns one dictionary per play:
```python
results = fb.run(env, mode="auto", episodes=100)       # no window needed without render=True
print(sum(r["outcome"] == "catch" for r in results) / len(results))
```
Keys: `outcome` (catch, incomplete, pbu, int, sack, timeout, throw_away), `yards`, `td`, `reward`, `ticks`, `defense`.

## 4. Play the QB (`examples/human_play.py`)
```python
import football_rl as fb

env = fb.make(n_wr=3, defense="random", render_mode="human")
fb.run(env, mode="human", episodes=10)
```
Run it with `python examples/human_play.py`.

The human plays the QB, so the environment must have `qb="learned"` (the default). The other positions play automatically.

| Key | Action |
|---|---|
| ← / → (hold) | Move the QB left / right |
| 1 ... 9 | Throw to receiver 1 ... 9 (with the middle lead option, 2 yards) |
| 0 or T | Throw the ball away |
| Space / H / Esc | Pause / HUD / quit |

The QB is sacked if a defender reaches him, or after 3.5 seconds (`contact.pocket_ticks`). Add `n_ol=3` for more protection, or `defense="blitz"` for pressure.

## 5. Random play
```python
import football_rl as fb

env = fb.make(n_wr=3, seed=0)
results = fb.run(env, fb.random_policy(seed=0), episodes=200)
print(sum(r["reward"] for r in results) / len(results))     # average reward of random play
```
`fb.random_policy` picks uniformly among legal actions. Add `render=True` (and `render_mode="human"` on the env) to watch it.

### Stepping manually
To use a custom loop instead of `fb.run`, call `env.reset()` and then `env.step(actions)` until the play ends. `actions` is a dict `{agent_name: action_index}`, with one entry per trained agent (`env.agents`).

**Random QB only** (the default environment, where only the QB is trained):
```python
import random
import football_rl as fb

env = fb.make(seed=0)
state, info = env.reset()
done = False
while not done:
    action = random.choice(env.legal_actions("qb"))
    state, reward, terminated, truncated, info = env.step({"qb": action})
    done = terminated or truncated
print(info["outcome"], info["yards"], info["events"])
```

**Random QB and random receivers** (and blockers): train those roles in the settings, then build the dict for every agent. Because `legal_actions` returns only `[0]` for agents without a decision, there is no need to check who is active:
```python
import random
import football_rl as fb

env = fb.make(n_wr=3, wr="route", ol="auto", seed=0)   # QB + 3 receivers choose; blockers are automatic
print(env.agents)                                       # ['qb', 'wr1', 'wr2', 'wr3']

state, info = env.reset()
done = False
while not done:
    actions = {agent: random.choice(env.legal_actions(agent)) for agent in env.agents}
    state, reward, terminated, truncated, info = env.step(actions)
    done = terminated or truncated
print(info["outcome"], info["routes"])                  # the routes the random receivers ended up running
```
With `wr="route"` each receiver picks a random route once at the snap; with `wr="move"` they steer randomly every tick, which looks like jittery wandering. Add `ol="block", n_ol=2` to make the blockers random too. The loop is unchanged because it just iterates `env.agents`.

**Different behavior per role**: build the dict directly.
```python
while not done:
    actions = {"qb": my_model_action(state, info["masks"]["qb"]),
               "wr1": random.choice(env.legal_actions("wr1")),
               "wr2": random.choice(env.legal_actions("wr2"))}
    state, reward, terminated, truncated, info = env.step(actions)
    done = terminated or truncated
```

**Let the built-in offense play a role**: leave it out of the dict. `env.step({})` has the built-in offense play every role for that tick, and `env.step({"wr1": 3})` controls only `wr1` and automates the rest. (To have a role automatic for the whole run, set it to `"auto"` in the settings instead.)

## 6. Reading what happened
Each `step` returns `info` with:
- `outcome`, `yards`, `td`: how the play ended (`None` while it is running)
- `defense`, `routes`: what was played
- `events`: this tick's event log, for example `snap`, `throw`, `block_engaged`, `block_shed`, `pass_resolved`
- `active` / `masks`: which trained agents have a decision, and which actions are legal

Rendering without a window: use `render_mode="rgb_array"`. `env.render()` returns an image array (set `SDL_VIDEODRIVER=dummy` on a headless machine).
