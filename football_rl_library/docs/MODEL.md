# Connecting a model

The library deals only in numpy arrays, so it works with Keras, PyTorch, plain numpy, or any other controller. There are three pieces: **input** (the state), **output** (actions), and **visualization**. For installation, see [INSTALL.md](INSTALL.md). For settings and play modes, see [PLAY.md](PLAY.md).

## 1. Input: get the state
```python
import football_rl as fb

env = fb.make(n_wr=2, seed=0)
state, info = env.reset()           # state: float32 array, shape (env.state_dim,)
state = env.state()                 # the current state at any time
```
The state is one flat vector holding the whole game, the same for every agent. Read parts of it by name:
```python
env.named_state()["qb_pos"]         # dict of every named part
env.read("ball_pos")                # one named part
env.layout["ball_pos"]              # its slice in the vector
```
Layout, in order: `[x, y, vx, vy]` per player (QB, WRs, OLs, defenders; named `qb_pos`, `wr1_vel`, `d3_pos`, ...), then `ball_in_flight`, `ball_pos`, `ball_target`, `ball_ttl`, `thrown`, `tick_frac`, a one-hot route per WR (`wr1_route`, ...), and OL one-hots (`ol1_assign`, `ol1_engaged`). Positions are normalized (x / 26.65, (y - 15) / 25) and velocities divided by 10.

## 2. Output: send actions
Actions are discrete. Each agent has a named list of actions, and the list index is the action number.
```python
env.agents                          # roles under control, e.g. ['qb']
env.actions["qb"]                   # ['stay', 'left', 'right', 'throw_wr1_lead0', ..., 'throw_away']
env.n_actions["qb"]                 # output size for that agent
env.action_id("qb", "throw_away")   # name -> index
info["masks"]["qb"]                 # bool array: which actions are legal right now (or env.mask("qb"))
info["active"]                      # {"qb": True, ...}: which agents have a real decision this tick

state, reward, terminated, truncated, info = env.step({"qb": 2})
```
Index 0 is always a harmless no-op. An agent with no decision this tick (for example a WR after the snap in `"route"` mode) only has action 0 legal, and its action is ignored. An agent left out of the dict is played by the built-in offense.

Which roles are controlled is set in `fb.make`: `qb="learned"` (default), `wr="route"` or `"move"`, `ol="block"` or `"move"`. Everything else is automatic. See [PLAY.md](PLAY.md) for the action sets.

The reward is paid when the play ends: catch `yards/10` (+1 for a TD), sack `-depth/10`, interception `-1.5`, otherwise 0. Weights are in `cfg.reward`.

### Custom loop
For full control (collecting data, custom exploration), step the environment directly:
```python
state, info = env.reset()
done = False
while not done:
    action = my_model(state, info["masks"]["qb"])
    state, reward, terminated, truncated, info = env.step({"qb": action})
    done = terminated or truncated
print(info["outcome"], info["yards"])
```
`terminated` is a real play end (catch, sack, interception, throw away); `truncated` is a timeout. With several agents, build the dict from `env.agents`, using only agents with `info["active"][agent]` set.

### Evaluating
```python
policy = lambda state, mask: int(np.flatnonzero(mask)[0])      # any fn(state, mask) -> action index
def avg(results): return sum(r["reward"] for r in results) / len(results)
print("model :", avg(fb.run(env, policy, episodes=300)))
print("random:", avg(fb.run(env, fb.random_policy(0), episodes=300)))
print("auto  :", avg(fb.run(fb.make(qb="auto", seed=0), mode="auto", episodes=300)))
```
Defenses are stochastic, so compare over hundreds of plays. Use `seed=` for repeatable runs.

## 3. Visualize
Needs pygame (`pip install pygame`).
```python
env = fb.make(n_wr=3, render_mode="human")
fb.play_human(env)                  # a human plays the QB with the keyboard
fb.watch(env, lambda state, mask: int(np.flatnonzero(mask)[0]))   # watch a policy: any fn(state, mask) -> action
fb.watch(env)                       # watch the built-in offense
```
Keys when playing: **←/→** move, **1-9** throw to that receiver, **0** or **T** throw away. In any window: **Space** pause, **→** single-step while paused, **R** next play, **+ / -** speed, **H** HUD, **Esc** quit. For frames without a window, use `render_mode="rgb_array"` and `env.render()`. See [PLAY.md](PLAY.md).
