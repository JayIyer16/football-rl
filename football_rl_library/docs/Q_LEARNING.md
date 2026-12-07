# Setting up Q-learning

This guide shows how to train a Q-network (or any value-based agent) on the environment. It works with Keras, PyTorch or plain numpy, because the library only deals in numpy arrays. For installation, see [INSTALL.md](INSTALL.md).

## 1. The problem in five lines
- One play is one episode.
- The **state** is one flat float32 array holding the whole game: `env.state()` has shape `(env.state_dim,)`.
- The **actions** are discrete. `env.actions["qb"]` lists the names, and `env.n_actions["qb"]` is how many.
- A **mask** says which actions are legal right now.
- The **reward** is one team reward paid when the play ends: catch `yards/10` (+1 for a TD), sack `-depth/10`, interception `-1.5`, otherwise 0.

## 2. Choose what you train
Trained roles are listed in `env.agents`. Everything else is played by the built-in offense.

```python
import football_rl as fb

env = fb.make(seed=0)                                  # train only the QB (default)
env = fb.make(qb="auto", wr="route")                   # train only the receivers (each picks a route at the snap)
env = fb.make(wr="route", ol="block", n_ol=2)          # train QB + WRs + OL together
print(env.agents)                                      # e.g. ['qb', 'wr1', 'wr2', 'ol1', 'ol2']
```

Action sets per role:
| Role | Mode | Actions |
|---|---|---|
| QB | `qb="learned"` | `stay`, `left`, `right`, `throw_wr{k}_lead{n}` for each receiver and lead option, `throw_away` |
| WR | `wr="route"` | one action per route (`route_go`, `route_slant`, ...), chosen at the snap only |
| WR | `wr="move"` | 9 compass directions (`stay`, `N`, `NE`, ..., `NW`), every tick |
| OL | `ol="block"` | `stay_home`, `block_d1` ... `block_dN`, re-chosen every `ol_decision_interval` ticks (5) |
| OL | `ol="move"` | 9 compass directions, every tick |
| Defender | `df="move"` | 9 compass directions, every tick (agents `d1`..`dN`; the defense reward is zero-sum). See [DEFENSE.md](DEFENSE.md), which also covers learned pre-snap alignment and self-play |

**Index 0 is always a harmless no-op.** An agent with no decision this tick (for example a WR after the snap in `"route"` mode) only has action 0 legal, and its action is ignored.

## 3. State, actions and masks
```python
state, info = env.reset()
state.shape, state.dtype            # (env.state_dim,), float32
env.layout["ball_pos"]              # slice for a named part of the state
env.read("qb_pos")                  # same, returns the values
env.actions["qb"]                   # names; the list index IS the action number
info["active"]                      # {"qb": True, ...}: which agents have a real decision now
info["masks"]["qb"]                 # bool array of legal actions (or env.mask("qb"), env.legal_actions("qb"))
```
Each `info` from `step` carries fresh `active` and `masks`.

State layout, in order: `[x, y, vx, vy]` per player (QB, WRs, OLs, defenders; named `qb_pos`, `wr1_vel`, `d3_pos`, ...), then `ball_in_flight`, `ball_pos`, `ball_target`, `ball_ttl`, `thrown`, `tick_frac`, a one-hot route per WR (`wr1_route`, ...), and OL one-hots (`ol1_assign`, `ol1_engaged`). Positions are normalized (x / 26.65, (y - 15) / 25) and velocities divided by 10. The vector is the same for every agent. If you share one network between several agents, append your own agent-id one-hot (see section 5).

## 4. Using `fb.run` (recommended)
`run` handles the loop, exploration, rewards and transitions:
```python
buffer = fb.ReplayBuffer(50_000)
policy = fb.q_policy(q_fn)          # q_fn(state) -> 1-D array of Q-values; illegal actions are masked for you
results = fb.run(env, policy, episodes=10, epsilon=0.1, buffer=buffer, gamma=0.99)
batch = buffer.sample(64)           # dict of stacked numpy arrays
```
`q_fn` is any function from a state to Q-values:
```python
# Keras
q_fn = lambda s: model(s[None], training=False).numpy()[0]
# PyTorch
q_fn = lambda s: model(torch.as_tensor(s)[None]).detach().numpy()[0]
# numpy
q_fn = lambda s: s @ W + b
```
`epsilon` is the probability of picking a random legal action instead of the policy's choice. For several trained roles, give a dict of policies and a buffer samples per agent:
```python
fb.run(env, {"qb": qb_policy, "wr1": wr_policy, "wr2": wr_policy}, episodes=10, buffer=buffer)
batch = buffer.sample(64, agent="qb")        # agent= is required when several agents are stored
```
Trained roles without a policy are played by the built-in offense.

## 5. Sample inputs and outputs of the Q-function
The Q-function maps **one state to one Q-value per action of that agent**. The numbers below are real output from the environment, using a randomly-initialized linear "network" (`q = state @ W`) just to show shapes and formats. A trained network gives the same shapes with meaningful values.

### Case A: only the QB is trained
```python
env = fb.make(seed=0)                  # env.agents == ['qb'], env.state_dim == 72
state, info = env.reset()
```
**Input**: the state, a float32 array of shape `(72,)`. The first values are the QB, WR1 and WR2 `[x, y, vx, vy]` (normalized):
```
state[:8] = [ 0.00  -0.80   0.00   0.00  -0.55  -0.60   0.00   0.00 ]     # qb_pos, qb_vel, wr1_pos, wr1_vel ... (72 values in total)
```
**Output**: an array of shape `(10,)`, one Q-value per QB action (`env.n_actions["qb"] == 10`):

| index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| action | stay | left | right | throw_wr1_lead0 | throw_wr1_lead2 | throw_wr1_lead4 | throw_wr2_lead0 | throw_wr2_lead2 | throw_wr2_lead4 | throw_away |
| Q | 0.34 | 0.02 | 0.85 | -0.51 | 0.22 | -1.03 | -0.32 | -0.99 | **1.14** | -0.68 |

With every action legal (`info["masks"]["qb"] == [1 1 1 1 1 1 1 1 1 1]`), `fb.q_policy(q_fn)(state, mask)` returns `8`, the index of the largest Q, which is `throw_wr2_lead4`. That is the number you pass to `env.step({"qb": 8})`.

**In training you feed batches.** `buffer.sample(64)` gives `state` of shape `(64, 72)`, so the network maps `(64, 72) -> (64, 10)`, and the Q-value of the action actually taken is `Q[range(64), batch["action"]]`.

### Case B: the whole offense is trained
```python
env = fb.make(n_wr=2, n_ol=1, wr="route", ol="block", seed=0)
env.agents          # ['qb', 'wr1', 'wr2', 'ol1']
env.n_actions       # {'qb': 10, 'wr1': 11, 'wr2': 11, 'ol1': 5}
```
Every agent sees **the same state**, but each has its **own action set**, so each agent's Q-function has a different output size:

| Agent | Input | Output (one Q per action) | Actions |
|---|---|---|---|
| `qb` | state `(72,)` | `(10,)` | stay, left, right, 6 throws, throw_away |
| `wr1`, `wr2` | state `(72,)` | `(11,)` | `route_go`, `route_slant`, ..., `route_drag` |
| `ol1` | state `(72,)` | `(5,)` | `stay_home`, `block_d1` ... `block_d4` |

Real output for the first two ticks of a play (each agent's Q-vector, and the action its policy chose):
```
--- tick 0 | active: {'qb': True, 'wr1': True, 'wr2': True, 'ol1': True}
qb   Q=[ 0.06  1.41  1.65 -0.67  1.46 -0.16 -0.27 -0.01 -0.99  0.62] -> 2 (right)
wr1  Q=[-0.45 -0.15  0.28 -0.86  1.57 -0.09 -0.36  0.36  1.05  0.53 -0.84] -> 4 (route_curl)
wr2  Q=[-0.14  0.84 -1.26 -0.13 -1.40 -0.33 -1.28 -0.62  1.75 -0.19  0.63] -> 8 (route_comeback)
ol1  Q=[ 0.43 -0.56  0.95  1.33  0.36] -> 3 (block_d3)
env.step({"qb": 2, "wr1": 4, "wr2": 8, "ol1": 3})

--- tick 1 | active: {'qb': True, 'wr1': False, 'wr2': False, 'ol1': False}
qb   Q=[ 0.15  0.46  0.84 -1.13  1.65 -0.54 -0.87 -0.79 -0.78  0.28] -> 4 (throw_wr1_lead2)
wr1  not asked; mask=[1 0 0 0 0 0 0 0 0 0 0]
wr2  not asked; mask=[1 0 0 0 0 0 0 0 0 0 0]
ol1  not asked; mask=[1 0 0 0 0]
```
What to notice:
- At tick 0 everyone decides. After that the receivers have no decision (their route is chosen once), and the OL only decides again every 5 ticks, so their masks allow only action 0. **Don't query them.** If you do, `q_policy` returns `0` no matter what the network outputs, because the mask removes everything else.
- The QB's second Q-vector differs from its first because the state changed (the players moved one tick).
- Masks are as long as that agent's action set (10, 11, 11, 5), not the same length for everyone.
- `fb.run` does the "who is active" bookkeeping and the dict-building for you. You only supply the policies.

**Option 1: one network per agent** (simplest). Each network has input `(72,)` and its own output size:
```python
policies = {a: fb.q_policy(make_q_fn(nets[a])) for a in env.agents}      # one q_fn per agent
fb.run(env, policies, episodes=10, buffer=buffer, epsilon=0.1)
batch = buffer.sample(64, agent="wr1")      # state (n, 72), action (n,), mask (n, 11)
```
**Option 2: one shared network.** Add an agent one-hot to the input and pad the output to the largest action set; `q_policy` ignores the padding entries beyond an agent's action count:
```python
n_agents, max_a = len(env.agents), max(env.n_actions.values())     # 4 and 11
# network: input (72 + 4,) -> output (11,)
def shared_q(i):
    onehot = np.eye(n_agents, dtype=np.float32)[i]
    return lambda s: model(np.concatenate([s, onehot])[None]).numpy()[0]

policies = {a: fb.q_policy(shared_q(i)) for i, a in enumerate(env.agents)}
```
When training the shared network, build each batch input the same way (`np.concatenate([batch["state"], onehot_for_that_agent], axis=1)`), and pad each agent's `mask` and `next_mask` to length `max_a` with `False` before combining agents.

**Amount of data differs by agent.** A trained QB or OL generates many decisions per play, while a WR in `"route"` mode generates one. In a run of 20 plays the buffers held 20 transitions for each WR but many more for the QB and OL, and `buffer.sample(64, agent="wr1")` returns all 20 when fewer than 64 exist. Plan batch sizes and update schedules per agent.

## 6. What a transition means
`buffer.sample` returns these keys:

| Key | Shape | Meaning |
|---|---|---|
| `state`, `next_state` | `(B, state_dim)` | state at the decision, and at the agent's next decision |
| `action` | `(B,)` | action index taken |
| `reward` | `(B,)` | reward since the decision, already discounted by `gamma` over skipped ticks |
| `done` | `(B,)` | 1.0 only for a real play end (catch, sack, interception, ...). A timeout is **not** done; keep bootstrapping. |
| `mask`, `next_mask` | `(B, n_actions)` | legal actions at `state` and `next_state` |
| `k` | `(B,)` | ticks elapsed between the two decisions |

A transition is stored per **decision**, not per 0.1 s tick. The QB decides every tick until it throws, but receivers in `"route"` mode decide once. The TD target is therefore:

```
target = reward + gamma**k * (1 - done) * max over legal a' of Q_target(next_state, a')
```
Apply `next_mask` before the max: set illegal entries to `-inf`.

## 7. Writing your own loop
If you need full control (for example per-tick transitions or custom exploration), step the environment yourself:
```python
state, info = env.reset()
done = False
while not done:
    mask = info["masks"]["qb"]
    a = int(np.random.choice(np.flatnonzero(mask)))                  # your epsilon-greedy here
    next_state, reward, terminated, truncated, info = env.step({"qb": a})
    done = terminated or truncated
    buffer.add(fb.Transition("qb", state, a, reward, next_state, terminated, mask, info["masks"]["qb"], 1))
    state = next_state
```
`Transition(agent, state, action, reward, next_state, done, mask, next_mask, k)`. Here every tick is a transition, so `k=1`. Pass `terminated` as `done`, not `truncated`.

## 8. Evaluating
Evaluate greedily (`epsilon=0`, no buffer) and compare to baselines:
```python
def avg(results): return np.mean([r["reward"] for r in results])
print("model :", avg(fb.run(env, fb.q_policy(q_fn), episodes=300)))
print("random:", avg(fb.run(env, fb.random_policy(0), episodes=300)))
auto_env = fb.make(qb="auto", seed=0)
print("auto  :", avg(fb.run(auto_env, mode="auto", episodes=300)))     # built-in QB
```
Use `seed=` for repeatable evaluation. To watch the trained model, create the environment with `render_mode="human"` and call `fb.run(env, policy, render=True)`.

## 9. Some ideas
- **Start simple:** `n_wr=2, n_def=4, defense="zone"` with only the QB trained. Raise difficulty gradually (`defense="random"`, more defenders), or change `defense` between runs for a curriculum.
- **The reward is sparse** (paid only when the play ends), so keep `gamma` near 1 and `epsilon` high early.
- **Defenses are stochastic.** Compare scores over hundreds of plays, not a few.
- **Training several roles at once** (`wr="route"`, `ol="block"`) works, but they all share one team reward. Train the QB first, then add roles. You can freeze a trained role by passing its policy in the dict and not updating it.
- **Rebalancing:** reward weights are in `cfg.reward` (`yard_scale`, `td_bonus`, `int_penalty`). Catch and interception odds are in `cfg.passing`.
- **Speed:** about 20,000 environment steps per second on one core when headless.
