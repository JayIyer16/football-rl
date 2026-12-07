# Training the defense (and learned alignment)

Everything here is **opt-in**. With the defaults (`df="auto"`, `wr_align="auto"`, `df_align="scheme"`) the built-in defense schemes run exactly as before, and seeded runs are identical. See [Q_LEARNING.md](Q_LEARNING.md) for the general training setup.

## 1. Train the defenders
```python
import football_rl as fb
env = fb.make(n_wr=3, n_ol=2, n_def=4, df="move")        # QB + defenders d1..d4 are trained
env.agents            # ['qb', 'd1', 'd2', 'd3', 'd4']
env.actions["d1"]     # ['stay', 'N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']   (9 compass moves, every tick)
```
- Add `qb="auto"` to train only the defense against the built-in offense. Add `wr="route"` / `ol="block"` to train those roles too.
- `df_agents=[1, 3]` trains only those defenders; the scheme (`defense=...`) keeps playing the others.
- A trained defender with no action this step falls back to the scheme, like every other role.
- Trained defenders move at `speeds.db`, **always count as rushers** and ignore the "break on the ball" reflex (they see `ball_target` in the state and decide for themselves). An OL can always engage them. Set `cfg.contact.block_anyone = True` to let OL also engage scheme-played defenders (default `False`, the old behaviour).
- Tackles, sacks, interceptions and pass breakups use the defenders' real positions, so any trained defender can make them.

## 2. Rewards
The defense is **zero-sum**: its reward is minus the offense reward, plus optional bonuses in `cfg.reward`
(`def_sack_bonus`, `def_int_bonus`, `def_incomplete_bonus`, all `0.0` by default). `env.step` still returns the
offense reward; each step's `info` carries:
```python
info["team_rewards"]   # {"offense": r, "defense": r_def}
info["rewards"]        # {agent: reward of that agent's team}  (what fb.run stores in the buffer)
```
`fb.run` summaries now also have `def_reward`.

## 3. Learned alignment
```python
env = fb.make(n_wr=3, n_def=4, wr_align="learned", df_align="learned")
env.agents    # ['qb', 'wr1_align', 'wr2_align', 'wr3_align', 'd1_align', ..., 'd4_align']
```
These are independent of `wr` / `df`: you can learn alignment while the routes and the coverage stay automatic.
Each `*_align` agent makes **one** decision before the snap, in sequence (`info["phase"]`, also `env.phase`):

| phase | who decides | what happens |
|---|---|---|
| `off_align` | `wr*_align` | receivers pick a spot; their routes start from it |
| `def_align` | `d*_align` | defenders pick a spot, seeing where the offense lined up |
| `play` | everyone else | the snap; normal play |

- Action 0 is **`keep`** (the default alignment). The others are `x{X}_y{Y}` spots from `cfg.alignment` (`x_spots`, `wr_y_spots`, `def_y_spots`). x is clipped to the field.
- Pre-snap steps take no time and pay reward 0. A phase with no learned alignment is skipped (e.g. only `wr_align` goes straight from `off_align` to `play`). `fb.run` handles all of this; an agent that gives no action keeps the default spot.
- `df_align="learned"` uses `df_agents` (default all defenders). Scheme roles are tied to the defender number (`man` pairs by receiver order, `blitz` rushes the last k), so a scheme defender that lines up elsewhere still plays its role from there.
- The QB and OL are not aligned by an agent.
- The state vector does not change in any phase. It does not say which phase it is, so use `info["phase"]` / `info["active"]`.

## 4. Self-play
Train both sides at once with `qb="learned", df="move"`, and optionally `wr="route"`, `wr_align="learned"`, `df_align="learned"`. Pass one policy per agent. To freeze a side, give its policy and don't update its network; to hand a side to the built-in play, leave it out of the dict:
```python
env = fb.make(qb="learned", df="move", n_def=4)
offense = {"qb": qb_policy}
defense = {f"d{j}": def_policy for j in range(1, 5)}
fb.run(env, {**offense, **defense}, episodes=100, buffer=buffer, epsilon=0.1)
batch = buffer.sample(64, agent="d1")        # d1's rewards are the defense's
```
All defenders see the same state; add a one-hot of the defender's number if you share one network (see Q_LEARNING.md, section 5). See `examples/train_defense.py` for a runnable loop.
