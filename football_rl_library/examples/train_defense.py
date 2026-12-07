"""Defense and self-play scaffolding. Run: python examples/train_defense.py
Swap `random_policy` for your own q_policy / model_policy to train; the loops below don't change."""
import numpy as np

import football_rl as fb

mean = lambda res, key: float(np.mean([r[key] for r in res]))

# 1. Defense vs the built-in offense (qb="auto"): only d1..d4 are trained.
env = fb.make(n_wr=3, n_ol=2, n_def=4, qb="auto", df="move", seed=0)
print("trained agents:", env.agents)
buffer = fb.ReplayBuffer(50_000)
policies = {a: fb.random_policy(i) for i, a in enumerate(env.agents)}          # <- your defender policies
res = fb.run(env, policies, episodes=200, epsilon=0.1, buffer=buffer, gamma=0.99)
print(f"random defense  : defense reward {mean(res, 'def_reward'):+.3f}")
base = fb.run(fb.make(n_wr=3, n_ol=2, n_def=4, qb="auto", seed=0), mode="auto", episodes=200)
print(f"built-in defense: defense reward {mean(base, 'def_reward'):+.3f}")
print("d1 batch:", {k: v.shape for k, v in buffer.sample(32, agent="d1").items()})

# 2. Self-play: QB, routes, alignment and defense all learned. Alternate which side you update.
env = fb.make(n_wr=3, n_ol=2, n_def=4, wr="route", df="move", wr_align="learned", df_align="learned", seed=0)
print("\nself-play agents:", env.agents)
offense = [a for a in env.agents if not a.startswith("d")]
defense = [a for a in env.agents if a.startswith("d")]
policies = {a: fb.random_policy(i) for i, a in enumerate(env.agents)}
buffer = fb.ReplayBuffer(50_000)
for rnd in range(4):
    learner = defense if rnd % 2 else offense                                   # the other side stays frozen
    res = fb.run(env, policies, episodes=100, epsilon=0.2, buffer=buffer)
    # ... for a in learner: batch = buffer.sample(64, agent=a); update policies[a]'s network from `batch` ...
    print(f"round {rnd}: updating {'defense' if learner is defense else 'offense'} | "
          f"offense {mean(res, 'reward'):+.3f}  defense {mean(res, 'def_reward'):+.3f}")
