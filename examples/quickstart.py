"""Configure a game, read the state/actions, store transitions. Run: python examples/quickstart.py"""
import football_rl as fb

# 1. Configure (all settings live in football_rl/config.py)
env = fb.make(
    n_wr=3, n_ol=2, n_def=5,                 # players on each side (+ the QB)
    defense="zone",                          # "man" | "zone" | "blitz" | "disguised" | "random" | {"man": .5, "zone": .5}
    qb="learned", wr="auto", ol="auto",      # trained roles; the rest run automatically
    wr_routes=["post", "go", "slant"],       # how the automatic receivers play
    seed=0,
)

# 2. State and actions
state, info = env.reset()
print("state array:", state.shape, "| trained agents:", env.agents)
print("QB actions:", env.actions["qb"])
print("legal now:", env.legal_actions("qb"), "| ball_pos slice:", env.layout["ball_pos"])

# 3. Step manually
state, reward, terminated, truncated, info = env.step({"qb": 0})

# 4. Run a policy and store transitions
buffer = fb.ReplayBuffer(10_000)
results = fb.run(env, fb.random_policy(0), episodes=50, buffer=buffer)
print("avg reward:", sum(r["reward"] for r in results) / len(results), "| transitions:", len(buffer))
batch = buffer.sample(32)
print({k: v.shape for k, v in batch.items()})
