"""Configure a game, read the input state, feed in actions, and watch. Run: python examples/quickstart.py"""
import football_rl as fb

# 1. Configure (all settings live in football_rl/config.py)
env = fb.make(
    n_wr=3, n_ol=2, n_def=5,                 # players on each side (+ the QB)
    defense="zone",                          # "man" | "zone" | "blitz" | "disguised" | "random" | {"man": .5, "zone": .5}
    qb="learned", wr="auto", ol="auto",      # controlled roles; the rest run automatically
    wr_routes=["post", "go", "slant"],       # how the automatic receivers play
    seed=0,
)

# 2. Input: the state
state, info = env.reset()
print("state array:", state.shape, "| agents:", env.agents)
print("qb position:", env.named_state(state)["qb_pos"])

# 3. Output: an action index per agent
print("QB actions:", env.actions["qb"], "| legal now:", env.legal_actions("qb"))
state, reward, terminated, truncated, info = env.step({"qb": env.action_id("qb", "right")})

# 4. Let a model drive it: any function from state to one score per action
model = lambda s: [0.0] * env.n_actions["qb"]
results = fb.run(env, fb.model_policy(model), episodes=50)
print("avg reward:", sum(r["reward"] for r in results) / len(results))

# 5. Visualize (needs pygame): fb.watch(env, fb.model_policy(model))  |  fb.play_human(env)
