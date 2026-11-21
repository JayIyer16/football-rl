"""You are the QB (needs pygame). Left/Right move, 1-3 throw to that receiver, 0 or T throw away."""
import football_rl as fb

env = fb.make(n_wr=3, defense="random", render_mode="human")
fb.run(env, mode="human", episodes=10)
