"""Watch the built-in offense play (needs pygame). Esc quits, Space pauses, R skips to the next play."""
import football_rl as fb

env = fb.make(n_wr=3, n_ol=3, n_def=6, defense="random", qb="auto", wr_routes="random", render_mode="human")
fb.run(env, mode="auto", episodes=20, render=True)
