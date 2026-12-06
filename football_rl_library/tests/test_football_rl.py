import itertools

import numpy as np
import pytest

import football_rl as fb


def play(env, policy=None, episodes=3, **kw):
    return fb.run(env, policy, mode="model" if policy else "auto", episodes=episodes, **kw)


@pytest.mark.parametrize("n_wr,n_ol,n_def", [(1, 0, 1), (2, 1, 4), (4, 3, 7), (6, 5, 11)])
@pytest.mark.parametrize("defense", ["man", "zone", "blitz", "disguised"])
def test_player_counts_and_schemes(n_wr, n_ol, n_def, defense):
    env = fb.make(n_wr=n_wr, n_ol=n_ol, n_def=n_def, defense=defense, seed=0)
    assert len(env.names) == 1 + n_wr + n_ol + n_def
    assert len(play(env, fb.random_policy(0))) == 3
    assert len(play(env)) == 3


@pytest.mark.parametrize("wr,ol", list(itertools.product(["auto", "route", "move"], ["auto", "block", "move"])))
def test_trained_roles(wr, ol):
    env = fb.make(n_wr=3, n_ol=2, wr=wr, ol=ol, seed=0)
    expected = ["qb"] + ([] if wr == "auto" else ["wr1", "wr2", "wr3"]) + ([] if ol == "auto" else ["ol1", "ol2"])
    assert env.agents == expected
    play(env, fb.random_policy(0))
    play(env)                                   # trained roles fall back to the built-in offense


def test_state_actions_masks():
    env = fb.make(n_wr=3, wr="route", seed=0)
    state, info = env.reset()
    assert state.shape == (env.state_dim,) and state.dtype == np.float32 and np.isfinite(state).all()
    assert env.layout["ball_pos"].stop <= env.state_dim and env.read("qb_pos").shape == (2,)
    assert env.n_actions["qb"] == len(env.actions["qb"]) == 3 + 3 * 3 + 1
    assert env.legal_actions("qb") == list(range(env.n_actions["qb"]))
    assert info["active"] == {"qb": True, "wr1": True, "wr2": True, "wr3": True}
    state, *_, info = env.step({"qb": 0})
    assert not info["active"]["wr1"] and env.legal_actions("wr1") == [0]    # route is chosen at the snap only


def test_wr_route_action_overrides_default():
    env = fb.make(wr="route", wr_routes=["go", "go"], seed=0)
    env.reset()
    env.step({"wr1": env.actions["wr1"].index("route_post")})
    assert env.s.routes_run == ["post", "go"]


def test_defense_choice():
    for name in ("man", "zone", "blitz"):
        assert fb.make(defense=name).reset()[1]["defense"] == name
    assert fb.make(defense="zone").reset(defense="man")[1]["defense"] == "man"
    with pytest.raises(ValueError):
        fb.make(defense="nope").reset()


def test_custom_defense():
    @fb.register_scheme("statues")
    class Statues(fb.DefenseScheme):
        def align(self, rng, s):
            return np.tile([0.0, 20.0], (self.n, 1))

        def act(self, s, rng):
            s.des[s.d0:] = 0.0
    assert fb.make(defense="statues", seed=0).reset()[1]["defense"] == "statues"


def test_auto_offense_settings():
    cfg = fb.Config(qb="auto", seed=0, wr_routes=["hitch", "drag"])
    cfg.qb_auto.hold_ticks = 5
    cfg.qb_auto.target = 1
    env = fb.FootballEnv(cfg)
    env.reset()
    for _ in range(80):
        _, _, te, tr, info = env.step({})
        if te or tr:
            break
    assert info["routes"] == ["hitch", "drag"]
    throws = [e for e in env.s.events if e[1] == "throw"]
    assert throws and throws[0][0] >= 5 and throws[0][2]["target"] == "wr2"


def test_seed_determinism():
    a = play(fb.make(seed=3), episodes=5, seed=3)
    b = play(fb.make(seed=3), episodes=5, seed=3)
    assert a == b


def test_model_policy_respects_mask():
    pol = fb.model_policy(lambda s: np.array([5.0, 1.0, 9.0]))
    assert pol(None, np.array([True, True, False])) == 0


def test_model_policy_ignores_padded_outputs():
    pol = fb.model_policy(lambda s: np.array([1.0, 2.0, 99.0]))   # shared model padded to 3, this agent has 2 actions
    assert pol(None, np.array([True, True])) == 1


def test_model_policy_sampling_only_picks_legal():
    pol = fb.model_policy(lambda s: np.zeros(4), sample=True, seed=0)
    assert {pol(None, np.array([False, True, False, True])) for _ in range(50)} == {1, 3}


def test_named_state_and_action_id():
    env = fb.make(n_wr=2, seed=0)
    state, _ = env.reset()
    named = env.named_state(state)
    assert set(named) == set(env.layout) and np.array_equal(named["qb_pos"], env.read("qb_pos", state))
    assert env.action_id("qb", "throw_away") == env.n_actions["qb"] - 1


def test_bad_config_and_actions():
    for kw in ({"n_wr": 0}, {"n_def": 12}, {"wr": "x"}, {"n_ol": 0, "ol": "block"}):
        with pytest.raises(ValueError):
            fb.make(**kw)
    env = fb.make(seed=0)
    env.reset()
    with pytest.raises(ValueError):
        env.step({"wr1": 0})                    # wr is not trained
    with pytest.raises(ValueError):
        fb.run(env, mode="model")               # no policy


def test_transitions_and_buffer():
    env = fb.make(seed=0, wr="route")
    buf = fb.ReplayBuffer(1000)
    fb.run(env, {"qb": fb.random_policy(0), "wr1": fb.random_policy(1)}, episodes=10, buffer=buf, gamma=0.9)
    assert len(buf) > 10
    b = buf.sample(8, agent="qb")
    assert b["state"].shape == (8, env.state_dim) and b["mask"].shape == (8, env.n_actions["qb"])
    assert b["done"].max() <= 1 and (b["k"] >= 1).all()
    with pytest.raises(ValueError):
        buf.sample(4)                           # two agents stored: must say which


def test_terminal_transition_carries_discounted_reward():
    env = fb.make(seed=0)
    buf = fb.ReplayBuffer()
    res = fb.run(env, fb.random_policy(0), episodes=1, buffer=buf, gamma=0.5)[0]
    ts = list(buf._data["qb"])
    last = ts[-1]
    assert last.done == (res["outcome"] != "timeout")
    assert last.reward == pytest.approx(res["reward"] * 0.5 ** (last.k - 1))
    assert all(t.reward == 0 for t in ts[:-1])


def test_q_policy_respects_mask():
    pol = fb.q_policy(lambda s: np.array([5.0, 1.0, 9.0]))
    assert pol(None, np.array([True, True, False])) == 0


def test_epsilon_exploration_overrides_policy():
    env = fb.make(seed=0)
    always_stay = lambda state, mask: 0
    res = fb.run(env, always_stay, episodes=20, epsilon=1.0, seed=0)
    assert {r["outcome"] for r in res} - {"sack", "timeout"}


def test_q_policy_ignores_padded_outputs():
    pol = fb.q_policy(lambda s: np.array([1.0, 2.0, 99.0]))
    assert pol(None, np.array([True, True])) == 1


def test_throw_away_penalty():
    for pen in (0.0, 0.3):
        env = fb.make(seed=0)
        env.cfg.reward.throw_away_penalty = pen
        env.reset(seed=0)
        _, r, term, _, info = env.step(env.action_id("qb", "throw_away"))
        assert info["outcome"] == "throw_away" and term and r == pytest.approx(-pen)
