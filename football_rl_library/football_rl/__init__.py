"""football_rl: a configurable 2D football passing-play environment for reinforcement learning.

Start with `make(...)`; every setting is in `config.py`.
"""
from .config import Config, QBAuto
from .defense import DefenseScheme, register_scheme
from .env import FootballEnv, make
from .play import ReplayBuffer, Transition, model_policy, play_human, q_policy, random_policy, run, watch
from .routes import PLAYBOOK, ROUTES, Route

__all__ = ["Config", "QBAuto", "FootballEnv", "make", "run", "watch", "play_human", "model_policy", "q_policy", "random_policy", "ReplayBuffer", "Transition",
           "DefenseScheme", "register_scheme", "ROUTES", "PLAYBOOK", "Route"]
