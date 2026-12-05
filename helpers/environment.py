"""Environment construction, counting and reproducible seeding."""

from __future__ import annotations

import random

import gymnasium as gym
import mo_gymnasium as mo_gym
import numpy as np
import torch


class CountingEnv(gym.Wrapper):
    """Count transitions without modifying observations or rewards."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.environment_steps = 0

    def step(self, action):
        result = self.env.step(action)
        self.environment_steps += 1
        return result


def make_env(env_id: str, seed: int | None = None, count_steps: bool = False, **env_kwargs) -> gym.Env:
    """Create one raw MO-Gymnasium environment with the standard time limit."""

    env: gym.Env = mo_gym.make(env_id, **env_kwargs)
    if env.unwrapped.reward_space.shape != (2,):
        env.close()
        raise ValueError(f"{env_id} must expose exactly two objectives")
    if env.spec is None or env.spec.max_episode_steps != 1000:
        env.close()
        raise ValueError(f"{env_id} must use a 1000-step episode limit")
    if count_steps:
        env = CountingEnv(env)
    if seed is not None:
        env.reset(seed=int(seed))
        env.action_space.seed(int(seed))
        env.observation_space.seed(int(seed))
    return env


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for one isolated run process."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

