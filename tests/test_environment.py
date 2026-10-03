import numpy as np
import pytest

from helpers.environment import make_env
from training.config import ENVIRONMENTS


@pytest.mark.parametrize("env_id", ENVIRONMENTS)
def test_robot_environment_has_two_rewards_and_1000_step_limit(env_id):
    env = make_env(env_id, seed=123)
    try:
        observation, _ = env.reset(seed=123)
        _, reward, _, _, _ = env.step(env.action_space.sample())
        assert np.asarray(observation).shape == env.observation_space.shape
        assert np.asarray(reward).shape == (2,)
        assert env.spec.max_episode_steps == 1000
    finally:
        env.close()
