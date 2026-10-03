import gymnasium as gym
import numpy as np

from helpers.candidates import Candidate
from helpers.evaluation import evaluate_candidates


class TwoStepVectorEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.step_number = 0
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        self.step_number += 1
        value = float(np.asarray(action)[0])
        reward = np.array([value, 2.0 - value], dtype=np.float32)
        return np.zeros(1, dtype=np.float32), reward, self.step_number == 2, False, {}


def test_evaluation_uses_undiscounted_objective_means_and_pareto_filtering():
    candidates = [
        Candidate("left", "left", np.array([0, 1]), lambda observation: np.array([0.0])),
        Candidate("right", "right", np.array([1, 0]), lambda observation: np.array([1.0])),
    ]
    result = evaluate_candidates(TwoStepVectorEnv(), candidates, [10, 11, 12], reward_dim=2)
    np.testing.assert_allclose(result.mean_returns, [[0, 4], [2, 2]])
    np.testing.assert_allclose(result.front, [[0, 4], [2, 2]])
    assert result.environment_steps == 12
