"""Rollout-based policy evaluation shared by training and final evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import gymnasium as gym
import numpy as np

from helpers.candidates import Candidate
from helpers.pareto import pareto_front


@dataclass(frozen=True)
class EvaluationResult:
    """Mean candidate returns and their Pareto subset."""

    mean_returns: np.ndarray
    front: np.ndarray
    environment_steps: int


def evaluate_candidates(
    env: gym.Env,
    candidates: Sequence[Candidate],
    episode_seeds: Sequence[int],
    reward_dim: int,
) -> EvaluationResult:
    """Evaluate each candidate on identical reset seeds using undiscounted return."""

    if not candidates:
        raise ValueError("at least one candidate is required")
    if not episode_seeds:
        raise ValueError("at least one evaluation seed is required")

    means: list[np.ndarray] = []
    total_steps = 0
    for candidate in candidates:
        episode_returns: list[np.ndarray] = []
        for seed in episode_seeds:
            observation, _ = env.reset(seed=int(seed))
            vector_return = np.zeros(reward_dim, dtype=np.float64)
            terminated = truncated = False
            while not (terminated or truncated):
                action = np.asarray(candidate.act(observation), dtype=np.float32)
                if not np.all(np.isfinite(action)):
                    raise ValueError(f"candidate {candidate.identifier} produced a non-finite action")
                if not env.action_space.contains(action):
                    raise ValueError(
                        f"candidate {candidate.identifier} produced an invalid action "
                        f"with shape {action.shape}"
                    )
                observation, reward, terminated, truncated, _ = env.step(action)
                reward_array = np.asarray(reward, dtype=np.float64)
                if reward_array.shape != (reward_dim,):
                    raise ValueError(
                        f"expected reward shape {(reward_dim,)}, got {reward_array.shape}"
                    )
                vector_return += reward_array
                total_steps += 1
            if not np.all(np.isfinite(vector_return)):
                raise ValueError(f"candidate {candidate.identifier} produced a non-finite return")
            episode_returns.append(vector_return)
        means.append(np.mean(np.stack(episode_returns), axis=0))

    mean_returns = np.stack(means)
    return EvaluationResult(
        mean_returns=mean_returns,
        front=pareto_front(mean_returns),
        environment_steps=total_steps,
    )
