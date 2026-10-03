"""Shared runtime plumbing for algorithm-specific training loops."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import gymnasium as gym

from helpers.candidates import Candidate
from helpers.evaluation import evaluate_candidates
from helpers.io import append_front_csv


@dataclass
class PeriodicEvaluator:
    """Evaluate once for every crossed target checkpoint, excluding step zero."""

    env: gym.Env
    csv_path: Path
    interval: int
    total_timesteps: int
    episode_seeds: Sequence[int]
    reward_dim: int = 2
    benchmark_steps: int = 0

    def __post_init__(self) -> None:
        if self.interval <= 0:
            raise ValueError("evaluation interval must be positive")
        self.next_target = self.interval
        self.last_evaluated_step: int | None = None

    def maybe_evaluate(
        self,
        actual_train_steps: int,
        candidate_supplier: Callable[[], Sequence[Candidate]],
    ) -> bool:
        """Evaluate the current policies if at least one target was crossed."""

        if self.next_target > self.total_timesteps or actual_train_steps < self.next_target:
            return False
        if self.last_evaluated_step == actual_train_steps:
            return False

        candidates = list(candidate_supplier())
        result = evaluate_candidates(
            self.env,
            candidates,
            self.episode_seeds,
            reward_dim=self.reward_dim,
        )
        append_front_csv(self.csv_path, actual_train_steps, result.front)
        self.benchmark_steps += result.environment_steps
        self.last_evaluated_step = actual_train_steps
        print(
            f"periodic evaluation: timestep={actual_train_steps}, "
            f"candidates={len(candidates)}, pareto_points={len(result.front)}",
            flush=True,
        )

        while self.next_target <= actual_train_steps:
            self.next_target += self.interval
        return True
