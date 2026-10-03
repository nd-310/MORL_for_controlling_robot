import csv

import gymnasium as gym
import numpy as np

from helpers.candidates import Candidate
from helpers.io import CSV_COLUMNS, append_front_csv, load_checkpoint, save_checkpoint
from training.runtime import PeriodicEvaluator


class OneStepEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(1, dtype=np.float32), np.array([1.0, 2.0]), True, False, {}


def test_csv_schema_and_repeated_timestep(tmp_path):
    path = tmp_path / "front.csv"
    append_front_csv(path, 320_000, np.array([[1, 2], [2, 1]]))
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == CSV_COLUMNS
    assert [row["timestep"] for row in rows] == ["320000", "320000"]


def test_periodic_evaluator_skips_zero_and_logs_crossed_boundary(tmp_path):
    path = tmp_path / "periodic.csv"
    evaluator = PeriodicEvaluator(OneStepEnv(), path, 10, 20, [100_000])
    candidate = Candidate("only", "only", np.array([0.5, 0.5]), lambda obs: np.zeros(1))
    assert not evaluator.maybe_evaluate(0, lambda: [candidate])
    assert not evaluator.maybe_evaluate(9, lambda: [candidate])
    assert evaluator.maybe_evaluate(12, lambda: [candidate])
    assert not evaluator.maybe_evaluate(12, lambda: [candidate])
    assert evaluator.maybe_evaluate(20, lambda: [candidate])
    with path.open(newline="", encoding="utf-8") as handle:
        assert [int(row["timestep"]) for row in csv.DictReader(handle)] == [12, 20]


def test_checkpoint_round_trip(tmp_path):
    path = tmp_path / "model.pt"
    payload = {"format_version": 1, "tensor": np.array([1, 2])}
    save_checkpoint(path, payload, overwrite=False)
    loaded = load_checkpoint(path)
    np.testing.assert_array_equal(loaded["tensor"], payload["tensor"])
