"""Locked benchmark defaults and artifact locations."""

from __future__ import annotations

from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "training" / "model"
LOG_DIR = PROJECT_ROOT / "training" / "log"
FINAL_RESULTS_DIR = PROJECT_ROOT / "final_eval" / "result"

ENVIRONMENTS = (
    "mo-walker2d-v5",
    "mo-hopper-2obj-v5",
    "mo-halfcheetah-v5",
)
ALGORITHMS = ("capql", "pgmorl", "morld")
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
FINAL_MODEL_SEEDS = (0, 1, 2)

TOTAL_TIMESTEPS = 4_000_000
EVAL_INTERVAL = 400_000
MAX_CANDIDATES = 50
PERIODIC_EPISODES = 5
FINAL_EPISODES = 10
PERIODIC_SEEDS = tuple(range(100_000, 100_005))
FINAL_SEEDS = tuple(range(200_000, 200_010))
FINAL_WEIGHT_COUNT = 50

# Internal PGMORL/MORL-D reference point. This is an algorithm setting and is
# intentionally separate from the future reference point used to report HV.
ALGORITHM_REFERENCE_POINTS = {
    env_id: np.array([-100.0, -100.0], dtype=np.float32) for env_id in ENVIRONMENTS
}
