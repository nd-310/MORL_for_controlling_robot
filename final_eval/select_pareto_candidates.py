"""Select the point closest to y=x on each pooled final Pareto front."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from final_eval.schema import FINAL_CSV_COLUMNS
from helpers.io import artifact_stem
from helpers.pareto import non_dominated_mask
from training.config import ALGORITHMS, ENVIRONMENTS, FINAL_RESULTS_DIR


class SelectedCandidate(TypedDict):
    id: str
    training_seed: int
    model: str


@dataclass(frozen=True)
class _FinalPoint:
    candidate_id: str
    training_seed: int
    objectives: tuple[float, float]


def _load_points(input_dir: Path) -> dict[tuple[str, str], list[_FinalPoint]]:
    groups: dict[tuple[str, str], list[_FinalPoint]] = defaultdict(list)
    for path in sorted(input_dir.glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if tuple(reader.fieldnames or ()) != FINAL_CSV_COLUMNS:
                continue
            for row in reader:
                environment, algorithm = row["environment"], row["algorithm"]
                if environment not in ENVIRONMENTS or algorithm not in ALGORITHMS:
                    continue
                try:
                    seed = int(row["training_seed"])
                    objectives = (float(row["objective_1"]), float(row["objective_2"]))
                except (TypeError, ValueError) as error:
                    raise ValueError(f"Invalid seed or objective in {path}:{reader.line_num}") from error
                candidate_id = row["candidate_id"]
                if not candidate_id or not np.all(np.isfinite(objectives)):
                    raise ValueError(f"Missing candidate ID or non-finite objective in {path}:{reader.line_num}")
                groups[(environment, algorithm)].append(_FinalPoint(candidate_id, seed, objectives))
    return groups


def select_pareto_candidates(input_dir: Path | str = FINAL_RESULTS_DIR) -> dict[str, dict[str, SelectedCandidate]]:
    """Select one final policy per environment and algorithm using all available seeds.

    Min-max bounds come from all final CSV points for the environment, before
    filtering each algorithm's pooled Pareto front. Distance ties are broken by
    the larger normalized return sum. Exact remaining ties keep the first row
    in sorted CSV order.
    """
    groups = _load_points(Path(input_dir))
    missing = [(env, algo) for env in ENVIRONMENTS for algo in ALGORITHMS if (env, algo) not in groups]
    if missing:
        combinations = ", ".join(f"{env}/{algo}" for env, algo in missing)
        raise ValueError(f"Missing final-evaluation candidates in {input_dir}: {combinations}")

    selected: dict[str, dict[str, SelectedCandidate]] = {}
    for environment in ENVIRONMENTS:
        values_by_algorithm = {
            algo: np.asarray([point.objectives for point in groups[(environment, algo)]], dtype=np.float64)
            for algo in ALGORITHMS
        }
        all_values = np.vstack(list(values_by_algorithm.values()))
        lower = all_values.min(axis=0)
        span = all_values.max(axis=0) - lower

        selected[environment] = {}
        for algorithm, values in values_by_algorithm.items():
            indices = np.flatnonzero(non_dominated_mask(values))
            front = values[indices]
            # An objective with zero range is at its observed best for every policy.
            normalized = np.divide(front - lower, span, out=np.ones_like(front), where=span > 0)
            differences = np.abs(normalized[:, 0] - normalized[:, 1])
            tied = np.flatnonzero(np.isclose(differences, differences.min(), rtol=0, atol=1e-12))
            best = tied[np.argmax(normalized[tied].sum(axis=1))]
            point = groups[(environment, algorithm)][indices[best]]
            selected[environment][algorithm] = {
                "id": point.candidate_id,
                "training_seed": point.training_seed,
                "model": artifact_stem(algorithm, point.training_seed, environment),
            }
    return selected


if __name__ == "__main__":
    print(json.dumps(select_pareto_candidates(), indent=2))
