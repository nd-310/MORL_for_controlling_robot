import csv

import numpy as np

from final_eval.calculate_metrics import calculate
from final_eval.schema import FINAL_CSV_COLUMNS
from helpers.metrics import expected_utility, hypervolume_2d, sparsity, uniform_weights


def test_two_objective_metrics_have_expected_values():
    front = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0]])
    assert hypervolume_2d(front, [0.0, 0.0]) == 6.0
    assert sparsity(front) == 2.0
    assert expected_utility(front, uniform_weights(3)) == 8.0 / 3.0


def _write_front(path, algorithm, seed, points):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FINAL_CSV_COLUMNS)
        writer.writeheader()
        for index, point in enumerate(points):
            writer.writerow(
                {
                    "algorithm": algorithm,
                    "training_seed": seed,
                    "environment": "mo-halfcheetah-v5",
                    "candidate_id": f"candidate_{index}",
                    "weight_1": index,
                    "weight_2": 1 - index,
                    "objective_1": point[0],
                    "objective_2": point[1],
                    "evaluation_episodes": 10,
                }
            )


def test_metric_cli_core_writes_per_seed_and_summary_without_cardinality(tmp_path):
    _write_front(tmp_path / "capql_0.csv", "capql", 0, [[1, 3], [3, 1]])
    _write_front(tmp_path / "capql_1.csv", "capql", 1, [[1.5, 3], [3, 1.5]])

    metrics_path, summary_path = calculate(tmp_path, overwrite=False, weight_count=3)
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        metric_rows = list(csv.DictReader(handle))
    with summary_path.open(newline="", encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))

    assert len(metric_rows) == 2
    assert len(summary_rows) == 1
    assert "cardinality" not in metric_rows[0]
    assert "hypervolume" in metric_rows[0]
    assert "sparsity" in metric_rows[0]
    assert "eum" in metric_rows[0]
