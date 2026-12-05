import csv
from pathlib import Path

import numpy as np

from training.calculate_training_metrics import calculate, uniform_simplex_weights
from training.plot_training_metrics import plot_metrics


def _write_front(path: Path, rows: list[tuple[int, float, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("timestep", "objective_1", "objective_2"))
        writer.writerows(rows)


def test_calculate_uses_minus_100_default_and_filters_hv_only(tmp_path, capsys):
    input_dir = tmp_path / "log"
    input_dir.mkdir()
    _write_front(
        input_dir / "capql_0_test-env.csv",
        [(400_000, -200.0, 100.0), (400_000, 100.0, 0.0)],
    )
    output = tmp_path / "metrics.csv"

    calculate(input_dir=input_dir, output_path=output)

    with output.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert row["reference_point"] == "-100.0;-100.0"
    assert float(row["hypervolume"]) == 20_000.0
    assert row["front_size"] == "2"
    assert row["hv_front_size"] == "1"
    assert "excluded from HV only" in capsys.readouterr().err


def test_three_dimensional_weights_are_exact_size_and_on_simplex():
    weights = uniform_simplex_weights(3, 50)
    assert weights.shape == (50, 3)
    assert np.all(weights >= 0.0)
    assert np.allclose(weights.sum(axis=1), 1.0)


def test_plot_metrics_writes_png_for_each_metric(tmp_path):
    metric_path = tmp_path / "metrics.csv"
    fieldnames = (
        "algorithm",
        "training_seed",
        "environment",
        "timestep",
        "hypervolume",
        "sparsity",
        "eum",
    )
    with metric_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for environment in (
            "mo-walker2d-v5",
            "mo-hopper-2obj-v5",
            "mo-halfcheetah-v5",
        ):
            for algorithm in ("capql", "morld", "pgmorl"):
                for seed in range(3):
                    for timestep in (400_000, 800_000):
                        writer.writerow(
                            {
                                "algorithm": algorithm,
                                "training_seed": seed,
                                "environment": environment,
                                "timestep": timestep,
                                "hypervolume": timestep + seed,
                                "sparsity": 10.0 + seed,
                                "eum": 20.0 + seed,
                            }
                        )

    outputs = plot_metrics(metric_path, tmp_path / "plots", dpi=72)

    assert len(outputs) == 3
    assert all(path.suffix == ".png" for path in outputs)
    assert {path.name for path in outputs} == {
        "hypervolume_comparison.png",
        "sparsity_comparison.png",
        "eum_comparison.png",
    }
    assert all(path.exists() and path.stat().st_size > 0 for path in outputs)
