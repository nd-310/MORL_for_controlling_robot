"""Compute HV, PGMORL sparsity and EUM from final-evaluation CSV files."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from final_eval.schema import FINAL_CSV_COLUMNS
from helpers.metrics import expected_utility, hypervolume_2d, sparsity, uniform_weights
from helpers.pareto import non_dominated_mask
from training.config import FINAL_RESULTS_DIR, FINAL_WEIGHT_COUNT


METRIC_COLUMNS = (
    "algorithm",
    "training_seed",
    "environment",
    "hypervolume",
    "sparsity",
    "eum",
    "reference_point_1",
    "reference_point_2",
    "eum_weight_count",
)

SUMMARY_COLUMNS = (
    "algorithm",
    "environment",
    "hypervolume_mean",
    "hypervolume_std",
    "sparsity_mean",
    "sparsity_std",
    "eum_mean",
    "eum_std",
    "reference_point_1",
    "reference_point_2",
)


def _read_front(path: Path) -> tuple[str, int, str, np.ndarray]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FINAL_CSV_COLUMNS:
            raise ValueError(f"unexpected final-evaluation CSV schema in {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"empty final-evaluation CSV: {path}")

    algorithms = {row["algorithm"] for row in rows}
    seeds = {int(row["training_seed"]) for row in rows}
    environments = {row["environment"] for row in rows}
    if len(algorithms) != 1 or len(seeds) != 1 or len(environments) != 1:
        raise ValueError(f"mixed run metadata in {path}")
    points = np.asarray(
        [[float(row["objective_1"]), float(row["objective_2"])] for row in rows],
        dtype=np.float64,
    )
    if not np.all(non_dominated_mask(points)):
        raise ValueError(f"{path} contains duplicate or dominated solutions")
    return algorithms.pop(), seeds.pop(), environments.pop(), points


def empirical_reference_point(fronts: Iterable[np.ndarray], margin: float = 0.05) -> np.ndarray:
    """Return a common per-environment nadir point with a reproducible margin."""

    if margin <= 0.0:
        raise ValueError("reference margin must be positive")
    values = np.concatenate([np.asarray(front, dtype=np.float64) for front in fronts], axis=0)
    minima = np.min(values, axis=0)
    spans = np.ptp(values, axis=0)
    padding = margin * np.maximum(spans, 1.0)
    return minima - padding


def _write_csv(
    path: Path,
    columns: Sequence[str],
    rows: Sequence[dict[str, str]],
    overwrite: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_runs(
    input_dir: Path,
    excluded_paths: Iterable[Path] = (),
) -> list[tuple[str, int, str, np.ndarray]]:
    """Load final-evaluation fronts while ignoring derived CSV reports."""

    excluded = {Path(path).resolve() for path in excluded_paths}
    runs = []
    for path in sorted(Path(input_dir).glob("*.csv")):
        if path.resolve() in excluded:
            continue
        with path.open("r", newline="", encoding="utf-8") as handle:
            header = tuple(next(csv.reader(handle), ()))
        if header != FINAL_CSV_COLUMNS:
            continue
        runs.append(_read_front(path))
    if not runs:
        raise FileNotFoundError(f"no final-evaluation CSV files found in {input_dir}")
    return runs


def compute_metric_tables(
    runs: Sequence[tuple[str, int, str, np.ndarray]],
    reference_margin: float = 0.05,
    weight_count: int = FINAL_WEIGHT_COUNT,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Compute per-seed and aggregate native-front metric rows."""

    if not runs:
        raise ValueError("at least one final-evaluation run is required")

    by_environment: dict[str, list[np.ndarray]] = defaultdict(list)
    for _, _, environment, front in runs:
        by_environment[environment].append(front)
    references = {
        environment: empirical_reference_point(fronts, reference_margin)
        for environment, fronts in by_environment.items()
    }
    weights = uniform_weights(weight_count)

    metric_rows = []
    numeric_by_group: dict[tuple[str, str], list[tuple[float, float, float]]] = defaultdict(list)
    for algorithm, seed, environment, front in runs:
        reference = references[environment]
        hv_value = hypervolume_2d(front, reference)
        sparsity_value = sparsity(front)
        eum_value = expected_utility(front, weights)
        numeric_by_group[(algorithm, environment)].append((hv_value, sparsity_value, eum_value))
        metric_rows.append(
            {
                "algorithm": algorithm,
                "training_seed": str(seed),
                "environment": environment,
                "hypervolume": repr(hv_value),
                "sparsity": repr(sparsity_value),
                "eum": repr(eum_value),
                "reference_point_1": repr(float(reference[0])),
                "reference_point_2": repr(float(reference[1])),
                "eum_weight_count": str(weight_count),
            }
        )
    metric_rows.sort(key=lambda row: (row["algorithm"], row["environment"], int(row["training_seed"])))

    summary_rows = []
    for (algorithm, environment), values in sorted(numeric_by_group.items()):
        array = np.asarray(values, dtype=np.float64)
        standard_deviation = np.std(array, axis=0, ddof=1) if len(array) > 1 else np.zeros(3)
        reference = references[environment]
        summary_rows.append(
            {
                "algorithm": algorithm,
                "environment": environment,
                "hypervolume_mean": repr(float(np.mean(array[:, 0]))),
                "hypervolume_std": repr(float(standard_deviation[0])),
                "sparsity_mean": repr(float(np.mean(array[:, 1]))),
                "sparsity_std": repr(float(standard_deviation[1])),
                "eum_mean": repr(float(np.mean(array[:, 2]))),
                "eum_std": repr(float(standard_deviation[2])),
                "reference_point_1": repr(float(reference[0])),
                "reference_point_2": repr(float(reference[1])),
            }
        )

    return metric_rows, summary_rows


def calculate(
    input_dir: Path = FINAL_RESULTS_DIR,
    output_path: Path | None = None,
    summary_path: Path | None = None,
    reference_margin: float = 0.05,
    weight_count: int = FINAL_WEIGHT_COUNT,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Read all final fronts, then write per-seed and aggregate metric tables."""

    input_dir = Path(input_dir)
    output_path = output_path or input_dir / "metrics.csv"
    summary_path = summary_path or input_dir / "metrics_summary.csv"
    runs = load_runs(input_dir, (output_path, summary_path))
    metric_rows, summary_rows = compute_metric_tables(
        runs,
        reference_margin=reference_margin,
        weight_count=weight_count,
    )

    _write_csv(Path(output_path), METRIC_COLUMNS, metric_rows, overwrite)
    _write_csv(Path(summary_path), SUMMARY_COLUMNS, summary_rows, overwrite)
    return Path(output_path), Path(summary_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=FINAL_RESULTS_DIR)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--reference-margin", type=float, default=0.05)
    parser.add_argument("--weight-count", type=int, default=FINAL_WEIGHT_COUNT)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output, summary = calculate(
        input_dir=args.input_dir,
        output_path=args.output,
        summary_path=args.summary_output,
        reference_margin=args.reference_margin,
        weight_count=args.weight_count,
        overwrite=args.overwrite,
    )
    print(f"wrote {output}")
    print(f"wrote {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
