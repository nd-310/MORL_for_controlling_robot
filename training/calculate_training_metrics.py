"""Calculate per-timestep HV, sparsity, and EUM from training-front CSVs."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from pymoo.indicators.hv import HV

from helpers.pareto import pareto_front
from training.config import FINAL_WEIGHT_COUNT, LOG_DIR, PROJECT_ROOT


DEFAULT_REFERENCE_VALUE = -100.0
DEFAULT_OUTPUT = PROJECT_ROOT / "training" / "result" / "training_metrics.csv"
METRIC_COLUMNS = (
    "algorithm",
    "training_seed",
    "environment",
    "timestep",
    "hypervolume",
    "sparsity",
    "eum",
    "front_size",
    "hv_front_size",
    "eum_weight_count",
    "objective_count",
    "reference_point",
)
FILENAME_PATTERN = re.compile(r"^(?P<algorithm>[^_]+)_(?P<seed>\d+)_(?P<environment>.+)\.csv$")
OBJECTIVE_PATTERN = re.compile(r"^objective_(\d+)$")


def _objective_columns(fieldnames: Sequence[str] | None, path: Path) -> tuple[str, ...]:
    if not fieldnames or "timestep" not in fieldnames:
        raise ValueError(f"missing timestep column in {path}")
    numbered = []
    for name in fieldnames:
        match = OBJECTIVE_PATTERN.fullmatch(name)
        if match:
            numbered.append((int(match.group(1)), name))
    numbered.sort()
    expected = list(range(1, len(numbered) + 1))
    if len(numbered) < 2 or [number for number, _ in numbered] != expected:
        raise ValueError(f"expected consecutive objective_1..objective_n columns in {path}")
    return tuple(name for _, name in numbered)


def _read_run(path: Path) -> tuple[str, int, str, tuple[str, ...], dict[int, np.ndarray]]:
    match = FILENAME_PATTERN.fullmatch(path.name)
    if not match:
        raise ValueError(f"unexpected training CSV filename: {path.name}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = _objective_columns(reader.fieldnames, path)
        grouped: dict[int, list[list[float]]] = defaultdict(list)
        for line_number, row in enumerate(reader, start=2):
            try:
                timestep = int(row["timestep"])
                point = [float(row[column]) for column in columns]
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid numeric value in {path}:{line_number}") from error
            if timestep < 0 or not np.all(np.isfinite(point)):
                raise ValueError(f"invalid value in {path}:{line_number}")
            grouped[timestep].append(point)
    if not grouped:
        raise ValueError(f"empty training CSV: {path}")
    arrays = {step: np.asarray(points, dtype=np.float64) for step, points in grouped.items()}
    return (
        match.group("algorithm"),
        int(match.group("seed")),
        match.group("environment"),
        columns,
        arrays,
    )


def _compositions(total: int, parts: int) -> Iterable[tuple[int, ...]]:
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for remainder in _compositions(total - first, parts - 1):
            yield (first, *remainder)


def uniform_simplex_weights(objective_count: int, count: int) -> np.ndarray:
    """Return a deterministic, well-spaced set of linear-utility weights."""

    if objective_count < 2:
        raise ValueError("objective_count must be at least two")
    if count < objective_count:
        raise ValueError("weight count must be at least the objective count")
    if objective_count == 2:
        first = np.linspace(0.0, 1.0, num=count, dtype=np.float64)
        return np.column_stack((first, 1.0 - first))

    # Construct a dense simplex lattice, then select an exact-size maximin subset.
    partitions = 1
    target_candidates = max(count * 5, count)
    while math.comb(partitions + objective_count - 1, objective_count - 1) < target_candidates:
        partitions += 1
    candidates = np.asarray(
        list(_compositions(partitions, objective_count)), dtype=np.float64
    ) / partitions

    chosen = []
    for objective in range(objective_count):
        vertex = np.zeros(objective_count)
        vertex[objective] = 1.0
        chosen.append(int(np.argmin(np.linalg.norm(candidates - vertex, axis=1))))
    chosen = list(dict.fromkeys(chosen))
    distances = np.min(
        np.linalg.norm(candidates[:, None, :] - candidates[chosen][None, :, :], axis=2),
        axis=1,
    )
    distances[chosen] = -1.0
    while len(chosen) < count:
        index = int(np.argmax(distances))
        chosen.append(index)
        distances = np.minimum(distances, np.linalg.norm(candidates - candidates[index], axis=1))
        distances[chosen] = -1.0
    return candidates[chosen]


def sparsity(front: np.ndarray) -> float:
    """PGMORL sparsity over any number of maximisation objectives."""

    if len(front) < 2:
        return 0.0
    squared_gaps = 0.0
    for objective in range(front.shape[1]):
        squared_gaps += float(np.sum(np.square(np.diff(np.sort(front[:, objective])))))
    return squared_gaps / (len(front) - 1)


def expected_utility(front: np.ndarray, weights: np.ndarray) -> float:
    return float(np.mean(np.max(weights @ front.T, axis=1)))


def hypervolume(front: np.ndarray, reference: np.ndarray) -> tuple[float, int]:
    """Return HV and number of points that weakly dominate the reference point."""

    eligible = front[np.all(front >= reference, axis=1)]
    if not len(eligible):
        return 0.0, 0
    # pymoo minimises, so negate both the maximisation front and reference point.
    return float(HV(ref_point=-reference).do(-eligible)), len(eligible)


def _write_csv(path: Path, rows: Sequence[dict[str, str]], overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {path}; pass --overwrite to replace it")
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=METRIC_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def calculate(
    input_dir: Path = LOG_DIR,
    output_path: Path = DEFAULT_OUTPUT,
    reference_point: Sequence[float] | None = None,
    weight_count: int = FINAL_WEIGHT_COUNT,
    overwrite: bool = False,
) -> Path:
    paths = sorted(Path(input_dir).glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"no training CSV files found in {input_dir}")
    runs = [_read_run(path) for path in paths]
    objective_counts = {len(columns) for _, _, _, columns, _ in runs}
    if len(objective_counts) != 1:
        raise ValueError("all training CSVs must have the same number of objectives")
    objective_count = objective_counts.pop()
    reference = np.asarray(
        reference_point if reference_point is not None else [DEFAULT_REFERENCE_VALUE] * objective_count,
        dtype=np.float64,
    )
    if reference.shape != (objective_count,) or not np.all(np.isfinite(reference)):
        raise ValueError(f"reference point must contain {objective_count} finite values")
    weights = uniform_simplex_weights(objective_count, weight_count)

    rows = []
    affected_fronts = 0
    excluded_points = 0
    for algorithm, seed, environment, _, grouped in runs:
        for timestep, points in sorted(grouped.items()):
            front = pareto_front(points)
            hv_value, hv_front_size = hypervolume(front, reference)
            if hv_front_size != len(front):
                affected_fronts += 1
                excluded_points += len(front) - hv_front_size
            rows.append(
                {
                    "algorithm": algorithm,
                    "training_seed": str(seed),
                    "environment": environment,
                    "timestep": str(timestep),
                    "hypervolume": repr(hv_value),
                    "sparsity": repr(sparsity(front)),
                    "eum": repr(expected_utility(front, weights)),
                    "front_size": str(len(front)),
                    "hv_front_size": str(hv_front_size),
                    "eum_weight_count": str(len(weights)),
                    "objective_count": str(objective_count),
                    "reference_point": ";".join(map(str, reference.tolist())),
                }
            )
    rows.sort(
        key=lambda row: (
            row["environment"],
            row["algorithm"],
            int(row["training_seed"]),
            int(row["timestep"]),
        )
    )
    _write_csv(Path(output_path), rows, overwrite)
    if affected_fronts:
        print(
            f"warning: {excluded_points} Pareto points across {affected_fronts} fronts do not "
            f"dominate reference point {reference.tolist()} and were excluded from HV only",
            file=sys.stderr,
        )
    return Path(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=LOG_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--reference-point",
        type=float,
        nargs="+",
        help="HV reference coordinates; default is -100 in every objective",
    )
    parser.add_argument("--weight-count", type=int, default=FINAL_WEIGHT_COUNT)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output = calculate(
        input_dir=args.input_dir,
        output_path=args.output,
        reference_point=args.reference_point,
        weight_count=args.weight_count,
        overwrite=args.overwrite,
    )
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
