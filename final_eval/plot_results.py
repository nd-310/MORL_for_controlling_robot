"""Create native Pareto-front figures and a mean +/- std metric table."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from final_eval.calculate_metrics import compute_metric_tables, load_runs
from helpers.pareto import pareto_front
from training.config import (
    ALGORITHMS,
    ENVIRONMENTS,
    FINAL_MODEL_SEEDS,
    FINAL_RESULTS_DIR,
    FINAL_WEIGHT_COUNT,
)


ALGORITHM_LABELS = {"capql": "CAPQL", "pgmorl": "PGMORL", "morld": "MORL/D"}
ENVIRONMENT_LABELS = {
    "mo-halfcheetah-v5": "HalfCheetah",
    "mo-hopper-2obj-v5": "Hopper",
    "mo-walker2d-v5": "Walker2d",
}
ALGORITHM_STYLES = {
    "capql": ("#E6AB02", "*"),
    "pgmorl": ("#56B4E9", "o"),
    "morld": ("#D62728", "^"),
}
MARKER_SIZES = {"capql": 72, "pgmorl": 44, "morld": 50}
AXIS_LABELS = {
    "mo-walker2d-v5": ("Forward velocity return", "Control-cost return"),
    "mo-hopper-2obj-v5": ("Forward velocity return", "Jump-height return"),
    "mo-halfcheetah-v5": ("Forward velocity return", "Control-cost return"),
}
TABLE_COLUMNS = ("environment", "algorithm", "HV ↑", "EUM ↑", "Sparsity ↓")


def _atomic_save_figure(figure: plt.Figure, path: Path, dpi: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    try:
        figure.savefig(temporary, dpi=dpi, bbox_inches="tight")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_table_csv(path: Path, rows: Sequence[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=TABLE_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _format_metric(mean: str, standard_deviation: str) -> str:
    mean_value = float(mean)
    std_value = float(standard_deviation)
    scale = max(abs(mean_value), abs(std_value))
    if scale != 0.0 and (scale >= 1.0e4 or scale < 1.0e-2):
        return f"{mean_value:.3e} ± {std_value:.3e}"
    return f"{mean_value:.3f} ± {std_value:.3f}"


def _validate_complete(runs: Sequence[tuple[str, int, str, np.ndarray]]) -> None:
    actual = {(algorithm, seed, environment) for algorithm, seed, environment, _ in runs}
    expected = {
        (algorithm, seed, environment)
        for algorithm in ALGORITHMS
        for seed in FINAL_MODEL_SEEDS
        for environment in ENVIRONMENTS
    }
    missing = sorted(expected - actual)
    duplicated = len(actual) != len(runs)
    if missing or duplicated:
        details = []
        if missing:
            details.append("missing: " + ", ".join(f"{a}/seed={s}/{e}" for a, s, e in missing))
        if duplicated:
            details.append("duplicate run metadata found")
        raise ValueError("incomplete final-evaluation set; " + "; ".join(details))


def _plot_pareto_fronts(
    runs: Sequence[tuple[str, int, str, np.ndarray]],
    output_path: Path,
) -> None:
    grouped: dict[tuple[str, str], list[tuple[int, np.ndarray]]] = defaultdict(list)
    for algorithm, seed, environment, front in runs:
        grouped[(environment, algorithm)].append((seed, front))

    environment_order = [
        environment
        for environment in ENVIRONMENTS
        if any(run_environment == environment for _, _, run_environment, _ in runs)
    ]
    extra_environments = sorted(
        {environment for _, _, environment, _ in runs} - set(environment_order)
    )
    environment_order.extend(extra_environments)
    row_count = (len(environment_order) + 1) // 2
    figure_height = 6.1 * row_count
    figure = plt.figure(figsize=(14.4, figure_height))
    grid = figure.add_gridspec(
        row_count,
        4,
        left=0.09,
        right=0.985,
        bottom=0.8 / figure_height,
        top=1 - 1.05 / figure_height,
        wspace=0.5,
        hspace=0.28,
    )

    for index, environment in enumerate(environment_order):
        row, position = divmod(index, 2)
        column = 2 * position
        if index == len(environment_order) - 1 and position == 0:
            column = 1  # Center a lone panel while keeping the same width.
        axis = figure.add_subplot(grid[row, column : column + 2])
        algorithm_order = list(ALGORITHMS) + sorted(
            {algorithm for run_environment, algorithm in grouped if run_environment == environment}
            - set(ALGORITHMS)
        )
        for algorithm in algorithm_order:
            seed_fronts = sorted(grouped.get((environment, algorithm), []))
            if not seed_fronts:
                continue
            color, marker = ALGORITHM_STYLES.get(algorithm, ("#7A5195", "D"))
            union_front = pareto_front(np.vstack([front for _, front in seed_fronts]))
            axis.scatter(
                union_front[:, 0],
                union_front[:, 1],
                color=color,
                marker=marker,
                s=MARKER_SIZES.get(algorithm, 36),
                alpha=0.8,
                linewidths=0,
                label=ALGORITHM_LABELS.get(algorithm, algorithm),
            )
        axis.set_title(
            ENVIRONMENT_LABELS.get(environment, environment), fontsize=17, fontweight="bold"
        )
        x_label, y_label = AXIS_LABELS.get(
            environment,
            ("Objective 1 return", "Objective 2 return"),
        )
        axis.set_xlabel(x_label, fontsize=16, fontweight="bold")
        axis.set_ylabel(y_label, fontsize=16, fontweight="bold")
        axis.tick_params(labelsize=13)
        axis.ticklabel_format(style="sci", axis="both", scilimits=(-3, 4), useMathText=True)
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=max(1, len(labels)),
        fontsize=15,
        frameon=False,
    )
    _atomic_save_figure(figure, output_path)
    plt.close(figure)


def _build_table_rows(summary_rows: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    by_key = {(row["environment"], row["algorithm"]): row for row in summary_rows}
    rows = []
    environment_order = list(ENVIRONMENTS) + sorted(
        {row["environment"] for row in summary_rows} - set(ENVIRONMENTS)
    )
    algorithm_order = list(ALGORITHMS) + sorted(
        {row["algorithm"] for row in summary_rows} - set(ALGORITHMS)
    )
    for environment in environment_order:
        for algorithm in algorithm_order:
            row = by_key.get((environment, algorithm))
            if row is None:
                continue
            rows.append(
                {
                    "environment": ENVIRONMENT_LABELS.get(environment, environment),
                    "algorithm": ALGORITHM_LABELS.get(algorithm, algorithm),
                    "HV ↑": _format_metric(row["hypervolume_mean"], row["hypervolume_std"]),
                    "EUM ↑": _format_metric(row["eum_mean"], row["eum_std"]),
                    "Sparsity ↓": _format_metric(row["sparsity_mean"], row["sparsity_std"]),
                }
            )
    return rows


def _render_table(rows: Sequence[dict[str, str]], output_path: Path) -> None:
    cell_text = [[row[column] for column in TABLE_COLUMNS] for row in rows]
    figure_height = 1.5 + 0.48 * len(rows)
    figure, axis = plt.subplots(figsize=(13.5, figure_height))
    axis.axis("off")
    table = axis.table(
        cellText=cell_text,
        colLabels=TABLE_COLUMNS,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.17, 0.14, 0.23, 0.23, 0.23],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.45)
    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor("#D0D0D0")
        if row_index == 0:
            cell.set_facecolor("#263238")
            cell.set_text_props(color="white", weight="bold")
        elif row_index % 2 == 0:
            cell.set_facecolor("#F3F6F8")
        if column_index in (0, 1) and row_index > 0:
            cell.set_text_props(weight="bold")
    axis.set_title(
        "Native-front metrics: mean ± sample std over 3 training seeds",
        pad=16,
        fontweight="bold",
    )
    figure.tight_layout()
    _atomic_save_figure(figure, output_path)
    plt.close(figure)


def create_report(
    input_dir: Path = FINAL_RESULTS_DIR,
    output_dir: Path | None = None,
    reference_margin: float = 0.05,
    weight_count: int = FINAL_WEIGHT_COUNT,
    allow_partial: bool = False,
) -> tuple[Path, Path, Path]:
    """Create a Pareto plot, summary-table CSV and rendered table image."""

    input_dir = Path(input_dir)
    output_dir = Path(output_dir) if output_dir else input_dir / "report"
    runs = load_runs(input_dir)
    if not allow_partial:
        _validate_complete(runs)
    _, summary_rows = compute_metric_tables(
        runs,
        reference_margin=reference_margin,
        weight_count=weight_count,
    )
    table_rows = _build_table_rows(summary_rows)

    pareto_path = output_dir / "pareto_fronts_native.png"
    table_csv_path = output_dir / "summary_table_native.csv"
    table_image_path = output_dir / "summary_table_native.png"
    _plot_pareto_fronts(runs, pareto_path)
    _write_table_csv(table_csv_path, table_rows)
    _render_table(table_rows, table_image_path)
    return pareto_path, table_csv_path, table_image_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=FINAL_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reference-margin", type=float, default=0.05)
    parser.add_argument("--weight-count", type=int, default=FINAL_WEIGHT_COUNT)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="render available runs instead of requiring all 27 final-evaluation CSVs",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    paths = create_report(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        reference_margin=args.reference_margin,
        weight_count=args.weight_count,
        allow_partial=args.allow_partial,
    )
    for path in paths:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
