"""Plot publication-style per-timestep training metrics with 95% confidence intervals."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter
from scipy.stats import t as student_t

from training.calculate_training_metrics import DEFAULT_OUTPUT
from training.config import PROJECT_ROOT


DEFAULT_PLOT_DIR = PROJECT_ROOT / "training" / "plots"
METRICS = {
    "hypervolume": "Hypervolume",
    "sparsity": "Sparsity",
    "eum": "EUM",
}
COLORS = {
    "capql": "#0072B2",
    "morld": "#D55E00",
    "pgmorl": "#009E73",
}
DISPLAY_NAMES = {
    "capql": "CAPQL",
    "morld": "MORL/D",
    "pgmorl": "PGMORL",
}
PANEL_ENVIRONMENTS = (
    ("mo-walker2d-v5", "(a)"),
    ("mo-hopper-2obj-v5", "(b)"),
    ("mo-halfcheetah-v5", "(c)"),
)
ALGORITHM_ORDER = ("capql", "morld", "pgmorl")


def _read_metrics(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"algorithm", "training_seed", "environment", "timestep", *METRICS}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing columns in {path}: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"empty metric CSV: {path}")
    return rows


def _mean_ci(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(array))
    if len(array) < 2:
        return mean, 0.0
    standard_error = float(np.std(array, ddof=1) / np.sqrt(len(array)))
    half_width = float(student_t.ppf(0.975, df=len(array) - 1) * standard_error)
    return mean, half_width


def plot_metrics(
    input_path: Path = DEFAULT_OUTPUT,
    output_dir: Path = DEFAULT_PLOT_DIR,
    dpi: int = 300,
) -> list[Path]:
    rows = _read_metrics(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    available_environments = {row["environment"] for row in rows}
    missing_environments = {
        environment for environment, _ in PANEL_ENVIRONMENTS if environment not in available_environments
    }
    if missing_environments:
        raise ValueError(
            "missing environments required for the three-panel figure: "
            + ", ".join(sorted(missing_environments))
        )
    available_algorithms = {row["algorithm"] for row in rows}
    algorithms = [algorithm for algorithm in ALGORITHM_ORDER if algorithm in available_algorithms]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 12,
            "axes.labelsize": 15,
            "axes.labelweight": "bold",
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    outputs = []
    for metric, y_label in METRICS.items():
        # A wide, shallow canvas and a 0.7 axes aspect ratio make the horizontal
        # direction visibly longer than the vertical direction in every panel.
        # The y axes remain independent because the environments have very
        # different metric scales.
        figure, axes = plt.subplots(1, 3, figsize=(14.0, 5.5), sharex=False, sharey=False)
        figure.subplots_adjust(left=0.08, right=0.98, bottom=0.20, top=0.82, wspace=0.30)
        legend_handles = []
        legend_labels = []

        for panel_index, (axis, (environment, panel_label)) in enumerate(
            zip(axes, PANEL_ENVIRONMENTS)
        ):
            environment_rows = [row for row in rows if row["environment"] == environment]
            for algorithm in algorithms:
                selected = [row for row in environment_rows if row["algorithm"] == algorithm]
                by_timestep: dict[int, list[float]] = defaultdict(list)
                for row in selected:
                    by_timestep[int(row["timestep"])].append(float(row[metric]))
                if not by_timestep:
                    continue
                x_values = np.asarray(sorted(by_timestep), dtype=np.float64)
                statistics = [_mean_ci(by_timestep[int(step)]) for step in x_values]
                means = np.asarray([value[0] for value in statistics])
                intervals = np.asarray([value[1] for value in statistics])
                color = COLORS.get(algorithm)
                line = axis.plot(
                    x_values,
                    means,
                    color=color,
                    linewidth=1.8,
                    alpha=0.8,
                    label=DISPLAY_NAMES.get(algorithm, algorithm.upper()),
                )[0]
                axis.fill_between(
                    x_values,
                    means - intervals,
                    means + intervals,
                    color=line.get_color(),
                    alpha=0.2,
                    linewidth=0,
                )
                if panel_index == 0:
                    legend_handles.append(line)
                    legend_labels.append(DISPLAY_NAMES.get(algorithm, algorithm.upper()))

            axis.grid(False)
            axis.set_box_aspect(0.7)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((0, 0))
            axis.xaxis.set_major_formatter(formatter)
            axis.tick_params(direction="out", width=1.0)
            axis.text(
                0.5,
                -0.20,
                panel_label,
                transform=axis.transAxes,
                ha="center",
                va="top",
                fontsize=12,
            )

        figure.supxlabel("Timesteps", fontweight="bold", fontsize=15, y=0.10)
        figure.supylabel(y_label, fontweight="bold", fontsize=15, x=0.015)
        figure.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.93),
            ncol=len(legend_labels),
            frameon=False,
        )

        png_path = output_dir / f"{metric}_comparison.png"
        figure.savefig(png_path, dpi=dpi)
        plt.close(figure)
        outputs.append(png_path)
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PLOT_DIR)
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    outputs = plot_metrics(args.input, args.output_dir, args.dpi)
    print(f"wrote {len(outputs)} plot files to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
