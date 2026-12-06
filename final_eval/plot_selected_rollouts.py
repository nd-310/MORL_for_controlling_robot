"""Compare velocity and actuator work for the selected final Pareto policies."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from final_eval.final_eval import _device
from final_eval.measure_selected_stops import record_mechanical_trace
from final_eval.plot_results import (
    ALGORITHM_LABELS,
    ALGORITHM_STYLES,
    ENVIRONMENT_LABELS,
    _atomic_save_figure,
)
from final_eval.select_pareto_candidates import select_pareto_candidates
from simulation.record_policy_gif import load_saved_candidate, make_extended_env
from training.config import ALGORITHMS, ENVIRONMENTS, FINAL_RESULTS_DIR, FINAL_SEEDS

OUTPUT_PATH = FINAL_RESULTS_DIR / "report" / "selected_policy_rollouts.png"
EPISODE_SEED = FINAL_SEEDS[0]
LINE_OPACITY = {"capql": 0.65, "pgmorl": 0.65, "morld": 0.50}


def collect_selected_rollouts(episode_seed: int = EPISODE_SEED) -> dict[tuple[str, str], np.ndarray]:
    """Replay the selected policies using the same rules as the stopping-time report."""
    selected = select_pareto_candidates()
    device = _device("auto")
    traces: dict[tuple[str, str], np.ndarray] = {}
    for environment in ENVIRONMENTS:
        with make_extended_env(environment) as env:
            for algorithm in ALGORITHMS:
                selection = selected[environment][algorithm]
                candidate = load_saved_candidate(
                    env, device, algorithm, selection["training_seed"], environment, selection["id"]
                )
                trace, result = record_mechanical_trace(env, candidate, episode_seed)
                traces[(environment, algorithm)] = trace
                duration, _, work, distance = trace[-1]
                mean_velocity = distance / duration if duration > 0 else 0
                work_per_m = f"{work / distance:.3f} J/m" if distance > 0 else "n/a J/m"
                print(
                    f"{selection['model']} / {candidate.identifier}: {duration:.3f} s, {result.reason()}. "
                    f"{distance:.3f} m, {mean_velocity:.3f} m/s, {work / 1000:.3f} kJ, {work_per_m}",
                    flush=True,
                )
    return traces


def plot_rollouts(traces: dict[tuple[str, str], np.ndarray], output_path: Path) -> None:
    """Create the simulation time series in the native Pareto report style."""
    figure, axes = plt.subplots(len(ENVIRONMENTS), 2, figsize=(12.4, 11.8), sharex="row", squeeze=False)
    try:
        for row, (environment, (velocity_axis, work_axis)) in enumerate(zip(ENVIRONMENTS, axes)):
            for algorithm in ALGORITHMS:
                time, velocity, work = traces[(environment, algorithm)][:, :3].T
                color, marker = ALGORITHM_STYLES[algorithm]
                style = {
                    "color": color,
                    "marker": marker,
                    "markevery": max(len(time) // 8, 1),
                    "markersize": 4,
                    "markeredgewidth": 0,
                    "linewidth": 1.15,
                    "alpha": LINE_OPACITY[algorithm],
                    "label": ALGORITHM_LABELS[algorithm],
                }
                velocity_axis.plot(time, velocity, **style)
                work_axis.plot(time, work / 1000, **style)

            velocity_axis.set_ylabel("Velocity (m/s)", fontsize=14, fontweight="bold")
            work_axis.set_ylabel("Positive work (kJ)", fontsize=14, fontweight="bold")
            end_time = max(traces[(environment, algo)][-1, 0] for algo in ALGORITHMS)
            velocity_axis.set_xlim(0, end_time)
            for axis in (velocity_axis, work_axis):
                if row == len(ENVIRONMENTS) - 1:
                    axis.set_xlabel("Simulation time (s)", fontsize=14, fontweight="bold")
                axis.ticklabel_format(style="sci", axis="both", scilimits=(-3, 4), useMathText=True)

        axes[0, 0].set_title("Forward velocity", fontweight="bold")
        axes[0, 1].set_title("Cumulative mechanical work", fontweight="bold")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=len(labels), frameon=False)
        figure.tight_layout(rect=(0.05, 0, 1, 0.945))
        for environment, (axis, _) in zip(ENVIRONMENTS, axes):
            position = axis.get_position()
            figure.text(
                0.023, (position.y0 + position.y1) / 2, ENVIRONMENT_LABELS[environment],
                rotation=90, ha="center", va="center", fontsize=14, fontweight="bold",
            )
        _atomic_save_figure(figure, output_path)
    finally:
        plt.close(figure)


def main() -> None:
    traces = collect_selected_rollouts()
    plot_rollouts(traces, OUTPUT_PATH)
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
