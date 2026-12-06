"""Measure stop times, horizontal travel and mechanical work for selected policies."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from gymnasium import Env

from final_eval.final_eval import _device
from final_eval.select_pareto_candidates import select_pareto_candidates
from helpers.candidates import Candidate
from simulation.record_policy_gif import RolloutResult, load_saved_candidate, make_extended_env, run_rollout
from training.config import ALGORITHMS, ENVIRONMENTS, FINAL_RESULTS_DIR, FINAL_SEEDS

OUTPUT_PATH = FINAL_RESULTS_DIR / "report" / "selected_policy_stop_times.csv"
DEFAULT_OBSERVATION_SECONDS = 300


def record_mechanical_trace(
    env: Env, candidate: Candidate, episode_seed: int, max_seconds: float = DEFAULT_OBSERVATION_SECONDS
) -> tuple[np.ndarray, RolloutResult]:
    """Sample time, forward velocity, positive work and signed horizontal displacement."""
    simulator = env.unwrapped
    model, data = simulator.model, simulator.data
    root = model.joint("rootx")
    velocity_index = int(root.dofadr[0])
    position_index = int(root.qposadr[0])
    physics_dt = float(model.opt.timestep)
    measurements: list[tuple[float, float, float, float]] = []
    work = 0.0

    def observe_physics() -> None:
        nonlocal work
        if measurements:
            power = data.actuator_force * data.actuator_velocity
            work += float(np.maximum(power, 0.0).sum()) * physics_dt
        measurements.append((data.time, data.qvel[velocity_index], work, data.qpos[position_index]))

    result = run_rollout(
        env,
        candidate,
        max_seconds=max_seconds,
        until_fall=True,
        episode_seed=episode_seed,
        observe_physics=observe_physics,
    )
    trace = np.asarray(measurements, dtype=np.float64)
    if not np.all(np.isfinite(trace)) or not np.isclose(trace[-1, 0], result.elapsed_seconds, rtol=0, atol=1e-7):
        raise ValueError(f"Invalid trace for candidate {candidate.identifier!r}")
    trace[:, 3] -= trace[0, 3]
    trace[-1, 0] = result.elapsed_seconds
    return trace, result


def measure_stops(max_seconds: float) -> list[dict]:
    selected = select_pareto_candidates()
    device = _device("auto")
    rows = []
    for environment in ENVIRONMENTS:
        with make_extended_env(environment) as env:
            for algorithm in ALGORITHMS:
                selection = selected[environment][algorithm]
                candidate = load_saved_candidate(
                    env, device, algorithm, selection["training_seed"], environment, selection["id"]
                )
                trace, result = record_mechanical_trace(env, candidate, FINAL_SEEDS[0], max_seconds)
                work_j = float(trace[-1, 2])
                horizontal_positions = trace[:, 3]
                net_progress_m = float(horizontal_positions[-1])
                horizontal_travel_m = float(np.abs(np.diff(horizontal_positions)).sum())
                rows.append({
                    "environment": environment,
                    "algorithm": algorithm,
                    "training_seed": selection["training_seed"],
                    "candidate_id": candidate.identifier,
                    "episode_seed": FINAL_SEEDS[0],
                    "stop_time_s": f"{result.elapsed_seconds:.3f}" if result.status == "criteria_met" else "",
                    "observed_time_s": f"{result.elapsed_seconds:.3f}",
                    "status": result.status,
                    "contact_part": result.contact_part,
                    "contact_time_s": result.contact_seconds,
                    "forward_progress_last_10s_m": result.forward_progress_m,
                    "horizontal_travel_m": horizontal_travel_m,
                    "net_forward_displacement_m": net_progress_m,
                    "mean_forward_velocity_m_s": net_progress_m / result.elapsed_seconds if result.elapsed_seconds > 0 else None,
                    "positive_mechanical_work_j": work_j,
                    "work_per_horizontal_meter_j_m": work_j / horizontal_travel_m if horizontal_travel_m > 0 else None,
                    "work_per_net_forward_meter_j_m": work_j / net_progress_m if net_progress_m > 0 else None,
                })
                print(
                    f"{selection['model']} / {candidate.identifier}: {result.elapsed_seconds:.3f} s, {result.reason()}",
                    flush=True,
                )
    return rows


def write_report(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8-sig", newline="", delete=False)
    temporary = Path(output.name)
    try:
        with output:
            writer = csv.DictWriter(output, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-seconds", type=float, default=DEFAULT_OBSERVATION_SECONDS, help="Observation limit in simulated seconds"
    )
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("--max-seconds must be positive and finite")
    write_report(OUTPUT_PATH, measure_stops(args.max_seconds))
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
