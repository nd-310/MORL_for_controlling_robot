"""Plot forward velocity and positive actuator work for a saved policy."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import mujoco
import numpy as np
from matplotlib.figure import Figure

from final_eval.final_eval import (
    _capql_candidates,
    _device,
    _morld_candidates,
    _pgmorl_candidates,
    _validate_checkpoint,
)
from helpers.candidates import Candidate
from helpers.environment import make_env
from helpers.io import artifact_stem, load_checkpoint
from training.config import (
    ALGORITHMS,
    ENVIRONMENTS,
    FINAL_SEEDS,
    FINAL_WEIGHT_COUNT,
    MAX_CANDIDATES,
    MODEL_DIR,
    PROJECT_ROOT,
)

TRACE_COLUMNS = ("time_s", "velocity_x_m_s", "positive_actuator_work_j")


def record_rollout(
    env: gym.Env, candidate: Candidate, episode_seed: int, *, include_displacement: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Sample velocity and positive work, optionally including net forward displacement."""
    observation, _ = env.reset(seed=episode_seed)
    simulator = env.unwrapped
    model, data = simulator.model, simulator.data
    root_x = model.joint("rootx")
    root_x_dof = int(root_x.dofadr[0])
    root_x_qpos = int(root_x.qposadr[0])
    start_x = float(data.qpos[root_x_qpos])
    start_time = float(data.time)
    physics_dt = float(model.opt.timestep)
    work = 0.0
    samples = [(0.0, float(data.qvel[root_x_dof]), work, 0.0)]
    reward_sum = np.zeros(2, dtype=np.float64)
    original_step = simulator._step_mujoco_simulation

    def step_with_measurements(action: np.ndarray, n_frames: int) -> None:
        nonlocal work
        data.ctrl[:] = action
        for _ in range(n_frames):
            mujoco.mj_step(model, data)
            power = data.actuator_force * data.actuator_velocity
            work += float(np.maximum(power, 0.0).sum()) * physics_dt
            samples.append((
                float(data.time) - start_time,
                float(data.qvel[root_x_dof]),
                work,
                float(data.qpos[root_x_qpos]) - start_x,
            ))
        mujoco.mj_rnePostConstraint(model, data)

    simulator._step_mujoco_simulation = step_with_measurements
    try:
        terminated = truncated = False
        while not (terminated or truncated):
            action = np.asarray(candidate.act(observation), dtype=np.float32)
            if not np.all(np.isfinite(action)) or not env.action_space.contains(action):
                raise ValueError(f"candidate {candidate.identifier} returned an invalid action")
            observation, reward, terminated, truncated, _ = env.step(action)
            reward_sum += reward
    finally:
        simulator._step_mujoco_simulation = original_step

    trace = np.asarray(samples, dtype=np.float64)
    if not np.all(np.isfinite(trace)):
        raise ValueError("rollout produced a non-finite measurement")
    return (trace if include_displacement else trace[:, :3]), reward_sum


def save_plot(trace: np.ndarray, path: Path, title: str) -> None:
    time, velocity, work = trace.T
    figure = Figure(figsize=(9, 5.8), layout="constrained")
    velocity_axis, work_axis = figure.subplots(2, 1, sharex=True)
    figure.suptitle(title)
    velocity_axis.plot(time, velocity, color="#23598C", linewidth=0.9)
    velocity_axis.axhline(0.0, color="#606060", linewidth=0.6)
    velocity_axis.set_ylabel("Forward velocity (m/s)")
    work_axis.plot(time, work / 1000.0, color="#A74727", linewidth=1.5)
    work_axis.set_ylabel("Positive actuator work (kJ)")
    work_axis.set_xlabel("Simulation time (s)")
    for axis in (velocity_axis, work_axis):
        axis.grid(alpha=0.25)
        axis.margins(x=0)
    figure.savefig(path, dpi=180)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=ALGORITHMS, required=True)
    parser.add_argument("--env", choices=ENVIRONMENTS, required=True)
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--episode-seed", type=int, default=FINAL_SEEDS[0])
    parser.add_argument("--candidate-limit", type=int, default=FINAL_WEIGHT_COUNT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "final_eval" / "rollouts")
    args = parser.parse_args()
    if not 2 <= args.candidate_limit <= MAX_CANDIDATES:
        parser.error(f"--candidate-limit must be in [2, {MAX_CANDIDATES}]")

    device = _device(args.device)
    run = artifact_stem(args.algo, args.training_seed, args.env)
    payload = load_checkpoint(MODEL_DIR / f"{run}.pt", device=device)
    _validate_checkpoint(payload, args.algo, args.training_seed, args.env)

    with make_env(args.env) as env:
        if args.algo == "capql":
            candidates = _capql_candidates(payload, env, device, args.candidate_limit)
        elif args.algo == "pgmorl":
            candidates = _pgmorl_candidates(payload, device, args.candidate_limit)
        else:
            candidates = _morld_candidates(payload, device, args.candidate_limit)
        candidate = next((item for item in candidates if item.identifier == args.candidate_id), None)
        if candidate is None:
            valid_ids = ", ".join(item.identifier for item in candidates)
            parser.error(f"Unknown candidate {args.candidate_id!r}. Available: {valid_ids}")
        trace, returns = record_rollout(env, candidate, args.episode_seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{run}_{candidate.identifier}_episode_{args.episode_seed}"
    csv_path = args.output_dir / f"{stem}.csv"
    png_path = args.output_dir / f"{stem}.png"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(TRACE_COLUMNS)
        writer.writerows(trace)
    title = f"{args.env} — {args.algo.upper()}, training seed {args.training_seed}, episode seed {args.episode_seed}"
    save_plot(trace, png_path, title)
    print(f"Return: {returns.tolist()}")
    print(f"Duration: {trace[-1, 0]:.3f} s. Positive actuator work: {trace[-1, 2]:.2f} J.")
    print(f"Wrote {csv_path} and {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
