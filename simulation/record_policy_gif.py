"""Record a saved Pareto candidate as a MuJoCo GIF."""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable, Sequence

import gymnasium as gym
import mo_gymnasium
import mujoco
import numpy as np
import torch
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

from final_eval.final_eval import (
    _device,
    _morld_candidates,
    _pgmorl_candidates,
    _validate_checkpoint,
    capql_candidates_for_weights,
)
from helpers.candidates import Candidate
from helpers.environment import make_env, seed_everything
from helpers.io import artifact_stem, load_checkpoint
from training.config import ALGORITHMS, ENVIRONMENTS, FINAL_RESULTS_DIR, FINAL_SEEDS, MODEL_DIR, PROJECT_ROOT

OUTPUT_DIR = PROJECT_ROOT / "simulation" / "gifs"
CLIP_SECONDS = 15
EXTENDED_CLIP_SECONDS = 60
FRAME_MS = 50
FLOOR_CONTACT_SECONDS = 2.0
PROGRESS_WINDOW_SECONDS = 10.0
MIN_FORWARD_PROGRESS_M = 1.0


@dataclass(frozen=True)
class RolloutResult:
    elapsed_seconds: float
    status: str
    contact_part: str | None = None
    contact_seconds: float | None = None
    forward_progress_m: float | None = None

    def reason(self) -> str:
        if self.status == "criteria_met":
            return (
                f"{self.contact_part} contacted the floor for {self.contact_seconds:.3f} s and "
                f"forward displacement was {self.forward_progress_m:.3f} m in the last {PROGRESS_WINDOW_SECONDS:g} s"
            )
        return {
            "time_limit": "observation time limit reached",
            "terminated": "the environment reported an unhealthy state",
            "truncated": "episode time limit reached",
        }[self.status]


def parse_model_name(model_name: str) -> tuple[str, int, str]:
    stem = model_name.removesuffix(".pt")
    error = "--model must be a checkpoint name like capql_0_mo-halfcheetah-v5"
    try:
        algorithm, seed_text, environment = stem.split("_", 2)
        seed = int(seed_text)
    except ValueError:
        raise ValueError(error) from None
    if (
        algorithm not in ALGORITHMS
        or seed < 0
        or environment not in ENVIRONMENTS
        or stem != artifact_stem(algorithm, seed, environment)
    ):
        raise ValueError(error)
    return algorithm, seed, environment


def read_final_weight(
    path: Path, candidate_id: str, algorithm: str, seed: int, environment: str
) -> np.ndarray:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"algorithm", "training_seed", "environment", "candidate_id", "weight_1", "weight_2"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} does not have the expected final evaluation columns")
        rows = [row for row in reader if row["candidate_id"] == candidate_id]
    if len(rows) != 1:
        raise ValueError(f"Expected one row for {candidate_id!r} in {path.name}, found {len(rows)}")
    row = rows[0]
    if (row["algorithm"], row["training_seed"], row["environment"]) != (algorithm, str(seed), environment):
        raise ValueError(f"The candidate metadata in {path.name} does not match the checkpoint")
    weight = np.asarray([row["weight_1"], row["weight_2"]], dtype=np.float32)
    if not np.all(np.isfinite(weight)):
        raise ValueError(f"Candidate {candidate_id!r} has non-finite weights in {path.name}")
    return weight


def restore_candidate(
    checkpoint: dict,
    env: gym.Env,
    device: torch.device,
    algorithm: str,
    candidate_id: str,
    weight: np.ndarray,
) -> Candidate:
    if algorithm == "capql":
        return capql_candidates_for_weights(checkpoint, env, device, [(candidate_id, weight)])[0]

    records = [entry for entry in checkpoint["final_candidates"] if entry["identifier"] == candidate_id]
    if len(records) != 1:
        raise ValueError(f"Expected one checkpoint policy for {candidate_id!r}, found {len(records)}")
    if not np.allclose(records[0]["weight"], weight):
        raise ValueError(f"The CSV and checkpoint weights for {candidate_id!r} differ")
    restore = _pgmorl_candidates if algorithm == "pgmorl" else _morld_candidates
    return restore({**checkpoint, "final_candidates": records}, device, limit=1)[0]


def load_saved_candidate(
    env: gym.Env, device: torch.device, algorithm: str, seed: int, environment: str, candidate_id: str
) -> Candidate:
    stem = artifact_stem(algorithm, seed, environment)
    weight = read_final_weight(FINAL_RESULTS_DIR / f"{stem}.csv", candidate_id, algorithm, seed, environment)
    checkpoint = load_checkpoint(MODEL_DIR / f"{stem}.pt", device)
    _validate_checkpoint(checkpoint, algorithm, seed, environment)
    seed_everything(seed)
    return restore_candidate(checkpoint, env, device, algorithm, candidate_id, weight)


def make_extended_env(environment: str, **options) -> gym.Env:
    """Run beyond the default episode limits so the requested stop rule can be observed."""
    if environment in ("mo-walker2d-v5", "mo-hopper-2obj-v5"):
        options["terminate_when_unhealthy"] = False
    return mo_gymnasium.make(environment, max_episode_steps=-1, **options)


def _floor_contact_parts(model: mujoco.MjModel, data: mujoco.MjData, floor_id: int) -> set[int]:
    """Return the robot geometry IDs with active floor contacts at this step."""
    parts = set()
    for contact in data.contact:
        if contact.efc_address < 0 or floor_id not in contact.geom:
            continue
        first, second = map(int, contact.geom)
        part = second if first == floor_id else first
        if part >= 0 and model.geom_bodyid[part] != 0:
            parts.add(part)
    return parts


def run_rollout(
    env: gym.Env,
    candidate: Candidate,
    *,
    max_seconds: float,
    until_fall: bool,
    episode_seed: int = FINAL_SEEDS[0],
    capture: Callable[[], None] | None = None,
    observe_physics: Callable[[], None] | None = None,
) -> RolloutResult:
    """Replay a policy, optionally observing each physics step in an extended rollout."""
    if observe_physics is not None and not until_fall:
        raise ValueError("Physics observations require an extended rollout")
    simulator = env.unwrapped
    model, data = simulator.model, simulator.data
    position_index = int(model.joint("rootx").qposadr[0])
    floor_id = model.geom("floor").id
    observation, _ = env.reset(seed=episode_seed)
    if observe_physics is not None:
        observe_physics()

    physics_dt = float(model.opt.timestep)
    physics_steps = 0
    contact_steps: dict[int, int] = {}
    stop_result = None
    physics_limit = math.floor(max_seconds / physics_dt + 1e-9)
    required_contact_steps = math.ceil(FLOOR_CONTACT_SECONDS / physics_dt - 1e-9)
    progress_steps = round(PROGRESS_WINDOW_SECONDS / physics_dt)
    positions = deque([float(data.qpos[position_index])], maxlen=progress_steps + 1)

    def step_with_stop_check(action: np.ndarray, n_frames: int) -> None:
        nonlocal physics_steps, contact_steps, stop_result
        data.ctrl[:] = action
        for _ in range(min(n_frames, physics_limit - physics_steps)):
            mujoco.mj_step(model, data)
            physics_steps += 1
            if observe_physics is not None:
                observe_physics()
            # A foot cannot inherit the other foot's contact timer.
            touching = _floor_contact_parts(model, data, floor_id)
            contact_steps = {part: contact_steps.get(part, 0) + 1 for part in touching}
            positions.append(float(data.qpos[position_index]))
            if physics_steps < progress_steps:
                continue
            forward_progress = positions[-1] - positions[0]
            if forward_progress >= MIN_FORWARD_PROGRESS_M:
                continue
            for part, steps in sorted(contact_steps.items()):
                if steps >= required_contact_steps:
                    stop_result = RolloutResult(
                        elapsed_seconds=physics_steps * physics_dt,
                        status="criteria_met",
                        contact_part=model.geom(part).name or str(part),
                        contact_seconds=steps * physics_dt,
                        forward_progress_m=forward_progress,
                    )
                    break
            if stop_result is not None:
                break
        mujoco.mj_rnePostConstraint(model, data)

    frame_interval = FRAME_MS / 1000
    frame_count = 0
    if capture is not None:
        capture()
        frame_count = 1
    original_step = simulator._step_mujoco_simulation
    if until_fall:
        step_limit = math.ceil(physics_limit / simulator.frame_skip)
        simulator._step_mujoco_simulation = step_with_stop_check
    else:
        step_limit = math.ceil(max_seconds / simulator.dt)
    try:
        for step in range(1, step_limit + 1):
            action = np.asarray(candidate.act(observation), dtype=np.float32)
            if not np.all(np.isfinite(action)) or not env.action_space.contains(action):
                raise ValueError(f"Candidate {candidate.identifier!r} returned an invalid action")
            observation, _, terminated, truncated, _ = env.step(action)
            finished = terminated or truncated or stop_result is not None or step == step_limit
            if capture is not None and (finished or data.time + 1e-9 >= frame_count * frame_interval):
                capture()
                frame_count += 1
            if stop_result is not None:
                return stop_result
            if terminated or truncated:
                return RolloutResult(float(data.time), "terminated" if terminated else "truncated")
    finally:
        if until_fall:
            simulator._step_mujoco_simulation = original_step
    elapsed = physics_steps * physics_dt if until_fall else float(data.time)
    return RolloutResult(elapsed, "time_limit")


def record_frames(
    env: gym.Env,
    candidate: Candidate,
    algorithm: str,
    *,
    max_seconds: float = CLIP_SECONDS,
    until_fall: bool = False,
) -> tuple[list[Image.Image], float, str]:
    simulator = env.unwrapped
    model, data = simulator.model, simulator.data
    velocity_index = int(model.joint("rootx").dofadr[0])
    floor_size = model.geom("floor").size
    visible_extent = floor_size[:2].copy()
    font_path = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    font = ImageFont.truetype(str(font_path), size=16)
    frames: list[Image.Image] = []
    if until_fall:
        max_seconds = min(max_seconds, EXTENDED_CLIP_SECONDS)

    def capture() -> None:
        # Extend the visible plane while rendering and restore its size before stepping.
        try:
            floor_size[:2] = 0.0
            frame = Image.fromarray(env.render()).convert("RGB")
        finally:
            floor_size[:2] = visible_extent
        draw = ImageDraw.Draw(frame)
        draw.rounded_rectangle((10, 10, 320, 40), radius=5, fill=(20, 27, 36))
        label = f"{algorithm.upper()}   {data.time:05.2f} s   vx {data.qvel[velocity_index]:+.2f} m/s"
        draw.text((19, 16), label, font=font, fill=(255, 255, 255))
        if max_seconds > CLIP_SECONDS:
            frame = frame.quantize(colors=128)
        frames.append(frame)

    result = run_rollout(env, candidate, max_seconds=max_seconds, until_fall=until_fall, capture=capture)
    return frames, result.elapsed_seconds, result.reason()


def save_gif(
    frames: list[Image.Image], path: Path, *, repeat: bool = True, elapsed_seconds: float | None = None
) -> None:
    loop_options = {"loop": 0} if repeat else {}
    duration: int | list[int] = FRAME_MS
    if elapsed_seconds is not None:
        # GIF delays are stored in centiseconds. Include the final frame within the measured duration.
        total_ticks = max(len(frames), round(elapsed_seconds * 100))
        ticks_per_frame, extra = divmod(total_ticks, len(frames))
        if len(frames) == 1:
            duration = 10 * total_ticks
        else:
            duration = [10 * (ticks_per_frame + (i < extra)) for i in range(len(frames))]
    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(dir=path.parent, suffix=".gif", delete=False)
    temporary = Path(output.name)
    try:
        with output:
            frames[0].save(
                output, format="GIF", save_all=True, append_images=frames[1:], duration=duration, **loop_options
            )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Saved checkpoint name, with or without .pt")
    parser.add_argument("--id", required=True, help="candidate_id in the matching final evaluation CSV")
    parser.add_argument(
        "--until-fall",
        action="store_true",
        help=(
            f"Stop when one part has touched the floor for {FLOOR_CONTACT_SECONDS:g} s and forward displacement is "
            f"below {MIN_FORWARD_PROGRESS_M:g} m over the last {PROGRESS_WINDOW_SECONDS:g} s "
            f"(recording capped at {EXTENDED_CLIP_SECONDS:g} s)"
        ),
    )
    parser.add_argument("--max-seconds", type=float, help="Recording time cap, normally 15 s or at most 60 s with --until-fall")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.id):
        parser.error("--id may contain only letters, digits, hyphens and underscores")
    if args.max_seconds is None:
        max_seconds = EXTENDED_CLIP_SECONDS if args.until_fall else CLIP_SECONDS
    elif not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("--max-seconds must be positive and finite")
    else:
        max_seconds = args.max_seconds
    if args.until_fall:
        max_seconds = min(max_seconds, EXTENDED_CLIP_SECONDS)

    try:
        algorithm, seed, environment = parse_model_name(args.model)
        stem = artifact_stem(algorithm, seed, environment)
        device = _device("auto")
        render_options = {"render_mode": "rgb_array", "width": 640, "height": 360}
        if args.until_fall:
            env = make_extended_env(environment, **render_options)
        else:
            env = make_env(environment, **render_options)
        with env:
            candidate = load_saved_candidate(env, device, algorithm, seed, environment, args.id)
            frames, duration, reason = record_frames(
                env, candidate, algorithm, max_seconds=max_seconds, until_fall=args.until_fall,
            )
        suffix = "_until_fall" if args.until_fall else ""
        if args.max_seconds is not None:
            suffix += f"_{max_seconds:g}s"
        path = OUTPUT_DIR / f"{stem}_{args.id}_episode_{FINAL_SEEDS[0]}{suffix}.gif"
        save_gif(frames, path, repeat=not args.until_fall, elapsed_seconds=duration if args.until_fall else None)
    except (csv.Error, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(f"Saved {path} ({len(frames)} frames, {device}).")
    print(f"Stopped after {duration:.3f} s: {reason}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
