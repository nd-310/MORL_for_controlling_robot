"""Record a saved Pareto candidate as a MuJoCo GIF."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Sequence

import gymnasium as gym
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
FRAME_MS = 50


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


def record_frames(env: gym.Env, candidate: Candidate, algorithm: str) -> list[Image.Image]:
    simulator = env.unwrapped
    data = simulator.data
    velocity_index = int(simulator.model.joint("rootx").dofadr[0])
    floor_size = simulator.model.geom("floor").size
    visible_extent = floor_size[:2].copy()
    font_path = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    font = ImageFont.truetype(str(font_path), size=16)
    observation, _ = env.reset(seed=FINAL_SEEDS[0])
    frames: list[Image.Image] = []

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
        frames.append(frame)

    capture()
    frame_interval = FRAME_MS / 1000
    step_limit = math.ceil(CLIP_SECONDS / simulator.dt)
    for step in range(1, step_limit + 1):
        action = np.asarray(candidate.act(observation), dtype=np.float32)
        if not np.all(np.isfinite(action)) or not env.action_space.contains(action):
            raise ValueError(f"Candidate {candidate.identifier!r} returned an invalid action")
        observation, _, terminated, truncated, _ = env.step(action)
        episode_ended = terminated or truncated
        if step * simulator.dt + 1e-9 >= len(frames) * frame_interval or episode_ended:
            capture()
        if episode_ended:
            break
    return frames


def save_gif(frames: list[Image.Image], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(dir=path.parent, suffix=".gif", delete=False)
    temporary = Path(output.name)
    try:
        with output:
            frames[0].save(
                output, format="GIF", save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0
            )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Saved checkpoint name, with or without .pt")
    parser.add_argument("--id", required=True, help="candidate_id in the matching final evaluation CSV")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.id):
        parser.error("--id may contain only letters, digits, hyphens and underscores")

    try:
        algorithm, seed, environment = parse_model_name(args.model)
        stem = artifact_stem(algorithm, seed, environment)
        weight = read_final_weight(FINAL_RESULTS_DIR / f"{stem}.csv", args.id, algorithm, seed, environment)
        device = _device("auto")
        checkpoint = load_checkpoint(MODEL_DIR / f"{stem}.pt", device)
        _validate_checkpoint(checkpoint, algorithm, seed, environment)
        seed_everything(seed)
        with make_env(environment, render_mode="rgb_array", width=640, height=360) as env:
            candidate = restore_candidate(checkpoint, env, device, algorithm, args.id, weight)
            frames = record_frames(env, candidate, algorithm)
        path = OUTPUT_DIR / f"{stem}_{args.id}_episode_{FINAL_SEEDS[0]}.gif"
        save_gif(frames, path)
    except (csv.Error, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(f"Saved {path} ({len(frames)} frames, {device}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
