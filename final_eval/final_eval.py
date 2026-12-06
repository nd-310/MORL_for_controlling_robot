"""Final rollout evaluation for saved CAPQL, PGMORL and MORL/D models."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import numpy as np
import torch
from morl_baselines.multi_policy.capql.capql import Policy as CAPQLPolicy
from morl_baselines.single_policy.ser.mo_ppo import MOPPONet
from morl_baselines.single_policy.ser.mosac_continuous_action import MOSACActor

from helpers.candidates import Candidate
from helpers.environment import make_env, seed_everything
from helpers.evaluation import evaluate_candidates
from helpers.io import artifact_stem, load_checkpoint
from helpers.metrics import uniform_weights
from helpers.pareto import non_dominated_mask
from final_eval.schema import FINAL_CSV_COLUMNS
from training.config import (
    ALGORITHMS,
    ENVIRONMENTS,
    FINAL_EPISODES,
    FINAL_MODEL_SEEDS,
    FINAL_RESULTS_DIR,
    FINAL_SEEDS,
    FINAL_WEIGHT_COUNT,
    MAX_CANDIDATES,
    MODEL_DIR,
)
from training.policy_adapters import normalise_pgmorl_observation


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; use --device cpu or auto")
    return device


def _validate_checkpoint(payload: dict[str, Any], algo: str, seed: int, env_id: str) -> None:
    expected = {"algorithm": algo, "training_seed": seed, "env_id": env_id}
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"checkpoint {key} is {payload.get(key)!r}; expected {value!r}")
    if not isinstance(payload.get("architecture"), dict):
        raise ValueError("checkpoint has no architecture metadata")
    if not isinstance(payload.get("timestep"), int) or payload["timestep"] <= 0:
        raise ValueError("checkpoint has an invalid final timestep")

    entries = payload.get("final_candidates")
    if not isinstance(entries, list) or not entries:
        raise ValueError("checkpoint has no final candidates")
    if len(entries) > MAX_CANDIDATES:
        raise ValueError(f"checkpoint exceeds the {MAX_CANDIDATES}-candidate limit")
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("identifier"), str):
            raise ValueError("checkpoint contains an invalid candidate record")
        weight = np.asarray(entry.get("weight"), dtype=np.float64)
        if weight.shape != (2,) or not np.all(np.isfinite(weight)):
            raise ValueError("checkpoint contains an invalid candidate preference")
        if algo != "capql" and not isinstance(entry.get("state_dict"), dict):
            raise ValueError("checkpoint candidate has no policy state")

    state_dicts = (
        [payload.get("policy_state_dict")]
        if algo == "capql"
        else [entry["state_dict"] for entry in entries]
    )
    for state_dict in state_dicts:
        if not isinstance(state_dict, dict):
            raise ValueError("checkpoint has no policy state")
        for tensor in state_dict.values():
            if torch.is_tensor(tensor) and not bool(torch.isfinite(tensor).all()):
                raise ValueError("checkpoint contains non-finite policy parameters")


def _capql_candidates(
    payload: dict[str, Any], env: gym.Env, device: torch.device, count: int
) -> list[Candidate]:
    named_weights = [
        (f"capql_weight_{index:03d}", weight)
        for index, weight in enumerate(uniform_weights(count))
    ]
    return capql_candidates_for_weights(payload, env, device, named_weights)


def capql_candidates_for_weights(
    payload: dict[str, Any],
    env: gym.Env,
    device: torch.device,
    named_weights: Sequence[tuple[str, np.ndarray]],
) -> list[Candidate]:
    """Restore a CAPQL policy and bind candidates to their exact preference vectors."""
    architecture = payload["architecture"]
    policy = CAPQLPolicy(
        architecture["observation_dim"],
        architecture["reward_dim"],
        architecture["action_dim"],
        env.action_space,
        net_arch=architecture["net_arch"],
    ).to(device)
    policy.load_state_dict(payload["policy_state_dict"])
    policy.eval()

    candidates = []
    for identifier, weight_value in named_weights:
        weight = weight_value.astype(np.float32)

        def act(observation, current_weight=weight):
            observation_tensor = torch.as_tensor(observation, dtype=torch.float32, device=device)
            weight_tensor = torch.as_tensor(current_weight, dtype=torch.float32, device=device)
            with torch.no_grad():
                action = policy.get_action(observation_tensor, weight_tensor)
            return action.detach().cpu().numpy()

        candidates.append(Candidate(identifier, identifier, weight, act, policy))
    return candidates


def _evenly_limit_entries(entries: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if len(entries) <= limit:
        return list(entries)
    indices = np.linspace(0, len(entries) - 1, num=limit, dtype=int)
    return [entries[index] for index in indices]


def _pgmorl_candidates(
    payload: dict[str, Any], device: torch.device, limit: int
) -> list[Candidate]:
    architecture = payload["architecture"]
    stats = payload.get("preprocessing")
    low = np.asarray(architecture["action_low"], dtype=np.float32)
    high = np.asarray(architecture["action_high"], dtype=np.float32)
    candidates = []
    for entry in _evenly_limit_entries(payload["final_candidates"], limit):
        network = MOPPONet(
            tuple(architecture["observation_shape"]),
            tuple(architecture["action_shape"]),
            architecture["reward_dim"],
            architecture["net_arch"],
        ).to(device)
        network.load_state_dict(entry["state_dict"])
        network.eval()

        def act(observation, current_network=network):
            transformed = normalise_pgmorl_observation(observation, stats)
            tensor = torch.as_tensor(transformed, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                action = current_network.actor_mean(tensor)[0]
            return np.clip(action.detach().cpu().numpy(), low, high)

        weight = np.asarray(entry["weight"], dtype=np.float32)
        candidates.append(Candidate(entry["identifier"], entry["identifier"], weight, act, network))
    return candidates


def _morld_candidates(
    payload: dict[str, Any], device: torch.device, limit: int
) -> list[Candidate]:
    architecture = payload["architecture"]
    candidates = []
    for entry in _evenly_limit_entries(payload["final_candidates"], limit):
        actor = MOSACActor(
            tuple(architecture["observation_shape"]),
            tuple(architecture["action_shape"]),
            architecture["reward_dim"],
            architecture["action_low"],
            architecture["action_high"],
            architecture["net_arch"],
        ).to(device)
        actor.load_state_dict(entry["state_dict"])
        actor.eval()

        def act(observation, current_actor=actor):
            tensor = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                _, _, mean_action = current_actor.get_action(tensor)
            return mean_action[0].detach().cpu().numpy()

        weight = np.asarray(entry["weight"], dtype=np.float32)
        candidates.append(Candidate(entry["identifier"], entry["identifier"], weight, act, actor))
    return candidates


def _write_final_csv(path: Path, rows: Sequence[dict[str, str]], overwrite: bool) -> None:
    if not rows:
        raise ValueError("cannot write an empty final Pareto front")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FINAL_CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def evaluate_one(
    algo: str,
    seed: int,
    env_id: str,
    episodes: int = FINAL_EPISODES,
    device_name: str = "auto",
    candidate_limit: int = FINAL_WEIGHT_COUNT,
    output_dir: Path = FINAL_RESULTS_DIR,
    overwrite: bool = False,
) -> Path:
    """Evaluate one checkpoint and atomically write its non-dominated solutions."""

    if not 1 <= episodes <= len(FINAL_SEEDS):
        raise ValueError(f"episodes must be in [1, {len(FINAL_SEEDS)}]")
    if not 2 <= candidate_limit <= MAX_CANDIDATES:
        raise ValueError(f"candidate limit must be in [2, {MAX_CANDIDATES}]")

    stem = artifact_stem(algo, seed, env_id)
    checkpoint_path = MODEL_DIR / f"{stem}.pt"
    output_path = Path(output_dir) / f"{stem}.csv"
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output_path}")

    device = _device(device_name)
    payload = load_checkpoint(checkpoint_path, device=device)
    _validate_checkpoint(payload, algo, seed, env_id)
    seed_everything(seed)
    env = make_env(env_id, seed=FINAL_SEEDS[0])
    try:
        if algo == "capql":
            candidates = _capql_candidates(payload, env, device, candidate_limit)
        elif algo == "pgmorl":
            candidates = _pgmorl_candidates(payload, device, candidate_limit)
        elif algo == "morld":
            candidates = _morld_candidates(payload, device, candidate_limit)
        else:
            raise ValueError(f"unsupported algorithm: {algo}")

        result = evaluate_candidates(env, candidates, FINAL_SEEDS[:episodes], reward_dim=2)
        mask = non_dominated_mask(result.mean_returns)
        selected = [
            (candidate, point)
            for candidate, point, keep in zip(candidates, result.mean_returns, mask)
            if keep
        ]
        selected.sort(key=lambda item: (float(item[1][0]), float(item[1][1])))
        rows = [
            {
                "algorithm": algo,
                "training_seed": str(seed),
                "environment": env_id,
                "candidate_id": candidate.identifier,
                "weight_1": repr(float(candidate.weight[0])),
                "weight_2": repr(float(candidate.weight[1])),
                "objective_1": repr(float(point[0])),
                "objective_2": repr(float(point[1])),
                "evaluation_episodes": str(episodes),
            }
            for candidate, point in selected
        ]
        _write_final_csv(output_path, rows, overwrite=overwrite)
        print(
            f"[OK] {algo}, seed={seed}, env={env_id}: "
            f"{len(candidates)} candidates -> {len(rows)} non-dominated solutions, "
            f"{result.environment_steps} environment steps -> {output_path}",
            flush=True,
        )
        return output_path
    finally:
        env.close()


def selected_targets(args: argparse.Namespace) -> list[tuple[str, int, str]]:
    algorithms = ALGORITHMS if args.algo in (None, "all") else (args.algo,)
    seeds = FINAL_MODEL_SEEDS if args.seed is None else tuple(args.seed)
    environments = ENVIRONMENTS if args.env is None else tuple(args.env)
    return [
        (algorithm, seed, environment)
        for algorithm in algorithms
        for seed in seeds
        for environment in environments
    ]


def run(args: argparse.Namespace) -> int:
    failures = []
    targets = selected_targets(args)
    for index, (algo, seed, env_id) in enumerate(targets, start=1):
        print(f"[{index}/{len(targets)}] {algo}, seed={seed}, env={env_id}", flush=True)
        try:
            evaluate_one(
                algo=algo,
                seed=seed,
                env_id=env_id,
                episodes=args.episodes,
                device_name=args.device,
                candidate_limit=args.candidate_limit,
                output_dir=args.output_dir,
                overwrite=args.overwrite,
            )
        except Exception as error:
            failures.append((algo, seed, env_id, str(error)))
            print(f"[FAILED] {algo}, seed={seed}, env={env_id}: {error}", file=sys.stderr)

    if failures:
        print(f"{len(failures)} of {len(targets)} evaluations failed.", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=(*ALGORITHMS, "all"))
    parser.add_argument("--seed", type=int, nargs="+", choices=FINAL_MODEL_SEEDS)
    parser.add_argument("--env", nargs="+", choices=ENVIRONMENTS)
    parser.add_argument("--episodes", type=int, default=FINAL_EPISODES)
    parser.add_argument("--candidate-limit", type=int, default=FINAL_WEIGHT_COUNT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=FINAL_RESULTS_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
