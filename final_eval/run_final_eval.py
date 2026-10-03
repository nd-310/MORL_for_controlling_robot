"""Load final checkpoints and evaluate their saved candidate sets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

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
from helpers.io import artifact_stem, load_checkpoint, write_front_csv
from training.config import (
    ALGORITHMS,
    DEFAULT_SEEDS,
    ENVIRONMENTS,
    FINAL_EPISODES,
    FINAL_RESULTS_DIR,
    FINAL_SEEDS,
    MAX_CANDIDATES,
    MODEL_DIR,
)
from training.policy_adapters import normalise_pgmorl_observation


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _validate_checkpoint(payload: dict[str, Any], algo: str, seed: int, env_id: str) -> None:
    expected = {"algorithm": algo, "training_seed": seed, "env_id": env_id}
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"checkpoint {key} is {payload.get(key)!r}; expected {value!r}")
    timestep = payload.get("timestep")
    if not isinstance(timestep, int) or timestep <= 0:
        raise ValueError("checkpoint has an invalid final timestep")
    entries = payload.get("final_candidates")
    if not isinstance(entries, list) or not entries:
        raise ValueError("checkpoint has no final candidates")
    if len(entries) > MAX_CANDIDATES:
        raise ValueError("checkpoint exceeds the 50-candidate benchmark limit")
    architecture = payload.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError("checkpoint has no architecture metadata")
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("identifier"), str):
            raise ValueError("checkpoint contains an invalid candidate record")
        weight = np.asarray(entry.get("weight"), dtype=np.float64)
        if weight.shape != (2,) or not np.all(np.isfinite(weight)):
            raise ValueError("checkpoint contains an invalid candidate preference")
        state_dict = entry.get("state_dict")
        if algo != "capql" and not isinstance(state_dict, dict):
            raise ValueError("checkpoint candidate has no policy state")
        if isinstance(state_dict, dict):
            for tensor in state_dict.values():
                if torch.is_tensor(tensor) and not bool(torch.isfinite(tensor).all()):
                    raise ValueError("checkpoint contains non-finite policy parameters")
    if algo == "capql":
        state_dict = payload.get("policy_state_dict")
        if not isinstance(state_dict, dict):
            raise ValueError("CAPQL checkpoint has no policy state")
        for tensor in state_dict.values():
            if torch.is_tensor(tensor) and not bool(torch.isfinite(tensor).all()):
                raise ValueError("checkpoint contains non-finite policy parameters")


def _capql_candidates(
    payload: dict[str, Any], env: gym.Env, device: torch.device
) -> list[Candidate]:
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
    result = []
    for entry in payload["final_candidates"]:
        weight = np.asarray(entry["weight"], dtype=np.float32)

        def act(observation, current_weight=weight):
            observation_tensor = torch.as_tensor(observation, dtype=torch.float32, device=device)
            weight_tensor = torch.as_tensor(current_weight, dtype=torch.float32, device=device)
            with torch.no_grad():
                action = policy.get_action(observation_tensor, weight_tensor)
            return action.detach().cpu().numpy()

        result.append(Candidate(entry["identifier"], entry["identifier"], weight, act, policy))
    return result


def _pgmorl_candidates(payload: dict[str, Any], device: torch.device) -> list[Candidate]:
    architecture = payload["architecture"]
    stats = payload.get("preprocessing")
    low = np.asarray(architecture["action_low"], dtype=np.float32)
    high = np.asarray(architecture["action_high"], dtype=np.float32)
    result = []
    for entry in payload["final_candidates"]:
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
        result.append(Candidate(entry["identifier"], entry["identifier"], weight, act, network))
    return result


def _morld_candidates(payload: dict[str, Any], device: torch.device) -> list[Candidate]:
    architecture = payload["architecture"]
    result = []
    for entry in payload["final_candidates"]:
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
        result.append(Candidate(entry["identifier"], entry["identifier"], weight, act, actor))
    return result


def evaluate_one(
    algo: str,
    seed: int,
    env_id: str,
    episodes: int,
    device_name: str,
    overwrite: bool,
) -> Path:
    """Evaluate one checkpoint and atomically write one final front."""

    stem = artifact_stem(algo, seed, env_id)
    checkpoint_path = MODEL_DIR / f"{stem}.pt"
    output_path = FINAL_RESULTS_DIR / f"{stem}.csv"
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output_path}")
    if not 1 <= episodes <= len(FINAL_SEEDS):
        raise ValueError(f"final episodes must be in [1, {len(FINAL_SEEDS)}]")

    device = _device(device_name)
    payload = load_checkpoint(checkpoint_path, device=device)
    _validate_checkpoint(payload, algo, seed, env_id)
    seed_everything(seed)
    env = make_env(env_id, seed=FINAL_SEEDS[0])
    try:
        if algo == "capql":
            candidates = _capql_candidates(payload, env, device)
        elif algo == "pgmorl":
            candidates = _pgmorl_candidates(payload, device)
        elif algo == "morld":
            candidates = _morld_candidates(payload, device)
        else:
            raise ValueError(f"unsupported algorithm: {algo}")
        result = evaluate_candidates(
            env,
            candidates,
            FINAL_SEEDS[:episodes],
            reward_dim=2,
        )
        write_front_csv(
            output_path,
            timestep=payload["timestep"],
            front=result.front,
            overwrite=overwrite,
        )
        return output_path
    finally:
        env.close()


def run(args: argparse.Namespace) -> int:
    algorithms = ALGORITHMS if args.algo == "all" else (args.algo,)
    failures: list[tuple[str, int, str, str]] = []
    for algo in algorithms:
        for seed in args.seeds:
            for env_id in args.env:
                try:
                    path = evaluate_one(
                        algo,
                        seed,
                        env_id,
                        args.episodes,
                        args.device,
                        args.overwrite,
                    )
                    print(f"wrote {path}", flush=True)
                except Exception as error:
                    failures.append((algo, seed, env_id, str(error)))
                    print(f"FAILED {algo}, seed={seed}, env={env_id}: {error}", file=sys.stderr)
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=(*ALGORITHMS, "all"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--env", nargs="+", choices=ENVIRONMENTS, default=ENVIRONMENTS)
    parser.add_argument("--episodes", type=int, default=FINAL_EPISODES)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
