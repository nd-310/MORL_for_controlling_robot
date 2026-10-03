"""Algorithm-specific candidate extraction and deterministic actions."""

from __future__ import annotations

from typing import Any, Iterable

import gymnasium as gym
import numpy as np
import torch

from helpers.candidates import Candidate, select_candidates
from helpers.io import state_dict_fingerprint


def _parameter_device(module: torch.nn.Module) -> torch.device:
    return next(module.parameters()).device


def _capql_weights(count: int) -> list[np.ndarray]:
    values = np.linspace(0.0, 1.0, num=count, dtype=np.float32)
    return [np.array([value, 1.0 - value], dtype=np.float32) for value in values]


def capql_candidates(agent: Any, limit: int) -> list[Candidate]:
    """Create preference-conditioned CAPQL candidates."""

    policy_digest = state_dict_fingerprint(agent.policy.state_dict())
    candidates: list[Candidate] = []
    for index, weight in enumerate(_capql_weights(limit)):
        identifier = f"capql_weight_{index:03d}"

        def act(observation, current_weight=weight):
            return agent.eval(np.asarray(observation, dtype=np.float32), current_weight)

        candidates.append(
            Candidate(
                identifier=identifier,
                fingerprint=f"{policy_digest}:{weight.tolist()}",
                weight=weight,
                act=act,
                payload=agent.policy,
            )
        )
    return candidates


def pgmorl_observation_stats(agent: Any) -> dict[str, np.ndarray | float] | None:
    """Combine PGMORL workers' observation-normalisation statistics."""

    if not hasattr(agent.env, "envs") or not agent.env.envs:
        return None
    normalizers = []
    for worker in agent.env.envs:
        wrapper = worker
        while True:
            if isinstance(wrapper, gym.wrappers.NormalizeObservation):
                normalizers.append(wrapper)
                break
            if not hasattr(wrapper, "env"):
                break
            wrapper = wrapper.env
    if not normalizers:
        return None

    counts = np.asarray([normalizer.obs_rms.count for normalizer in normalizers], dtype=np.float64)
    means = np.stack([np.asarray(normalizer.obs_rms.mean) for normalizer in normalizers])
    variances = np.stack([np.asarray(normalizer.obs_rms.var) for normalizer in normalizers])
    total_count = float(np.sum(counts))
    mean = np.sum(means * counts[:, None], axis=0) / total_count
    second_moment = np.sum((variances + means**2) * counts[:, None], axis=0) / total_count
    variance = np.maximum(second_moment - mean**2, 0.0)
    return {
        "mean": mean.astype(np.float64),
        "var": variance.astype(np.float64),
        "epsilon": float(normalizers[0].epsilon),
        "count": total_count,
    }


def normalise_pgmorl_observation(
    observation: np.ndarray,
    stats: dict[str, np.ndarray | float] | None,
) -> np.ndarray:
    """Apply the same observation transformation used by PGMORL workers."""

    result = np.asarray(observation, dtype=np.float32)
    if stats is not None:
        result = (result - np.asarray(stats["mean"])) / np.sqrt(
            np.asarray(stats["var"]) + float(stats["epsilon"])
        )
    return np.clip(result, -10.0, 10.0).astype(np.float32)


def _pgmorl_policy_candidates(agent: Any) -> Iterable[tuple[str, Any]]:
    for index, policy in enumerate(agent.agents):
        yield f"active_{index:03d}", policy
    for index, policy in enumerate(agent.population.individuals):
        yield f"population_{index:03d}", policy
    for index, policy in enumerate(agent.archive.individuals):
        yield f"archive_{index:03d}", policy


def pgmorl_candidates(agent: Any, limit: int) -> list[Candidate]:
    """Extract deterministic PPO policies from active workers and archives."""

    stats = pgmorl_observation_stats(agent)
    low = np.asarray(agent.action_space.low, dtype=np.float32)
    high = np.asarray(agent.action_space.high, dtype=np.float32)
    candidates: list[Candidate] = []

    for identifier, policy in _pgmorl_policy_candidates(agent):
        network = policy.networks
        weight = np.asarray(policy.np_weights, dtype=np.float32).copy()
        fingerprint = state_dict_fingerprint(network.state_dict())

        def act(observation, current_network=network, current_stats=stats):
            transformed = normalise_pgmorl_observation(observation, current_stats)
            tensor = torch.as_tensor(transformed, dtype=torch.float32, device=_parameter_device(current_network))
            with torch.no_grad():
                action = current_network.actor_mean(tensor.unsqueeze(0))[0]
            return np.clip(action.detach().cpu().numpy(), low, high)

        candidates.append(
            Candidate(identifier, fingerprint, weight, act, payload=network)
        )
    return select_candidates(candidates, limit=limit)


def _morld_policy_candidates(agent: Any) -> Iterable[tuple[str, Any]]:
    for index, policy in enumerate(agent.population):
        yield f"population_{index:03d}", policy
    for index, policy in enumerate(agent.archive.individuals):
        yield f"archive_{index:03d}", policy


def morld_candidates(agent: Any, limit: int) -> list[Candidate]:
    """Extract deterministic SAC actors from the current population and archive."""

    candidates: list[Candidate] = []
    for identifier, policy in _morld_policy_candidates(agent):
        actor = policy.wrapped.actor
        weight = np.asarray(policy.weights, dtype=np.float32).copy()
        fingerprint = state_dict_fingerprint(actor.state_dict())

        def act(observation, current_actor=actor):
            tensor = torch.as_tensor(
                observation,
                dtype=torch.float32,
                device=_parameter_device(current_actor),
            ).unsqueeze(0)
            with torch.no_grad():
                _, _, mean_action = current_actor.get_action(tensor)
            return mean_action[0].detach().cpu().numpy()

        candidates.append(
            Candidate(identifier, fingerprint, weight, act, payload=actor)
        )
    return select_candidates(candidates, limit=limit)
