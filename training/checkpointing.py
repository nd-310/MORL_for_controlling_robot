"""Algorithm-aware inference checkpoint construction."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from helpers.candidates import Candidate
from helpers.io import cpu_state_dict
from training.policy_adapters import pgmorl_observation_stats


def _serialise_policy_entries(
    entries: Iterable[tuple[str, Any, np.ndarray]],
    network_getter,
) -> list[dict[str, Any]]:
    return [
        {
            "identifier": identifier,
            "weight": np.asarray(weight, dtype=np.float32),
            "state_dict": cpu_state_dict(network_getter(policy).state_dict()),
        }
        for identifier, policy, weight in entries
    ]


def capql_checkpoint(agent: Any, candidates: list[Candidate], **metadata: Any) -> dict[str, Any]:
    """Build a portable CAPQL inference checkpoint."""

    return {
        "format_version": 1,
        "algorithm": "capql",
        **metadata,
        "architecture": {
            "observation_dim": int(agent.observation_dim),
            "reward_dim": int(agent.reward_dim),
            "action_dim": int(agent.action_dim),
            "net_arch": list(agent.net_arch),
            "action_low": np.asarray(agent.action_space.low, dtype=np.float32),
            "action_high": np.asarray(agent.action_space.high, dtype=np.float32),
        },
        "policy_state_dict": cpu_state_dict(agent.policy.state_dict()),
        "population": [],
        "archive": [],
        "final_candidates": [
            {"identifier": item.identifier, "weight": np.asarray(item.weight, dtype=np.float32)}
            for item in candidates
        ],
        "preprocessing": None,
    }


def pgmorl_checkpoint(agent: Any, candidates: list[Candidate], **metadata: Any) -> dict[str, Any]:
    """Build a portable PGMORL multi-policy inference checkpoint."""

    population = _serialise_policy_entries(
        (
            (f"population_{index:03d}", policy, policy.np_weights)
            for index, policy in enumerate(agent.population.individuals)
        ),
        lambda policy: policy.networks,
    )
    archive = _serialise_policy_entries(
        (
            (f"archive_{index:03d}", policy, policy.np_weights)
            for index, policy in enumerate(agent.archive.individuals)
        ),
        lambda policy: policy.networks,
    )
    final_candidates = [
        {
            "identifier": item.identifier,
            "weight": np.asarray(item.weight, dtype=np.float32),
            "state_dict": cpu_state_dict(item.payload.state_dict()),
        }
        for item in candidates
    ]
    return {
        "format_version": 1,
        "algorithm": "pgmorl",
        **metadata,
        "architecture": {
            "observation_shape": tuple(agent.observation_shape),
            "action_shape": tuple(agent.action_space.shape),
            "reward_dim": int(agent.reward_dim),
            "net_arch": list(agent.net_arch),
            "action_low": np.asarray(agent.action_space.low, dtype=np.float32),
            "action_high": np.asarray(agent.action_space.high, dtype=np.float32),
        },
        "population": population,
        "archive": archive,
        "final_candidates": final_candidates,
        "preprocessing": pgmorl_observation_stats(agent),
    }


def morld_checkpoint(agent: Any, candidates: list[Candidate], **metadata: Any) -> dict[str, Any]:
    """Build a portable MORL/D multi-policy inference checkpoint."""

    population = _serialise_policy_entries(
        (
            (f"population_{index:03d}", policy, policy.weights)
            for index, policy in enumerate(agent.population)
        ),
        lambda policy: policy.wrapped.actor,
    )
    archive = _serialise_policy_entries(
        (
            (f"archive_{index:03d}", policy, policy.weights)
            for index, policy in enumerate(agent.archive.individuals)
        ),
        lambda policy: policy.wrapped.actor,
    )
    wrapped = agent.population[0].wrapped
    final_candidates = [
        {
            "identifier": item.identifier,
            "weight": np.asarray(item.weight, dtype=np.float32),
            "state_dict": cpu_state_dict(item.payload.state_dict()),
        }
        for item in candidates
    ]
    return {
        "format_version": 1,
        "algorithm": "morld",
        **metadata,
        "architecture": {
            "observation_shape": tuple(agent.observation_shape),
            "action_shape": tuple(agent.action_space.shape),
            "reward_dim": int(agent.reward_dim),
            "net_arch": list(wrapped.net_arch),
            "action_low": np.asarray(agent.action_space.low, dtype=np.float32),
            "action_high": np.asarray(agent.action_space.high, dtype=np.float32),
        },
        "population": population,
        "archive": archive,
        "final_candidates": final_candidates,
        "preprocessing": None,
    }
