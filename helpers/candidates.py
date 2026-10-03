"""Candidate representation and deterministic candidate limiting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class Candidate:
    """A policy/preference pair that can act in an evaluation environment."""

    identifier: str
    fingerprint: str
    weight: np.ndarray
    act: Callable[[np.ndarray], np.ndarray]
    payload: Any = field(default=None, compare=False, repr=False)



def select_candidates(candidates: Sequence[Candidate], limit: int = 50) -> list[Candidate]:
    """Deduplicate, sort and evenly subsample candidates without rollouts."""

    if limit <= 0:
        raise ValueError("candidate limit must be positive")

    unique: dict[str, Candidate] = {}
    for candidate in candidates:
        unique.setdefault(candidate.fingerprint, candidate)

    ordered = sorted(
        unique.values(),
        key=lambda candidate: (
            float(candidate.weight[0]) if len(candidate.weight) else 0.0,
            candidate.identifier,
        ),
    )
    if len(ordered) <= limit:
        return ordered

    indices = np.linspace(0, len(ordered) - 1, num=limit, dtype=int)
    return [ordered[index] for index in indices]
