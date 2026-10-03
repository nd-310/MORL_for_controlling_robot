"""Pareto dominance utilities for maximisation problems."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def non_dominated_mask(points: npt.ArrayLike) -> np.ndarray:
    """Return a mask selecting unique, non-dominated points.

    Every objective is maximised. Exact duplicate rows are reduced to their
    first occurrence before dominance is evaluated.
    """

    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("points must be a two-dimensional array")
    if len(values) == 0:
        return np.zeros(0, dtype=bool)
    if not np.all(np.isfinite(values)):
        raise ValueError("points contain NaN or infinity")

    mask = np.zeros(len(values), dtype=bool)
    _, first_indices = np.unique(values, axis=0, return_index=True)
    first_indices = np.sort(first_indices)

    for index in first_indices:
        point = values[index]
        dominated = np.any(
            np.all(values[first_indices] >= point, axis=1)
            & np.any(values[first_indices] > point, axis=1)
        )
        if not dominated:
            mask[index] = True
    return mask


def pareto_front(points: npt.ArrayLike) -> np.ndarray:
    """Return the unique Pareto front sorted by the first objective."""

    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("points must be a two-dimensional array")
    front = values[non_dominated_mask(values)]
    if len(front) == 0:
        return front
    order = np.lexsort(tuple(front[:, column] for column in reversed(range(front.shape[1]))))
    return front[order]

