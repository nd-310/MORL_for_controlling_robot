"""Performance indicators for two-objective maximisation fronts."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def _front_array(front: npt.ArrayLike) -> np.ndarray:
    values = np.asarray(front, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) == 0:
        raise ValueError("front must have shape (n, 2) with at least one point")
    if not np.all(np.isfinite(values)):
        raise ValueError("front contains NaN or infinity")
    return values


def uniform_weights(count: int = 50) -> np.ndarray:
    """Return evenly spaced weights on the two-objective unit simplex."""

    if count < 2:
        raise ValueError("weight count must be at least two")
    first = np.linspace(0.0, 1.0, num=count, dtype=np.float64)
    return np.column_stack((first, 1.0 - first))


def hypervolume_2d(front: npt.ArrayLike, reference_point: npt.ArrayLike) -> float:
    """Compute exact dominated hypervolume for a maximisation front in 2-D."""

    values = _front_array(front)
    reference = np.asarray(reference_point, dtype=np.float64)
    if reference.shape != (2,) or not np.all(np.isfinite(reference)):
        raise ValueError("reference point must contain two finite values")
    if np.any(values < reference):
        raise ValueError("reference point must be weakly dominated by every front point")

    ordered = values[np.argsort(values[:, 0])]
    heights = np.maximum.accumulate(ordered[::-1, 1])[::-1]
    previous_x = float(reference[0])
    area = 0.0
    for (x_value, _), height in zip(ordered, heights):
        x = float(x_value)
        if x > previous_x:
            area += (x - previous_x) * max(0.0, float(height) - reference[1])
            previous_x = x
    return float(area)


def sparsity(front: npt.ArrayLike) -> float:
    """Compute the PGMORL sparsity indicator (lower is more even)."""

    values = _front_array(front)
    if len(values) < 2:
        return 0.0
    total = 0.0
    for objective in range(values.shape[1]):
        differences = np.diff(np.sort(values[:, objective]))
        total += float(np.sum(np.square(differences)))
    return total / (len(values) - 1)


def expected_utility(front: npt.ArrayLike, weights: npt.ArrayLike) -> float:
    """Return mean best linear utility over a fixed set of preferences."""

    values = _front_array(front)
    preferences = np.asarray(weights, dtype=np.float64)
    if preferences.ndim != 2 or preferences.shape[1] != 2 or len(preferences) == 0:
        raise ValueError("weights must have shape (n, 2)")
    if not np.all(np.isfinite(preferences)):
        raise ValueError("weights contain NaN or infinity")
    if np.any(preferences < 0.0) or not np.allclose(preferences.sum(axis=1), 1.0):
        raise ValueError("weights must be non-negative and sum to one")
    utilities = preferences @ values.T
    return float(np.mean(np.max(utilities, axis=1)))
