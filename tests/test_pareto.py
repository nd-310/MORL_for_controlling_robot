import numpy as np
import pytest

from helpers.pareto import non_dominated_mask, pareto_front


def test_pareto_front_deduplicates_and_removes_dominated_points():
    points = np.array([[1, 1], [1, 1], [2, 0], [0, 2], [0, 0], [1.5, 1.5]])
    np.testing.assert_array_equal(
        non_dominated_mask(points),
        np.array([False, False, True, True, False, True]),
    )
    np.testing.assert_allclose(pareto_front(points), [[0, 2], [1.5, 1.5], [2, 0]])


def test_pareto_rejects_non_finite_values():
    with pytest.raises(ValueError, match="NaN or infinity"):
        pareto_front([[1.0, np.nan]])
