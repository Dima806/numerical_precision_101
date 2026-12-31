"""Tolerance comparison succeeds where ``==`` fails on mathematically-equal values."""

import numpy as np

from src.algorithms import compare


def test_raw_equality_is_fooled_but_tolerance_is_not() -> None:
    left = 0.1 + 0.2
    right = 0.3
    assert compare.exact_equal(left, right) is False
    assert compare.almost_equal(left, right) is True


def test_arrays_close_accepts_equal_by_math_values() -> None:
    computed = np.array([0.1 + 0.2, 1.0 + 2.0])
    expected = np.array([0.3, 3.0])
    assert compare.arrays_close(computed, expected)
    assert not np.array_equal(computed, expected)  # raw equality fails on the first element
