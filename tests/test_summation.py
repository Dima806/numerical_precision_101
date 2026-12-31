"""Compensated and pairwise summation beat the naive sum, measured against the exact total."""

import numpy as np

from src.algorithms import summation
from src.exact import truth


def _rel_error(approx: float, exact: float) -> float:
    return abs(approx - exact) / abs(exact)


def test_stable_sums_beat_naive_in_float32() -> None:
    data = np.full(1_000_000, 0.1, dtype=np.float32)
    exact = float(truth.exact_sum(data))
    naive_error = _rel_error(summation.sum_naive(data), exact)
    kahan_error = _rel_error(summation.sum_kahan(data), exact)
    pairwise_error = _rel_error(summation.sum_pairwise(data), exact)

    assert kahan_error < naive_error
    assert pairwise_error < naive_error
    assert kahan_error < 1e-5


def test_compensated_sum_is_near_exact_in_float64() -> None:
    data = np.full(1_000_000, 0.1, dtype=np.float64)
    exact = float(truth.exact_sum(data))
    naive_error = _rel_error(summation.sum_naive(data), exact)
    kahan_error = _rel_error(summation.sum_kahan(data), exact)

    assert kahan_error <= naive_error
    assert kahan_error < 1e-12
