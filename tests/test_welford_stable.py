"""Welford and the two-pass formula recover the exact variance where the naive one fails."""

import numpy as np

from src.algorithms import compare, variance
from src.exact import truth


def _offset_data() -> np.ndarray:
    rng = np.random.default_rng(12345)
    return (rng.standard_normal(10_000) + 1e9).astype(np.float64)


def test_stable_algorithms_match_exact_where_naive_does_not() -> None:
    data = _offset_data()
    exact = float(truth.exact_variance(data))
    naive = variance.variance_one_pass(data)
    welford = variance.variance_welford(data)
    two_pass = variance.variance_two_pass(data)

    assert compare.almost_equal(welford, exact, rtol=1e-6, atol=1e-9)
    assert compare.almost_equal(two_pass, exact, rtol=1e-9, atol=1e-12)
    assert not compare.almost_equal(naive, exact, rtol=1e-6, atol=1e-9)
