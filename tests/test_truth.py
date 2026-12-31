"""The exact-answer oracle must be correct: that is what everything else is scored against."""

from fractions import Fraction

import numpy as np

from src.exact import truth


def test_exact_sum_mean_and_population_variance() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert truth.exact_sum(x) == Fraction(10)
    assert truth.exact_mean(x) == Fraction(5, 2)
    # Squared deviations 2.25 + 0.25 + 0.25 + 2.25 = 5, over n = 4.
    assert truth.exact_variance(x) == Fraction(5, 4)


def test_exact_sample_variance_uses_ddof() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert truth.exact_variance(x, ddof=1) == Fraction(5, 3)


def test_oracle_returns_exact_rationals() -> None:
    x = np.array([0.1, 0.2, 0.3])
    total = truth.exact_sum(x)
    assert isinstance(total, Fraction)
    # The stored floats are not the decimals 0.1, 0.2, 0.3, so the exact sum is not 0.6.
    assert total != Fraction(6, 10)
