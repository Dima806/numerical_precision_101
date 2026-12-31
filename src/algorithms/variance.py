"""Variance three ways, from scratch.

- ``variance_one_pass``: the textbook formula mean(x^2) - mean(x)^2. One pass, and
  numerically unstable: it subtracts two large near-equal numbers, so on data offset
  far from zero it loses all significant digits and can return a NEGATIVE value.
- ``variance_two_pass``: compute the mean first, then the mean squared deviation.
  Two passes, and numerically stable.
- ``variance_welford``: Welford's online algorithm. One pass, stable, and needs only
  running accumulators (no second pass and no stored array).

All compute the population variance by default (ddof=0).
"""

from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[Any]


def variance_one_pass(x: FloatArray, ddof: int = 0) -> float:
    """Naive one-pass variance: mean of squares minus square of the mean.

    This is the formula every textbook prints. It is mathematically correct and
    numerically treacherous: the subtraction cancels, so it can return a negative
    number for a quantity that cannot be negative.
    """
    n = x.size
    dtype = x.dtype
    mean = x.sum(dtype=dtype) / n
    mean_of_squares = np.square(x).sum(dtype=dtype) / n
    population = float(mean_of_squares - mean * mean)
    if ddof:
        return population * n / (n - ddof)
    return population


def variance_two_pass(x: FloatArray, ddof: int = 0) -> float:
    """Stable two-pass variance: subtract the mean first, then sum the squares."""
    n = x.size
    dtype = x.dtype
    mean = x.sum(dtype=dtype) / n
    squared_deviations = np.square(x - mean).sum(dtype=dtype)
    return float(squared_deviations / (n - ddof))


def variance_welford(x: FloatArray, ddof: int = 0) -> float:
    """Welford's online variance: one pass, stable, running accumulators only."""
    mean = 0.0
    m2 = 0.0
    count = 0
    for value in np.asarray(x).ravel():
        count += 1
        current = float(value)
        delta = current - mean
        mean += delta / count
        m2 += delta * (current - mean)
    return m2 / (count - ddof)
