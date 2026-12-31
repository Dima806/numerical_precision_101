"""The exact-answer oracle.

Every floating-point result in this project is measured against a known-correct
value computed here with Python's arbitrary-precision rationals (fractions.Fraction).
Each float64 or float32 value is itself an exact rational, so the exact sum, mean
and variance of an array are computed with no rounding error at all. That exact
value is the ground truth the naive and stable algorithms are scored against.
"""

from fractions import Fraction
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[Any]


def _as_fractions(x: FloatArray) -> list[Fraction]:
    """Convert every array element to the exact rational that the float represents."""
    return [Fraction(float(value)) for value in np.asarray(x).ravel()]


def exact_sum(x: FloatArray) -> Fraction:
    """Exact sum of the array, carrying no rounding error."""
    total = Fraction(0)
    for value in _as_fractions(x):
        total += value
    return total


def exact_mean(x: FloatArray) -> Fraction:
    """Exact arithmetic mean of the array."""
    values = _as_fractions(x)
    total = Fraction(0)
    for value in values:
        total += value
    return total / len(values)


def exact_variance(x: FloatArray, ddof: int = 0) -> Fraction:
    """Exact variance of the array (population variance when ddof is 0)."""
    values = _as_fractions(x)
    n = len(values)
    running = Fraction(0)
    for value in values:
        running += value
    mean = running / n
    squared = Fraction(0)
    for value in values:
        squared += (value - mean) ** 2
    return squared / (n - ddof)
