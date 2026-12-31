"""Summation three ways, from scratch.

- ``sum_naive``: left-to-right accumulation in the array's own dtype. Rounding error
  grows with the element count, and it is far worse in float32.
- ``sum_pairwise``: divide-and-conquer. Error grows like log(n) instead of n.
- ``sum_kahan``: compensated (Kahan) summation. Carries a running correction term
  that recovers the low-order bits the naive sum throws away.

Each returns a Python float; measure them against ``src.exact.truth.exact_sum``.
"""

from typing import Any

import numpy.typing as npt

FloatArray = npt.NDArray[Any]


def sum_naive(x: FloatArray) -> float:
    """Naive left-to-right accumulation, in the array's own dtype."""
    total = x.dtype.type(0.0)
    for value in x:
        total = total + value
    return float(total)


def _pairwise_reduce(x: FloatArray, block: int) -> Any:
    """Recursively sum halves; sum small blocks directly."""
    n = x.size
    if n <= block:
        total = x.dtype.type(0.0)
        for value in x:
            total = total + value
        return total
    mid = n // 2
    return _pairwise_reduce(x[:mid], block) + _pairwise_reduce(x[mid:], block)


def sum_pairwise(x: FloatArray, block: int = 128) -> float:
    """Pairwise (divide-and-conquer) summation. Error grows like log(n)."""
    return float(_pairwise_reduce(x, block))


def sum_kahan(x: FloatArray) -> float:
    """Compensated (Kahan) summation: a running correction term recovers lost bits."""
    total = x.dtype.type(0.0)
    compensation = x.dtype.type(0.0)
    for value in x:
        adjusted = value - compensation
        tentative = total + adjusted
        compensation = (tentative - total) - adjusted
        total = tentative
    return float(total)
