"""Where the numerical instabilities actually bite in machine-learning code.

Three everyday operations, each shown failing with the naive code and working with
the stable code:

1. Softmax over large logits overflows to inf until you subtract the max.
2. Log-loss on a confident wrong prediction returns inf until you work in log space.
3. Feature standardization divides by a spread the one-pass variance computed wrong,
   so the "standardized" features are garbage (or NaN) with the naive estimator.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

from src.algorithms import logspace, variance

FloatArray = npt.NDArray[Any]


def softmax_overflow_naive(logits: FloatArray) -> FloatArray:
    """The softmax a from-scratch model writes first. Overflows to inf, then NaN."""
    return logspace.softmax_naive(logits)


def softmax_overflow_fixed(logits: FloatArray) -> FloatArray:
    """The same softmax with the one-line max-subtraction fix."""
    return logspace.softmax_stable(logits)


def log_loss_confident_wrong_naive(logits: FloatArray, label: int) -> float:
    """Log-loss on a confident wrong prediction: the naive form returns inf."""
    return logspace.log_loss_naive(logits, label)


def log_loss_confident_wrong_fixed(logits: FloatArray, label: int) -> float:
    """The same log-loss worked in log space: a large but finite number."""
    return logspace.log_loss_stable(logits, label)


def standardize_naive(x: FloatArray) -> FloatArray:
    """Standardize with a spread from the naive one-pass variance.

    On data offset far from zero the one-pass variance is wrong (even negative), so
    the division is by a corrupted or NaN spread and the output is meaningless.
    """
    array = np.asarray(x, dtype=np.float64)
    mean = array.sum() / array.size
    spread = variance.variance_one_pass(array)
    std = np.sqrt(spread) if spread > 0.0 else float("nan")
    return (array - mean) / std


def standardize_stable(x: FloatArray) -> FloatArray:
    """Standardize with a spread from Welford's stable variance."""
    array = np.asarray(x, dtype=np.float64)
    mean = array.sum() / array.size
    spread = variance.variance_welford(array)
    return (array - mean) / np.sqrt(spread)
