"""Log-space arithmetic: the fix for products that underflow and exponentials that overflow.

- ``logsumexp``: compute log(sum(exp(a))) by subtracting the max first, so the
  exponentials never overflow.
- ``softmax_naive`` vs ``softmax_stable``: the naive form exponentiates the raw
  logits and overflows to inf on large values; the stable form subtracts the max.
- ``log_loss_naive`` vs ``log_loss_stable``: the naive form takes the log of a
  probability that has underflowed to 0 and returns inf; the stable form works in
  log space and stays finite.
- ``log_prob_product_*`` and ``log1p_*``: the product-underflow and near-one
  cancellation patterns and their fixes.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[Any]


def logsumexp(values: FloatArray) -> float:
    """Stable log(sum(exp(values))): subtract the max so exp never overflows."""
    array = np.asarray(values, dtype=np.float64)
    amax = float(np.max(array))
    if not np.isfinite(amax):
        return amax
    shifted = array - amax
    return amax + float(np.log(np.sum(np.exp(shifted))))


def softmax_naive(logits: FloatArray) -> FloatArray:
    """Naive softmax: exponentiate the raw logits. Overflows to inf on large values."""
    exponentials = np.exp(np.asarray(logits, dtype=np.float64))
    return exponentials / exponentials.sum()


def softmax_stable(logits: FloatArray) -> FloatArray:
    """Stable softmax: subtract the max logit before exponentiating."""
    array = np.asarray(logits, dtype=np.float64)
    exponentials = np.exp(array - np.max(array))
    return exponentials / exponentials.sum()


def log_loss_naive(logits: FloatArray, label: int) -> float:
    """Naive cross-entropy: -log of the naive-softmax probability. Returns inf on underflow."""
    probabilities = softmax_naive(logits)
    return float(-np.log(probabilities[label]))


def log_loss_stable(logits: FloatArray, label: int) -> float:
    """Stable cross-entropy worked entirely in log space: logsumexp minus the true logit."""
    array = np.asarray(logits, dtype=np.float64)
    return logsumexp(array) - float(array[label])


def log_prob_product_naive(probabilities: FloatArray) -> float:
    """Naive log-probability: multiply, then take the log. Underflows to -inf."""
    product = np.prod(np.asarray(probabilities, dtype=np.float64))
    return float(np.log(product))


def log_prob_product_stable(probabilities: FloatArray) -> float:
    """Stable log-probability: sum the logs instead of logging the product."""
    array = np.asarray(probabilities, dtype=np.float64)
    return float(np.sum(np.log(array)))


def log1p_naive(x: float) -> float:
    """Naive log(1 + x): loses all precision when x is tiny, because 1 + x rounds to 1."""
    return float(np.log(1.0 + x))


def log1p_stable(x: float) -> float:
    """Stable log(1 + x) via log1p, which keeps precision for tiny x."""
    return float(np.log1p(x))
