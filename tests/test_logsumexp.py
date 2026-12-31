"""Stable softmax and log-loss avoid the overflow and infinity the naive versions hit."""

import numpy as np

from src.algorithms import compare, logspace
from src.ml import where_it_bites


def _large_logits() -> np.ndarray:
    return np.arange(10, dtype=np.float64) * 1000.0


def test_naive_softmax_overflows_but_stable_does_not() -> None:
    logits = _large_logits()
    with np.errstate(over="ignore", invalid="ignore"):
        naive = logspace.softmax_naive(logits)
    stable = logspace.softmax_stable(logits)

    assert np.any(~np.isfinite(naive))
    assert np.all(np.isfinite(stable))
    assert compare.almost_equal(float(stable.sum()), 1.0)


def test_naive_log_loss_is_infinite_but_stable_is_finite() -> None:
    logits = _large_logits()  # a confident prediction; the true label (0) has the smallest logit
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        naive = where_it_bites.log_loss_confident_wrong_naive(logits, 0)
    stable = where_it_bites.log_loss_confident_wrong_fixed(logits, 0)

    assert not np.isfinite(naive)
    assert np.isfinite(stable)
    assert stable > 0.0


def test_logsumexp_matches_the_direct_formula_on_small_values() -> None:
    values = np.array([0.0, 1.0, 2.0])
    direct = float(np.log(np.sum(np.exp(values))))
    assert compare.almost_equal(logspace.logsumexp(values), direct)
