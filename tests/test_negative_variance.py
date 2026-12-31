"""The showpiece: the naive one-pass variance returns a negative number on offset data."""

import numpy as np

from src.algorithms import variance


def _offset_data() -> np.ndarray:
    """Standard-normal data shifted far from zero, the case that breaks one-pass variance."""
    rng = np.random.default_rng(12345)
    return (rng.standard_normal(10_000) + 1e9).astype(np.float64)


def test_one_pass_variance_goes_negative_on_offset_data() -> None:
    naive = variance.variance_one_pass(_offset_data())
    assert naive < 0.0  # a variance cannot be negative; nothing raised an error


def test_one_pass_variance_is_fine_on_well_scaled_data() -> None:
    rng = np.random.default_rng(12345)
    well_scaled = rng.standard_normal(10_000)
    assert variance.variance_one_pass(well_scaled) > 0.0
