"""Comparing computed floats.

``exact_equal`` is the bug: ``==`` on two values that should be equal by mathematics
branches on last-bit rounding noise. ``almost_equal`` and ``arrays_close`` are the
fix: compare within a relative-and-absolute tolerance.

This module is the one place in ``src`` that is allowed to use ``==`` on floats, and
only inside ``exact_equal``, whose whole purpose is to demonstrate the bug.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[Any]


def almost_equal(a: float, b: float, rtol: float = 1e-9, atol: float = 1e-12) -> bool:
    """True when a and b agree within a relative-and-absolute tolerance."""
    return bool(np.isclose(a, b, rtol=rtol, atol=atol))


def arrays_close(a: FloatArray, b: FloatArray, rtol: float = 1e-9, atol: float = 1e-12) -> bool:
    """True when every element of a and b agrees within tolerance."""
    return bool(np.allclose(a, b, rtol=rtol, atol=atol))


def exact_equal(a: float, b: float) -> bool:
    """Raw ``==`` on computed floats. This is the latent bug; never use it in real code."""
    return bool(a == b)  # allow-float-eq: this demonstrates the bug on purpose
