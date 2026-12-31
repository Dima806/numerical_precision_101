"""Streamlit explorer for numerical_precision_101.

Four interactive demos:
1. Float inspector: a decimal, its nearest float, the rounding error, == vs tolerance.
2. Negative variance: slide the offset and watch the one-pass variance go negative.
3. Sum that drifts: raise the count and switch dtype and watch the naive sum drift.
4. Softmax overflow: raise the logit magnitude and watch the naive softmax overflow.

Run with: make run
"""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.algorithms import compare, logspace, summation, variance
from src.config import Settings, load_settings
from src.exact import truth
from src.visualisation import PALETTE, apply_style, save_figure


def _save_button(fig: plt.Figure, name: str, settings: Settings) -> None:
    if st.button("Save this figure as a PNG", key=name):
        path = save_figure(fig, name, settings.output)
        st.success(f"Saved to {path}")


def _bar_figure(labels: list[str], values: list[float], ylabel: str) -> plt.Figure:
    apply_style()
    fig, ax = plt.subplots()
    colors = [PALETTE["naive"], PALETTE["stable"], PALETTE["exact"]][: len(labels)]
    ax.bar(labels, values, color=colors)
    ax.axhline(0.0, color=PALETTE["exact"], linewidth=1.0)
    ax.set_ylabel(ylabel)
    return fig


def _error_figure(naive_error: float, stable_error: float) -> plt.Figure:
    apply_style()
    fig, ax = plt.subplots()
    heights = [max(naive_error, 1e-20), max(stable_error, 1e-20)]
    ax.bar(["naive", "Kahan"], heights, color=[PALETTE["naive"], PALETTE["stable"]])
    ax.set_yscale("log")
    ax.set_ylabel("absolute error vs exact total")
    return fig


def _probability_figure(probabilities: np.ndarray) -> plt.Figure:
    apply_style()
    fig, ax = plt.subplots()
    ax.plot(range(len(probabilities)), probabilities, marker="o", color=PALETTE["stable"])
    ax.set_xlabel("class index")
    ax.set_ylabel("stable softmax probability")
    return fig


def _float_inspector() -> None:
    st.header("Float inspector")
    text = st.text_input("Enter a decimal number", value="0.1")
    try:
        value = float(text)
    except ValueError:
        st.error("That is not a number.")
        return
    stored = np.float64(value)
    st.write(f"Nearest float64 (full precision): {stored:.20f}")
    left = 0.1 + 0.2
    right = 0.3
    st.subheader("The classic: 0.1 + 0.2 vs 0.3")
    st.write(f"0.1 + 0.2 = {left:.20f}")
    st.write(f"0.3       = {right:.20f}")
    st.write(f"Raw `==` says they are equal: **{compare.exact_equal(left, right)}**")
    st.write(f"A tolerance says they are equal: **{compare.almost_equal(left, right)}**")


def _variance_demo() -> None:
    st.header("The negative variance")
    settings = load_settings()
    offset_exp = st.slider("Offset from zero (10 to the power x)", 0, 12, 9)
    rng = np.random.default_rng(settings.seed)
    data = (rng.standard_normal(settings.variance.n) + 10.0**offset_exp).astype(np.float64)
    exact = float(truth.exact_variance(data))
    naive = variance.variance_one_pass(data)
    welford = variance.variance_welford(data)
    cols = st.columns(3)
    cols[0].metric("Exact variance", f"{exact:.4f}")
    cols[1].metric("One-pass (naive)", f"{naive:.4f}", delta=f"{naive - exact:.4f}")
    cols[2].metric("Welford (stable)", f"{welford:.4f}", delta=f"{welford - exact:.4f}")
    if naive < 0.0:
        st.error(
            f"The one-pass variance is NEGATIVE ({naive:.2f}). A variance cannot be negative."
        )
    fig = _bar_figure(["one-pass", "Welford", "exact"], [naive, welford, exact], "variance")
    st.pyplot(fig)
    _save_button(fig, "variance_demo", settings)


def _summation_demo() -> None:
    st.header("The sum that drifts")
    settings = load_settings()
    exponent = st.slider("Number of values (10 to the power x)", 3, 6, 6)
    dtype_name = st.radio("dtype", ["float64", "float32"], horizontal=True)
    dtype = np.float32 if dtype_name == "float32" else np.float64
    data = np.full(10**exponent, settings.summation.value, dtype=dtype)
    exact = float(truth.exact_sum(data))
    naive = summation.sum_naive(data)
    kahan = summation.sum_kahan(data)
    cols = st.columns(3)
    cols[0].metric("Exact total", f"{exact:.6f}")
    cols[1].metric("Naive", f"{naive:.6f}", delta=f"{naive - exact:.2e}")
    cols[2].metric("Kahan", f"{kahan:.6f}", delta=f"{kahan - exact:.2e}")
    fig = _error_figure(abs(naive - exact), abs(kahan - exact))
    st.pyplot(fig)
    _save_button(fig, "summation_demo", settings)


def _softmax_demo() -> None:
    st.header("Softmax overflow")
    settings = load_settings()
    scale = st.slider("Largest logit", 1.0, 1000.0, 800.0)
    logits = np.linspace(0.0, scale, settings.logspace.n_classes)
    with np.errstate(over="ignore", invalid="ignore"):
        naive = logspace.softmax_naive(logits)
    stable = logspace.softmax_stable(logits)
    st.write(f"Naive softmax is all-finite: **{bool(np.all(np.isfinite(naive)))}**")
    st.write(f"Stable softmax sums to: **{stable.sum():.6f}**")
    fig = _probability_figure(stable)
    st.pyplot(fig)
    _save_button(fig, "softmax_demo", settings)


def main() -> None:
    st.set_page_config(page_title="Numerical Precision 101", page_icon="1")
    st.title("Numerical Precision 101")
    st.caption(
        "Floating-point arithmetic is finite, non-associative, and silent. "
        "Every value here is measured against an exact oracle."
    )
    choice = st.sidebar.radio(
        "Demo",
        ["Float inspector", "Negative variance", "Sum that drifts", "Softmax overflow"],
    )
    if choice == "Float inspector":
        _float_inspector()
    elif choice == "Negative variance":
        _variance_demo()
    elif choice == "Sum that drifts":
        _summation_demo()
    else:
        _softmax_demo()


main()
