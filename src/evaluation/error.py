"""Measure the error of naive vs stable algorithms against the exact oracle.

Run directly with ``python -m src.evaluation.error`` (or ``make demo``). It builds
the planted known-answer inputs, runs each naive and stable algorithm, prints the
error of each against the exact truth, and writes a JSON summary to the data dir.
"""

from dataclasses import dataclass

import numpy as np

from src.algorithms import compare, logspace, summation, variance
from src.config import Settings, load_settings
from src.exact import truth
from src.ml import where_it_bites
from src.visualisation import save_data


@dataclass
class Result:
    """One measured comparison: a computed value against the exact truth."""

    case: str
    value: float
    exact: float

    @property
    def rel_error(self) -> float:
        """Relative error of the computed value against the exact value."""
        denom = abs(self.exact)
        if denom < 1e-300:
            return abs(self.value - self.exact)
        return abs(self.value - self.exact) / denom


def _result_dict(result: Result) -> dict[str, object]:
    return {
        "case": result.case,
        "value": result.value,
        "exact": result.exact,
        "rel_error": result.rel_error,
    }


def _print_section(title: str, results: list[Result]) -> None:
    print(f"\n=== {title} ===")
    header = f"{'case':<40}{'computed':>20}{'exact':>16}{'rel error':>13}"
    print(header)
    print("-" * len(header))
    for result in results:
        print(
            f"{result.case:<40}{result.value:>20.8g}{result.exact:>16.8g}{result.rel_error:>13.2e}"
        )


def _variance_section(settings: Settings) -> list[Result]:
    cfg = settings.variance
    rng = np.random.default_rng(settings.seed)
    base = rng.standard_normal(cfg.n) * cfg.spread
    well_scaled = (base + cfg.offset_small).astype(np.float64)
    offset = (base + cfg.offset_large).astype(np.float64)
    exact_well = float(truth.exact_variance(well_scaled))
    exact_offset = float(truth.exact_variance(offset))
    exact_mean = float(truth.exact_mean(offset))
    return [
        Result("mean of offset data (the mean is fine)", float(offset.mean()), exact_mean),
        Result(
            "variance one-pass (well scaled)", variance.variance_one_pass(well_scaled), exact_well
        ),
        Result("variance one-pass (offset 1e9)", variance.variance_one_pass(offset), exact_offset),
        Result("variance two-pass (offset 1e9)", variance.variance_two_pass(offset), exact_offset),
        Result("variance Welford (offset 1e9)", variance.variance_welford(offset), exact_offset),
    ]


def _summation_section(settings: Settings) -> list[Result]:
    cfg = settings.summation
    results: list[Result] = []
    for name, dtype in (("float64", np.float64), ("float32", np.float32)):
        data = np.full(cfg.n, cfg.value, dtype=dtype)
        exact = float(truth.exact_sum(data))
        results.append(Result(f"sum naive ({name})", summation.sum_naive(data), exact))
        results.append(Result(f"sum pairwise ({name})", summation.sum_pairwise(data), exact))
        results.append(Result(f"sum Kahan ({name})", summation.sum_kahan(data), exact))
    return results


def _logspace_section(settings: Settings) -> tuple[list[Result], dict[str, object]]:
    cfg = settings.logspace
    logits = np.arange(cfg.n_classes, dtype=np.float64) * cfg.logit_scale
    small_probs = np.full(2000, 0.01)
    exact_log_product = 2000.0 * float(np.log(0.01))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        naive_softmax = where_it_bites.softmax_overflow_naive(logits)
        naive_log_loss = where_it_bites.log_loss_confident_wrong_naive(logits, 0)
        naive_product = logspace.log_prob_product_naive(small_probs)
    stable_softmax = where_it_bites.softmax_overflow_fixed(logits)
    stable_log_loss = where_it_bites.log_loss_confident_wrong_fixed(logits, 0)
    stable_product = logspace.log_prob_product_stable(small_probs)
    results = [
        Result("log-loss confident-wrong naive", naive_log_loss, stable_log_loss),
        Result("log-loss confident-wrong stable", stable_log_loss, stable_log_loss),
        Result("log prob-product naive", naive_product, exact_log_product),
        Result("log prob-product stable", stable_product, exact_log_product),
    ]
    extra: dict[str, object] = {
        "softmax_naive_has_nan": bool(np.any(~np.isfinite(naive_softmax))),
        "softmax_stable_sums_to_one": compare.almost_equal(
            float(stable_softmax.sum()),
            1.0,
            rtol=settings.tolerance.rtol,
            atol=settings.tolerance.atol,
        ),
        "softmax_naive_vs_stable_agree_on_small_logits": compare.arrays_close(
            logspace.softmax_naive(np.array([1.0, 2.0, 3.0])),
            logspace.softmax_stable(np.array([1.0, 2.0, 3.0])),
        ),
    }
    return results, extra


def _log1p_section() -> list[Result]:
    x = 1e-16
    exact = x  # log1p(x) equals x to machine precision for x this small
    return [
        Result("log(1+x) naive, x=1e-16", logspace.log1p_naive(x), exact),
        Result("log1p(x) stable, x=1e-16", logspace.log1p_stable(x), exact),
    ]


def _standardization_section(settings: Settings) -> dict[str, object]:
    cfg = settings.variance
    rng = np.random.default_rng(settings.seed + 1)
    offset = (rng.standard_normal(cfg.n) * cfg.spread + cfg.offset_large).astype(np.float64)
    naive_standardized = where_it_bites.standardize_naive(offset)
    stable_standardized = where_it_bites.standardize_stable(offset)
    return {
        "naive_standardized_all_finite": bool(np.all(np.isfinite(naive_standardized))),
        "stable_standardized_all_finite": bool(np.all(np.isfinite(stable_standardized))),
        "stable_standardized_has_unit_variance": compare.almost_equal(
            variance.variance_welford(stable_standardized), 1.0, rtol=1e-6, atol=1e-9
        ),
    }


def _comparison_section(settings: Settings) -> dict[str, object]:
    left = 0.1 + 0.2
    right = 0.3
    return {
        "0.1 + 0.2 == 0.3 (raw equality)": compare.exact_equal(left, right),
        "0.1 + 0.2 close to 0.3 (tolerance)": compare.almost_equal(
            left, right, rtol=settings.tolerance.rtol, atol=settings.tolerance.atol
        ),
        "(0.1 + 0.2) - 0.3": left - right,
    }


def main() -> None:
    """Run every comparison, print the errors, and save a JSON summary."""
    settings = load_settings()
    variance_results = _variance_section(settings)
    summation_results = _summation_section(settings)
    logspace_results, logspace_flags = _logspace_section(settings)
    log1p_results = _log1p_section()
    standardization_flags = _standardization_section(settings)
    comparison_flags = _comparison_section(settings)

    _print_section(
        "Variance: one-pass can go negative; two-pass and Welford recover", variance_results
    )
    _print_section(
        "Summation: naive drifts (worse in float32); pairwise and Kahan hold", summation_results
    )
    _print_section(
        "Log space: products underflow and logits overflow until you use logs", logspace_results
    )
    _print_section("Cancellation: log(1 + x) loses the tiny x that log1p keeps", log1p_results)

    print("\n=== Softmax / standardization / float equality (flags) ===")
    flags = {**logspace_flags, **standardization_flags, **comparison_flags}
    for key, value in flags.items():
        print(f"  {key:<42} {value}")

    summary: dict[str, object] = {
        "variance": [_result_dict(r) for r in variance_results],
        "summation": [_result_dict(r) for r in summation_results],
        "logspace": [_result_dict(r) for r in logspace_results],
        "cancellation": [_result_dict(r) for r in log1p_results],
        "flags": flags,
    }
    path = save_data(summary, "demo_summary", settings.output)
    print(f"\nSaved JSON summary to {path}")


if __name__ == "__main__":
    main()
