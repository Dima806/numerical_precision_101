# numerical_precision_101

Project memory for Claude Code. Keep it current. No em dashes anywhere in this repo (enforced by `make conventions`).

## What this is
An educational "101" portfolio project for data scientists about floating-point numerical precision, built as an ARENA: plant computations whose EXACT answers are known, run the naive and the stable algorithm, and measure each one's error against the exact truth. The corruption becomes a number, not a warning.

Deliverable shape: 6 Jupyter notebooks, a `src/` library of from-scratch algorithms, a lightweight Streamlit app, and a known-answer test suite. Pure numpy, CPU only, runs inside a 2-CPU / 8 GB GitHub Codespace with no GPU.

Audience: data scientists who have hit a mysterious NaN, an infinity, or an impossible value and never traced it to floating point, and practitioners who write their own variance, sum, normalization, or loss code.

## Thesis (what we are proving)
Float arithmetic is finite-precision, non-associative, lossy on cancellation, and SILENT. It returns a number, and the number can be wrong with no error to warn you.
- The textbook one-pass variance can come out NEGATIVE.
- A naive million-element SUM DRIFTS from the true total.
- Subtracting two near-equal numbers destroys most of the significant digits.
- A softmax over large logits OVERFLOWS to infinity.
- `==` on computed floats branches on last-bit noise and is a latent BUG.

The stable fixes (Welford, pairwise and compensated summation, log-sum-exp, tolerance comparison) are a few lines and decades old. Everything is MEASURED against an EXACT oracle.

## Narrative arc (notebooks, in order)
01 floats are not numbers -> 02 THE NEGATIVE VARIANCE (showpiece) -> 03 the sum that drifts -> 04 cancellation and log space -> 05 WHERE IT BITES IN ML (showpiece) -> 06 what to actually do.

| # | File | Beat |
|---|------|------|
| 01 | `01_floats_are_not_numbers.ipynb` | 0.1 + 0.2 != 0.3, machine epsilon, non-associativity, computed value != its math twin |
| 02 | `02_the_negative_variance.ipynb` | naive one-pass variance returns a negative number on offset data; two-pass and Welford recover it |
| 03 | `03_the_sum_that_drifts.ipynb` | naive million-element sum drifts (worse in float32); pairwise and compensated sums hold |
| 04 | `04_cancellation_and_log_space.ipynb` | near-equal subtraction loses digits; small-probability products underflow; log-sum-exp recovers |
| 05 | `05_where_it_bites_in_ml.ipynb` | softmax overflow, log-loss infinity, standardization by a bad spread; each failing then fixed |
| 06 | `06_what_to_actually_do.ipynb` | the honest framework; when naive is fine; ships the oracle and the stable algorithms |

## Stack and constraints
- Python >= 3.11. Package manager: uv ONLY (never pip, poetry, or conda).
- Runtime deps: numpy, pandas, matplotlib, plotly, streamlit, pydantic, pydantic-settings, pyyaml.
- Exact answers: standard-library `fractions` and `decimal`. Optional extra: `mpmath` (extra-high-precision reference).
- Dev deps: pytest, pytest-cov, ruff, ty, vulture, jupyter, ipykernel, nbconvert, nbclient.
- The repo runs from the source tree (`python -m src.evaluation.error`), not as an installed package: uv `package = false`, and pytest finds `src` via `pythonpath = ["."]`.
- All open source. CPU only, no GPU. On the 2-CPU / 8 GB budget million-element arrays are trivial and every notebook runs in under 2 minutes.
- No external data required. One optional notebook uses a keyless open numeric column to ground the summation drift in real data. No scraping, no API keys, no registration.

## Repository layout
```
config/settings.yaml          offsets, magnitudes, sample sizes, dtypes, seeds
notebooks/01..06_*.ipynb       the narrative arc above
src/
  config.py                   pydantic-settings loaded from config/settings.yaml
  exact/truth.py              EXACT answers via rationals / high precision = the ground truth
  algorithms/
    variance.py               naive one-pass vs two-pass vs Welford, from scratch
    summation.py              naive vs pairwise vs compensated (Kahan), from scratch
    logspace.py               log-sum-exp, log1p/expm1, stable softmax and log-loss
    compare.py                tolerance-based float comparison (why == is a bug)
  ml/where_it_bites.py        softmax overflow, log-loss infinity, standardization by a bad spread
  evaluation/error.py         relative error of naive vs stable vs the exact truth (make demo)
  visualisation.py            shared plot style, save_figure (PNG), save_data (JSON)
app/streamlit_app.py          float inspector, variance, summation, softmax/log-loss demos
tools/
  check_conventions.py        house + project convention checks (see Guardrails)
  vulture_whitelist.py        hand-checked names frameworks touch (pydantic model_config)
tests/                        known-answer tests, each asserted against the exact oracle
outputs/figures/              PNG figures from the notebooks (at most 19; currently 16)
outputs/data/                 JSON companion for every figure, plus demo_summary.json
```

## Commands
Run everything through the Makefile from the repo root.

| Target | Does |
|--------|------|
| `make setup` | first-time: install uv if missing, `uv sync --all-extras`, register the Jupyter kernel |
| `make sync` | `uv sync --all-extras` |
| `make lint` | ruff format, then ruff check --fix, then ty check |
| `make test` | pytest; `make test-cov` adds coverage |
| `make demo` | run the naive-vs-stable error comparison against the exact oracle (`python -m src.evaluation.error`) |
| `make notebooks` | execute all notebooks 01..06 (120s timeout each) |
| `make conventions` | house + project checks, including NO-FLOAT-EQUALITY |
| `make deadcode` | vulture inventory to REVIEW; never auto-delete; whitelist is hand-checked |
| `make guardrails` | deadcode + conventions |
| `make run` | Streamlit app on port 8501 |
| `make lab` | JupyterLab |
| `make ci` | sync + lint + guardrails + test |
| `make dev` | fast loop: lint + test |
| `make clean` / `make reset` | clear caches; reset also removes `.venv` |

## Domain concepts (the facts the code must honor)
- Floats are IEEE 754 and finite-precision. Addition is NON-ASSOCIATIVE: the order you add in changes the result. `0.1 + 0.2 != 0.3`. Machine epsilon is about 2.2e-16 for float64 and about 1.2e-7 for float32.
- NEGATIVE VARIANCE: the naive one-pass formula `mean(x^2) - mean(x)^2` subtracts two large near-equal quantities (catastrophic cancellation) and can return a negative value on data offset far from zero. Fix: the two-pass formula or WELFORD's running algorithm. A negative variance fed into a standard deviation produces a downstream NaN with no obvious cause.
- SUMMATION DRIFT: naive left-to-right accumulation lets rounding error grow with the element count, and it is worse in float32. Fix: PAIRWISE summation or COMPENSATED (Kahan) summation. Always measured against the exact total.
- CANCELLATION and PRODUCTS: subtracting near-equal numbers destroys significance; multiplying many small probabilities underflows to 0, and exponentiating large logits overflows to inf. Fix: work in LOG SPACE (log-sum-exp with the max subtracted, `log1p`/`expm1`).
- FLOAT EQUALITY: `==` and `!=` on computed floats branch on last-bit noise. Use a TOLERANCE (`np.isclose` or an explicit absolute/relative tolerance). Enforced mechanically in `src` (see Guardrails).
- WHERE IT BITES IN ML: softmax overflow (subtract the max before `exp`), log-loss returning inf on a confident wrong prediction (move to log space or clip), standardization dividing by a spread the one-pass variance computed wrong.
- THREE PATTERNS to recognize before the bug: CANCELLATION, ACCUMULATION, PRODUCTS of small or large numbers. Plus the float32-vs-float64 tradeoff.

## Honesty (do not over-claim)
- numpy already protects you in its own reductions: `np.var` and `np.sum` use stable methods. The exposure is in YOUR OWN loops, YOUR OWN formulas, float32 accumulation, and custom losses. Target the lesson there.
- The naive version is genuinely fine on small, well-scaled data. Frame the stable forms as cheap insurance, not as mandatory everywhere. Notebook 06 states this plainly.
- The failures are not contrived: the inputs are the ordinary cases that trigger them (data offset from zero, large counts, large logits, confident wrong predictions).

## The exact oracle (ground truth)
Every floating-point algorithm's error is measured against a KNOWN-CORRECT value computed exactly with standard-library `fractions.Fraction` or `decimal.Decimal` (optionally `mpmath`), never against another approximation. Inputs are generated with known exact answers and a fixed seed, controlling the offset from zero, the magnitude span, the sample size, and the dtype (float32 vs float64).

## Testing and acceptance
- Tests assert REQUIRED BEHAVIOUR against the exact oracle, not that a function was called a certain way:
  - the exact oracle itself is correct (`test_truth.py`),
  - the naive one-pass variance goes negative on offset data (`test_negative_variance.py`),
  - Welford matches the exact variance where naive fails (`test_welford_stable.py`),
  - compensated and pairwise sums beat naive against the exact total (`test_summation.py`),
  - stable softmax and log-loss avoid the inf the naive versions hit (`test_logsumexp.py`),
  - tolerance comparison succeeds where `==` fails on mathematically-equal values (`test_no_equality.py`).
- WITHHOLD rule: a numeric result the stable algorithm cannot confirm against the exact oracle within tolerance FAILS. An unverified numeric claim is not acceptable.
- Reproducibility: seeded inputs; the negative variance, the summation drift, the overflow, and every stable recovery are asserted, not merely shown.

## Guardrails (mechanical, not prose)
- `make lint` = ruff (format + check --fix) + ty.
- `make deadcode` = vulture as an INVENTORY to review; never auto-delete; the whitelist in `tools/vulture_whitelist.py` is hand-checked.
- `make conventions` = `tools/check_conventions.py`, which enforces the house and project rules below and must report ZERO findings.
- `make guardrails` = deadcode + conventions. `make ci` = sync + lint + guardrails + test.

### Conventions enforced
- uv only: no pip / poetry / conda invocations anywhere.
- No em dashes in any file (code, docs, notebooks).
- Notebooks are named exactly `01`..`06` with the titles above.
- NO-FLOAT-EQUALITY: `src` must not use `==` or `!=` on float values or arrays. Use `np.isclose` or an explicit tolerance. The checker flags any float equality in `src`.
- Line length 99; ruff rule set `E, F, W, I, UP, N, B, A, SIM, PTH` (E501 ignored); target py311.

## Definition of done
`make lint` passes with zero errors, `make test` passes 100%, `make guardrails` reports zero findings, and every numeric claim in the notebooks and the app is asserted against the exact oracle. Each notebook runs in under 2 minutes on the 2-CPU Codespace.

## Outputs and figures
- Notebooks are built with nbformat (builder scripts) and executed in place by `make notebooks` (`nbconvert --execute --inplace`, 120s timeout each; all six run in about a minute).
- Every visual is saved as a PNG under `outputs/figures/`, and the numbers behind it as a JSON companion of the same name under `outputs/data/`, through `src.visualisation.save_figure` and `save_data`. `make demo` also writes `outputs/data/demo_summary.json`.
- Figure budget: at most 19 PNGs. There are 16 (three per notebook for 01-05, one recap for 06). Check every figure renders legibly before considering it done.
- Notebook code avoids float `==` as well, matching the project rule.

## Streamlit app (app/streamlit_app.py)
Four interactive demos: (1) float inspector: enter a decimal and see its nearest float, the rounding error, and `==` versus a tolerance comparison. (2) variance demo: slide the offset from zero and watch the naive one-pass variance go negative while Welford holds the exact answer. (3) summation demo: raise the count and switch dtype and watch the naive sum drift while compensated summation stays accurate. (4) softmax/log-loss: raise the logit magnitude and watch the naive softmax overflow while the stable one holds.

## Working style
- Caveman mode: ON. Code-first, terse, minimal prose. Skill at `.claude/skills/caveman.md`.
- Run `/compact` at notebook boundaries to keep context lean.

## Related projects (same author, github.com/Dima806)
This repo owns the floating-point mechanics underneath several others; README.md carries the annotated list. The closest:
- boosting_arena: where two libraries summing a column in different orders disagreed in the last bits.
- decoding_101 and transformers_101: the log-sum-exp and stable-softmax tricks applied to decoding and attention.
- quantization_101: what low precision (int8, float16) actually costs, the dtype theme taken further.
- naive_bayes_101 and expectation_maximization_101: working in log space to dodge product underflow.
- backprop_101: where cancellation and vanishing magnitudes bite in gradients.
