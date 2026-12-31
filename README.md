# numerical_precision_101

### Your variance came out negative and your sum is wrong

A hands-on arena that plants computations whose exact answers are known, then shows,
measured against those answers, that the floating-point arithmetic underneath everyday
data science quietly corrupts results in ways no error message warns you about. The
one-pass variance formula every textbook prints can return a negative number; summing a
million values in the naive order loses digits a smarter order keeps; subtracting two
nearly-equal numbers destroys most of their significance; 0.1 plus 0.2 is not 0.3; and
testing two floats with `==` is a latent bug. The project builds the stable alternatives
from scratch (Welford's running variance, pairwise and compensated summation, the
log-sum-exp trick, tolerance comparison) and shows exactly where the naive versions bite
in real machine-learning code.

Pure numpy, CPU only, runs inside a 2-CPU / 8 GB GitHub Codespace with no GPU.

## The showpiece

Take a column of numbers whose variance you know exactly, shift it far from zero the way
a real feature measured in large units is, and compute the variance with the one-pass
formula (the mean of the squares minus the square of the mean). It returns a negative
number, which is impossible, because it subtracts two enormous near-equal quantities and
keeps only the rounding noise that survives. Nothing errors.

![The one-pass variance collapses and goes negative as data moves from zero](outputs/figures/fig02_01_onepass_vs_offset.png)

The two-pass formula and Welford's online algorithm recover the exact answer for a few
extra lines. Every demo in the project tells the same story: the naive version is quietly,
confidently wrong, and the stable version is right.

![Naive vs stable error across every demo](outputs/figures/fig06_01_naive_vs_stable_recap.png)

## Measured results

Every number below is measured against an exact oracle (arbitrary-precision rationals),
not against another approximation. Reproduce them with `make demo`.

| Problem | Naive result | Stable result | Exact |
|---|---|---|---|
| Variance, data offset by 1e9 (float64) | `-256` (negative) | `1.0094` (Welford) | `1.0094` |
| Sum of 1,000,000 copies of 0.1 (float32) | relative error `9.6e-03` | `1.5e-08` (Kahan) | known exactly |
| Log-loss on a confident wrong prediction | `inf` | finite and linear | finite |
| Softmax over large logits | `NaN` (overflow) | sums to `1.0` | sums to 1 |
| log(1 + x) at x = 1e-16 | `0` (all digits lost) | `1e-16` (log1p) | `1e-16` |

## Quickstart

Requires Python 3.11 or newer. The package manager is [uv](https://docs.astral.sh/uv/);
this project does not use pip, poetry or conda.

```bash
make setup      # install uv if needed, sync dependencies, register the Jupyter kernel
make demo       # print the naive vs stable error against the exact oracle
make test       # run the known-answer tests
make notebooks  # execute all six notebooks in place
make run        # launch the Streamlit explorer
make ci         # the full gate: sync, lint, guardrails, test
```

Run `make help` to see every target.

## The notebooks

Each notebook runs in under two minutes and saves its figures as PNG files under
`outputs/figures/`, with the numbers behind each figure as a JSON companion under
`outputs/data/`.

1. **[01 Floats Are Not Numbers](notebooks/01_floats_are_not_numbers.ipynb)** - 0.1 + 0.2 is not 0.3, machine epsilon, and the non-associativity of float addition.
2. **[02 The Negative Variance](notebooks/02_the_negative_variance.ipynb)** - the showpiece: the one-pass variance goes negative, and two-pass and Welford recover it.
3. **[03 The Sum That Drifts](notebooks/03_the_sum_that_drifts.ipynb)** - the naive sum drifts with the count and far worse in float32; pairwise and compensated summation hold.
4. **[04 Cancellation and Log Space](notebooks/04_cancellation_and_log_space.ipynb)** - subtracting near-equal numbers, products that underflow, and the log-space fix.
5. **[05 Where It Bites in ML](notebooks/05_where_it_bites_in_ml.ipynb)** - softmax overflow, log-loss infinity, and standardization by a bad spread, each failing then fixed.
6. **[06 What to Actually Do](notebooks/06_what_to_actually_do.ipynb)** - the honest framework, and when the naive version is genuinely fine.

## How it works

- **The exact oracle** (`src/exact/truth.py`) computes the true sum, mean and variance of
  an array with Python's arbitrary-precision rationals, so every floating-point result is
  scored against a known-correct value.
- **The algorithms** (`src/algorithms/`) are built from scratch: variance three ways
  (one-pass, two-pass, Welford), summation three ways (naive, pairwise, Kahan), log-space
  arithmetic (log-sum-exp, log1p, stable softmax and log-loss), and tolerance comparison.
- **The ML failure cases** (`src/ml/where_it_bites.py`) show the same instabilities inside
  a softmax, a log-loss, and a feature standardization.
- **The inputs are generated** with known exact answers and a fixed seed. No external data
  is required, and there is no scraping, no API keys, and no registration.

## Guardrails

`make ci` runs ruff (format and lint) and ty (types), then the mechanical guardrails, then
the tests. The guardrails include a project convention checker (`tools/check_conventions.py`)
that enforces: no em dashes, uv-only tooling, the notebook naming scheme, and no float
equality (`==` or `!=` on floats) anywhere in `src`. Tests assert the required behaviour
against the exact oracle: the naive variance goes negative, Welford matches the exact value,
compensated summation beats naive, stable softmax and log-loss avoid the infinities, and
tolerance comparison succeeds where `==` fails.

## Project layout

```
config/settings.yaml   offsets, magnitudes, sample sizes, dtypes, seeds
src/exact/             the exact-answer oracle
src/algorithms/        variance, summation, logspace, compare (from scratch)
src/ml/                where the instabilities bite in ML
src/evaluation/        error of naive vs stable vs exact (make demo)
notebooks/             the six-notebook narrative
app/                   the Streamlit explorer
tools/                 convention checker and vulture whitelist
tests/                 known-answer tests
outputs/               figures (PNG) and their data (JSON)
```

## Related projects

Part of a set of hands-on data-science arenas by the same author. This one owns the
floating-point mechanics underneath the others.

- [boosting_arena](https://github.com/Dima806/boosting_arena) - a head-to-head of XGBoost, LightGBM and CatBoost, where two libraries summing a column in different orders disagreed in the last bits: the summation-order story in the wild.
- [decoding_101](https://github.com/Dima806/decoding_101) - turning a language model's probabilities into text, using the same log-sum-exp and max-subtraction tricks built here.
- [transformers_101](https://github.com/Dima806/transformers_101) - the architecture behind large language models from scratch, including the stable softmax inside attention.
- [quantization_101](https://github.com/Dima806/quantization_101) - shrinking a model to fewer bits, and what low precision (int8, float16) actually costs: the dtype theme taken further.
- [naive_bayes_101](https://github.com/Dima806/naive_bayes_101) - a classifier that sums log-probabilities instead of multiplying them, exactly to dodge the product underflow shown here.
- [expectation_maximization_101](https://github.com/Dima806/expectation_maximization_101) - EM for Gaussian mixtures, with log-sum-exp in the E-step to keep the responsibilities stable.
- [backprop_101](https://github.com/Dima806/backprop_101) - the algorithm that trains every neural network, and where cancellation and vanishing magnitudes bite in gradients.

More at [github.com/Dima806](https://github.com/Dima806).

## References

- Goldberg, D. (1991). What Every Computer Scientist Should Know About Floating-Point Arithmetic. *ACM Computing Surveys.*
- Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.). SIAM.
- Welford, B. P. (1962). Note on a Method for Calculating Corrected Sums of Squares and Products. *Technometrics.*
- Kahan, W. (1965). Further Remarks on Reducing Truncation Errors. *Communications of the ACM.*

## License

Apache-2.0. See [LICENSE](LICENSE).
