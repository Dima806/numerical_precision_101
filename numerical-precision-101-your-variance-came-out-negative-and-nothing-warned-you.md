# Your Variance Came Out Negative, and Nothing Warned You

Your own variance, sum and softmax can return a wrong answer with no error. Three shapes cause almost all of it.

You have written this code. You take a variance the quick way, mean of squares minus square of the mean. You sum a few million rows. You run softmax over a batch of logits (a model's raw scores) to turn them into probabilities. None of it raised an error. Then the softmax came back full of NaN, the not-a-number value, the variance came back negative, and the million-row total was wrong in a digit you never checked. Floating point followed IEEE 754 exactly; nothing in it flags a wrong answer.

Disclosure: this piece was drafted and edited with AI assistance; the code, data and figures are mine, and every number is measured against an exact answer.

**Float arithmetic has finite precision and rounds at every step. The order you add in changes the result, and when the result is wrong, nothing flags it.**

So I built an arena to measure the damage. Every input has an answer I know exactly, from Python's `fractions.Fraction`, which never rounds; I call it the oracle. I vary the four things that cause trouble: distance from zero, how wide the values spread, element count, and float32 against float64 (32 or 64 bits per number). Then I run the naive and the stable algorithm against that oracle, with one fixed seed.

## A float is not the number you typed

Start with the one line everybody quotes.

```python
0.1 + 0.2         # 0.30000000000000004
0.1 + 0.2 == 0.3  # False
```

A float64 stores each number in 53 binary digits (its significand), which fixes its smallest relative step at about 2.2e-16, the machine epsilon. None of 0.1, 0.2 and 0.3 has an exact binary form, so each is stored as the nearest value the format can hold. Add the stored 0.1 and 0.2 and the result lands just above the stored 0.3, by about 5.6e-17, too small to see but enough to make the equality check return False.

![fig01_01_decimal_representation_error.png](outputs/figures/fig01_01_decimal_representation_error.png)

Each short decimal is stored as the nearest float, off by up to about 4.4e-17. None of 0.1, 0.2, 0.3 is exact, so their sum misses 0.3.

Because every operation rounds, the order you add in changes the result. For inputs spanning a wide range of magnitudes, (a + b) + c and a + (b + c) disagree about one time in five.

![fig01_03_non_associativity.png](outputs/figures/fig01_03_non_associativity.png)

Across 200,000 random triples the two groupings differed 20 percent of the time, median gap near 1.6e-16.

A computed float is the format's nearest stand-in for the number you meant, re-rounded at every step, so comparing two of them for exact equality is a bet on the last bit.

## The variance that came out negative

Here is the reflex, the one-pass variance you write without a second thought.

```python
# the reflex: one pass, mean of squares minus square of the mean
var = (x * x).mean() - x.mean() ** 2
```

On data near zero it is fine; the relative error, the miss as a fraction of the true value, is about 2.2e-16. Slide that same data out to around a billion and it returns -256.0, against a true variance of about 1.0094. The sign alone says it is broken. Values near a billion are ordinary, like Unix timestamps near 1.7e9 or large IDs.

![fig02_01_onepass_vs_offset.png](outputs/figures/fig02_01_onepass_vs_offset.png)

Accurate only to about 1e7. Past that the value turns to noise, swinging between positive, zero and negative, and it is meaningless well before 1e8.

The cause is cancellation. At a billion, both terms sit near 1e18, where consecutive float64 values are already about 128 apart. Each is rounded to that grid, so the true difference of about 1 falls below the spacing and is lost; the subtraction returns leftover rounding, here exactly -256, two steps of the grid. The fix is decades old. Subtract the mean first so the squares stay small (two-pass), or keep a running mean and sum of squares in one pass (Welford, 1962).

```python
# the fix: subtract the mean first, so the squared deviations stay small
mu = x.mean()
var = ((x - mu) ** 2).mean()
```

![fig02_03_error_vs_offset.png](outputs/figures/fig02_03_error_vs_offset.png)

Relative error against the exact variance. The naive curve climbs past 1, no correct digits left. Two-pass stays at machine precision. Welford holds near 1e-8 to a billion, then drifts to a few times 1e-7, a little behind two-pass, the cost of a single sweep.

**You do not need strange data to get a negative variance. The ordinary one-pass formula does it as soon as the values sit far from zero, and the NaN only shows up later, when you square-root it for a standard deviation, far from the line that caused it.**

## The sum that drifts

Add a long list left to right and each step rounds the running total, so the error accumulates with the count. A million float64 numbers summing to 100000 leave the naive loop off by a relative 1.3e-11, small enough to ignore. In float32, the format you reach for to halve memory, the same sum is off by 9.6e-3, nearly a percent.

![fig03_03_dtype_comparison.png](outputs/figures/fig03_03_dtype_comparison.png)

At a million elements naive float32 is off by 9.6e-3. float64 drops that to 1.3e-11. Kahan in float32 reaches 1.5e-8, far better than naive float32 but short of naive float64.

Kahan's compensated summation carries the low-order bits each addition drops into the next step.

```python
# the fix: carry the lost low-order bits in a running compensation
s = c = 0.0
for v in x:
    y = v - c
    t = s + y
    c = (t - s) - y
    s = t
```

## Cancellation, and why log space rescues it

It is the same cause under all of this: subtract two numbers that agree in their leading digits and those digits vanish, lifting the rounding noise to the front.

![fig04_01_catastrophic_cancellation.png](outputs/figures/fig04_01_catastrophic_cancellation.png)

As two inputs approach each other the difference loses digits; near the machine epsilon no correct digits are left and the relative error is 1.

Products fail the other way. Multiply many probabilities and the result underflows to zero: a running product of 0.01 hits exactly 0.0 at 162 terms, so its log is negative infinity, though the true log is an ordinary -746. Work in log space instead, adding logarithms rather than multiplying, and the value stays readable all the way down.

![fig04_02_product_underflow.png](outputs/figures/fig04_02_product_underflow.png)

The product of 0.01 underflows to zero at 162 terms, so its log is negative infinity; summing the logs instead stays finite, with no floor to hit.

The same idea rescues log(1 + x) for tiny x: below about 1e-16, 1 + x rounds back to 1.0 and the log returns 0, a 100 percent error. In numpy, `log1p` keeps the small term and `expm1` does the same for exp(x) minus 1.

**Almost every failure is one of three shapes: subtracting near-equal numbers, long running sums, or products of many tiny or huge numbers. Name the shape and you know the fix.**

## Where it bites in machine learning

In real model code it shows up three ways. Softmax turns a row of scores into probabilities by exponentiating the logits, and the exponential of a large logit overflows: once the logits reach about 711 the naive softmax returns NaN, because exp of 710 passes the float64 ceiling (1.8e308) to inf, and inf over inf is NaN. Subtract the largest logit first and the result is identical and never overflows, since every exponent is now zero or below.

```python
# the fix: subtract the largest logit, so no exponent is ever positive
z = logits - logits.max()
p = np.exp(z) / np.exp(z).sum()
```

![fig05_01_softmax_overflow.png](outputs/figures/fig05_01_softmax_overflow.png)

Below about 711 the two curves sit on top of each other. Above it the naive softmax goes to NaN, while the stable one keeps returning a clean top-class probability.

The same confident logit breaks log-loss, the score that grades a prediction, lower is better. A wrong prediction with probability near zero on the true class takes the log of zero, so the whole batch's score is infinite. Work in log space and it holds at the exact value, here 9000. Clipping the probability off zero also removes the infinity, but the result then depends on the clip threshold, not the true loss. The same bad variance, reused to standardize a column to spread 1, gives a spread of 1.42 at offset 5e7 and all NaN by 1e9.

![fig05_03_standardization.png](outputs/figures/fig05_03_standardization.png)

Center first, or use Welford, and the standardized spread holds at 1.0. The one-pass path degrades, then goes NaN.

**numpy's reductions are stable, so the method is rarely the problem. The exposure is your own code: a hand-rolled variance, a float32 array you hand to np.sum, or a loss you wrote yourself.**

## The arena

Put naive next to stable and score both against the oracle. The whole project then fits in one chart.

![fig06_01_naive_vs_stable_recap.png](outputs/figures/fig06_01_naive_vs_stable_recap.png)

Naive relative error against stable, every case at once. The bars run off the right edge wherever the answer is wrong by orders of magnitude or is NaN.

## When the naive version is fine

On small, well-scaled data your own formulas are fine too; reach for the stable versions only in the cases above.

## What to take away

- Learn the three shapes: cancellation, accumulation, and products of many tiny or huge numbers.
- Center before you square: two-pass or Welford turns -256 back into 1.0094.
- Watch the dtype: float32 can lose nearly a percent on a million-element sum, so accumulate in float64 or compensate.
- Stay in log space: subtract the max before a softmax, sum logs instead of logging a product, use log1p near zero.
- Never compare computed floats with exact equality; use a tolerance such as np.isclose.

These exact numbers come from one seeded run, and on your data they will land elsewhere. The failure shapes stay the same: far from zero, large counts, and low precision are where the naive version quietly returns something wrong.

Code, the six notebooks, the from-scratch algorithms, the exact oracle and a small app:

https://github.com/Dima806/numerical_precision_101

Where two libraries summing the same column in a different order disagreed in the last bits:

https://github.com/Dima806/boosting_arena

The same log-space trick against product underflow, inside a classifier built from scratch:

https://github.com/Dima806/naive_bayes_101

Suggested Medium tags, in order: Floating Point, Data Science, Python, Machine Learning, Numerical Computing

## Further reading

1. Goldberg, What Every Computer Scientist Should Know About Floating-Point Arithmetic (1991), ACM Computing Surveys
2. Welford, Note on a Method for Calculating Corrected Sums of Squares and Products (1962), Technometrics
3. Kahan, Further Remarks on Reducing the Truncation Error (1965), Communications of the ACM
4. Higham, Accuracy and Stability of Numerical Algorithms (2002), SIAM
