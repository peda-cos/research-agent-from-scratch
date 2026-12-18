# Result Evaluator

The runner produced numbers. The evaluator decides whether those numbers are an
improvement, a regression, or noise. This module is the verdict path: it pairs a
candidate run with a baseline run on the same seeds, normalises log-scaled
metrics, computes a direction-aware relative improvement, runs a paired t test
from scratch, and emits one immutable `Verdict` that the orchestrator can attach
to a hypothesis.

A single number from a run does not say whether a change is real. The same
configuration with a different seed gives a different loss or perplexity. The
correct comparison is paired: the same seeds, the same data, once with the
candidate and once with the baseline. Each seed contributes a difference; the
mean of those differences is the effect, and the standard error of those
differences is the noise floor. The evaluator also refuses to call a change real
when its magnitude is below a fixed practical threshold, regardless of the
p value.

The implementation is Python, the first language listed by the spec. It uses
only the standard library at runtime, makes no network call, and needs no API
key or GPU. Lesson 52's `ExperimentResult` satisfies the input protocol
structurally; this module never imports a sibling module.

## Quickstart

Requires Python 3.11 or newer. From a fresh clone:

```bash
cd 53-result-evaluator
./verify.sh
.venv/bin/python code/main.py
.venv/bin/python -m unittest discover -s code/tests -t . -v
```

`verify.sh` creates a module-local `.venv`, installs the pinned `mypy==2.4.1`
into it, runs a strict type check, runs all tests, and compares two demo runs
byte for byte. The first verification run needs network access for the mypy
wheel; the evaluator, tests, and demo never touch the network. `verify.sh` is
idempotent and safe to run repeatedly. There is no `requirements.txt` because
the runtime has zero third-party dependencies.

## Architecture

```mermaid
flowchart TD
    A[candidate ExperimentResult records] --> P[pair by seed]
    B[baseline ExperimentResult records] --> P
    P --> N[normalise metric scale]
    N --> I[direction-aware improvement]
    N --> T[paired t test]
    I --> V[verdict decision table]
    T --> V
    V --> O[Verdict record]
    O --> Q[attach to hypothesis queue]
```

| Component | Responsibility |
| --- | --- |
| `MetricSpec` | Validated metric name, preferred direction, and scale. |
| `Verdict` | Immutable one-line conclusion with the means, effect, p value, thresholds, label, and rationale. |
| `ExperimentResultLike` | Read-only protocol for `spec_id`, `terminal`, and `metrics`; lesson 52's result satisfies it. |
| `RunResult` | Small concrete result record used by tests and the demo. |
| `Evaluator` | Pairs by seed, normalises, computes improvement and p value, and applies the decision table. |
| `regularized_incomplete_beta` | Regularised incomplete beta via a Lentz continued fraction. |
| `two_sided_p` | Two-sided Student-t p value from a t statistic and degrees of freedom. |
| `paired_t_test` | Paired t statistic and p value over aligned candidate/baseline values. |
| `relative_improvement` | Signed relative improvement under `higher_is_better` or `lower_is_better`. |
| `main` | Deterministic demo covering all four verdict labels plus a failed run. |
| `verify.sh` | Offline-capable gate after the first dependency install. |

## Contracts

```text
MetricSpec
  name      : str
  direction : "higher_is_better" | "lower_is_better"
  scale     : "linear" | "log"          # default "linear"

Verdict
  hypothesis_id          : int
  metric                 : str
  direction              : "higher_is_better" | "lower_is_better"
  scale                  : "linear" | "log"
  candidate_mean         : float
  baseline_mean          : float
  improvement            : float
  p_value                : float | None   # None when n < 2
  significance_threshold : float
  improvement_threshold  : float
  verdict                : "improved" | "regressed" | "noise" | "failed"
  rationale              : str

ExperimentResultLike (protocol)
  spec_id  : str
  terminal : str
  metrics  : Mapping[str, object]
```

`MetricSpec` rejects a blank name, an unknown direction, or an unknown scale.
`Evaluator(significance_threshold=0.05, improvement_threshold=0.02)` rejects
thresholds outside `[0, 1]` and `[0, infinity)`. `Verdict` and `RunResult` are
frozen slots dataclasses.

The evaluator never mutates a result or its metrics mapping. A lesson 52
`ExperimentResult` can be passed directly:

```python
from code.main import Evaluator, LOG, LOWER, MetricSpec

verdict = Evaluator().evaluate(
    hypothesis.id,
    MetricSpec("perplexity", direction=LOWER, scale=LOG),
    candidates,   # lesson 52-style ExperimentResult records
    baselines,
)
print(verdict.verdict, verdict.rationale)
```

## Evaluation semantics

### Pairing and failure handling

The evaluator reads `result.metrics["seed"]` and requires a unique integer seed
in each list. Booleans are rejected even though `bool` is an `int` subclass.
Pairs are formed by seed and sorted by seed, so input order does not affect the
verdict. If the seed sets differ, a seed is missing or non-integer, a seed is
duplicated, or both lists are empty, the evaluator raises `PairingError`; the
orchestrator should re-run.

Terminal states are checked before pairing, on both sides. Any candidate or
baseline record whose `terminal` is not `"ok"` produces a `failed` verdict whose
rationale names the first failing run and terminal. Checking the baseline too is
a defensive extension: a failed baseline cannot form a valid comparison, and a
failed run may have no seed or metric to pair. A missing, non-numeric,
non-finite, or non-positive log metric also produces `failed`, not an exception
and not an imputed value. A zero baseline mean makes relative improvement
undefined, so it also produces `failed`.

Failed verdicts carry `candidate_mean = baseline_mean = NaN`,
`improvement = 0.0`, and `p_value = None`; the rationale always explains why.

### Direction-aware improvement

```text
higher_is_better: improvement = (candidate_mean - baseline_mean) / abs(baseline_mean)
lower_is_better:  improvement = (baseline_mean - candidate_mean) / abs(baseline_mean)
```

Improvement is signed. A negative improvement on a higher-is-better metric means
the candidate is worse. Accuracy, throughput, and recall are higher-is-better;
loss, perplexity, and wall time are lower-is-better.

### Log normalisation

Perplexity is exponential in loss, so a small loss change can be a large
perplexity change. For any metric whose `scale` is `"log"`, each observation is
replaced by its natural logarithm before means, improvement, and the paired
test. Metrics with `scale="linear"` skip the transform. A perplexity baseline of
32.0 and candidate of 28.0 gives:

```text
baseline_mean  = log(32.0) = 3.465736
candidate_mean = log(28.0) = 3.332205
improvement    = (3.465736 - 3.332205) / 3.465736 = 0.038529
```

`candidate_mean` and `baseline_mean` are therefore in evaluator space: log space
for `scale="log"`. `exp(candidate_mean)` is the geometric mean of the candidate
perplexities, not the arithmetic mean of the raw values. The paired test also
runs on the normalised values, so the log-perplexity test is a test on the loss
scale.

### Verdict decision table

The table is applied in order, with strict inequalities:

1. Any failed terminal or unusable metric → `failed`.
2. `abs(improvement) < improvement_threshold` → `noise`.
3. `improvement == 0` → `noise` (even when the threshold is exactly zero).
4. `p_value is None` or `p_value > significance_threshold` → `noise`.
5. `improvement > 0` → `improved`.
6. `improvement < 0` → `regressed`.
7. Otherwise → `noise`.

Equality is not "below": an improvement exactly at the threshold can still be
called, and a p value exactly at the significance threshold is significant.
A single paired seed yields `p_value = None`, so it can never be called improved
or regressed, even when its relative improvement clears the magnitude threshold.

### Rationale

The rationale is one deterministic line. Examples from the demo:

```text
perplexity improved by 3.58% (p=2.813e-11, n=8).
accuracy regressed by 3.35% (p=2.071e-06, n=6).
throughput changed by 0.32%, below the 2.00% improvement threshold (p=0.0012, n=6).
latency changed by 3.85% but p=0.1161 exceeds the 5.00% significance threshold (n=5).
perplexity changed by 10.00% but only 1 paired seed available; a p-value needs at least 2.
no perplexity verdict: candidate run 'exp_failed' ended 'timeout', expected 'ok'.
```

## Statistical implementation

For paired values `candidate_i` and `baseline_i`, the evaluator forms
`d_i = candidate_i - baseline_i`. Means use `_scaled_mean` (divide by the
largest absolute value, sum with `math.fsum`, rescale), and the paired test
scales finite differences by `max(abs(d_i))` before computing:

```text
mean     = sum(d_i) / n
variance = sum((d_i - mean)^2) / (n - 1)
t_stat   = mean / sqrt(variance / n)
df       = n - 1
p_value  = two_sided_p(t_stat, df)
```

Scaling prevents `OverflowError` on finite large values and avoids squaring
tiny differences to zero. Sums use `math.fsum`, so the implementation does not
lose precision to naive accumulation. The published lesson uses NumPy for
means and variances; this build deliberately uses the standard library instead,
keeping the runtime dependency-free while preserving the same formulas. No
SciPy is used. Arithmetic that still produces a non-finite improvement or
p-value becomes a `failed` verdict instead of escaping.

The two-sided p value is the regularised incomplete beta identity:

```text
p = I_x(df / 2, 1 / 2),  x = df / (df + t_stat^2)
I_x(a, b) = B(x; a, b) / B(a, b)
```

`regularized_incomplete_beta` evaluates the continued fraction with Lentz's
method, using accurate `log(x)`/`log(y)` front-end logs, paired `x` and `y`
tails, `math.lgamma` with a stabilized large-argument ratio, a 200-iteration
cap, `epsilon = 3e-14`, and a minimum denominator of `1e-300`. `two_sided_p`
computes both tails directly from `r = |t|/sqrt(df)`, so huge degrees of freedom
do not round `x` to 1 and return p=1 for an ordinary t statistic. A non-finite
beta evaluation raises `RuntimeError` instead of being silently clamped to 0.
The direct and symmetry branches follow the Numerical Recipes `betai`/`betacf`
formulation.

Degenerate cases are explicit. If the paired differences are all equal and
non-zero, including equal non-dyadic differences such as `0.2 - 0.1`, the
standard error is zero, so `t_stat = ±inf` and `p_value = 0.0`. If every
difference is zero, `t_stat = 0.0` and `p_value = 1.0`. With `n < 2`, both return
values are `None`.

The tests compare the implementation against two published SciPy `ttest_rel`
reference values and the closed-form df-2 p value; see **Measured results**.
The reference values are hardcoded, so the test suite does not depend on SciPy
or NumPy.

## Deterministic demo

`.venv/bin/python code/main.py` prints five scenarios and returns `0` only when
the labels match the expected sequence.

| Scenario | Direction / scale | Candidate values | Baseline values | Expected |
| --- | --- | --- | --- | --- |
| `perplexity` | lower / log | `28.0, 28.5, 28.2, 28.9, 28.4, 29.1, 28.3, 28.8` | `32.0, 32.4, 31.8, 32.6, 32.2, 32.8, 32.1, 32.5` | `improved` |
| `accuracy` | higher / linear | `0.780, 0.805, 0.790, 0.815, 0.775, 0.800` | `0.810, 0.830, 0.820, 0.840, 0.800, 0.830` | `regressed` |
| `throughput` | higher / linear | `100.5, 102.4, 98.3, 101.2, 99.2, 100.3` | `100.0, 102.0, 98.0, 101.0, 99.0, 100.0` | `noise` (below threshold) |
| `latency` | lower / linear | `96.0, 118.0, 80.0, 112.0, 94.0` | `100.0, 120.0, 90.0, 110.0, 100.0` | `noise` (not significant) |
| `perplexity_failed` | lower / log | one candidate record with terminal `timeout` | one `ok` baseline seed | `failed` |

Seeds are `1..n` in each run's metrics. The demo has no randomness, clock read,
or external I/O, so its output is byte-identical across runs. `verify.sh` proves
that with `cmp`.

## Offline and real-service/GPU boundary

Everything shipped here runs offline. There is no HTTP client, provider SDK,
credential, paid API, container, or GPU dependency in the source, tests, or demo.
The only install-time network access is `verify.sh` downloading the pinned mypy
wheel on the first run.

There is no real-provider or GPU mode to simulate: evaluation is pure arithmetic
over in-memory metric records. The real integration boundary is the
`ExperimentResultLike` protocol. To evaluate real runs, pass records with
`spec_id`, `terminal`, and a metrics mapping containing an integer `"seed"` and
the requested metric. Lesson 52's `ExperimentResult` already has those fields.
A GPU-based runner changes only how the metrics are produced; the evaluator call
is unchanged.

## Measured results

Measured locally with Python 3.14.10 on Linux x86-64, using pinned
`mypy==2.4.1`. No NumPy, SciPy, provider, or GPU was used.

- `./verify.sh`: strict mypy reports no issues in **4 source files**;
  **28/28 tests pass**; two demo runs compare byte-identical; the script prints
  `Verification passed.`
- Demo verdicts (displayed values):

  | Scenario | Verdict | Improvement | Displayed p |
  | --- | --- | ---: | ---: |
  | `perplexity` | `improved` | `+3.58%` | `2.813e-11` |
  | `accuracy` | `regressed` | `-3.35%` | `2.071e-06` |
  | `throughput` | `noise` | `+0.32%` | `0.0012` |
  | `latency` | `noise` | `+3.85%` | `0.1161` |
  | `perplexity_failed` | `failed` | `n/a` | `n/a` |

  The throughput case clears significance but not the 2% practical threshold.
  The latency case clears the magnitude threshold but not the 5% significance
  threshold. Those are different noise paths.

- Statistical reference checks:

  | Check | Expected | Computed | Absolute error |
  | --- | ---: | ---: | ---: |
  | SciPy reference 1 (`t=0.4549717054410304`, `df=499`) | `0.6493274702088672` | `0.649327470208775` | `9.2e-14` |
  | SciPy reference 2 (`t=-5.879467544540889`, `df=499`) | `7.540777129099917e-09` | `7.540777129101158e-09` | `1.2e-21` |
  | Closed-form df-2 (`diffs=[1,2,3]`) | `0.07417990022744858` | `0.07417990022744851` | `6.9e-17` |

  The closed-form case also checks `t = 3.464101615137755`. These are
  measurements from the shipped test suite, not benchmark claims.

## Limitations

- **Paired-test assumptions.** The test assumes independent seed pairs and
  approximately normal differences. The evaluator does not test normality or
  independence; with small `n`, the test has low power.
- **No multiplicity correction.** Evaluating many hypotheses at a 5% threshold
  inflates the false-positive rate. Correcting across hypotheses is the
  orchestrator's responsibility.
- **Unique integer seeds required.** Missing, non-integer, or duplicate seeds
  raise `PairingError` instead of guessing a pairing.
- **No imputation.** Missing, non-finite, or invalid metrics produce `failed`.
  The evaluator never fills a value or drops an inconvenient pair.
- **Zero baseline mean is undefined.** Relative improvement needs a non-zero
  baseline; that case returns `failed` rather than infinity.
- **Two-sided only.** There is no one-sided alternative, confidence interval, or
  minimum-detectable-effect calculation.
- **Log means are geometric.** For `scale="log"`, `candidate_mean` and
  `baseline_mean` are means of natural logs. Exponentiating them yields
  geometric means, not raw arithmetic means.
- **NaN in failed records.** Failed verdicts use `NaN` means. Python and most
  scientific stacks accept that; strict JSON does not. Serialize failed records
  with a null/placeholder convention if the downstream store rejects `NaN`.
- **Floating-point determinism is platform-scoped.** The code uses no randomness
  or clock, but last-bit differences across Python builds and platforms are not
  claimed to disappear.
- **Synthetic fixtures are not benchmarks.** The demo metrics are hand-built to
  exercise verdict paths. They say nothing about model quality or latency.
- **No security boundary.** The evaluator trusts its in-memory records; it does
  not validate that a runner actually executed anything.

## References

1. [Result Evaluator capstone specification](https://aiengineeringfromscratch.com/learn/capstone-projects/result-evaluator) — required verdict shape, direction rules, log normalisation, pairing rule, and decision table.
2. [SciPy `ttest_rel` documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html) — paired-test definition, degrees of freedom, and the two published reference p values used in the tests.
3. [NIST/SEMATECH 7.3.1.1: Analysis of paired observations](https://www.itl.nist.gov/div898/handbook/prc/section3/prc311.htm) — paired differences, mean and sample standard deviation, and `n - 1` degrees of freedom.
4. [Wikipedia: Student's t-test](https://en.wikipedia.org/wiki/Student%27s_t-test) — paired-samples formulation and two-sided p-value interpretation.
5. [Numerical Recipes legacy `betai.c`](https://pages.astro.umd.edu/~ricotti/NEWWEB/teaching/ASTR415/InClassExamples/NR3/legacy/nr2/C_211/recipes/betai.c) — regularised incomplete beta and Lentz continued-fraction structure used by the p-value helper.

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Pedro Monteiro.
