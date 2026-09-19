"""Turn paired experiment runs into one deterministic verdict.

The evaluator compares a candidate configuration against a baseline on the same
seeds. It normalises log-scaled metrics, computes a direction-aware relative
improvement, runs a paired t test from scratch, and joins the two signals in a
fixed decision table.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

Direction = Literal["higher_is_better", "lower_is_better"]
Scale = Literal["linear", "log"]
VerdictLabel = Literal["improved", "regressed", "noise", "failed"]

HIGHER: Direction = "higher_is_better"
LOWER: Direction = "lower_is_better"
LINEAR: Scale = "linear"
LOG: Scale = "log"

_BETA_MAX_ITERATIONS = 200
_BETA_EPSILON = 3.0e-14
_BETA_FPMIN = 1.0e-300


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """Description of one metric's improvement direction and scale."""

    name: str
    direction: Direction
    scale: Scale = "linear"

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("metric name must be non-empty")
        if self.direction not in (HIGHER, LOWER):
            raise ValueError("direction must be 'higher_is_better' or 'lower_is_better'")
        if self.scale not in (LINEAR, LOG):
            raise ValueError("scale must be 'linear' or 'log'")


@dataclass(frozen=True, slots=True)
class Verdict:
    """The one-line conclusion the orchestrator attaches to a hypothesis."""

    hypothesis_id: int
    metric: str
    direction: Direction
    scale: Scale
    candidate_mean: float
    baseline_mean: float
    improvement: float
    p_value: float | None
    significance_threshold: float
    improvement_threshold: float
    verdict: VerdictLabel
    rationale: str


class PairingError(ValueError):
    """Candidate and baseline runs cannot be matched by seed."""


class ExperimentResultLike(Protocol):
    """Structural subset of lesson 52's ExperimentResult."""

    @property
    def spec_id(self) -> str: ...

    @property
    def terminal(self) -> str: ...

    @property
    def metrics(self) -> Mapping[str, object]: ...


@dataclass(frozen=True, slots=True)
class RunResult:
    """Concrete result record used by tests and the demo."""

    spec_id: str
    terminal: str
    metrics: dict[str, object]


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Evaluate the incomplete-beta continued fraction with Lentz's method."""

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _BETA_FPMIN:
        d = _BETA_FPMIN
    d = 1.0 / d
    h = d

    for m in range(1, _BETA_MAX_ITERATIONS + 1):
        m2 = 2 * m

        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETA_FPMIN:
            d = _BETA_FPMIN
        c = 1.0 + aa / c
        if abs(c) < _BETA_FPMIN:
            c = _BETA_FPMIN
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETA_FPMIN:
            d = _BETA_FPMIN
        c = 1.0 + aa / c
        if abs(c) < _BETA_FPMIN:
            c = _BETA_FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta

        if abs(delta - 1.0) < _BETA_EPSILON:
            return h

    raise RuntimeError("incomplete beta continued fraction did not converge")


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Return the regularised incomplete beta function I_x(a, b)."""

    if not (math.isfinite(a) and math.isfinite(b)) or a <= 0.0 or b <= 0.0:
        raise ValueError("a and b must be positive finite numbers")
    if not math.isfinite(x) or x < 0.0 or x > 1.0:
        raise ValueError("x must be finite and in [0, 1]")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0

    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        value = front * _beta_continued_fraction(a, b, x) / a
    else:
        value = 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, value))


def two_sided_p(t_stat: float, df: float) -> float:
    """Return the two-sided p value for a t statistic with df degrees of freedom."""

    if math.isnan(t_stat) or not math.isfinite(df) or df <= 0.0:
        raise ValueError("t_stat must not be NaN and df must be positive and finite")
    if math.isinf(t_stat):
        return 0.0
    x = df / (df + t_stat * t_stat)
    return regularized_incomplete_beta(df / 2.0, 0.5, x)


def paired_t_test(
    candidate: Sequence[float],
    baseline: Sequence[float],
) -> tuple[float | None, float | None]:
    """Run a two-sided paired t test over aligned candidate and baseline values."""

    if len(candidate) != len(baseline):
        raise ValueError("candidate and baseline must have the same length")

    n = len(candidate)
    diffs = [float(c) - float(b) for c, b in zip(candidate, baseline)]
    if not all(math.isfinite(diff) for diff in diffs):
        raise ValueError("candidate and baseline values must be finite")
    if n < 2:
        return None, None

    mean = math.fsum(diffs) / n
    variance = math.fsum((diff - mean) ** 2 for diff in diffs) / (n - 1)
    standard_error = math.sqrt(variance / n)

    if standard_error == 0.0:
        if mean == 0.0:
            return 0.0, 1.0
        return math.copysign(math.inf, mean), 0.0

    t_stat = mean / standard_error
    return t_stat, two_sided_p(t_stat, n - 1)


def relative_improvement(
    candidate_mean: float,
    baseline_mean: float,
    direction: Direction,
) -> float:
    """Return signed relative improvement in the metric's preferred direction."""

    if not (math.isfinite(candidate_mean) and math.isfinite(baseline_mean)):
        raise ValueError("candidate and baseline means must be finite")
    if baseline_mean == 0.0:
        raise ValueError("baseline mean is zero; relative improvement is undefined")

    if direction == HIGHER:
        return (candidate_mean - baseline_mean) / abs(baseline_mean)
    return (baseline_mean - candidate_mean) / abs(baseline_mean)
