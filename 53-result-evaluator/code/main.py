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
from numbers import Integral, Real
from typing import Literal, Protocol

Direction = Literal["higher_is_better", "lower_is_better"]
Scale = Literal["linear", "log"]
VerdictLabel = Literal["improved", "regressed", "noise", "failed"]
Terminal = Literal["ok", "timeout", "oom", "crash"]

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


class _InvalidMetric(ValueError):
    """A run does not expose a usable value for the requested metric."""


_NoiseReason = Literal[
    "below_threshold",
    "no_change",
    "insufficient_seeds",
    "not_significant",
]


@dataclass(frozen=True, slots=True)
class _Decision:
    verdict: VerdictLabel
    noise_reason: _NoiseReason | None


class ExperimentResultLike(Protocol):
    """Structural subset of lesson 52's ExperimentResult."""

    @property
    def spec_id(self) -> str: ...

    @property
    def terminal(self) -> Terminal: ...

    @property
    def metrics(self) -> Mapping[str, object]: ...


@dataclass(frozen=True, slots=True)
class RunResult:
    """Concrete result record used by tests and the demo."""

    spec_id: str
    terminal: Terminal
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


def _log_gamma_ratio_large(a: float, b: float) -> float:
    """Return log(Gamma(a + b) / Gamma(a)) for large a and small b."""

    ratio = b / a
    correction = -b / (12.0 * a * (a + b))
    return (
        b * math.log(a)
        + (a + b - 0.5) * math.log1p(ratio)
        - b
        + correction
    )


def _log_beta(a: float, b: float) -> float:
    if a >= 1.0e6 and b <= a * 1.0e-3:
        return math.lgamma(b) - _log_gamma_ratio_large(a, b)
    if b >= 1.0e6 and a <= b * 1.0e-3:
        return math.lgamma(a) - _log_gamma_ratio_large(b, a)
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _regularized_incomplete_beta_xy(
    a: float, b: float, x: float, y: float
) -> float:
    if x <= 0.0:
        return 0.0
    if y <= 0.0:
        return 1.0
    log_x = math.log1p(-y) if x >= 0.5 else math.log(x)
    log_y = math.log1p(-x) if y >= 0.5 else math.log(y)
    log_front = -_log_beta(a, b) + a * log_x + b * log_y
    try:
        front = math.exp(log_front)
    except OverflowError as exc:
        raise RuntimeError("incomplete beta front overflowed") from exc
    if x < (a + 1.0) / (a + b + 2.0):
        value = front * _beta_continued_fraction(a, b, x) / a
    else:
        value = 1.0 - front * _beta_continued_fraction(b, a, y) / b
    if not math.isfinite(value):
        raise RuntimeError("incomplete beta evaluation produced a non-finite value")
    return min(1.0, max(0.0, value))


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
    return _regularized_incomplete_beta_xy(a, b, x, 1.0 - x)


def two_sided_p(t_stat: float, df: float) -> float:
    """Return the two-sided p value for a t statistic with df degrees of freedom."""

    if math.isnan(t_stat) or not math.isfinite(df) or df <= 0.0:
        raise ValueError("t_stat must not be NaN and df must be positive and finite")
    if math.isinf(t_stat):
        return 0.0
    if t_stat == 0.0:
        return 1.0
    r = abs(t_stat) / math.sqrt(df)
    if r > 1.0:
        inverse = 1.0 / r
        x = inverse * inverse / (1.0 + inverse * inverse)
        y = 1.0 / (1.0 + inverse * inverse)
    else:
        r_squared = r * r
        x = 1.0 / (1.0 + r_squared)
        y = r_squared * x
    return _regularized_incomplete_beta_xy(df / 2.0, 0.5, x, y)


def paired_t_test(
    candidate: Sequence[float],
    baseline: Sequence[float],
) -> tuple[float | None, float | None]:
    """Run a two-sided paired t test over aligned candidate and baseline values."""

    if len(candidate) != len(baseline):
        raise ValueError("candidate and baseline must have the same length")

    n = len(candidate)
    diffs: list[float] = []
    for c, b in zip(candidate, baseline):
        try:
            diff = float(c) - float(b)
        except (OverflowError, ValueError) as exc:
            raise ValueError("candidate and baseline values must be finite") from exc
        if not math.isfinite(diff):
            raise ValueError("candidate and baseline values must be finite")
        diffs.append(diff)
    if n < 2:
        return None, None

    first = diffs[0]
    if diffs.count(first) == n:
        if first == 0.0:
            return 0.0, 1.0
        return math.copysign(math.inf, first), 0.0

    max_abs = max(abs(diff) for diff in diffs)
    normalized = [diff / max_abs for diff in diffs]
    mean_norm = math.fsum(normalized) / n
    deviation_sq = math.fsum((value - mean_norm) ** 2 for value in normalized)
    standard_error_norm = math.sqrt(deviation_sq / (n - 1) / n)
    if standard_error_norm == 0.0:
        if mean_norm == 0.0:
            return 0.0, 1.0
        return math.copysign(math.inf, mean_norm), 0.0

    t_stat = mean_norm / standard_error_norm
    p_value = two_sided_p(t_stat, n - 1)
    if not math.isfinite(p_value) or not 0.0 <= p_value <= 1.0:
        raise ValueError("paired t test produced an invalid p-value")
    return t_stat, p_value


def relative_improvement(
    candidate_mean: float,
    baseline_mean: float,
    direction: Direction,
) -> float:
    """Return signed relative improvement in the metric's preferred direction."""

    if direction not in (HIGHER, LOWER):
        raise ValueError(f"unknown direction: {direction!r}")
    if not (math.isfinite(candidate_mean) and math.isfinite(baseline_mean)):
        raise ValueError("candidate and baseline means must be finite")
    if baseline_mean == 0.0:
        raise ValueError("baseline mean is zero; relative improvement is undefined")

    if direction == HIGHER:
        ratio = (candidate_mean - baseline_mean) / abs(baseline_mean)
    else:
        ratio = (baseline_mean - candidate_mean) / abs(baseline_mean)
    if not math.isfinite(ratio):
        raise ValueError("relative improvement is non-finite")
    return ratio


def _scaled_mean(values: Sequence[float]) -> float:
    scale = max(abs(value) for value in values)
    if scale == 0.0:
        return 0.0
    return scale * (math.fsum(value / scale for value in values) / len(values))


def _format_p(value: float | None) -> str:
    if value is None:
        return "n/a"
    if 0.0 < value < 1e-4:
        return f"{value:.3e}"
    return f"{value:.4f}"


class Evaluator:
    """Join normalisation, improvement, and a paired test into one verdict."""

    def __init__(
        self,
        significance_threshold: float = 0.05,
        improvement_threshold: float = 0.02,
    ) -> None:
        if (
            not math.isfinite(significance_threshold)
            or significance_threshold < 0.0
            or significance_threshold > 1.0
        ):
            raise ValueError("significance_threshold must be finite and in [0, 1]")
        if not math.isfinite(improvement_threshold) or improvement_threshold < 0.0:
            raise ValueError("improvement_threshold must be finite and non-negative")

        self.significance_threshold = significance_threshold
        self.improvement_threshold = improvement_threshold

    def evaluate(
        self,
        hypothesis_id: int,
        metric_spec: MetricSpec,
        candidates: Sequence[ExperimentResultLike],
        baselines: Sequence[ExperimentResultLike],
    ) -> Verdict:
        terminal_failure = self._terminal_failure(candidates, baselines)
        if terminal_failure is not None:
            return self._failed_verdict(hypothesis_id, metric_spec, terminal_failure)

        pairs = self._pair_by_seed(candidates, baselines)
        try:
            candidate_values, baseline_values = self._metric_values(metric_spec, pairs)
        except _InvalidMetric as exc:
            return self._failed_verdict(hypothesis_id, metric_spec, str(exc))

        n = len(candidate_values)
        try:
            candidate_mean = _scaled_mean(candidate_values)
            baseline_mean = _scaled_mean(baseline_values)
            improvement = relative_improvement(
                candidate_mean,
                baseline_mean,
                metric_spec.direction,
            )
            _, p_value = paired_t_test(candidate_values, baseline_values)
            if p_value is not None and (
                not math.isfinite(p_value) or not 0.0 <= p_value <= 1.0
            ):
                raise ValueError("paired t test produced an invalid p-value")
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            return self._failed_verdict(hypothesis_id, metric_spec, str(exc))

        decision = self._classify(improvement, p_value)
        rationale = self._rationale(
            metric_spec,
            decision,
            improvement,
            p_value,
            n,
        )

        return Verdict(
            hypothesis_id=hypothesis_id,
            metric=metric_spec.name,
            direction=metric_spec.direction,
            scale=metric_spec.scale,
            candidate_mean=candidate_mean,
            baseline_mean=baseline_mean,
            improvement=improvement,
            p_value=p_value,
            significance_threshold=self.significance_threshold,
            improvement_threshold=self.improvement_threshold,
            verdict=decision.verdict,
            rationale=rationale,
        )

    def _classify(
        self,
        improvement: float,
        p_value: float | None,
    ) -> _Decision:
        if abs(improvement) < self.improvement_threshold:
            return _Decision("noise", "below_threshold")
        if improvement == 0.0:
            return _Decision("noise", "no_change")
        if p_value is None:
            return _Decision("noise", "insufficient_seeds")
        if p_value > self.significance_threshold:
            return _Decision("noise", "not_significant")
        if improvement > 0.0:
            return _Decision("improved", None)
        return _Decision("regressed", None)

    def _rationale(
        self,
        metric_spec: MetricSpec,
        decision: _Decision,
        improvement: float,
        p_value: float | None,
        n: int,
    ) -> str:
        magnitude = abs(improvement)
        p_text = _format_p(p_value)

        if decision.verdict == "improved":
            return (
                f"{metric_spec.name} improved by {magnitude:.2%} "
                f"(p={p_text}, n={n})."
            )
        if decision.verdict == "regressed":
            return (
                f"{metric_spec.name} regressed by {magnitude:.2%} "
                f"(p={p_text}, n={n})."
            )
        if decision.noise_reason == "below_threshold":
            return (
                f"{metric_spec.name} changed by {magnitude:.2%}, below the "
                f"{self.improvement_threshold:.2%} improvement threshold "
                f"(p={p_text}, n={n})."
            )
        if decision.noise_reason == "no_change":
            return (
                f"{metric_spec.name} showed no change (0.00%, "
                f"p={p_text}, n={n})."
            )
        if decision.noise_reason == "insufficient_seeds":
            seed_word = "seed" if n == 1 else "seeds"
            return (
                f"{metric_spec.name} changed by {magnitude:.2%} but only {n} "
                f"paired {seed_word} available; a p-value needs at least 2."
            )
        return (
            f"{metric_spec.name} changed by {magnitude:.2%} but p={p_text} "
            f"exceeds the {self.significance_threshold:.2%} significance "
            f"threshold (n={n})."
        )

    def _failed_verdict(
        self,
        hypothesis_id: int,
        metric_spec: MetricSpec,
        reason: str,
    ) -> Verdict:
        return Verdict(
            hypothesis_id=hypothesis_id,
            metric=metric_spec.name,
            direction=metric_spec.direction,
            scale=metric_spec.scale,
            candidate_mean=math.nan,
            baseline_mean=math.nan,
            improvement=0.0,
            p_value=None,
            significance_threshold=self.significance_threshold,
            improvement_threshold=self.improvement_threshold,
            verdict="failed",
            rationale=f"no {metric_spec.name} verdict: {reason}.",
        )

    @staticmethod
    def _terminal_failure(
        candidates: Sequence[ExperimentResultLike],
        baselines: Sequence[ExperimentResultLike],
    ) -> str | None:
        for role, results in (("candidate", candidates), ("baseline", baselines)):
            for result in results:
                if result.terminal != "ok":
                    return (
                        f"{role} run {result.spec_id!r} ended "
                        f"{result.terminal!r}, expected 'ok'"
                    )
        return None

    @staticmethod
    def _pair_by_seed(
        candidates: Sequence[ExperimentResultLike],
        baselines: Sequence[ExperimentResultLike],
    ) -> list[tuple[int, ExperimentResultLike, ExperimentResultLike]]:
        candidate_by_seed = Evaluator._index_by_seed(candidates, "candidate")
        baseline_by_seed = Evaluator._index_by_seed(baselines, "baseline")

        if not candidate_by_seed and not baseline_by_seed:
            raise PairingError("no paired runs: both result lists are empty")

        if candidate_by_seed.keys() != baseline_by_seed.keys():
            candidate_only = sorted(
                set(candidate_by_seed) - set(baseline_by_seed)
            )
            baseline_only = sorted(
                set(baseline_by_seed) - set(candidate_by_seed)
            )
            raise PairingError(
                f"seed sets differ: candidate-only {candidate_only}, "
                f"baseline-only {baseline_only}"
            )

        return [
            (seed, candidate_by_seed[seed], baseline_by_seed[seed])
            for seed in sorted(candidate_by_seed)
        ]

    @staticmethod
    def _index_by_seed(
        results: Sequence[ExperimentResultLike],
        role: str,
    ) -> dict[int, ExperimentResultLike]:
        index: dict[int, ExperimentResultLike] = {}
        for result in results:
            metrics = result.metrics
            if "seed" not in metrics:
                raise PairingError(
                    f"{role} run {result.spec_id!r} has no 'seed' metric"
                )
            raw_seed = metrics["seed"]
            if isinstance(raw_seed, bool) or not isinstance(raw_seed, Integral):
                raise PairingError(
                    f"{role} run {result.spec_id!r} has no integer metrics['seed']"
                )
            seed = int(raw_seed)
            if seed in index:
                raise PairingError(f"duplicate {role} seed {seed}")
            index[seed] = result
        return index

    @staticmethod
    def _metric_values(
        metric_spec: MetricSpec,
        pairs: Sequence[tuple[int, ExperimentResultLike, ExperimentResultLike]],
    ) -> tuple[list[float], list[float]]:
        candidate_values: list[float] = []
        baseline_values: list[float] = []
        metric_name = metric_spec.name
        is_log = metric_spec.scale == LOG
        read_metric = Evaluator._read_metric

        for seed, candidate, baseline in pairs:
            candidate_value = read_metric(
                candidate,
                metric_name,
                seed,
                "candidate",
            )
            baseline_value = read_metric(
                baseline,
                metric_name,
                seed,
                "baseline",
            )

            if is_log:
                if candidate_value <= 0.0:
                    raise _InvalidMetric(
                        f"candidate run {candidate.spec_id!r} seed {seed} has a "
                        f"non-positive {metric_name!r} value for log scale"
                    )
                if baseline_value <= 0.0:
                    raise _InvalidMetric(
                        f"baseline run {baseline.spec_id!r} seed {seed} has a "
                        f"non-positive {metric_name!r} value for log scale"
                    )
                candidate_value = math.log(candidate_value)
                baseline_value = math.log(baseline_value)

            candidate_values.append(candidate_value)
            baseline_values.append(baseline_value)

        return candidate_values, baseline_values

    @staticmethod
    def _read_metric(
        result: ExperimentResultLike,
        metric_name: str,
        seed: int,
        role: str,
    ) -> float:
        metrics = result.metrics
        try:
            raw_value = metrics[metric_name]
        except KeyError:
            raise _InvalidMetric(
                f"{role} run {result.spec_id!r} seed {seed} has no "
                f"{metric_name!r} metric"
            ) from None
        if isinstance(raw_value, bool) or not isinstance(raw_value, Real):
            raise _InvalidMetric(
                f"{role} run {result.spec_id!r} seed {seed} has a non-numeric "
                f"{metric_name!r} value"
            )

        try:
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError):
            raise _InvalidMetric(
                f"{role} run {result.spec_id!r} seed {seed} has an unreadable "
                f"{metric_name!r} value"
            ) from None

        if not math.isfinite(value):
            raise _InvalidMetric(
                f"{role} run {result.spec_id!r} seed {seed} has a non-finite "
                f"{metric_name!r} value"
            )
        return value


def _runs_for(prefix: str, metric: str, values: Sequence[float]) -> list[RunResult]:
    return [
        RunResult(
            spec_id=f"{prefix}{index}",
            terminal="ok",
            metrics={"seed": index, metric: value},
        )
        for index, value in enumerate(values, start=1)
    ]


@dataclass(frozen=True, slots=True)
class _DemoCase:
    hypothesis_id: int
    name: str
    metric_spec: MetricSpec
    candidates: list[RunResult]
    baselines: list[RunResult]


def _demo_cases() -> list[_DemoCase]:
    return [
        _DemoCase(
            1,
            "perplexity",
            MetricSpec("perplexity", direction=LOWER, scale=LOG),
            _runs_for(
                "candidate",
                "perplexity",
                [28.0, 28.5, 28.2, 28.9, 28.4, 29.1, 28.3, 28.8],
            ),
            _runs_for(
                "baseline",
                "perplexity",
                [32.0, 32.4, 31.8, 32.6, 32.2, 32.8, 32.1, 32.5],
            ),
        ),
        _DemoCase(
            2,
            "accuracy",
            MetricSpec("accuracy", direction=HIGHER),
            _runs_for(
                "candidate",
                "accuracy",
                [0.780, 0.805, 0.790, 0.815, 0.775, 0.800],
            ),
            _runs_for(
                "baseline",
                "accuracy",
                [0.810, 0.830, 0.820, 0.840, 0.800, 0.830],
            ),
        ),
        _DemoCase(
            3,
            "throughput",
            MetricSpec("throughput", direction=HIGHER),
            _runs_for(
                "candidate",
                "throughput",
                [100.5, 102.4, 98.3, 101.2, 99.2, 100.3],
            ),
            _runs_for(
                "baseline",
                "throughput",
                [100.0, 102.0, 98.0, 101.0, 99.0, 100.0],
            ),
        ),
        _DemoCase(
            4,
            "latency",
            MetricSpec("latency", direction=LOWER),
            _runs_for(
                "candidate",
                "latency",
                [96.0, 118.0, 80.0, 112.0, 94.0],
            ),
            _runs_for(
                "baseline",
                "latency",
                [100.0, 120.0, 90.0, 110.0, 100.0],
            ),
        ),
        _DemoCase(
            5,
            "perplexity_failed",
            MetricSpec("perplexity", direction=LOWER, scale=LOG),
            [RunResult("exp_failed", "timeout", {"seed": 1})],
            _runs_for("baseline", "perplexity", [32.0]),
        ),
    ]


def _print_verdict(name: str, verdict: Verdict) -> None:
    improvement_text = (
        "n/a"
        if verdict.verdict == "failed"
        else f"{verdict.improvement:+.2%}"
    )
    candidate_mean_text = (
        "n/a"
        if math.isnan(verdict.candidate_mean)
        else f"{verdict.candidate_mean:.6f}"
    )
    baseline_mean_text = (
        "n/a"
        if math.isnan(verdict.baseline_mean)
        else f"{verdict.baseline_mean:.6f}"
    )
    print(
        f"{name}: verdict={verdict.verdict} "
        f"improvement={improvement_text} "
        f"p={_format_p(verdict.p_value)} "
        f"candidate_mean={candidate_mean_text} "
        f"baseline_mean={baseline_mean_text}"
    )
    print(f"  rationale: {verdict.rationale}")


def main() -> int:
    evaluator = Evaluator()

    print("Result Evaluator demo")
    labels: list[VerdictLabel] = []
    for case in _demo_cases():
        verdict = evaluator.evaluate(
            case.hypothesis_id,
            case.metric_spec,
            case.candidates,
            case.baselines,
        )
        labels.append(verdict.verdict)
        _print_verdict(case.name, verdict)

    expected: list[VerdictLabel] = [
        "improved",
        "regressed",
        "noise",
        "noise",
        "failed",
    ]
    return 0 if labels == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
