"""Turn paired experiment runs into one deterministic verdict.

The evaluator compares a candidate configuration against a baseline on the same
seeds. It normalises log-scaled metrics, computes a direction-aware relative
improvement, runs a paired t test from scratch, and joins the two signals in a
fixed decision table.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

Direction = Literal["higher_is_better", "lower_is_better"]
Scale = Literal["linear", "log"]
VerdictLabel = Literal["improved", "regressed", "noise", "failed"]

HIGHER: Direction = "higher_is_better"
LOWER: Direction = "lower_is_better"
LINEAR: Scale = "linear"
LOG: Scale = "log"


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
