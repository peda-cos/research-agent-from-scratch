"""UCB1 branch scheduling over parallel asyncio experiment slots.

The scheduler owns a hypothesis queue, per-branch UCB statistics, slot
occupancy, pruning, fan-out, budgets, and an audit trace. Experiments are
user-supplied asynchronous callables; the shipped runner is deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

DEFAULT_SLOTS = 3
DEFAULT_EXPLORATION_C = math.sqrt(2.0)
DEFAULT_PAPER_THRESHOLD = 0.7
DEFAULT_PRUNE_FLOOR = 0.2
DEFAULT_PRUNE_AFTER_RUNS = 3
DEFAULT_MAX_EXPERIMENTS = 24
DEFAULT_MAX_SECONDS = 5.0

TRACE_KINDS: tuple[str, ...] = ("pick", "dispatch", "result", "prune", "fan-out")
STOP_REASONS: tuple[str, ...] = ("queue_empty", "max_experiments", "max_seconds")


class SchedulerError(ValueError):
    """A contract, configuration, or participant protocol was violated."""


def _require_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise SchedulerError(f"{name} must be a string")
    text = value.strip()
    if not text:
        raise SchedulerError(f"{name} must not be empty")
    return text


def _require_int(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchedulerError(f"{name} must be an integer")
    if value < minimum:
        raise SchedulerError(f"{name} must be >= {minimum}")
    return value


def _require_finite_number(
    value: object, name: str, *, minimum: float | None = None
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchedulerError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise SchedulerError(f"{name} must be finite")
    if minimum is not None and number < minimum:
        raise SchedulerError(f"{name} must be >= {minimum}")
    return number


def _require_unit_number(value: object, name: str) -> float:
    number = _require_finite_number(value, name, minimum=0.0)
    if number > 1.0:
        raise SchedulerError(f"{name} must be <= 1")
    return number


def _freeze_mapping(mapping: Mapping[str, object], name: str) -> Mapping[str, object]:
    if not isinstance(mapping, Mapping):
        raise SchedulerError(f"{name} must be a mapping")
    copied: dict[str, object] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise SchedulerError(f"{name} keys must be strings")
        copied[key] = value
    return MappingProxyType(copied)


@dataclass(frozen=True, slots=True)
class Hypothesis:
    """One trial within a research branch."""

    id: str
    branch: str
    payload: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _require_text(self.id, "hypothesis id"))
        object.__setattr__(self, "branch", _require_text(self.branch, "hypothesis branch"))
        object.__setattr__(self, "payload", _freeze_mapping(self.payload, "hypothesis payload"))


@dataclass(frozen=True, slots=True)
class Result:
    """The outcome of one experiment, normalized onto a unit reward scale."""

    hypothesis_id: str
    branch: str
    reward: float
    payload: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "hypothesis_id", _require_text(self.hypothesis_id, "result hypothesis_id")
        )
        object.__setattr__(self, "branch", _require_text(self.branch, "result branch"))
        object.__setattr__(self, "reward", _require_unit_number(self.reward, "result reward"))
        object.__setattr__(self, "payload", _freeze_mapping(self.payload, "result payload"))


@dataclass(frozen=True, slots=True)
class BranchStats:
    """Completed-run statistics for one research branch."""

    branch: str
    runs: int = 0
    reward_sum: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "branch", _require_text(self.branch, "stats branch"))
        object.__setattr__(self, "runs", _require_int(self.runs, "stats runs", minimum=0))
        reward_sum = _require_finite_number(self.reward_sum, "stats reward_sum", minimum=0.0)
        object.__setattr__(self, "reward_sum", reward_sum)

    @property
    def mean_reward(self) -> float:
        if self.runs == 0:
            return 0.0
        return self.reward_sum / self.runs

    def with_reward(self, reward: float) -> BranchStats:
        return BranchStats(
            branch=self.branch,
            runs=self.runs + 1,
            reward_sum=self.reward_sum + _require_unit_number(reward, "reward"),
        )


def ucb_score(stats: BranchStats, *, total_runs: int, exploration_c: float) -> float:
    """Classic UCB1: untried branches are infinite, others are mean + bonus."""

    total = _require_int(total_runs, "total_runs", minimum=0)
    if total < stats.runs:
        raise SchedulerError("total_runs cannot be less than a branch's runs")
    exploration = _require_finite_number(exploration_c, "exploration_c", minimum=0.0)
    if stats.runs == 0:
        return math.inf
    bonus = exploration * math.sqrt(math.log(total) / stats.runs)
    return stats.mean_reward + bonus


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """One scheduling decision, with the UCB snapshot and slot occupancy."""

    seq: int
    kind: str
    branch: str | None
    hypothesis_id: str | None
    occupancy: int
    scores: Mapping[str, float]
    detail: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "seq", _require_int(self.seq, "event seq", minimum=1))
        if self.kind not in TRACE_KINDS:
            raise SchedulerError(f"event kind must be one of {TRACE_KINDS}")
        if self.branch is not None:
            object.__setattr__(self, "branch", _require_text(self.branch, "event branch"))
        if self.hypothesis_id is not None:
            object.__setattr__(
                self, "hypothesis_id", _require_text(self.hypothesis_id, "event hypothesis_id")
            )
        object.__setattr__(
            self, "occupancy", _require_int(self.occupancy, "event occupancy", minimum=0)
        )

        scores: dict[str, float] = {}
        if not isinstance(self.scores, Mapping):
            raise SchedulerError("event scores must be a mapping")
        for branch, value in self.scores.items():
            if not isinstance(branch, str) or not branch.strip():
                raise SchedulerError("event score branches must be non-empty strings")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SchedulerError("event scores must be numbers")
            score = float(value)
            if math.isnan(score) or score == -math.inf:
                raise SchedulerError("event scores must be finite or +inf")
            scores[branch] = score
        object.__setattr__(self, "scores", MappingProxyType(scores))
        object.__setattr__(self, "detail", _freeze_mapping(self.detail, "event detail"))


@dataclass(frozen=True, slots=True)
class PaperTrigger:
    """A one-per-branch signal that the paper-write stage should run."""

    branch: str
    mean_reward: float
    runs: int
    hypothesis_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "branch", _require_text(self.branch, "trigger branch"))
        object.__setattr__(
            self, "mean_reward", _require_unit_number(self.mean_reward, "trigger mean_reward")
        )
        object.__setattr__(self, "runs", _require_int(self.runs, "trigger runs", minimum=1))
        object.__setattr__(
            self, "hypothesis_id", _require_text(self.hypothesis_id, "trigger hypothesis_id")
        )


@dataclass(frozen=True, slots=True)
class BranchReport:
    """Final UCB state for one branch."""

    branch: str
    runs: int
    reward_sum: float
    mean_reward: float
    ucb: float
    pruned: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "branch", _require_text(self.branch, "report branch"))
        object.__setattr__(self, "runs", _require_int(self.runs, "report runs", minimum=0))
        object.__setattr__(
            self,
            "reward_sum",
            _require_finite_number(self.reward_sum, "report reward_sum", minimum=0.0),
        )
        object.__setattr__(
            self, "mean_reward", _require_unit_number(self.mean_reward, "report mean_reward")
        )
        ucb = _require_finite_number(self.ucb, "report ucb", minimum=0.0) if math.isfinite(
            self.ucb
        ) else float(self.ucb)
        if math.isnan(ucb) or ucb == -math.inf:
            raise SchedulerError("report ucb must be finite or +inf")
        object.__setattr__(self, "ucb", ucb)
        if not isinstance(self.pruned, bool):
            raise SchedulerError("report pruned must be a boolean")


@dataclass(frozen=True, slots=True)
class ScheduleReport:
    """The final scheduler state and its complete decision trace."""

    events: tuple[TraceEvent, ...]
    paper_triggers: tuple[PaperTrigger, ...]
    branches: Mapping[str, BranchReport]
    experiments_started: int
    experiments_run: int
    follow_ups_enqueued: int
    hypotheses_remaining: int
    stop_reason: str
    elapsed_s: float

    def __post_init__(self) -> None:
        events = tuple(self.events)
        triggers = tuple(self.paper_triggers)
        if not all(isinstance(event, TraceEvent) for event in events):
            raise SchedulerError("report events must be TraceEvent instances")
        if not all(isinstance(trigger, PaperTrigger) for trigger in triggers):
            raise SchedulerError("report triggers must be PaperTrigger instances")
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "paper_triggers", triggers)

        branches: dict[str, BranchReport] = {}
        if not isinstance(self.branches, Mapping):
            raise SchedulerError("report branches must be a mapping")
        for branch, value in self.branches.items():
            if not isinstance(branch, str) or not branch.strip():
                raise SchedulerError("report branch keys must be non-empty strings")
            if not isinstance(value, BranchReport):
                raise SchedulerError("report branch values must be BranchReport instances")
            branches[branch] = value
        object.__setattr__(self, "branches", MappingProxyType(branches))

        started = _require_int(self.experiments_started, "experiments_started", minimum=0)
        completed = _require_int(self.experiments_run, "experiments_run", minimum=0)
        if completed > started:
            raise SchedulerError("experiments_run cannot exceed experiments_started")
        object.__setattr__(self, "experiments_started", started)
        object.__setattr__(self, "experiments_run", completed)
        object.__setattr__(
            self,
            "follow_ups_enqueued",
            _require_int(self.follow_ups_enqueued, "follow_ups_enqueued", minimum=0),
        )
        object.__setattr__(
            self,
            "hypotheses_remaining",
            _require_int(self.hypotheses_remaining, "hypotheses_remaining", minimum=0),
        )
        if self.stop_reason not in STOP_REASONS:
            raise SchedulerError(f"stop_reason must be one of {STOP_REASONS}")
        object.__setattr__(
            self,
            "elapsed_s",
            _require_finite_number(self.elapsed_s, "elapsed_s", minimum=0.0),
        )
