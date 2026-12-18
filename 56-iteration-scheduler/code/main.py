"""UCB1 branch scheduling over parallel asyncio experiment slots.

The scheduler owns a hypothesis queue, per-branch UCB statistics, slot
occupancy, pruning, fan-out, budgets, and an audit trace. Experiments are
user-supplied asynchronous callables; the shipped runner is deterministic.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import tempfile
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal, TypeAlias, TypedDict, get_args

logger = logging.getLogger(__name__)

DEFAULT_SLOTS = 3
DEFAULT_EXPLORATION_C = math.sqrt(2.0)
DEFAULT_PAPER_THRESHOLD = 0.7
DEFAULT_PRUNE_FLOOR = 0.2
DEFAULT_PRUNE_AFTER_RUNS = 3
DEFAULT_MAX_EXPERIMENTS = 24
DEFAULT_MAX_SECONDS = 5.0

TraceKind = Literal["pick", "dispatch", "result", "prune", "fan-out"]
StopReason = Literal["queue_empty", "max_experiments", "max_seconds"]

TRACE_KINDS: tuple[TraceKind, ...] = get_args(TraceKind)
STOP_REASONS: tuple[StopReason, ...] = get_args(StopReason)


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
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise SchedulerError(f"{name} must be finite") from exc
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
    kind: TraceKind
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
        if isinstance(self.ucb, bool) or not isinstance(self.ucb, (int, float)):
            raise SchedulerError("report ucb must be a number")
        ucb = float(self.ucb)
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
    stop_reason: StopReason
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

    def failed_experiments(self) -> tuple[tuple[str | None, str], ...]:
        return tuple(
            (event.hypothesis_id, str(event.detail.get("error", "")))
            for event in self.events
            if event.kind == "result" and event.detail.get("failed") is True
        )


ExperimentRunner: TypeAlias = Callable[[Hypothesis], Awaitable[Result]]
Expander: TypeAlias = Callable[[Result], Sequence[Hypothesis]]


class SchedulerConfigDict(TypedDict):
    slots: int
    exploration_c: float
    paper_threshold: float
    prune_floor: float
    prune_after_runs: int
    max_experiments: int
    max_seconds: float


async def _cancel_pending(tasks: list[asyncio.Task[Result]]) -> None:
    if not tasks:
        return
    for task in tasks:
        task.cancel()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException) and not isinstance(
            result, asyncio.CancelledError
        ):
            logger.warning("scheduler task failed during cleanup: %r", result)


@dataclass(slots=True)
class _RunState:
    scheduler: IterationScheduler
    tasks: dict[asyncio.Task[Result], tuple[Hypothesis, int]]
    in_flight: dict[str, int]
    events: list[TraceEvent]
    paper_triggers: list[PaperTrigger]
    started: int = 0
    completed: int = 0
    dispatch_sequence: int = 0
    event_sequence: int = 0
    follow_ups: int = 0
    stop_reason: StopReason | None = None
    _scores: dict[str, float] | None = None

    def scores(self) -> dict[str, float]:
        if self._scores is None:
            self._scores = self.scheduler._current_scores()
        return self._scores

    def emit(
        self,
        kind: TraceKind,
        branch: str | None,
        hypothesis_id: str | None,
        detail: Mapping[str, object],
    ) -> None:
        self.event_sequence += 1
        self.events.append(
            TraceEvent(
                seq=self.event_sequence,
                kind=kind,
                branch=branch,
                hypothesis_id=hypothesis_id,
                occupancy=len(self.tasks),
                scores=self.scores(),
                detail=detail,
            )
        )

    def dispatch(self, branch: str, hypothesis: Hypothesis, score: float) -> None:
        scheduler = self.scheduler
        self.emit(
            "pick",
            branch,
            hypothesis.id,
            {"ucb": score, "queue_depth": len(scheduler._queues[branch])},
        )
        task = asyncio.create_task(scheduler._run_hypothesis(hypothesis))
        self.tasks[task] = (hypothesis, self.dispatch_sequence)
        self.dispatch_sequence += 1
        self.started += 1
        self.in_flight[branch] += 1
        self.emit(
            "dispatch",
            branch,
            hypothesis.id,
            {"experiments_started": self.started},
        )

    def record_result(
        self,
        hypothesis: Hypothesis,
        result: Result,
        failed: bool,
    ) -> None:
        scheduler = self.scheduler
        self.completed += 1
        stats = scheduler._stats[result.branch].with_reward(result.reward)
        scheduler._stats[result.branch] = stats
        self._scores = None
        detail: dict[str, object] = {
            "reward": result.reward,
            "runs": stats.runs,
            "mean_reward": stats.mean_reward,
            "failed": failed,
        }
        if failed:
            detail["error"] = result.payload.get("error", "")
        self.emit("result", result.branch, result.hypothesis_id, detail)

        pruned_now = False
        if (
            stats.runs >= scheduler._prune_after_runs
            and stats.mean_reward < scheduler._prune_floor
            and result.branch not in scheduler._pruned
        ):
            scheduler._pruned.add(result.branch)
            dropped = len(scheduler._queues[result.branch])
            scheduler._queues[result.branch].clear()
            self.emit(
                "prune",
                result.branch,
                result.hypothesis_id,
                {
                    "mean_reward": stats.mean_reward,
                    "runs": stats.runs,
                    "dropped_hypotheses": dropped,
                },
            )
            pruned_now = True

        paper_now = False
        if (
            not pruned_now
            and result.branch not in scheduler._pruned
            and stats.mean_reward >= scheduler._paper_threshold
            and result.branch not in scheduler._triggered_branches
        ):
            scheduler._triggered_branches.add(result.branch)
            self.paper_triggers.append(
                PaperTrigger(
                    branch=result.branch,
                    mean_reward=stats.mean_reward,
                    runs=stats.runs,
                    hypothesis_id=result.hypothesis_id,
                )
            )
            paper_now = True

        follow_count = 0
        expander = scheduler._expander
        if (
            not pruned_now
            and result.branch not in scheduler._pruned
            and expander is not None
            and result.reward > scheduler._paper_threshold
        ):
            produced = expander(result)
            follow_ups_batch = scheduler._validated_follow_ups(result, produced)
            for follow_up in follow_ups_batch:
                scheduler._queues[result.branch].append(follow_up)
                scheduler._seen_ids.add(follow_up.id)
            follow_count = len(follow_ups_batch)
            self.follow_ups += follow_count

        if paper_now or follow_count:
            self.emit(
                "fan-out",
                result.branch,
                result.hypothesis_id,
                {
                    "paper_trigger": paper_now,
                    "follow_ups": follow_count,
                },
            )

    def finish(self, elapsed_s: float) -> ScheduleReport:
        scheduler = self.scheduler
        stop_reason: StopReason = (
            "queue_empty" if self.stop_reason is None else self.stop_reason
        )
        scores = self.scores()
        branches: dict[str, BranchReport] = {}
        for branch_name in scheduler._branch_order:
            stats = scheduler._stats[branch_name]
            branches[branch_name] = BranchReport(
                branch=branch_name,
                runs=stats.runs,
                reward_sum=stats.reward_sum,
                mean_reward=stats.mean_reward,
                ucb=scores[branch_name],
                pruned=branch_name in scheduler._pruned,
            )
        return ScheduleReport(
            events=tuple(self.events),
            paper_triggers=tuple(self.paper_triggers),
            branches=branches,
            experiments_started=self.started,
            experiments_run=self.completed,
            follow_ups_enqueued=self.follow_ups,
            hypotheses_remaining=sum(
                len(queue) for queue in scheduler._queues.values()
            ),
            stop_reason=stop_reason,
            elapsed_s=elapsed_s,
        )


class IterationScheduler:
    """A single-use scheduler over a hypothesis queue and parallel slots."""

    def __init__(
        self,
        hypotheses: Iterable[Hypothesis],
        runner: ExperimentRunner,
        *,
        slots: int = DEFAULT_SLOTS,
        exploration_c: float = DEFAULT_EXPLORATION_C,
        paper_threshold: float = DEFAULT_PAPER_THRESHOLD,
        prune_floor: float = DEFAULT_PRUNE_FLOOR,
        prune_after_runs: int = DEFAULT_PRUNE_AFTER_RUNS,
        max_experiments: int = DEFAULT_MAX_EXPERIMENTS,
        max_seconds: float = DEFAULT_MAX_SECONDS,
        expander: Expander | None = None,
    ) -> None:
        if not callable(runner):
            raise SchedulerError("runner must be callable")
        if expander is not None and not callable(expander):
            raise SchedulerError("expander must be callable or None")

        self._runner = runner
        self._expander = expander
        self._slots = _require_int(slots, "slots", minimum=1)
        self._exploration_c = _require_finite_number(
            exploration_c, "exploration_c", minimum=0.0
        )
        self._paper_threshold = _require_unit_number(paper_threshold, "paper_threshold")
        self._prune_floor = _require_unit_number(prune_floor, "prune_floor")
        self._prune_after_runs = _require_int(
            prune_after_runs, "prune_after_runs", minimum=1
        )
        self._max_experiments = _require_int(
            max_experiments, "max_experiments", minimum=0
        )
        self._max_seconds = _require_finite_number(
            max_seconds, "max_seconds", minimum=0.0
        )

        self._queues: dict[str, deque[Hypothesis]] = {}
        self._branch_order: list[str] = []
        self._stats: dict[str, BranchStats] = {}
        self._seen_ids: set[str] = set()
        self._pruned: set[str] = set()
        self._triggered_branches: set[str] = set()
        self._run_called = False

        for hypothesis in hypotheses:
            if not isinstance(hypothesis, Hypothesis):
                raise SchedulerError("all queued hypotheses must be Hypothesis instances")
            if hypothesis.id in self._seen_ids:
                raise SchedulerError(f"duplicate hypothesis id: {hypothesis.id}")
            self._seen_ids.add(hypothesis.id)
            if hypothesis.branch not in self._queues:
                self._queues[hypothesis.branch] = deque()
                self._branch_order.append(hypothesis.branch)
                self._stats[hypothesis.branch] = BranchStats(hypothesis.branch)
            self._queues[hypothesis.branch].append(hypothesis)
        self._initial_hypotheses = sum(
            len(queue) for queue in self._queues.values()
        )

    @property
    def initial_hypotheses(self) -> int:
        return self._initial_hypotheses

    def config_snapshot(self) -> SchedulerConfigDict:
        return SchedulerConfigDict(
            slots=self._slots,
            exploration_c=self._exploration_c,
            paper_threshold=self._paper_threshold,
            prune_floor=self._prune_floor,
            prune_after_runs=self._prune_after_runs,
            max_experiments=self._max_experiments,
            max_seconds=self._max_seconds,
        )

    def _current_scores(self) -> dict[str, float]:
        total_runs = sum(stats.runs for stats in self._stats.values())
        return {
            branch: ucb_score(
                self._stats[branch],
                total_runs=total_runs,
                exploration_c=self._exploration_c,
            )
            for branch in self._branch_order
        }

    def _resolve_task_result(
        self,
        task: asyncio.Task[Result],
        hypothesis: Hypothesis,
    ) -> tuple[Result, bool]:
        failed = False
        try:
            result = task.result()
        except Exception as exc:
            failed = True
            result = Result(
                hypothesis_id=hypothesis.id,
                branch=hypothesis.branch,
                reward=0.0,
                payload={
                    "failed": True,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
        return self._validate_result(result, hypothesis), failed

    async def run(self) -> ScheduleReport:
        """Drive the queue until a budget or the queue is exhausted."""

        if self._run_called:
            raise SchedulerError("an IterationScheduler can only be run once")
        self._run_called = True

        loop = asyncio.get_running_loop()
        started_at = loop.time()
        deadline = started_at + self._max_seconds
        state = _RunState(
            scheduler=self,
            tasks={},
            in_flight={branch: 0 for branch in self._branch_order},
            events=[],
            paper_triggers=[],
        )

        try:
            while True:
                while len(state.tasks) < self._slots:
                    if state.started >= self._max_experiments:
                        if state.stop_reason is None:
                            state.stop_reason = "max_experiments"
                        break
                    if loop.time() >= deadline:
                        if state.stop_reason is None:
                            state.stop_reason = "max_seconds"
                        break
                    choice = self._pick(state.in_flight, state.scores())
                    if choice is None:
                        break
                    state.dispatch(*choice)

                if not state.tasks:
                    if state.stop_reason is None:
                        state.stop_reason = "queue_empty"
                    break

                if state.stop_reason is None:
                    remaining = max(0.0, deadline - loop.time())
                    done, _ = await asyncio.wait(
                        set(state.tasks),
                        timeout=remaining,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not done:
                        state.stop_reason = "max_seconds"
                        continue
                else:
                    done, _ = await asyncio.wait(
                        set(state.tasks), return_when=asyncio.FIRST_COMPLETED
                    )
                    if not done:
                        continue

                ordered = sorted(
                    (
                        (task, info)
                        for task, info in state.tasks.items()
                        if task in done
                    ),
                    key=lambda item: item[1][1],
                )
                for task, (hypothesis, _) in ordered:
                    del state.tasks[task]
                    state.in_flight[hypothesis.branch] -= 1
                    result, failed = self._resolve_task_result(task, hypothesis)
                    state.record_result(hypothesis, result, failed)
        finally:
            await _cancel_pending(list(state.tasks))

        elapsed_s = loop.time() - started_at
        return state.finish(elapsed_s)

    def _pick(
        self,
        in_flight: Mapping[str, int],
        scores: Mapping[str, float],
    ) -> tuple[str, Hypothesis, float] | None:
        best_branch: str | None = None
        best_score = 0.0
        best_idle_branch: str | None = None
        best_idle_score = 0.0
        for branch in self._branch_order:
            if not self._queues.get(branch) or branch in self._pruned:
                continue
            score = scores[branch]
            if best_branch is None or score > best_score:
                best_branch = branch
                best_score = score
            if in_flight.get(branch, 0) == 0 and (
                best_idle_branch is None or score > best_idle_score
            ):
                best_idle_branch = branch
                best_idle_score = score

        if best_branch is None:
            return None
        if best_idle_branch is not None:
            selected_branch = best_idle_branch
            selected_score = best_idle_score
        else:
            selected_branch = best_branch
            selected_score = best_score

        queue = self._queues.get(selected_branch)
        if not queue:
            raise SchedulerError(f"selected branch has no queued hypothesis: {selected_branch}")
        hypothesis = queue.popleft()
        return selected_branch, hypothesis, selected_score

    def _validate_result(self, result: object, hypothesis: Hypothesis) -> Result:
        if not isinstance(result, Result):
            raise SchedulerError("runner must return a Result")
        if result.hypothesis_id != hypothesis.id or result.branch != hypothesis.branch:
            raise SchedulerError(
                "runner returned a result for a different hypothesis or branch"
            )
        return result

    async def _run_hypothesis(self, hypothesis: Hypothesis) -> Result:
        return await self._runner(hypothesis)

    def _validated_follow_ups(
        self, result: Result, produced: Sequence[Hypothesis]
    ) -> list[Hypothesis]:
        try:
            candidates = list(produced)
        except TypeError as exc:
            raise SchedulerError(
                "expander must return a sequence of Hypothesis instances"
            ) from exc

        batch_ids: set[str] = set()
        for hypothesis in candidates:
            if not isinstance(hypothesis, Hypothesis):
                raise SchedulerError("expander returned a non-Hypothesis value")
            if hypothesis.branch != result.branch:
                raise SchedulerError("expander returned a hypothesis on another branch")
            if hypothesis.id in self._seen_ids or hypothesis.id in batch_ids:
                raise SchedulerError(f"expander reused hypothesis id: {hypothesis.id}")
            batch_ids.add(hypothesis.id)
        return candidates


def make_deterministic_runner(
    *, default_delay_ms: float = 5.0, default_reward: float = 0.5
) -> ExperimentRunner:
    """Return an async runner whose reward and delay come from the payload."""

    base_delay = _require_finite_number(
        default_delay_ms, "default_delay_ms", minimum=0.0
    )
    base_reward = _require_unit_number(default_reward, "default_reward")

    async def run(hypothesis: Hypothesis) -> Result:
        reward = _require_unit_number(
            hypothesis.payload.get("reward", base_reward),
            f"hypothesis {hypothesis.id} reward",
        )
        delay_ms = _require_finite_number(
            hypothesis.payload.get("delay_ms", base_delay),
            f"hypothesis {hypothesis.id} delay_ms",
            minimum=0.0,
        )
        generation = _require_int(
            hypothesis.payload.get("generation", 0),
            f"hypothesis {hypothesis.id} generation",
            minimum=0,
        )
        await asyncio.sleep(delay_ms / 1000.0)
        return Result(
            hypothesis_id=hypothesis.id,
            branch=hypothesis.branch,
            reward=reward,
            payload={"delay_ms": delay_ms, "generation": generation},
        )

    return run


def make_deterministic_expander(*, reward_step: float = 0.1) -> Expander:
    """Return two decaying follow-ups for a high-yield result."""

    step = _require_unit_number(reward_step, "reward_step")

    def expand(result: Result) -> list[Hypothesis]:
        raw_generation = result.payload.get("generation", 0)
        if isinstance(raw_generation, bool) or not isinstance(raw_generation, int):
            raise SchedulerError("generation payload must be an integer")
        if raw_generation < 0:
            raise SchedulerError("generation payload must be non-negative")
        generation = raw_generation + 1
        return [
            Hypothesis(
                id=f"{result.hypothesis_id}.f{index}",
                branch=result.branch,
                payload={
                    "reward": max(0.0, result.reward - step * index),
                    "parent": result.hypothesis_id,
                    "generation": generation,
                },
            )
            for index in (1, 2)
        ]

    return expand


def _json_number(value: float, name: str) -> float:
    return round(_require_finite_number(value, name), 6)


def _json_score(value: float) -> float | None:
    if math.isinf(value):
        return None
    return _json_number(value, "ucb score")


def _normalise_detail(value: object) -> object:
    if value is None or isinstance(value, str) or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, 6)
    if isinstance(value, Mapping):
        return {
            str(key): _normalise_detail(nested)
            for key, nested in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_normalise_detail(nested) for nested in value]
    raise SchedulerError(f"trace detail value is not JSON-compatible: {type(value).__name__}")


def trace_event_to_dict(event: TraceEvent) -> dict[str, object]:
    return {
        "seq": event.seq,
        "kind": event.kind,
        "branch": event.branch,
        "hypothesis_id": event.hypothesis_id,
        "occupancy": event.occupancy,
        "scores": {
            branch: _json_score(score) for branch, score in event.scores.items()
        },
        "detail": {
            key: _normalise_detail(value) for key, value in event.detail.items()
        },
    }


def paper_trigger_to_dict(trigger: PaperTrigger) -> dict[str, object]:
    return {
        "event": "paper.trigger",
        "branch": trigger.branch,
        "mean_reward": _json_number(trigger.mean_reward, "trigger mean_reward"),
        "runs": trigger.runs,
        "hypothesis_id": trigger.hypothesis_id,
    }


def branch_report_to_dict(branch: BranchReport) -> dict[str, object]:
    return {
        "branch": branch.branch,
        "runs": branch.runs,
        "reward_sum": _json_number(branch.reward_sum, "branch reward_sum"),
        "mean_reward": _json_number(branch.mean_reward, "branch mean_reward"),
        "ucb": _json_score(branch.ucb),
        "pruned": branch.pruned,
    }


def report_to_dict(report: ScheduleReport) -> dict[str, object]:
    return {
        "stop_reason": report.stop_reason,
        "experiments_started": report.experiments_started,
        "experiments_run": report.experiments_run,
        "follow_ups_enqueued": report.follow_ups_enqueued,
        "hypotheses_remaining": report.hypotheses_remaining,
        "elapsed_s": _json_number(report.elapsed_s, "elapsed_s"),
        "branches": [
            branch_report_to_dict(branch) for branch in report.branches.values()
        ],
        "paper_triggers": [
            paper_trigger_to_dict(trigger) for trigger in report.paper_triggers
        ],
        "trace": [trace_event_to_dict(event) for event in report.events],
    }


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-",
        dir=path.parent,
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except BaseException:
        try:
            temp_path.unlink()
        except OSError as exc:
            logger.warning("failed to remove temporary file %s: %s", temp_path, exc)
        raise


def build_demo_scheduler(
    *,
    slots: int = DEFAULT_SLOTS,
    max_experiments: int = 12,
    max_seconds: float = 30.0,
    delay_ms: float = 5.0,
) -> IterationScheduler:
    """Build the deterministic three-branch demonstration scheduler."""

    hypotheses = [
        Hypothesis("cal-1", "calibration", {"reward": 0.86}),
        Hypothesis("ret-1", "retrieval", {"reward": 0.12}),
        Hypothesis("dec-1", "decoding", {"reward": 0.55}),
        Hypothesis("cal-2", "calibration", {"reward": 0.90}),
        Hypothesis("ret-2", "retrieval", {"reward": 0.08}),
        Hypothesis("dec-2", "decoding", {"reward": 0.66}),
        Hypothesis("cal-3", "calibration", {"reward": 0.82}),
        Hypothesis("ret-3", "retrieval", {"reward": 0.10}),
    ]
    return IterationScheduler(
        hypotheses,
        make_deterministic_runner(default_delay_ms=delay_ms),
        slots=slots,
        max_experiments=max_experiments,
        max_seconds=max_seconds,
        expander=make_deterministic_expander(),
    )


def _format_report(report: ScheduleReport) -> str:
    lines = [
        f"{'branch':<14} {'runs':>4} {'mean':>8} {'ucb':>9}  status",
    ]
    for branch in report.branches.values():
        ucb = "inf" if math.isinf(branch.ucb) else f"{branch.ucb:.3f}"
        status = "pruned" if branch.pruned else "active"
        lines.append(
            f"{branch.branch:<14} {branch.runs:>4} {branch.mean_reward:>8.3f} "
            f"{ucb:>9}  {status}"
        )
    lines.append(
        f"experiments: {report.experiments_run} run / "
        f"{report.experiments_started} started"
    )
    lines.append(f"follow-ups enqueued: {report.follow_ups_enqueued}")
    lines.append(f"hypotheses remaining: {report.hypotheses_remaining}")
    lines.append(f"paper triggers: {len(report.paper_triggers)}")
    for trigger in report.paper_triggers:
        lines.append(
            f"  {trigger.branch}: mean={trigger.mean_reward:.3f} "
            f"at {trigger.hypothesis_id}"
        )
    lines.append(f"stop_reason: {report.stop_reason}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("demo-out"),
        help="directory for trace.json and report.json",
    )
    parser.add_argument("--slots", type=int, default=DEFAULT_SLOTS)
    parser.add_argument("--max-experiments", type=int, default=12)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--delay-ms", type=float, default=5.0)
    args = parser.parse_args(argv)

    output = Path(args.output)
    slots = int(args.slots)
    max_experiments = int(args.max_experiments)
    max_seconds = float(args.max_seconds)
    delay_ms = float(args.delay_ms)
    scheduler = build_demo_scheduler(
        slots=slots,
        max_experiments=max_experiments,
        max_seconds=max_seconds,
        delay_ms=delay_ms,
    )
    report = asyncio.run(scheduler.run())

    config: dict[str, object] = {
        **scheduler.config_snapshot(),
        "delay_ms": delay_ms,
        "initial_hypotheses": scheduler.initial_hypotheses,
    }
    report_payload = report_to_dict(report)
    write_json(
        output / "trace.json",
        {
            "config": config,
            "events": report_payload["trace"],
            "paper_triggers": report_payload["paper_triggers"],
        },
    )
    write_json(output / "report.json", report_payload)
    print(_format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
