"""Wire the research loop end to end.

The demo composes the lesson 54-56 primitives with a local deterministic
seed generator and experiment runner. Each stage either returns its declared
result or raises a typed error; no stage transforms another stage's output.

Run the CLI with ``python code/main.py``. The module README documents the
report shape, determinism boundary, and failure contracts.
"""

from __future__ import annotations

import argparse
import asyncio
import binascii
import importlib.util
import json
import math
import re
import struct
import sys
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any, cast

_ROOT = Path(__file__).resolve().parents[2]


class DemoError(ValueError):
    """The demo's own contract was violated."""


class UpstreamContractError(DemoError):
    """A lesson 54-56 module is missing or has an incompatible public surface."""


class BestResultError(DemoError):
    """The scheduler report cannot produce a best result."""


class NoTriggerError(BestResultError):
    """No branch crossed the paper threshold, so no paper can be written."""


def _load_lesson(
    relative: str, module_name: str, symbols: tuple[str, ...]
) -> ModuleType:
    """Load one lesson's ``code/main.py`` without relying on ``sys.path``.

    Registering the module in ``sys.modules`` before executing it is required:
    Python 3.14 dataclasses resolve ``cls.__module__`` through that mapping.
    """

    path = _ROOT / relative / "code" / "main.py"
    if not path.is_file():
        raise UpstreamContractError(f"lesson not found: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise UpstreamContractError(f"cannot load lesson: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    missing = [name for name in symbols if not hasattr(module, name)]
    if missing:
        raise UpstreamContractError(
            f"lesson {relative} is missing: {', '.join(missing)}"
        )
    return module


def _require_symbol(module: ModuleType, name: str) -> Any:
    """Return a symbol after ``_load_lesson`` has verified the contract."""

    return getattr(module, name)


_PAPER_LESSON = _load_lesson(
    "54-paper-writer",
    "_lesson57_paper_writer",
    (
        "PaperWriter",
        "PaperValidationError",
        "Paper",
        "Section",
        "Figure",
        "BibEntry",
        "validate_paper",
        "MockProseGenerator",
    ),
)
_CRITIC_LESSON = _load_lesson(
    "55-critic-loop",
    "_lesson57_critic",
    (
        "CriticLoop",
        "CritiqueError",
        "RevisionError",
        "Paper",
        "Section",
        "LoopResult",
        "DIMENSIONS",
        "paper_to_dict",
        "trace_event_to_dict",
        "make_deterministic_critic_pair",
    ),
)
_SCHEDULER_LESSON = _load_lesson(
    "56-iteration-scheduler",
    "_lesson57_scheduler",
    (
        "Hypothesis",
        "Result",
        "IterationScheduler",
        "PaperTrigger",
        "BranchReport",
        "ScheduleReport",
        "SchedulerError",
        "STOP_REASONS",
        "DEFAULT_PAPER_THRESHOLD",
        "report_to_dict",
        "write_json",
    ),
)

PaperWriter: Any = _require_symbol(_PAPER_LESSON, "PaperWriter")
PaperValidationError: type[Exception] = _require_symbol(
    _PAPER_LESSON, "PaperValidationError"
)
FullPaper: Any = _require_symbol(_PAPER_LESSON, "Paper")
FullSection: Any = _require_symbol(_PAPER_LESSON, "Section")
Figure: Any = _require_symbol(_PAPER_LESSON, "Figure")
BibEntry: Any = _require_symbol(_PAPER_LESSON, "BibEntry")
validate_paper: Any = _require_symbol(_PAPER_LESSON, "validate_paper")
MockProseGenerator: Any = _require_symbol(_PAPER_LESSON, "MockProseGenerator")

CriticLoop: Any = _require_symbol(_CRITIC_LESSON, "CriticLoop")
CritiqueError: type[Exception] = _require_symbol(_CRITIC_LESSON, "CritiqueError")
RevisionError: type[Exception] = _require_symbol(_CRITIC_LESSON, "RevisionError")
MiniPaper: Any = _require_symbol(_CRITIC_LESSON, "Paper")
MiniSection: Any = _require_symbol(_CRITIC_LESSON, "Section")
LoopResult: Any = _require_symbol(_CRITIC_LESSON, "LoopResult")
DIMENSIONS: tuple[str, ...] = tuple(_require_symbol(_CRITIC_LESSON, "DIMENSIONS"))
paper_to_dict: Any = _require_symbol(_CRITIC_LESSON, "paper_to_dict")
trace_event_to_dict: Any = _require_symbol(_CRITIC_LESSON, "trace_event_to_dict")
make_deterministic_critic_pair: Any = _require_symbol(
    _CRITIC_LESSON, "make_deterministic_critic_pair"
)

Hypothesis: Any = _require_symbol(_SCHEDULER_LESSON, "Hypothesis")
Result: Any = _require_symbol(_SCHEDULER_LESSON, "Result")
IterationScheduler: Any = _require_symbol(_SCHEDULER_LESSON, "IterationScheduler")
PaperTrigger: Any = _require_symbol(_SCHEDULER_LESSON, "PaperTrigger")
BranchReport: Any = _require_symbol(_SCHEDULER_LESSON, "BranchReport")
ScheduleReport: Any = _require_symbol(_SCHEDULER_LESSON, "ScheduleReport")
SchedulerError: type[Exception] = _require_symbol(
    _SCHEDULER_LESSON, "SchedulerError"
)
STOP_REASONS: tuple[str, ...] = tuple(
    _require_symbol(_SCHEDULER_LESSON, "STOP_REASONS")
)
DEFAULT_PAPER_THRESHOLD: float = float(
    _require_symbol(_SCHEDULER_LESSON, "DEFAULT_PAPER_THRESHOLD")
)
report_to_dict: Any = _require_symbol(_SCHEDULER_LESSON, "report_to_dict")
write_json: Any = _require_symbol(_SCHEDULER_LESSON, "write_json")


@dataclass(frozen=True, slots=True)
class DemoReport:
    """The composed result of every stage, with no transformed fields."""

    scheduler_report: Any
    best_branch: str
    best_reward: float
    critic_result: Any
    paper_manifest: Mapping[str, object]
    stop_reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.scheduler_report, ScheduleReport):
            raise DemoError("scheduler_report must be a ScheduleReport")
        if not isinstance(self.critic_result, LoopResult):
            raise DemoError("critic_result must be a LoopResult")
        if not isinstance(self.best_branch, str) or not self.best_branch.strip():
            raise DemoError("best_branch must be non-empty")
        if isinstance(self.best_reward, bool) or not isinstance(
            self.best_reward, (int, float)
        ):
            raise DemoError("best_reward must be a number")
        reward = float(self.best_reward)
        if not math.isfinite(reward) or not 0.0 <= reward <= 1.0:
            raise DemoError("best_reward must be finite and in [0, 1]")
        if not isinstance(self.paper_manifest, Mapping):
            raise DemoError("paper_manifest must be a mapping")
        if self.stop_reason != self.scheduler_report.stop_reason:
            raise DemoError("stop_reason must match the scheduler report")
        if self.best_branch not in self.scheduler_report.branches:
            raise DemoError(
                f"best_branch is not in the scheduler report: {self.best_branch}"
            )

        object.__setattr__(self, "best_branch", self.best_branch.strip())
        object.__setattr__(self, "best_reward", reward)
        object.__setattr__(
            self, "paper_manifest", MappingProxyType(dict(self.paper_manifest))
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize the report with the upstream stage serializers."""

        return {
            "best_branch": self.best_branch,
            "best_reward": float(self.best_reward),
            "critic_result": _critic_payload(self.critic_result),
            "paper_manifest": dict(self.paper_manifest),
            "scheduler_report": cast(
                dict[str, object], report_to_dict(self.scheduler_report)
            ),
            "stop_reason": self.stop_reason,
        }


def _critic_payload(result: Any) -> dict[str, object]:
    """Serialize an upstream ``LoopResult`` without losing trace fields."""

    if not isinstance(result, LoopResult):
        raise DemoError("critic_result must be a LoopResult")
    final_scores = {
        dimension: float(result.final_scores[dimension])
        for dimension in DIMENSIONS
    }
    trace = [
        cast(dict[str, object], trace_event_to_dict(event))
        for event in result.trace
    ]
    return {
        "converged": bool(result.converged),
        "draft": cast(dict[str, object], paper_to_dict(result.draft)),
        "final_scores": final_scores,
        "rounds": int(result.rounds),
        "trace": trace,
        "verdict": str(result.verdict),
    }


def _payload_number(
    payload: Mapping[str, object],
    key: str,
    default: float,
    *,
    minimum: float | None = None,
) -> float:
    """Read a finite numeric payload field, rejecting bools and strings."""

    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DemoError(f"hypothesis payload '{key}' must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise DemoError(f"hypothesis payload '{key}' must be finite")
    if minimum is not None and number < minimum:
        raise DemoError(f"hypothesis payload '{key}' must be >= {minimum}")
    return number


def _payload_int(
    payload: Mapping[str, object], key: str, default: int, *, minimum: int = 0
) -> int:
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise DemoError(f"hypothesis payload '{key}' must be an integer")
    if value < minimum:
        raise DemoError(f"hypothesis payload '{key}' must be >= {minimum}")
    return value


def seed_hypotheses() -> tuple[Any, ...]:
    """Return the three fixed seed hypotheses, one per research branch."""

    return (
        Hypothesis(
            "sparse-1",
            "sparse",
            {"reward": 0.72, "delay_ms": 12.0, "generation": 0},
        ),
        Hypothesis(
            "quant-1",
            "quant",
            {"reward": 0.78, "delay_ms": 8.0, "generation": 0},
        ),
        Hypothesis(
            "distill-1",
            "distill",
            {"reward": 0.81, "delay_ms": 4.0, "generation": 0},
        ),
    )


def follow_up_hypothesis(seed: Any) -> Any:
    """Return the deterministic one-step follow-up for one seed trial."""

    if not isinstance(seed, Hypothesis):
        raise DemoError("seed must be a Hypothesis")
    reward = _payload_number(seed.payload, "reward", 0.5)
    delay_ms = _payload_number(seed.payload, "delay_ms", 5.0, minimum=0.0)
    return Hypothesis(
        f"{seed.id}.f1",
        seed.branch,
        {
            "reward": max(0.0, reward - 0.08),
            "delay_ms": delay_ms,
            "generation": 1,
        },
    )


def demo_hypotheses() -> tuple[Any, ...]:
    """Return the six scheduled trials: seed then follow-up per branch."""

    seeds = seed_hypotheses()
    return tuple(
        hypothesis
        for seed in seeds
        for hypothesis in (seed, follow_up_hypothesis(seed))
    )


async def run_hypothesis(hypothesis: Any) -> Any:
    """Deterministic experiment runner: payload reward plus a fixed delay."""

    if not isinstance(hypothesis, Hypothesis):
        raise DemoError("hypothesis must be a Hypothesis")
    payload = hypothesis.payload
    reward = _payload_number(payload, "reward", 0.5)
    if reward > 1.0:
        raise DemoError("hypothesis reward must be <= 1")
    delay_ms = _payload_number(payload, "delay_ms", 5.0, minimum=0.0)
    generation = _payload_int(payload, "generation", 0)
    await asyncio.sleep(delay_ms / 1000.0)
    return Result(
        hypothesis_id=hypothesis.id,
        branch=hypothesis.branch,
        reward=reward,
        payload={"generation": generation, "delay_ms": delay_ms},
    )


def _run_scheduler(hypotheses: Sequence[Any]) -> Any:
    """Run the upstream scheduler to its self-terminating stop reason."""

    scheduler = IterationScheduler(
        hypotheses,
        run_hypothesis,
        slots=3,
        max_experiments=12,
        max_seconds=10.0,
    )
    return asyncio.run(scheduler.run())


def pick_best_branch(report: Any) -> Any:
    """Pick the trigger with the highest mean reward across all branches.

    Ties break alphabetically by branch id. The returned object is the stored
    upstream ``PaperTrigger``, not a reconstructed copy.
    """

    if not isinstance(report, ScheduleReport):
        raise BestResultError("report must be a ScheduleReport")
    triggers = tuple(report.paper_triggers)
    if not triggers:
        raise NoTriggerError("scheduler emitted no paper triggers")

    best_by_branch: dict[str, Any] = {}
    for trigger in triggers:
        if not isinstance(trigger, PaperTrigger):
            raise BestResultError("paper_triggers must contain PaperTriggers")
        if trigger.branch not in report.branches:
            raise BestResultError(
                f"paper trigger names an unknown branch: {trigger.branch}"
            )
        current = best_by_branch.get(trigger.branch)
        if current is None or trigger.mean_reward > current.mean_reward:
            best_by_branch[trigger.branch] = trigger

    winner = min(
        best_by_branch,
        key=lambda branch: (-best_by_branch[branch].mean_reward, branch),
    )
    return best_by_branch[winner]


def _originality_tag(mean_reward: float) -> str:
    """Map the trigger reward onto the critic's three originality tags."""

    if isinstance(mean_reward, bool) or not isinstance(mean_reward, (int, float)):
        raise DemoError("mean_reward must be a number")
    value = float(mean_reward)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise DemoError("mean_reward must be finite and in [0, 1]")
    if value >= 0.8:
        return "high"
    if value >= 0.6:
        return "medium"
    return "low"


def build_mini_paper(trigger: Any) -> Any:
    """Build the two-section draft the critic loop will revise."""

    if not isinstance(trigger, PaperTrigger):
        raise DemoError("trigger must be a PaperTrigger")
    abstract = (
        f"Branch {trigger.branch} produced the best scheduled reward "
        f"({trigger.mean_reward:.3f}) across {trigger.runs} run(s). "
        "This draft is synthetic and makes no scientific claim."
    )
    introduction = (
        f"The scheduler selected branch {trigger.branch} after "
        f"{trigger.runs} run(s), with a paper-trigger mean reward of "
        f"{trigger.mean_reward:.3f}. This draft is synthetic: it exists to "
        "exercise the critic contract, not to report a scientific finding."
    )
    results = (
        f"The selected trigger came from hypothesis {trigger.hypothesis_id}. "
        "Its reward is a deterministic fixture value defined by the demo, not "
        "a benchmark measurement. The critic will add structural evidence "
        "references; those references are also synthetic."
    )
    return MiniPaper(
        title=f"Best Scheduled Branch: {trigger.branch}",
        abstract=abstract,
        sections=(
            MiniSection("introduction", "Introduction", body=introduction),
            MiniSection("results", "Results", body=results),
        ),
        originality_tag=_originality_tag(trigger.mean_reward),
    )


def run_critic_loop(draft: Any) -> Any:
    """Run the upstream deterministic critic/reviser pair to a verdict."""

    if not isinstance(draft, MiniPaper):
        raise DemoError("draft must be a MiniPaper")
    critic, reviser = make_deterministic_critic_pair()
    return CriticLoop(critic, reviser).run(draft)

