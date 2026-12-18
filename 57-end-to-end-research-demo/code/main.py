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
import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import threading
import zlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any, Protocol, cast

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    _fcntl = cast(Any, None)

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]


class DemoError(ValueError):
    """The demo's own contract was violated."""


class UpstreamContractError(DemoError):
    """A lesson 54-56 module is missing or has an incompatible public surface."""


class BestResultError(DemoError):
    """The scheduler report cannot produce a best result."""


class NoTriggerError(BestResultError):
    """No branch crossed the paper threshold, so no paper can be written."""


class _HypothesisLike(Protocol):
    id: str
    branch: str
    payload: Mapping[str, object]


class _ResultLike(Protocol):
    hypothesis_id: str
    branch: str
    reward: float
    payload: Mapping[str, object]


class _TraceEventLike(Protocol):
    kind: str
    hypothesis_id: str | None
    detail: Mapping[str, object]


class _PaperTriggerLike(Protocol):
    branch: str
    mean_reward: float
    runs: int
    hypothesis_id: str


class _BranchReportLike(Protocol):
    branch: str
    runs: int
    reward_sum: float
    mean_reward: float
    ucb: float
    pruned: bool


class _ScheduleReportLike(Protocol):
    events: Sequence[_TraceEventLike]
    paper_triggers: Sequence[_PaperTriggerLike]
    branches: Mapping[str, _BranchReportLike]
    experiments_started: int
    experiments_run: int
    hypotheses_remaining: int
    stop_reason: str

    def failed_experiments(self) -> tuple[tuple[str | None, str], ...]:
        ...


class _MiniSectionLike(Protocol):
    id: str
    title: str
    body: str
    citation_refs: Sequence[str]


class _MiniPaperLike(Protocol):
    title: str
    abstract: str
    sections: Sequence[_MiniSectionLike]
    originality_tag: str


class _LoopResultLike(Protocol):
    draft: _MiniPaperLike
    trace: Sequence[object]
    verdict: str
    rounds: int
    converged: bool
    final_scores: Mapping[str, float]


class _FigureLike(Protocol):
    id: str
    path: Path
    caption: str
    label: str


class _FullSectionLike(Protocol):
    id: str
    title: str
    body: str
    cites: Sequence[str]
    figures: Sequence[str]


class _BibEntryLike(Protocol):
    key: str
    fields: Mapping[str, str]
    entry_type: str


class _FullPaperLike(Protocol):
    title: str
    abstract: str
    authors: Sequence[str]
    sections: Sequence[_FullSectionLike]
    figures: Sequence[_FigureLike]
    bibliography: Sequence[_BibEntryLike]


class _PaperWriterLike(Protocol):
    def write(self, paper: object, output_dir: str | Path) -> object:
        ...


def _load_module(relative: str, module_name: str) -> ModuleType:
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
    return module


def _verify_module_contract(
    module: ModuleType,
    relative: str,
    symbols: tuple[str, ...],
) -> None:
    missing = [name for name in symbols if not hasattr(module, name)]
    if missing:
        raise UpstreamContractError(
            f"lesson {relative} is missing: {', '.join(missing)}"
        )


def _load_lesson(
    relative: str, module_name: str, symbols: tuple[str, ...]
) -> ModuleType:
    module = _load_module(relative, module_name)
    _verify_module_contract(module, relative, symbols)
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
        "CriticLoopError",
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
CriticLoopError: type[Exception] = _require_symbol(
    _CRITIC_LESSON, "CriticLoopError"
)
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


def _require_unit_reward(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DemoError(f"{name} must be a number")
    reward = float(value)
    if not math.isfinite(reward) or not 0.0 <= reward <= 1.0:
        raise DemoError(f"{name} must be finite and in [0, 1]")
    return reward


@dataclass(frozen=True, slots=True)
class DemoReport:
    """The composed result of every stage, with no transformed fields."""

    scheduler_report: _ScheduleReportLike
    best_branch: str
    best_reward: float
    critic_result: _LoopResultLike
    paper_manifest: Mapping[str, object]
    stop_reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.scheduler_report, ScheduleReport):
            raise DemoError("scheduler_report must be a ScheduleReport")
        if not isinstance(self.critic_result, LoopResult):
            raise DemoError("critic_result must be a LoopResult")
        if not isinstance(self.best_branch, str) or not self.best_branch.strip():
            raise DemoError("best_branch must be non-empty")
        normalized_branch = self.best_branch.strip()
        reward = _require_unit_reward(self.best_reward, "best_reward")
        if not isinstance(self.paper_manifest, Mapping):
            raise DemoError("paper_manifest must be a mapping")
        if self.stop_reason != self.scheduler_report.stop_reason:
            raise DemoError("stop_reason must match the scheduler report")
        if normalized_branch not in self.scheduler_report.branches:
            raise DemoError(
                f"best_branch is not in the scheduler report: {normalized_branch}"
            )

        object.__setattr__(self, "best_branch", normalized_branch)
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


def _critic_payload(result: _LoopResultLike) -> dict[str, object]:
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
    maximum: float | None = None,
) -> float:
    """Read a finite numeric payload field, rejecting bools and strings."""

    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DemoError(f"hypothesis payload '{key}' must be a number")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise DemoError(f"hypothesis payload '{key}' must be finite") from exc
    if not math.isfinite(number):
        raise DemoError(f"hypothesis payload '{key}' must be finite")
    if minimum is not None and number < minimum:
        raise DemoError(f"hypothesis payload '{key}' must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise DemoError(f"hypothesis payload '{key}' must be <= {maximum}")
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


def _validate_hypothesis_payload(
    hypothesis: _HypothesisLike,
) -> tuple[float, float, int]:
    if not isinstance(hypothesis, Hypothesis):
        raise DemoError("hypothesis must be a Hypothesis")
    payload = hypothesis.payload
    reward = _payload_number(payload, "reward", 0.5, minimum=0.0, maximum=1.0)
    delay_ms = _payload_number(payload, "delay_ms", 5.0, minimum=0.0)
    generation = _payload_int(payload, "generation", 0)
    return reward, delay_ms, generation


def seed_hypotheses() -> tuple[_HypothesisLike, ...]:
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


def follow_up_hypothesis(seed: _HypothesisLike) -> _HypothesisLike:
    """Return the deterministic one-step follow-up for one seed trial."""

    if not isinstance(seed, Hypothesis):
        raise DemoError("seed must be a Hypothesis")
    reward, delay_ms, _ = _validate_hypothesis_payload(seed)
    return cast(
        _HypothesisLike,
        Hypothesis(
            f"{seed.id}.f1",
            seed.branch,
            {
                "reward": max(0.0, reward - 0.08),
                "delay_ms": delay_ms,
                "generation": 1,
            },
        ),
    )


def demo_hypotheses() -> tuple[_HypothesisLike, ...]:
    """Return the six scheduled trials: seed then follow-up per branch."""

    seeds = seed_hypotheses()
    return cast(
        tuple[_HypothesisLike, ...],
        tuple(
            hypothesis
            for seed in seeds
            for hypothesis in (seed, follow_up_hypothesis(seed))
        ),
    )


async def run_hypothesis(hypothesis: _HypothesisLike) -> _ResultLike:
    """Deterministic experiment runner: payload reward plus a fixed delay."""

    reward, delay_ms, generation = _validate_hypothesis_payload(hypothesis)
    await asyncio.sleep(delay_ms / 1000.0)
    return cast(
        _ResultLike,
        Result(
            hypothesis_id=hypothesis.id,
            branch=hypothesis.branch,
            reward=reward,
            payload={"generation": generation, "delay_ms": delay_ms},
        ),
    )


def _run_scheduler(
    hypotheses: Sequence[_HypothesisLike],
) -> _ScheduleReportLike:
    """Run the upstream scheduler to its self-terminating stop reason."""

    scheduler = IterationScheduler(
        hypotheses,
        run_hypothesis,
        slots=3,
        max_experiments=12,
        max_seconds=10.0,
    )
    return cast(_ScheduleReportLike, asyncio.run(scheduler.run()))


def pick_best_branch(report: _ScheduleReportLike) -> _PaperTriggerLike:
    """Pick the trigger with the highest mean reward across all branches.

    Ties break alphabetically by branch id. The returned object is the stored
    upstream ``PaperTrigger``, not a reconstructed copy.
    """

    if not isinstance(report, ScheduleReport):
        raise BestResultError("report must be a ScheduleReport")
    triggers = tuple(report.paper_triggers)
    if not triggers:
        raise NoTriggerError("scheduler emitted no paper triggers")

    best_by_branch: dict[str, _PaperTriggerLike] = {}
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

    value = _require_unit_reward(mean_reward, "mean_reward")
    if value >= 0.8:
        return "high"
    if value >= 0.6:
        return "medium"
    return "low"


def build_mini_paper(trigger: _PaperTriggerLike) -> _MiniPaperLike:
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
    return cast(
        _MiniPaperLike,
        MiniPaper(
            title=f"Best Scheduled Branch: {trigger.branch}",
            abstract=abstract,
            sections=(
                MiniSection("introduction", "Introduction", body=introduction),
                MiniSection("results", "Results", body=results),
            ),
            originality_tag=_originality_tag(trigger.mean_reward),
        ),
    )


def run_critic_loop(draft: _MiniPaperLike) -> _LoopResultLike:
    """Run the upstream deterministic critic/reviser pair to a verdict."""

    if not isinstance(draft, MiniPaper):
        raise DemoError("draft must be a MiniPaper")
    critic, reviser = make_deterministic_critic_pair()
    return cast(_LoopResultLike, CriticLoop(critic, reviser).run(draft))


def _safe_identifier(text: str) -> str:
    """Reduce a branch name to the writer's section/figure id alphabet."""

    if not isinstance(text, str):
        raise DemoError("identifier source must be a string")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", text):
        return text
    slug = re.sub(r"[^A-Za-z0-9.-]+", "-", text.strip()).strip("-.")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return f"{slug}-{digest}" if slug else f"branch-{digest}"


def _bib_key(citation_ref: str) -> str:
    """Convert the critic's ``cite:`` reference into a BibTeX key."""

    if not isinstance(citation_ref, str) or not citation_ref.strip():
        raise DemoError("citation reference must be non-empty")
    key = citation_ref.strip()
    if key.startswith("cite:"):
        key = key[len("cite:") :]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]*", key):
        raise DemoError(f"invalid citation reference: {citation_ref!r}")
    return key


def _chart_caption(
    triggers: Sequence[_PaperTriggerLike], selected_branch: str
) -> str:
    """Describe every trigger value; the chart itself has no glyphs."""

    ordered = sorted(triggers, key=lambda trigger: trigger.branch)
    if not ordered:
        raise DemoError("chart caption requires at least one trigger")
    values = ", ".join(
        f"{trigger.branch}={trigger.mean_reward:.3f}" for trigger in ordered
    )
    return (
        "Paper-trigger mean reward by branch: "
        f"{values}. Selected branch: {selected_branch}."
    )


def _upgrade_sections(
    sections: Sequence[_MiniSectionLike],
    figure_id: str,
    target_index: int,
) -> tuple[list[Any], dict[str, str]]:
    full_sections: list[Any] = []
    first_section_for_key: dict[str, str] = {}
    for index, section in enumerate(sections):
        keys: list[str] = []
        seen: set[str] = set()
        for citation_ref in section.citation_refs:
            key = _bib_key(citation_ref)
            if key not in seen:
                seen.add(key)
                keys.append(key)
            first_section_for_key.setdefault(key, section.id)
        markers = [f"[[cite:{key}]]" for key in keys]
        attaches_figure = index == target_index
        if attaches_figure:
            markers.append(f"[[fig:{figure_id}]]")
        body = section.body.rstrip()
        if markers:
            marker_text = " ".join(markers)
            body = f"{body}\n\n{marker_text}" if body else marker_text
        full_sections.append(
            FullSection(
                section.id,
                section.title,
                body=body,
                cites=tuple(keys),
                figures=(figure_id,) if attaches_figure else (),
            )
        )
    return full_sections, first_section_for_key


def _synthetic_bibliography(
    first_section_for_key: Mapping[str, str],
) -> tuple[Any, ...]:
    return tuple(
        BibEntry(
            key,
            {
                "author": "Autonomous Research Demo",
                "title": f"Synthetic evidence for {first_section_for_key[key]}",
                "note": (
                    "Synthetic bibliography entry generated by the demo; "
                    "not a real publication."
                ),
            },
            entry_type="misc",
        )
        for key in sorted(first_section_for_key)
    )


def mini_to_full_paper(
    draft: _MiniPaperLike,
    *,
    branch: str,
    mean_reward: float,
    figure_path: str | Path,
    figure_caption: str,
) -> _FullPaperLike:
    """Upgrade the converged critic draft into the paper-writer contract."""

    if not isinstance(draft, MiniPaper):
        raise DemoError("draft must be a MiniPaper")
    if not isinstance(branch, str) or not branch.strip():
        raise DemoError("branch must be non-empty")
    _require_unit_reward(mean_reward, "mean_reward")
    if not isinstance(figure_caption, str) or not figure_caption.strip():
        raise DemoError("figure_caption must be non-empty")

    figure_id = f"branch-{_safe_identifier(branch)}"
    sections = tuple(draft.sections)
    if not sections:
        raise DemoError("draft must contain at least one section")
    target_index = cast(
        int,
        next(
            (
                index
                for index, section in enumerate(sections)
                if section.id == "results"
                or section.title.casefold() == "results"
            ),
            0 if sections else None,
        ),
    )

    full_sections, first_section_for_key = _upgrade_sections(
        sections, figure_id, target_index
    )
    bibliography = _synthetic_bibliography(first_section_for_key)
    figure = Figure(figure_id, Path(figure_path), figure_caption.strip())
    return cast(
        _FullPaperLike,
        FullPaper(
            title=f"Scheduled Research Branch {branch}: An End-to-End Demo",
            authors=("Pedro Monteiro", "Autonomous Research Demo"),
            abstract=draft.abstract,
            sections=tuple(full_sections),
            figures=(figure,),
            bibliography=bibliography,
        ),
    )


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    checksum = binascii.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", checksum)


def _render_reward_chart(
    triggers: Sequence[_PaperTriggerLike],
    selected_branch: str,
) -> bytes:
    ordered = sorted(triggers, key=lambda trigger: trigger.branch)
    if not ordered:
        raise DemoError("chart requires at least one trigger")

    width, height = 480, 240
    stride = 1 + width * 3
    raw = bytearray(height * stride)
    white_row = b"\xff" * (width * 3)
    for y in range(height):
        row_start = y * stride
        raw[row_start + 1 : row_start + stride] = white_row

    grid = bytes((232, 232, 232))
    axis = bytes((30, 30, 30))
    threshold_color = bytes((200, 60, 60))
    selected_color = bytes((31, 79, 140))
    other_color = bytes((150, 156, 164))

    def put_pixel(x: int, y: int, color: bytes) -> None:
        if 0 <= x < width and 0 <= y < height:
            offset = y * stride + 1 + x * 3
            raw[offset : offset + 3] = color

    def fill_rect(
        x0: int, y0: int, x1: int, y1: int, color: bytes
    ) -> None:
        clipped_x0 = max(0, x0)
        clipped_y0 = max(0, y0)
        clipped_x1 = min(width, x1)
        clipped_y1 = min(height, y1)
        if clipped_x1 <= clipped_x0 or clipped_y1 <= clipped_y0:
            return
        span = color * (clipped_x1 - clipped_x0)
        span_len = len(span)
        start_x = clipped_x0 * 3
        for y in range(clipped_y0, clipped_y1):
            start = y * stride + 1 + start_x
            raw[start : start + span_len] = span

    left, right, bottom, top = 50, 430, 210, 30
    plot_height = bottom - top
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = bottom - int(value * plot_height)
        color = grid if value not in (0.0, 1.0) else axis
        fill_rect(left, y, right + 1, y + 1, color)
    fill_rect(left, top, left + 1, bottom + 1, axis)
    fill_rect(left, bottom, right + 1, bottom + 1, axis)

    threshold_y = bottom - int(DEFAULT_PAPER_THRESHOLD * plot_height)
    for x in range(left, right + 1):
        if x % 8 < 4:
            put_pixel(x, threshold_y, threshold_color)

    slot = (right - left) / len(ordered)
    bar_width = max(1, min(64, int(slot * 0.6)))
    for index, trigger in enumerate(ordered):
        x0 = left + int(index * slot + (slot - bar_width) / 2)
        bar_top = bottom - int(float(trigger.mean_reward) * plot_height)
        color = selected_color if trigger.branch == selected_branch else other_color
        fill_rect(x0, bar_top, x0 + bar_width, bottom, color)

    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(
            b"IHDR",
            struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0),
        )
        + _png_chunk(b"IDAT", zlib.compress(raw, 9))
        + _png_chunk(b"IEND", b"")
    )


def write_reward_chart(
    path: Path,
    triggers: Sequence[_PaperTriggerLike],
    selected_branch: str,
) -> None:
    """Write a deterministic 480x240 RGB bar chart of trigger means."""

    png = _render_reward_chart(triggers, selected_branch)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _read_json_object(path: Path) -> dict[str, object]:
    """Read one JSON object from disk with a typed error on contract break."""

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DemoError(f"cannot read {path}: {exc}") from exc
    try:
        value: object = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise DemoError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise DemoError(f"{path} must contain a JSON object")
    return cast(dict[str, object], dict(value))


def _digest_from_payload(
    report: DemoReport, payload: Mapping[str, object]
) -> dict[str, object]:
    scheduler_payload = cast(
        Mapping[str, object],
        payload["scheduler_report"],
    )
    scheduler: dict[str, object] = {
        key: value
        for key, value in scheduler_payload.items()
        if key not in {"elapsed_s", "trace"}
    }

    branches = cast(list[dict[str, object]], scheduler.get("branches", []))
    trigger_rows = cast(
        list[dict[str, object]], scheduler.get("paper_triggers", [])
    )
    scheduler["branches"] = sorted(
        branches, key=lambda row: str(row["branch"])
    )
    scheduler["paper_triggers"] = sorted(
        trigger_rows, key=lambda row: str(row["branch"])
    )

    event_kinds: dict[str, int] = {}
    dispatched: list[str] = []
    for event in report.scheduler_report.events:
        kind = str(event.kind)
        event_kinds[kind] = event_kinds.get(kind, 0) + 1
        if kind == "dispatch" and event.hypothesis_id is not None:
            dispatched.append(str(event.hypothesis_id))

    digest = dict(scheduler)
    digest.update(
        {
            "best_branch": report.best_branch,
            "best_reward": round(float(report.best_reward), 6),
            "critic_result": payload["critic_result"],
            "dispatched": sorted(dispatched),
            "event_kinds": dict(sorted(event_kinds.items())),
            "paper_manifest": dict(report.paper_manifest),
        }
    )
    return digest


def report_digest(report: DemoReport) -> dict[str, object]:
    """Return the stable projection used to prove determinism.

    Wall-clock elapsed time and scheduler event interleaving are runtime
    metadata. Decisions, branch statistics, critic trace, and paper output
    are deterministic.
    """

    return _digest_from_payload(report, report.to_dict())


_DEMO_OUTPUT_ENTRIES = frozenset(
    {"reward-chart.png", "paper", "demo-report.json", "demo-digest.json"}
)
_OUTPUT_LOCKS_GUARD = threading.Lock()
_OUTPUT_LOCKS: dict[Path, threading.Lock] = {}


def _normalise_output(output_dir: str | Path) -> Path:
    if isinstance(output_dir, Path):
        raw = str(output_dir)
    elif isinstance(output_dir, str):
        raw = output_dir
    else:
        raise DemoError("output directory must be a path")
    if not raw.strip():
        raise DemoError("output directory must be non-empty")
    trimmed = raw.rstrip("/") if raw != "/" else raw
    last = trimmed.rsplit("/", 1)[-1]
    if last in {"", ".", ".."}:
        raise DemoError(f"invalid output directory: {raw!r}")
    try:
        expanded = Path(raw).expanduser()
        return Path(os.path.abspath(expanded))
    except (OSError, RuntimeError, ValueError) as exc:
        raise DemoError(f"invalid output directory {raw!r}: {exc}") from exc


def _check_demo_output(output: Path) -> None:
    try:
        if output.is_symlink():
            raise DemoError(f"output path is a symlink: {output}")
        if not output.exists():
            return
        if not output.is_dir():
            raise DemoError(f"output path is not a directory: {output}")
        entries = {entry.name for entry in output.iterdir()}
    except OSError as exc:
        raise DemoError(f"cannot inspect output directory {output}: {exc}") from exc
    unexpected = sorted(entries - _DEMO_OUTPUT_ENTRIES)
    if unexpected:
        raise DemoError(
            f"output directory '{output}' contains unexpected entries: "
            f"{', '.join(unexpected)}"
        )


def _output_thread_lock(output: Path) -> threading.Lock:
    key = output.parent.resolve()
    with _OUTPUT_LOCKS_GUARD:
        return _OUTPUT_LOCKS.setdefault(key, threading.Lock())


@contextmanager
def _commit_lock(output: Path) -> Iterator[None]:
    with _output_thread_lock(output):
        if _fcntl is None:
            yield
            return
        fd = os.open(output.parent.resolve(), os.O_RDONLY)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
            yield
        finally:
            _fcntl.flock(fd, _fcntl.LOCK_UN)
            os.close(fd)


def _publish_stage(stage: Path, output: Path) -> None:
    backup: Path | None = None
    with _commit_lock(output):
        _check_demo_output(output)
        try:
            if output.exists():
                backup = Path(
                    tempfile.mkdtemp(
                        prefix=f".{output.name}.backup-",
                        dir=output.parent,
                    )
                )
                os.replace(output, backup)
            os.replace(stage, output)
        except BaseException as exc:
            if backup is not None and backup.exists():
                if not output.exists():
                    try:
                        os.replace(backup, output)
                    except BaseException as restore_exc:
                        raise DemoError(
                            f"failed to restore previous output from {backup}: "
                            f"{restore_exc}"
                        ) from restore_exc
                    backup = None
                elif not stage.exists():
                    cleanup_backup = backup
                    backup = None
                    try:
                        shutil.rmtree(cleanup_backup)
                    except OSError as cleanup_exc:
                        raise DemoError(
                            f"output committed but backup {cleanup_backup} "
                            f"could not be removed: {cleanup_exc}"
                        ) from cleanup_exc
                elif backup.is_dir() and not any(backup.iterdir()):
                    try:
                        backup.rmdir()
                    except OSError as rmdir_exc:
                        logger.warning(
                            "failed to remove empty backup %s: %s",
                            backup,
                            rmdir_exc,
                        )
                    backup = None
                else:
                    raise DemoError(
                        f"could not install new output; previous output is "
                        f"preserved at {backup}"
                    ) from exc
            raise
        if backup is not None:
            cleanup_backup = backup
            backup = None
            try:
                shutil.rmtree(cleanup_backup)
            except OSError as cleanup_exc:
                raise DemoError(
                    f"new output committed but backup {cleanup_backup} "
                    f"could not be removed: {cleanup_exc}"
                ) from cleanup_exc


def _resolve_paper_dir(paper_dir: object, expected: Path) -> Path:
    if not isinstance(paper_dir, (str, Path)):
        raise DemoError("paper writer must return the paper directory path")
    try:
        resolved = Path(paper_dir).resolve(strict=True)
        expected_resolved = expected.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise DemoError(f"invalid paper directory {paper_dir!r}: {exc}") from exc
    if resolved != expected_resolved or not resolved.is_dir():
        raise DemoError(
            f"paper writer wrote to {resolved}, expected {expected_resolved}"
        )
    return resolved


def _validate_paper_manifest(
    manifest: Mapping[str, object], paper_dir: Path
) -> None:
    sections = manifest.get("sections")
    figures = manifest.get("figures")
    citations = manifest.get("citations")
    if not isinstance(sections, list) or not sections:
        raise DemoError("paper manifest sections must be a non-empty list")
    if not isinstance(figures, list) or not figures:
        raise DemoError("paper manifest figures must be a non-empty list")
    if not isinstance(citations, list):
        raise DemoError("paper manifest citations must be a list")
    try:
        resolved_dir = paper_dir.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise DemoError(f"invalid paper directory {paper_dir}: {exc}") from exc
    for index, figure in enumerate(figures):
        if not isinstance(figure, Mapping):
            raise DemoError(f"paper manifest figure {index} must be an object")
        raw_path = figure.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            raise DemoError(f"paper manifest figure {index} path must be a string")
        relative = Path(raw_path)
        if relative.is_absolute():
            raise DemoError(
                f"paper manifest figure {index} path must be relative: {raw_path}"
            )
        try:
            candidate = (resolved_dir / relative).resolve(strict=True)
            is_file = candidate.is_file()
        except FileNotFoundError as exc:
            raise DemoError(
                f"paper manifest figure {index} file not found: {raw_path}"
            ) from exc
        except (OSError, RuntimeError, ValueError) as exc:
            raise DemoError(
                f"paper manifest figure {index} path is invalid: {raw_path}"
            ) from exc
        if not is_file:
            raise DemoError(
                f"paper manifest figure {index} file not found: {raw_path}"
            )
        if not candidate.is_relative_to(resolved_dir):
            raise DemoError(
                f"paper manifest figure {index} escapes paper directory: {raw_path}"
            )


def _normalise_hypotheses(
    seed: Sequence[_HypothesisLike] | None,
) -> tuple[_HypothesisLike, ...]:
    if seed is None:
        hypotheses = demo_hypotheses()
    else:
        try:
            hypotheses = tuple(seed)
        except TypeError as exc:
            raise DemoError("seed must be an iterable of hypotheses") from exc
    for hypothesis in hypotheses:
        _validate_hypothesis_payload(hypothesis)
    return hypotheses


def _run_stages(
    hypotheses: Sequence[_HypothesisLike],
) -> tuple[_ScheduleReportLike, _PaperTriggerLike, _LoopResultLike]:
    scheduler_report = _run_scheduler(hypotheses)
    for hypothesis_id, error in scheduler_report.failed_experiments():
        raise DemoError(f"experiment {hypothesis_id!r} failed: {error}")
    trigger = pick_best_branch(scheduler_report)
    draft = build_mini_paper(trigger)
    critic_result = run_critic_loop(draft)
    return scheduler_report, trigger, critic_result


def _write_demo_stage(
    stage: Path,
    scheduler_report: _ScheduleReportLike,
    trigger: _PaperTriggerLike,
    critic_result: _LoopResultLike,
    writer: _PaperWriterLike | None,
) -> DemoReport:
    chart = stage / "reward-chart.png"
    write_reward_chart(chart, scheduler_report.paper_triggers, trigger.branch)
    caption = _chart_caption(
        scheduler_report.paper_triggers, trigger.branch
    )
    full_paper = mini_to_full_paper(
        critic_result.draft,
        branch=trigger.branch,
        mean_reward=trigger.mean_reward,
        figure_path=chart,
        figure_caption=caption,
    )

    active_writer: _PaperWriterLike = (
        PaperWriter(MockProseGenerator()) if writer is None else writer
    )
    paper_dir = active_writer.write(full_paper, stage / "paper")
    resolved_paper = _resolve_paper_dir(paper_dir, stage / "paper")
    manifest = _read_json_object(resolved_paper / "manifest.json")
    _validate_paper_manifest(manifest, resolved_paper)
    demo_report = DemoReport(
        scheduler_report=scheduler_report,
        best_branch=trigger.branch,
        best_reward=trigger.mean_reward,
        critic_result=critic_result,
        paper_manifest=manifest,
        stop_reason=scheduler_report.stop_reason,
    )
    report_payload = demo_report.to_dict()
    write_json(stage / "demo-report.json", report_payload)
    write_json(
        stage / "demo-digest.json",
        _digest_from_payload(demo_report, report_payload),
    )
    return demo_report


def run_demo(
    output_dir: str | Path,
    *,
    seed: Sequence[_HypothesisLike] | None = None,
    writer: _PaperWriterLike | None = None,
) -> DemoReport:
    """Run all six stages, write the artifacts, and return the report."""

    output = _normalise_output(output_dir)
    _check_demo_output(output)
    hypotheses = _normalise_hypotheses(seed)
    scheduler_report, trigger, critic_result = _run_stages(hypotheses)

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(
            tempfile.mkdtemp(
                prefix=f".{output.name}.stage-",
                dir=output.parent,
            )
        )
    except OSError as exc:
        raise DemoError(f"cannot create staging directory for {output}: {exc}") from exc

    try:
        try:
            demo_report = _write_demo_stage(
                stage,
                scheduler_report,
                trigger,
                critic_result,
                writer,
            )
        except OSError as exc:
            raise DemoError(f"cannot stage demo artifacts: {exc}") from exc
        try:
            _publish_stage(stage, output)
        except OSError as exc:
            raise DemoError(f"cannot publish demo output: {exc}") from exc
        return demo_report
    finally:
        if stage.exists():
            try:
                shutil.rmtree(stage)
            except OSError as exc:
                if sys.exc_info()[0] is not None:
                    logger.warning(
                        "failed to remove staging directory %s: %s",
                        stage,
                        exc,
                    )
                else:
                    raise


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(
        description="Run the six-stage deterministic research demo."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "demo-out",
        help="output directory (default: module-local demo-out)",
    )
    args = parser.parse_args(argv)
    output = cast(Path, args.output)

    try:
        report = run_demo(output)
    except (
        DemoError,
        SchedulerError,
        PaperValidationError,
        CriticLoopError,
        CritiqueError,
        RevisionError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    manifest = report.paper_manifest
    sections = cast(Sequence[object], manifest.get("sections", []))
    figures = cast(Sequence[object], manifest.get("figures", []))
    citations = cast(Sequence[object], manifest.get("citations", []))
    print(f"stop: {report.stop_reason}")
    print(
        "experiments: "
        f"{report.scheduler_report.experiments_run} run / "
        f"{report.scheduler_report.experiments_started} started"
    )
    print(f"triggers: {len(report.scheduler_report.paper_triggers)}")
    print(f"best: {report.best_branch} ({report.best_reward:.3f})")
    print(
        f"critic: {report.critic_result.verdict} "
        f"after {report.critic_result.rounds} rounds"
    )
    print(
        f"paper: {len(sections)} sections / {len(figures)} figures / "
        f"{len(citations)} citations"
    )
    print(
        "wrote: paper.tex, references.bib, manifest.json, "
        "demo-report.json, demo-digest.json, reward-chart.png"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


