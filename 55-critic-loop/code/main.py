"""Structured critique, bounded revision, and an auditable convergence trace.

A paper draft is scored on five fixed dimensions. A critic returns both the
score vector and structured suggestions; a reviser applies each suggestion as
a targeted change. The harness owns the round counter, the trace, and the
stopping rules, so a critic and a reviser never share mutable state.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Protocol, TypedDict, get_args


Dimension = Literal[
    "clarity",
    "novelty",
    "evidence",
    "methodology",
    "related_work",
]
FinalVerdict = Literal["target", "plateau", "budget"]
TraceVerdict = Literal["continue", "target", "plateau", "budget"]
OriginalityTag = Literal["low", "medium", "high"]

DIMENSIONS: tuple[Dimension, ...] = get_args(Dimension)
FINAL_VERDICTS: tuple[FinalVerdict, ...] = get_args(FinalVerdict)
TRACE_VERDICTS: tuple[TraceVerdict, ...] = get_args(TraceVerdict)
ORIGINALITY_TAGS: tuple[OriginalityTag, ...] = get_args(OriginalityTag)
_WORD_COUNT_RE = re.compile(r"\b\w+\b")


class CritiqueError(ValueError):
    """A suggestion or critique violates the structured-critique contract."""


class RevisionError(ValueError):
    """A revision request cannot be applied to the target draft."""


class CriticLoopError(ValueError):
    """The loop is misconfigured or a participant breaks the protocol."""


def _require_bounded_score(
    value: object,
    label: str,
    error_type: type[ValueError],
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise error_type(f"{label} must be a finite number in [0, 10]")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 10.0:
        raise error_type(f"{label} must be a finite number in [0, 10]")
    return number


@dataclass(frozen=True, slots=True)
class Suggestion:
    """One targeted revision: a dimension, a section target, and an edit."""

    dimension: Dimension
    target: str
    edit: str

    def __post_init__(self) -> None:
        if self.dimension not in DIMENSIONS:
            raise CritiqueError(f"unknown dimension: {self.dimension!r}")
        if not self.target.strip():
            raise CritiqueError("suggestion target must be non-empty")
        if not self.edit.strip():
            raise CritiqueError("suggestion edit must be non-empty")
        object.__setattr__(self, "target", self.target.strip())
        object.__setattr__(self, "edit", self.edit.strip())


@dataclass(frozen=True, slots=True)
class Critique:
    """A score vector and the suggestions that are meant to improve it."""

    scores: Mapping[str, float]
    suggestions: tuple[Suggestion, ...]
    round: int
    reason: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.round, bool)
            or not isinstance(self.round, int)
            or self.round < 1
        ):
            raise CritiqueError("critique round must be an integer >= 1")
        if not self.reason.strip():
            raise CritiqueError("critique reason must be non-empty")

        provided = set(self.scores)
        expected = set(DIMENSIONS)
        missing = [dim for dim in DIMENSIONS if dim not in provided]
        unexpected = sorted(provided - expected)
        if missing:
            raise CritiqueError(f"missing dimensions: {', '.join(missing)}")
        if unexpected:
            raise CritiqueError(f"unexpected dimensions: {', '.join(unexpected)}")

        canonical = {
            dimension: _require_bounded_score(
                self.scores[dimension],
                f"score for {dimension!r}",
                CritiqueError,
            )
            for dimension in DIMENSIONS
        }
        object.__setattr__(self, "scores", MappingProxyType(canonical))
        object.__setattr__(self, "suggestions", tuple(self.suggestions))
        object.__setattr__(self, "reason", self.reason.strip())


@dataclass(frozen=True, slots=True)
class Section:
    """One ordered section with prose and structured evidence references."""

    id: str
    title: str
    body: str = ""
    figure_refs: tuple[str, ...] = ()
    citation_refs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Paper:
    """The minimal standalone draft shape the critic and reviser operate on."""

    title: str
    abstract: str
    sections: tuple[Section, ...]
    originality_tag: str = "medium"


class Critic(Protocol):
    """Scores a draft and proposes targeted revisions for one round."""

    def critique(self, draft: Paper, round: int) -> Critique: ...


class Reviser(Protocol):
    """Applies structured suggestions and returns a new draft."""

    def revise(self, draft: Paper, suggestions: Sequence[Suggestion]) -> Paper: ...


CLARITY_EDIT = (
    "This revision states the section's claim first, defines each technical term "
    "on first use, and separates the argument into short, verifiable steps that "
    "a reader can follow without external notes."
)
METHOD_EDIT = (
    "The method fixes the dataset, the baseline, and the evaluation protocol "
    "before any result is reported, then records each run with a seed and a "
    "configuration hash so another group can reproduce the comparison."
)
RELATED_EDIT = (
    "The related-work review groups prior systems by the problem they solve, "
    "states how each one differs from this draft, and names the closest baseline "
    "that the experiments must beat."
)
EVIDENCE_EDIT = (
    "The section points to the figure and citation that support its main claim "
    "so a reader can check the evidence without searching the appendix."
)


def _word_count(text: str) -> int:
    return len(_WORD_COUNT_RE.findall(text))


def _normalise_title(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def _section_id_error(sections: Sequence[Section]) -> str | None:
    seen: set[str] = set()
    for section in sections:
        if not isinstance(section.id, str) or not section.id.strip():
            return "section id must be non-empty"
        if section.id in seen:
            return f"duplicate section id: '{section.id}'"
        seen.add(section.id)
    return None


def _score_paper(
    paper: Paper,
    method_index: int | None,
    related_index: int | None,
) -> dict[str, float]:
    section_count = len(paper.sections)
    word_counts = [_word_count(section.body) for section in paper.sections]
    average_words = (
        sum(word_counts) / section_count
        if section_count
        else 0.0
    )
    clarity = min(10.0, average_words / 12.0)
    novelty = {
        "low": 2.0,
        "medium": 5.0,
        "high": 10.0,
    }.get(paper.originality_tag.strip().casefold(), 0.0)
    figure_coverage = (
        sum(1 for section in paper.sections if section.figure_refs) / section_count
        if section_count
        else 0.0
    )
    citation_coverage = (
        sum(1 for section in paper.sections if section.citation_refs) / section_count
        if section_count
        else 0.0
    )
    evidence = min(10.0, 10.0 * (0.6 * figure_coverage + 0.4 * citation_coverage))
    methodology = (
        0.0
        if method_index is None
        else min(10.0, word_counts[method_index] / 4.0)
    )
    related_work = (
        0.0
        if related_index is None
        else min(10.0, word_counts[related_index] / 4.0)
    )

    values = {
        "clarity": clarity,
        "novelty": novelty,
        "evidence": evidence,
        "methodology": methodology,
        "related_work": related_work,
    }
    return {dimension: round(values[dimension], 3) for dimension in DIMENSIONS}


def _ceiling_reason(scores: Mapping[str, float]) -> str:
    below_ceiling = [
        f"{dimension}={scores[dimension]:.3f}"
        for dimension in DIMENSIONS
        if scores[dimension] < 10.0
    ]
    if not below_ceiling:
        return "all dimensions at ceiling"
    return f"below ceiling: {', '.join(below_ceiling)}"


class DeterministicCritic:
    """Scores structural signals and proposes edits that move them upward."""

    @staticmethod
    def _clarity_suggestions(
        draft: Paper, scores: Mapping[str, float]
    ) -> list[Suggestion]:
        if scores["clarity"] >= 10.0:
            return []
        return [
            Suggestion("clarity", section.id, CLARITY_EDIT)
            for section in draft.sections
        ]

    @staticmethod
    def _novelty_suggestions(scores: Mapping[str, float]) -> list[Suggestion]:
        if scores["novelty"] >= 10.0:
            return []
        return [Suggestion("novelty", "metadata:originality_tag", "high")]

    @staticmethod
    def _evidence_suggestions(
        draft: Paper, scores: Mapping[str, float]
    ) -> list[Suggestion]:
        if scores["evidence"] >= 10.0:
            return []
        suggestions: list[Suggestion] = []
        for section in draft.sections:
            if not section.figure_refs:
                suggestions.append(
                    Suggestion("evidence", section.id, EVIDENCE_EDIT)
                )
            if not section.citation_refs:
                suggestions.append(
                    Suggestion("evidence", section.id, EVIDENCE_EDIT)
                )
        return suggestions

    @staticmethod
    def _methodology_suggestions(
        draft: Paper,
        scores: Mapping[str, float],
        method_index: int | None,
    ) -> list[Suggestion]:
        if scores["methodology"] >= 10.0:
            return []
        return [
            Suggestion(
                "methodology",
                draft.sections[method_index].id
                if method_index is not None
                else "Method",
                METHOD_EDIT,
            )
        ]

    @staticmethod
    def _related_work_suggestions(
        draft: Paper,
        scores: Mapping[str, float],
        related_index: int | None,
    ) -> list[Suggestion]:
        if scores["related_work"] >= 10.0:
            return []
        return [
            Suggestion(
                "related_work",
                draft.sections[related_index].id
                if related_index is not None
                else "Related Work",
                RELATED_EDIT,
            )
        ]

    def critique(self, draft: Paper, round: int) -> Critique:
        section_error = _section_id_error(draft.sections)
        if section_error is not None:
            raise CritiqueError(section_error)
        if not draft.sections:
            raise CritiqueError("draft must contain at least one section")
        method_index = _resolve_index(draft.sections, "Method")
        related_index = _resolve_index(draft.sections, "Related Work")
        scores = _score_paper(draft, method_index, related_index)
        suggestions = [
            *self._clarity_suggestions(draft, scores),
            *self._novelty_suggestions(scores),
            *self._evidence_suggestions(draft, scores),
            *self._methodology_suggestions(draft, scores, method_index),
            *self._related_work_suggestions(draft, scores, related_index),
        ]
        return Critique(
            scores=scores,
            suggestions=tuple(suggestions),
            round=round,
            reason=_ceiling_reason(scores),
        )


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")
    return slug or "section"


def _unique_slug(base: str, existing: Collection[str]) -> str:
    candidate = base
    suffix = 2
    while candidate in existing:
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def _next_ref(prefix: str, existing: Sequence[str]) -> str:
    number = len(existing) + 1
    candidate = f"{prefix}{number}"
    taken = set(existing)
    while candidate in taken:
        number += 1
        candidate = f"{prefix}{number}"
    return candidate


def _resolve_index(sections: Sequence[Section], target: str) -> int | None:
    for index, section in enumerate(sections):
        if section.id == target:
            return index
    wanted = _normalise_title(target)
    for index, section in enumerate(sections):
        if _normalise_title(section.title) == wanted:
            return index
    return None


def _append_body(body: str, edit: str) -> str:
    return f"{body.rstrip()}\n\n{edit}" if body.strip() else edit


def _apply_novelty(suggestion: Suggestion) -> str:
    if suggestion.target != "metadata:originality_tag":
        raise RevisionError(
            "novelty suggestions must target metadata:originality_tag"
        )
    tag = suggestion.edit.casefold()
    if tag not in ORIGINALITY_TAGS:
        raise RevisionError(f"unknown originality tag: {suggestion.edit!r}")
    return tag


def _extend_evidence_refs(
    section: Section,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    figure_refs = section.figure_refs
    citation_refs = section.citation_refs
    if not figure_refs:
        figure_refs = (
            *figure_refs,
            _next_ref(f"fig:{section.id}-", figure_refs),
        )
    elif not citation_refs:
        citation_refs = (
            *citation_refs,
            _next_ref(f"cite:{section.id}-", citation_refs),
        )
    else:
        figure_refs = (
            *figure_refs,
            _next_ref(f"fig:{section.id}-", figure_refs),
        )
    return figure_refs, citation_refs


def _apply_section_suggestion(
    sections: list[Section],
    suggestion: Suggestion,
    id_to_index: dict[str, int],
    title_to_index: dict[str, int],
) -> None:
    index = id_to_index.get(suggestion.target)
    if index is None:
        index = title_to_index.get(_normalise_title(suggestion.target))
    if index is None:
        canonical = {
            "methodology": "method",
            "related_work": "related work",
        }.get(suggestion.dimension)
        if canonical is None or _normalise_title(suggestion.target) != canonical:
            raise RevisionError(
                f"suggestion targets unknown section: {suggestion.target!r}"
            )
        section_id = _unique_slug(
            _slugify(suggestion.target),
            id_to_index.keys(),
        )
        sections.append(
            Section(section_id, suggestion.target, body=suggestion.edit)
        )
        new_index = len(sections) - 1
        id_to_index[section_id] = new_index
        title_to_index.setdefault(
            _normalise_title(suggestion.target), new_index
        )
        return

    section = sections[index]
    body = _append_body(section.body, suggestion.edit)
    figure_refs = section.figure_refs
    citation_refs = section.citation_refs
    if suggestion.dimension == "evidence":
        figure_refs, citation_refs = _extend_evidence_refs(section)
    sections[index] = replace(
        section,
        body=body,
        figure_refs=figure_refs,
        citation_refs=citation_refs,
    )


class DeterministicReviser:
    """Applies suggestions as targeted appends and structured evidence refs."""

    def revise(self, draft: Paper, suggestions: Sequence[Suggestion]) -> Paper:
        section_error = _section_id_error(draft.sections)
        if section_error is not None:
            raise RevisionError(section_error)
        sections: list[Section] = list(draft.sections)
        originality_tag = draft.originality_tag
        id_to_index: dict[str, int] = {}
        title_to_index: dict[str, int] = {}
        for index, section in enumerate(sections):
            id_to_index[section.id] = index
            title_to_index.setdefault(_normalise_title(section.title), index)

        for suggestion in suggestions:
            if suggestion.dimension == "novelty":
                originality_tag = _apply_novelty(suggestion)
            else:
                _apply_section_suggestion(
                    sections, suggestion, id_to_index, title_to_index
                )

        return Paper(
            title=draft.title,
            abstract=draft.abstract,
            sections=tuple(sections),
            originality_tag=originality_tag,
        )


def make_deterministic_critic_pair() -> tuple[DeterministicCritic, DeterministicReviser]:
    """Return the shipped critic and its matching deterministic reviser."""

    return DeterministicCritic(), DeterministicReviser()


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """One round's score vector and the convergence verdict it produced."""

    round: int
    scores: Mapping[str, float]
    mean_score: float
    improvement: float | None
    suggestion_count: int
    verdict: TraceVerdict

    def __post_init__(self) -> None:
        object.__setattr__(self, "scores", MappingProxyType(dict(self.scores)))


@dataclass(frozen=True, slots=True)
class LoopResult:
    """The final draft and the complete audit trail of its revisions."""

    draft: Paper
    trace: tuple[TraceEvent, ...]
    verdict: FinalVerdict

    def __post_init__(self) -> None:
        if not self.trace:
            raise CriticLoopError("LoopResult requires at least one trace event")
        if self.verdict not in FINAL_VERDICTS:
            raise CriticLoopError(f"unknown final verdict: {self.verdict!r}")
        object.__setattr__(self, "trace", tuple(self.trace))

    @property
    def rounds(self) -> int:
        return len(self.trace)

    @property
    def final_scores(self) -> Mapping[str, float]:
        return self.trace[-1].scores

    @property
    def converged(self) -> bool:
        return self.verdict in {"target", "plateau"}


@dataclass(frozen=True, slots=True)
class CriticLoop:
    """Owns the round counter, trace, and the three ordered stopping rules."""

    critic: Critic
    reviser: Reviser
    target_score: float = 8.0
    plateau_epsilon: float = 0.1
    max_rounds: int = 5

    def __post_init__(self) -> None:
        target_score = _require_bounded_score(
            self.target_score, "target_score", CriticLoopError
        )
        plateau_epsilon = _require_bounded_score(
            self.plateau_epsilon, "plateau_epsilon", CriticLoopError
        )
        if (
            isinstance(self.max_rounds, bool)
            or not isinstance(self.max_rounds, int)
            or self.max_rounds < 1
        ):
            raise CriticLoopError("max_rounds must be an integer >= 1")
        object.__setattr__(self, "target_score", target_score)
        object.__setattr__(self, "plateau_epsilon", plateau_epsilon)

    def _stopping_verdict(
        self,
        scores: Mapping[str, float],
        round_number: int,
        plateau_streak: int,
    ) -> FinalVerdict | None:
        if all(
            scores[dimension] >= self.target_score
            for dimension in DIMENSIONS
        ):
            return "target"
        if plateau_streak >= 2:
            return "plateau"
        if round_number >= self.max_rounds:
            return "budget"
        return None

    def run(self, draft: Paper) -> LoopResult:
        section_error = _section_id_error(draft.sections)
        if section_error is not None:
            raise CriticLoopError(section_error)
        previous_mean: float | None = None
        plateau_streak = 0
        current = draft
        trace: list[TraceEvent] = []

        for round_number in range(1, self.max_rounds + 1):
            critique = self.critic.critique(current, round_number)
            if critique.round != round_number:
                raise CriticLoopError(
                    f"critic returned round {critique.round}, "
                    f"expected {round_number}"
                )

            mean = sum(
                critique.scores[dimension] for dimension in DIMENSIONS
            ) / len(DIMENSIONS)
            improvement = (
                None if previous_mean is None else mean - previous_mean
            )
            if improvement is not None:
                plateau_streak = (
                    plateau_streak + 1
                    if improvement < self.plateau_epsilon
                    else 0
                )

            final_verdict = self._stopping_verdict(
                critique.scores,
                round_number,
                plateau_streak,
            )
            verdict: TraceVerdict = (
                "continue" if final_verdict is None else final_verdict
            )
            trace.append(
                TraceEvent(
                    round=round_number,
                    scores=critique.scores,
                    mean_score=mean,
                    improvement=improvement,
                    suggestion_count=len(critique.suggestions),
                    verdict=verdict,
                )
            )
            if final_verdict is not None:
                return LoopResult(
                    draft=current,
                    trace=tuple(trace),
                    verdict=final_verdict,
                )

            current = self.reviser.revise(current, critique.suggestions)
            previous_mean = mean

        raise CriticLoopError("critic loop exited without a verdict")


def build_demo_paper() -> Paper:
    """Build the synthetic draft used by the CLI and the convergence tests."""

    return Paper(
        title="Critic Loop: A Deterministic Draft",
        abstract=(
            "A synthetic paper used to demonstrate structured critique and "
            "bounded revision. It makes no scientific claims."
        ),
        sections=(
            Section(
                id="introduction",
                title="Introduction",
                body=(
                    "A paper draft is a set of claims that a reader must be able "
                    "to check. This draft treats revision as a controlled loop: a "
                    "critic scores the current text, a reviser applies only the "
                    "requested edits, and the harness records each round before "
                    "deciding whether to continue."
                ),
            ),
            Section(
                id="results",
                title="Results",
                body=(
                    "The demonstration uses a small synthetic draft. It contains "
                    "no real experiments. The scores therefore describe the "
                    "presence of structural evidence, not scientific quality. The "
                    "trace makes each change observable, including the rounds "
                    "where a dimension stalls."
                ),
            ),
            Section(
                id="discussion",
                title="Discussion",
                body=(
                    "Convergence is a property of the loop, not of the prose "
                    "alone. A critic that always approves stops immediately; a "
                    "critic that never approves spends the full budget. The useful "
                    "critic moves the score vector toward the target and exposes "
                    "when it cannot."
                ),
            ),
        ),
        originality_tag="medium",
    )


class SectionDict(TypedDict):
    body: str
    citation_refs: list[str]
    figure_refs: list[str]
    id: str
    title: str


class PaperDict(TypedDict):
    abstract: str
    originality_tag: str
    sections: list[SectionDict]
    title: str


class TraceEventDict(TypedDict):
    improvement: float | None
    mean_score: float
    round: int
    scores: dict[str, float]
    suggestion_count: int
    verdict: TraceVerdict


def paper_to_dict(paper: Paper) -> PaperDict:
    """Serialize the paper contract without depending on dataclass internals."""

    return PaperDict(
        abstract=paper.abstract,
        originality_tag=paper.originality_tag,
        sections=[
            SectionDict(
                body=section.body,
                citation_refs=list(section.citation_refs),
                figure_refs=list(section.figure_refs),
                id=section.id,
                title=section.title,
            )
            for section in paper.sections
        ],
        title=paper.title,
    )


def trace_event_to_dict(event: TraceEvent) -> TraceEventDict:
    """Serialize one trace event with the five dimensions in canonical order."""

    return TraceEventDict(
        improvement=event.improvement,
        mean_score=event.mean_score,
        round=event.round,
        scores={
            dimension: event.scores[dimension] for dimension in DIMENSIONS
        },
        suggestion_count=event.suggestion_count,
        verdict=event.verdict,
    )


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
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
        except OSError:
            pass
        raise


def _trace_payload(result: LoopResult, loop: CriticLoop) -> dict[str, object]:
    return {
        "config": {
            "max_rounds": loop.max_rounds,
            "plateau_epsilon": loop.plateau_epsilon,
            "target_score": loop.target_score,
        },
        "converged": result.converged,
        "final_scores": {
            dimension: result.final_scores[dimension]
            for dimension in DIMENSIONS
        },
        "rounds": result.rounds,
        "trace": [trace_event_to_dict(event) for event in result.trace],
        "verdict": result.verdict,
    }


def _format_trace(result: LoopResult) -> str:
    header = (
        f"{'round':>5} {'clarity':>8} {'novelty':>8} {'evidence':>9} "
        f"{'methodology':>12} {'related_work':>13} {'mean':>7} "
        f"{'suggestions':>12} verdict"
    )
    lines = [header]
    for event in result.trace:
        lines.append(
            f"{event.round:>5} {event.scores['clarity']:>8.3f} "
            f"{event.scores['novelty']:>8.3f} {event.scores['evidence']:>9.3f} "
            f"{event.scores['methodology']:>12.3f} "
            f"{event.scores['related_work']:>13.3f} "
            f"{event.mean_score:>7.3f} {event.suggestion_count:>12} "
            f"{event.verdict}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the deterministic critic/reviser pair and write its trace."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("demo-out"),
        help="directory for trace.json and final-draft.json (default: demo-out)",
    )
    parser.add_argument(
        "--target",
        type=float,
        default=8.0,
        help="score every dimension must reach (default: 8.0)",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.1,
        help="mean-improvement threshold for plateau detection (default: 0.1)",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=5,
        help="hard round budget (default: 5)",
    )
    args = parser.parse_args(argv)

    critic, reviser = make_deterministic_critic_pair()
    try:
        loop = CriticLoop(
            critic=critic,
            reviser=reviser,
            target_score=args.target,
            plateau_epsilon=args.epsilon,
            max_rounds=args.max_rounds,
        )
    except CriticLoopError as exc:
        parser.error(str(exc))

    result = loop.run(build_demo_paper())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "trace.json", _trace_payload(result, loop))
    write_json(output / "final-draft.json", paper_to_dict(result.draft))

    print(_format_trace(result))
    print(f"verdict: {result.verdict}")
    print(f"rounds: {result.rounds}")
    print(f"sections: {len(result.draft.sections)}")
    print(f"originality_tag: {result.draft.originality_tag}")
    print("wrote trace.json")
    print("wrote final-draft.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
