"""Structured critique, bounded revision, and an auditable convergence trace.

A paper draft is scored on five fixed dimensions. A critic returns both the
score vector and structured suggestions; a reviser applies each suggestion as
a targeted change. The harness owns the round counter, the trace, and the
stopping rules, so a critic and a reviser never share mutable state.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol


DIMENSIONS: tuple[str, ...] = (
    "clarity",
    "novelty",
    "evidence",
    "methodology",
    "related_work",
)
FINAL_VERDICTS: tuple[str, ...] = ("target", "plateau", "budget")
TRACE_VERDICTS: tuple[str, ...] = ("continue", *FINAL_VERDICTS)
ORIGINALITY_TAGS: tuple[str, ...] = ("low", "medium", "high")


class CritiqueError(ValueError):
    """A suggestion or critique violates the structured-critique contract."""


class RevisionError(ValueError):
    """A revision request cannot be applied to the target draft."""


class CriticLoopError(ValueError):
    """The loop is misconfigured or a participant breaks the protocol."""


@dataclass(frozen=True, slots=True)
class Suggestion:
    """One targeted revision: a dimension, a section target, and an edit."""

    dimension: str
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
        if self.round < 1:
            raise CritiqueError("critique round must be >= 1")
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

        for dimension in DIMENSIONS:
            value = self.scores[dimension]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 10.0
            ):
                raise CritiqueError(
                    f"score for {dimension!r} must be a finite number in [0, 10]"
                )

        canonical = {dim: float(self.scores[dim]) for dim in DIMENSIONS}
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
