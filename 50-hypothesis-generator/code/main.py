"""Deterministic hypothesis generation, novelty filtering, and ranking.

The module follows the capstone specification: a temperature-ramped sampler
produces tagged drafts, a hashed bag-of-words embedding filters near
duplicates, and the survivors are ranked by novelty, specificity, and
testability.  Everything here is standard library so the demo is portable.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass


class HypothesisParseError(ValueError):
    """Raised when a sampler response does not follow the tagged contract."""


@dataclass(frozen=True, slots=True)
class ParsedDraft:
    """A validated hypothesis before novelty and rank scores are attached."""

    text: str
    variables: list[str]
    metric: str
    baseline_ref: str | None


@dataclass(frozen=True, slots=True)
class Hypothesis:
    """A hypothesis queued for the downstream experiment runner."""

    id: int
    text: str
    variables: list[str]
    metric: str
    baseline_ref: str | None
    draft_pass: int
    temperature: float
    novelty_score: float
    rank_score: float


@dataclass(frozen=True, slots=True)
class GenerationReport:
    """Accounting for every draft attempted during one generator run."""

    seed_prompt: str
    seed: int
    temperatures: tuple[float, ...]
    drafts: int
    parsed: int
    parse_failures: int
    duplicates_rejected: int
    accepted: int


_TAG_RE = re.compile(
    r"^(CLAIM|VARIABLES|METRIC|BASELINE):[ \t]*(.*)$",
    re.IGNORECASE | re.MULTILINE,
)
_VARIABLE_SPLIT_RE = re.compile(r"[,;]")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def parse_response(response: str) -> ParsedDraft:
    """Parse one tagged sampler response.

    Required tags are CLAIM, VARIABLES, and METRIC.  BASELINE is optional.
    Tag names are case-insensitive, but each tag may appear at most once.
    Lines that do not start with a recognised tag are ignored.
    """

    tags: dict[str, str] = {}
    for match in _TAG_RE.finditer(response):
        name = match.group(1).upper()
        if name in tags:
            raise HypothesisParseError(f"duplicate {name} tag")
        tags[name] = match.group(2).strip()

    claim = tags.get("CLAIM", "").strip()
    variables_raw = tags.get("VARIABLES", "").strip()
    metric = tags.get("METRIC", "").strip()
    baseline_ref = tags.get("BASELINE", "").strip() or None

    if not claim:
        raise HypothesisParseError("missing or empty CLAIM tag")
    if not variables_raw:
        raise HypothesisParseError("missing or empty VARIABLES tag")
    if not metric:
        raise HypothesisParseError("missing or empty METRIC tag")

    variables: list[str] = []
    for raw_variable in _VARIABLE_SPLIT_RE.split(variables_raw):
        variable = raw_variable.strip()
        if variable and variable not in variables:
            variables.append(variable)
    if not variables:
        raise HypothesisParseError("VARIABLES tag contains no names")

    return ParsedDraft(
        text=claim,
        variables=variables,
        metric=metric,
        baseline_ref=baseline_ref,
    )


def tokenize(text: str) -> list[str]:
    """Return lowercase alphanumeric unigrams."""

    return _TOKEN_RE.findall(text.lower())


def embed(text: str, dimensions: int = 256) -> tuple[float, ...]:
    """Turn text into a deterministic unit-normalised hashed bag of unigrams.

    BLAKE2b is used instead of :func:`hash` because the built-in hash is
    salted per process.  An empty token stream produces an all-zero vector.
    """

    if dimensions < 1:
        raise ValueError("dimensions must be at least 1")

    vector = [0.0] * dimensions
    for token in tokenize(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest, "big") % dimensions
        vector[index] += 1.0

    norm = math.sqrt(math.fsum(value * value for value in vector))
    if norm == 0.0:
        return tuple(vector)
    return tuple(value / norm for value in vector)


def cosine_distance(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine distance in [0, 1] for non-negative embedding vectors."""

    if len(left) != len(right):
        raise ValueError("vectors must have the same length")

    dot = math.fsum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(math.fsum(value * value for value in left))
    right_norm = math.sqrt(math.fsum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 1.0

    similarity = dot / (left_norm * right_norm)
    similarity = max(-1.0, min(1.0, similarity))
    return max(0.0, min(1.0, 1.0 - similarity))


def nearest_novelty(
    embedding: Sequence[float],
    priors: Sequence[Sequence[float]],
) -> float:
    """Return the distance to the closest prior survivor, or 1.0 if none."""

    if not priors:
        return 1.0
    return min(cosine_distance(embedding, prior) for prior in priors)


def passes_novelty(novelty: float, threshold: float) -> bool:
    """Return True only when novelty is strictly above the threshold."""

    return novelty > threshold
