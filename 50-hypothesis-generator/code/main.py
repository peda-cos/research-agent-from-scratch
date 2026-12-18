"""Deterministic hypothesis generation, novelty filtering, and ranking.

The module follows the capstone specification: a temperature-ramped sampler
produces tagged drafts, a hashed bag-of-words embedding filters near
duplicates, and the survivors are ranked by novelty, specificity, and
testability.  Everything here is standard library so the demo is portable.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol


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
_TOKEN_RE = re.compile(r"[^\W_]+")


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer of at least 1")
    return value


def _require_finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _collect_tags(response: object) -> dict[str, str]:
    if not isinstance(response, str):
        raise HypothesisParseError("response must be a string")
    tags: dict[str, str] = {}
    for match in _TAG_RE.finditer(response):
        name = match.group(1).upper()
        if name in tags:
            raise HypothesisParseError(f"duplicate {name} tag")
        tags[name] = match.group(2).strip()
    return tags


def _split_variables(raw: str) -> list[str]:
    variables: list[str] = []
    seen: set[str] = set()
    for raw_variable in _VARIABLE_SPLIT_RE.split(raw):
        variable = raw_variable.strip()
        if variable and variable not in seen:
            seen.add(variable)
            variables.append(variable)
    return variables


def parse_response(response: str) -> ParsedDraft:
    """Parse one tagged sampler response.

    Required tags are CLAIM, VARIABLES, and METRIC.  BASELINE is optional.
    Tag names are case-insensitive, but each tag may appear at most once.
    Lines that do not start with a recognised tag are ignored.
    """

    tags = _collect_tags(response)

    claim = tags.get("CLAIM", "").strip()
    variables_raw = tags.get("VARIABLES", "").strip()
    metric = tags.get("METRIC", "").strip()
    baseline_ref = tags.get("BASELINE", "").strip() or None

    if not claim:
        raise HypothesisParseError("missing or empty CLAIM tag")
    if _TOKEN_RE.search(claim) is None:
        raise HypothesisParseError("CLAIM contains no tokens")
    if not variables_raw:
        raise HypothesisParseError("missing or empty VARIABLES tag")
    if not metric:
        raise HypothesisParseError("missing or empty METRIC tag")

    variables = _split_variables(variables_raw)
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

    dimensions = _require_positive_int(dimensions, "dimensions")
    return _embed_cached(text, dimensions)


@lru_cache(maxsize=8192)
def _token_bucket(token: str, dimensions: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dimensions


@lru_cache(maxsize=512)
def _embed_cached(text: str, dimensions: int) -> tuple[float, ...]:
    counts = Counter(tokenize(text))
    if not counts:
        return (0.0,) * dimensions

    vector = [0.0] * dimensions
    for token, count in counts.items():
        vector[_token_bucket(token, dimensions)] += count

    norm = math.sqrt(math.fsum(value * value for value in vector if value))
    if norm == 0.0:
        return tuple(vector)
    normalized = [0.0] * dimensions
    for index, value in enumerate(vector):
        if value:
            normalized[index] = value / norm
    return tuple(normalized)


def _cosine_distance_with_norms(
    left: Sequence[float],
    right: Sequence[float],
    left_norm: float,
    right_norm: float,
) -> float:
    if len(left) != len(right):
        raise ValueError("vectors must have the same length")
    dot = math.fsum(a * b for a, b in zip(left, right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 1.0
    similarity = dot / (left_norm * right_norm)
    similarity = max(-1.0, min(1.0, similarity))
    return max(0.0, min(1.0, 1.0 - similarity))


def cosine_distance(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine distance in [0, 1] for non-negative embedding vectors."""

    if len(left) != len(right):
        raise ValueError("vectors must have the same length")

    left_norm = math.sqrt(math.fsum(value * value for value in left))
    right_norm = math.sqrt(math.fsum(value * value for value in right))
    return _cosine_distance_with_norms(left, right, left_norm, right_norm)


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


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    """Tunable sampler, filter, and ranking settings."""

    n_passes: int = 6
    t_min: float = 0.2
    t_max: float = 1.2
    novelty_threshold: float = 0.25
    w_novelty: float = 0.4
    w_specificity: float = 0.3
    w_testability: float = 0.3
    specificity_target: int = 3
    embedding_dimensions: int = 256

    def __post_init__(self) -> None:
        _require_positive_int(self.n_passes, "n_passes")

        for name in ("t_min", "t_max", "novelty_threshold",
                     "w_novelty", "w_specificity", "w_testability"):
            _require_finite_number(getattr(self, name), name)
        if self.t_min < 0.0:
            raise ValueError("t_min must be non-negative")
        if self.t_max < self.t_min:
            raise ValueError("t_max must be greater than or equal to t_min")
        if not 0.0 <= self.novelty_threshold <= 1.0:
            raise ValueError("novelty_threshold must be in [0, 1]")

        weights = (self.w_novelty, self.w_specificity, self.w_testability)
        if any(weight < 0.0 for weight in weights):
            raise ValueError("rank weights must be non-negative")
        if not any(weight > 0.0 for weight in weights):
            raise ValueError("at least one rank weight must be positive")

        _require_positive_int(self.specificity_target, "specificity_target")
        _require_positive_int(self.embedding_dimensions, "embedding_dimensions")

    def schedule(self) -> tuple[float, ...]:
        """Return n_passes evenly spaced temperatures from t_min to t_max."""

        if self.n_passes == 1:
            return (self.t_min,)
        step = (self.t_max - self.t_min) / (self.n_passes - 1)
        values = [self.t_min + index * step for index in range(self.n_passes - 1)]
        values.append(self.t_max)
        return tuple(values)


class LLM(Protocol):
    """Minimal sampler contract; MockLLM and real-provider adapters implement it."""

    def sample(self, prompt: str, temperature: float, seed: int) -> str:
        """Return scripted or provider-generated text for one pass."""
        ...


MOCK_T_MIN = 0.2
MOCK_T_MAX = 1.2
TEMPERATURE_BOUNDARIES = (0.3, 0.5, 0.7, 0.9, 1.1)
MOCK_FALLBACK = "No tagged hypothesis is scripted for this prompt."


class MockLLM:
    """Deterministic scripted sampler keyed by prompt signature and temperature band."""

    def __init__(
        self,
        responses: Mapping[tuple[str, int], str | Sequence[str]],
    ) -> None:
        self._responses: dict[tuple[str, int], tuple[str, ...]] = {}
        for key, value in responses.items():
            if isinstance(value, str):
                variants = (value,)
            else:
                try:
                    variants = tuple(value)
                except TypeError as exc:
                    raise ValueError(
                        f"responses for {key!r} must be non-empty strings"
                    ) from exc
            if not variants or not all(
                isinstance(item, str) and item.strip() for item in variants
            ):
                raise ValueError(f"responses for {key!r} must be non-empty strings")
            self._responses[key] = variants

    @staticmethod
    def prompt_signature(prompt: str) -> str:
        """Canonicalise a prompt for table lookup."""

        return " ".join(prompt.lower().split())

    @staticmethod
    def temperature_bucket(temperature: float) -> int:
        """Map a temperature to one of six half-open bands."""

        if not math.isfinite(temperature):
            raise ValueError("temperature must be finite")
        return bisect.bisect_right(TEMPERATURE_BOUNDARIES, temperature)

    def sample(self, prompt: str, temperature: float, seed: int) -> str:
        """Return one scripted response, a fallback, or the low-temperature parrot."""

        if not math.isfinite(temperature):
            raise ValueError("temperature must be finite")
        if temperature < MOCK_T_MIN:
            return prompt
        if temperature > MOCK_T_MAX:
            return f"OFF-TOPIC DRAFT: {prompt}"

        key = (self.prompt_signature(prompt), self.temperature_bucket(temperature))
        variants = self._responses.get(key)
        if not variants:
            return MOCK_FALLBACK
        return variants[seed % len(variants)]


DEMO_PROMPT = (
    "Does retrieval augmentation reduce unsupported claims in small language models?"
)


def _tagged_response(
    claim: str,
    variables: str,
    metric: str,
    baseline: str | None = None,
) -> str:
    lines = [f"CLAIM: {claim}", f"VARIABLES: {variables}", f"METRIC: {metric}"]
    if baseline is not None:
        lines.append(f"BASELINE: {baseline}")
    return "\n".join(lines)


def demo_table() -> dict[tuple[str, int], tuple[str, ...]]:
    """Build the six-band, two-variant scripted fixture used by the demo."""

    signature = MockLLM.prompt_signature(DEMO_PROMPT)
    duplicate_0 = _tagged_response(
        "Few-shot retrieval demonstrations reduce factual errors in small language "
        "models more than increasing model size.",
        "retrieval_examples, model_scale, task_format",
        "factual_error_rate",
        "scaling-law-baseline-2024",
    )
    duplicate_1 = _tagged_response(
        "Sentence-level retrieval granularity improves attribution precision "
        "compared with document-level retrieval in multi-hop question answering.",
        "retrieval_granularity, hop_count, answer_span",
        "attribution_precision",
        "multihop-rag-2023",
    )

    return {
        (signature, 0): (
            _tagged_response(
                "Retrieval augmentation lowers the unsupported-claim rate of "
                "one-billion-parameter language models by at least twenty percent "
                "on open-domain question answering.",
                "model_scale, retrieval_corpus, question_domain, answer_length",
                "unsupported_claim_rate",
                "atlas-2023-closed-book",
            ),
            _tagged_response(
                "Constraining a small language model to quote retrieved passages "
                "reduces hallucinated citations in literature reviews.",
                "decoding_constraint, retrieval_depth, review_topic",
                "citation_support_rate",
                "survey-agent-2024",
            ),
        ),
        (signature, 1): (duplicate_0, duplicate_1),
        (signature, 2): (
            _tagged_response(
                "Prompting for uncertainty before answering cuts confident errors "
                "in medical question answering without lowering coverage.",
                "uncertainty_prompt, coverage_threshold, specialty",
                "confident_error_rate",
                "medqa-calibration-2024",
            ),
            _tagged_response(
                "Retrieval noise raises abstention rates more than it lowers "
                "answer accuracy for compact language models.",
                "noise_ratio, abstention_policy",
                "abstention_rate",
                "noisy-rag-2024",
            ),
        ),
        (signature, 3): (
            _tagged_response(
                "Chunk overlap above twenty percent increases duplicate evidence "
                "and reduces answer diversity.",
                "chunk_overlap, evidence_diversity, corpus_size",
                "evidence_duplication_rate",
            ),
            _tagged_response(
                "Reranking retrieved passages with a cross-encoder improves "
                "small-model factuality only when first-stage recall exceeds "
                "eighty percent.",
                "reranker_type, first_stage_recall, candidate_depth",
                "factuality_score",
                "two-stage-rag-2024",
            ),
        ),
        (signature, 4): (duplicate_0, duplicate_1),
        (signature, 5): (
            _tagged_response(
                "Retrieval augmentation should be disabled for questions whose "
                "answers are stable across paraphrases.",
                "paraphrase_stability, retrieval_trigger, model_scale",
                "unnecessary_retrieval_rate",
                "adaptive-rag-2024",
            ),
            _tagged_response(
                "Small language models trust retrieved passages less when those "
                "passages contradict their parametric memory.",
                "contradiction_type, passage_count",
                "trust_calibration_error",
            ),
        ),
    }


def specificity_score(variables: Sequence[str], target: int) -> float:
    """Score the count of unique concrete variables against a target count."""

    target = _require_positive_int(target, "target")
    return min(len(set(variables)) / target, 1.0)


def testability_score(metric: str, baseline_ref: str | None) -> float:
    """Reward a measurable metric and, even more, an explicit comparison baseline."""

    clean_metric = metric.strip() if isinstance(metric, str) else ""
    clean_baseline = baseline_ref.strip() if isinstance(baseline_ref, str) else ""
    if clean_metric and clean_baseline:
        return 1.0
    if clean_metric:
        return 0.5
    return 0.0


def rank_score(
    novelty: float,
    specificity: float,
    testability: float,
    config: GeneratorConfig,
) -> float:
    """Blend the three rank components using configured weights."""

    return (
        config.w_novelty * novelty
        + config.w_specificity * specificity
        + config.w_testability * testability
    )


def sort_queue(hypotheses: Iterable[Hypothesis]) -> list[Hypothesis]:
    """Sort by descending rank score, resolving ties by ascending survivor id."""

    return sorted(hypotheses, key=lambda hypothesis: (-hypothesis.rank_score, hypothesis.id))


class HypothesisGenerator:
    """Run the sampler/filter/rank loop and expose the last run's accounting."""

    def __init__(
        self,
        config: GeneratorConfig | None = None,
        llm: LLM | None = None,
        seed: int = 7,
    ) -> None:
        self.config = config if config is not None else GeneratorConfig()
        self.llm = llm if llm is not None else MockLLM(demo_table())
        self.seed = seed
        self.last_report: GenerationReport | None = None

    def _make_hypothesis(
        self,
        draft: ParsedDraft,
        novelty: float,
        pass_index: int,
        temperature: float,
        hypothesis_id: int,
    ) -> Hypothesis:
        specificity = specificity_score(
            draft.variables,
            self.config.specificity_target,
        )
        testability = testability_score(draft.metric, draft.baseline_ref)
        score = rank_score(novelty, specificity, testability, self.config)
        return Hypothesis(
            id=hypothesis_id,
            text=draft.text,
            variables=draft.variables,
            metric=draft.metric,
            baseline_ref=draft.baseline_ref,
            draft_pass=pass_index,
            temperature=temperature,
            novelty_score=novelty,
            rank_score=score,
        )

    def run(self, seed_prompt: str) -> list[Hypothesis]:
        """Generate, filter, and rank a fresh hypothesis queue."""

        self.last_report = None
        if not isinstance(seed_prompt, str) or not seed_prompt.strip():
            raise ValueError("seed_prompt must not be empty")

        temperatures = self.config.schedule()
        survivors: list[Hypothesis] = []
        prior_embeddings: list[tuple[float, ...]] = []
        prior_norms: list[float] = []
        parse_failures = 0
        parsed = 0
        duplicates_rejected = 0

        for pass_index, temperature in enumerate(temperatures, start=1):
            response = self.llm.sample(seed_prompt, temperature, self.seed)
            try:
                draft = parse_response(response)
            except HypothesisParseError:
                parse_failures += 1
                continue

            parsed += 1
            embedding = embed(draft.text, self.config.embedding_dimensions)
            embedding_norm = math.sqrt(
                math.fsum(value * value for value in embedding)
            )
            if prior_embeddings:
                novelty = min(
                    _cosine_distance_with_norms(
                        embedding,
                        prior_embedding,
                        embedding_norm,
                        prior_norm,
                    )
                    for prior_embedding, prior_norm in zip(
                        prior_embeddings, prior_norms
                    )
                )
            else:
                novelty = 1.0
            if not passes_novelty(novelty, self.config.novelty_threshold):
                duplicates_rejected += 1
                continue

            hypothesis = self._make_hypothesis(
                draft,
                novelty,
                pass_index,
                temperature,
                len(survivors) + 1,
            )
            survivors.append(hypothesis)
            prior_embeddings.append(embedding)
            prior_norms.append(embedding_norm)

        queue = sort_queue(survivors)
        self.last_report = GenerationReport(
            seed_prompt=seed_prompt,
            seed=self.seed,
            temperatures=temperatures,
            drafts=len(temperatures),
            parsed=parsed,
            parse_failures=parse_failures,
            duplicates_rejected=duplicates_rejected,
            accepted=len(queue),
        )
        return queue


def demo(
    seed: int = 7,
    config: GeneratorConfig | None = None,
) -> tuple[list[Hypothesis], GenerationReport]:
    """Run the deterministic demo and return its queue and accounting."""

    generator = HypothesisGenerator(config=config, seed=seed)
    queue = generator.run(DEMO_PROMPT)
    report = generator.last_report
    if report is None:
        raise RuntimeError("generator run did not produce a report")
    return queue, report


def main(argv: Sequence[str] | None = None) -> int:
    """Print the deterministic demo queue."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7, help="sampler variant seed")
    args = parser.parse_args(argv)

    queue, report = demo(seed=args.seed)
    schedule = ", ".join(f"{temperature:.2f}" for temperature in report.temperatures)
    print(f"Seed prompt: {report.seed_prompt}")
    print(f"Seed: {report.seed}")
    print(f"Temperature schedule: {schedule}")
    print(
        f"Drafts: {report.drafts} | parsed: {report.parsed} | "
        f"duplicates rejected: {report.duplicates_rejected} | "
        f"parse failures: {report.parse_failures} | accepted: {report.accepted}"
    )

    if not queue:
        print("Queue empty: no draft survived parsing and novelty filtering.")
        return 0

    for hypothesis in queue:
        baseline = hypothesis.baseline_ref or "none"
        print(
            f"#{hypothesis.id} rank={hypothesis.rank_score:.3f} "
            f"novelty={hypothesis.novelty_score:.3f} "
            f"T={hypothesis.temperature:.2f} vars={len(hypothesis.variables)} "
            f"metric={hypothesis.metric} baseline={baseline}"
        )
        print(f"   {hypothesis.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
