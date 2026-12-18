from __future__ import annotations

import argparse
import math
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeAlias, TypedDict, Union


@dataclass(slots=True)
class Paper:
    id: str
    title: str
    abstract: str
    year: int
    authors: list[str]
    references: list[str]
    citations: list[str]
    source: str


@dataclass(frozen=True, slots=True)
class _Seed:
    title: str
    abstract: str


_TOPIC_SEEDS: tuple[tuple[_Seed, ...], ...] = (
    (
        _Seed(
            "Sparse Attention for Efficient Sequence Modeling",
            "Sparse attention reduces the quadratic cost of self-attention on long sequences. "
            "We compare block and strided patterns across translation and language modeling tasks.",
        ),
        _Seed(
            "Top-k Token Selection in Transformer Layers",
            "Top-k token selection keeps only the most informative positions at each layer. "
            "A lightweight scorer learns the selection policy and lowers inference cost without retraining the backbone.",
        ),
        _Seed(
            "Structured Sparsity Patterns for Self-Attention",
            "Structured sparsity constrains attention masks to banded and block-diagonal patterns. "
            "The resulting kernels run faster than unstructured masks while retaining most of the accuracy.",
        ),
        _Seed(
            "Budgeted Attention with Learned Token Pruning",
            "Budgeted attention allocates a fixed compute budget across sequence positions. "
            "Learned pruning removes low-value tokens during encoding and improves throughput on long documents.",
        ),
        _Seed(
            "Block-Sparse Kernels for Faster Decoding",
            "Block-sparse kernels skip attention tiles whose scores fall below a threshold. "
            "Decoding latency drops on GPU hardware, and the approximation error stays within a measured tolerance.",
        ),
        _Seed(
            "Routing Tokens to Experts in Sparse Transformers",
            "Token routing sends each position to a small subset of expert blocks. "
            "The router balances load across experts and reduces active parameters during inference.",
        ),
        _Seed(
            "Adaptive Window Attention for Streaming Inputs",
            "Adaptive window attention resizes the local context as a stream arrives. "
            "The method preserves recency for dialogue and avoids recomputing the full attention matrix.",
        ),
        _Seed(
            "A Study of Attention Head Pruning",
            "We prune attention heads by measuring their contribution to validation loss. "
            "Aggressive pruning is safe in middle layers but degrades copying behavior in the first layers.",
        ),
        _Seed(
            "Dynamic Sparsity Schedules for Language Models",
            "Dynamic schedules change attention sparsity during training rather than fixing a mask. "
            "A gradual ramp stabilizes optimization and yields faster inference at the same perplexity.",
        ),
        _Seed(
            "Block Selection Routing for Transformer Inference",
            "Block selection routing assigns token budgets to groups at each layer. "
            "A learned controller chooses which groups to process, reducing compute while preserving "
            "accuracy on translation and summarization tasks.",
        ),
        _Seed(
            "Token Budgets Without Attention Bias",
            "We assign token budgets to transformer groups using a learned controller. "
            "The controller trades computation for accuracy without modifying the attention operation itself.",
        ),
        _Seed(
            "Learned Selection Policies for Transformer Layers",
            "A small policy network decides which layer groups to execute for each input. "
            "Layer selection cuts average compute while keeping hard examples on the full path.",
        ),
        _Seed(
            "Skipping Computation in Dense Sequence Models",
            "We study early-exit and group-skipping rules for dense sequence encoders. "
            "A confidence threshold removes redundant computation and changes accuracy by less than one point.",
        ),
        _Seed(
            "Sparse Attention with Content-Aware Masks",
            "Content-aware masks score token pairs before materializing the full attention matrix. "
            "The mask learner finds local structure and speeds up inference on structured text.",
        ),
        _Seed(
            "Fixed-Budget Routing for Encoder Decoding",
            "Fixed-budget routing assigns each token a processing budget derived from its position. "
            "The encoder preserves rare entities while reducing the cost of common function words.",
        ),
        _Seed(
            "Understanding the Accuracy Cost of Token Dropping",
            "Token dropping removes low-salience positions before the final transformer blocks. "
            "We measure where dropped tokens matter and propose a recovery step for named entities.",
        ),
        _Seed(
            "Efficient Inference via Layer-Wise Selection",
            "Layer-wise selection executes a subset of blocks for each request. "
            "A gate trained with a compute penalty chooses paths that preserve task accuracy on held-out prompts.",
        ),
        _Seed(
            "Sparse Attention Training from Scratch",
            "Training sparse attention from scratch avoids the mismatch caused by post-hoc masking. "
            "We report convergence curves and downstream scores for several mask schedules.",
        ),
        _Seed(
            "Sparse Attention at Long Context: An Empirical Study",
            "Sparse attention cuts long context inference cost for language modeling. "
            "We compare block sparse, top-k, and strided masks on retrieval benchmarks.",
        ),
        _Seed(
            "Comparing Selection Strategies for Long Sequences",
            "Selection strategies for long sequences trade recall against compute in different ways. "
            "Our comparison covers top-k, threshold, and routing policies under a shared benchmark.",
        ),
    ),
    (
        _Seed(
            "Retrieval Augmentation for Small Language Models",
            "Retrieval augmentation gives compact language models access to external passages. "
            "We measure grounding quality and latency when the retriever and generator run on one device.",
        ),
        _Seed(
            "Dense Retrieval with Hard Negative Mining",
            "Hard negatives sharpen the decision boundary of a dense retriever. "
            "Mining passages from the same topic improves recall without increasing the index size.",
        ),
        _Seed(
            "Reranking Passages for Grounded Generation",
            "A cross-encoder reranker orders retrieved passages before generation. "
            "Reranking removes distractors and improves citation precision on multi-hop questions.",
        ),
        _Seed(
            "Citation-Aware Retrieval Augmentation",
            "Citation-aware generation attaches a source span to every factual claim. "
            "The retriever returns passage identifiers, and a verifier rejects claims that lack supporting text.",
        ),
        _Seed(
            "Chunking Strategies for Retrieval Pipelines",
            "Chunk size and overlap determine which evidence a retriever can expose. "
            "We compare sentence, paragraph, and semantic chunking on answer accuracy and index cost.",
        ),
        _Seed(
            "Hybrid Lexical and Dense Retrieval",
            "Hybrid retrieval combines BM25 and dense vectors in a single candidate pool. "
            "A learned fusion weight adapts to queries where lexical matching and semantic similarity disagree.",
        ),
        _Seed(
            "Query Rewriting for Retrieval Augmented Generation",
            "Query rewriting expands ambiguous questions before retrieval. "
            "Generated subqueries recover missing entities and improve recall on conversational benchmarks.",
        ),
        _Seed(
            "Retrieval Augmentation across Domains",
            "Domain shift changes both the retriever and the generator. "
            "We evaluate retrieval augmentation on scientific, legal, and medical question answering with matched indexes.",
        ),
        _Seed(
            "Context Compression for Retrieved Passages",
            "Context compression shortens retrieved passages before they enter the prompt. "
            "Sentence selection keeps answer-bearing spans and reduces token cost for long documents.",
        ),
        _Seed(
            "Evaluating Retrieval Augmentation Faithfulness",
            "Faithfulness measures whether generated claims follow retrieved evidence. "
            "We compare human judgments with automatic entailment scores across three datasets.",
        ),
        _Seed(
            "Passage Grounding without Retrieval Tokens",
            "A prompt-only grounding method inserts passages as plain context. "
            "The approach avoids special retrieval tokens but loses some control over source attribution.",
        ),
        _Seed(
            "A Reranker for Noisy Document Collections",
            "Web collections contain duplicated and low-quality passages. "
            "A lightweight reranker filters noise before generation and improves answer precision.",
        ),
        _Seed(
            "Index Freshness in Dense Retrieval",
            "Document indexes become stale as sources change. "
            "We quantify freshness decay and test incremental re-encoding strategies for a dense retriever.",
        ),
        _Seed(
            "Multi-Hop Question Answering with Sparse Retrieval",
            "Multi-hop questions require evidence from several passages. "
            "A sparse retriever followed by iterative query expansion recovers chains that single-shot retrieval misses.",
        ),
        _Seed(
            "Grounded Generation with Source Citations",
            "We train a generator to quote source identifiers alongside each answer. "
            "Citation accuracy improves when the retriever returns overlapping evidence and the decoder is constrained.",
        ),
        _Seed(
            "Retrieval Augmentation for Code Assistants",
            "Code assistants retrieve repository snippets before completing a function. "
            "Retrieval augmentation improves API usage but can leak irrelevant imports into the suggestion.",
        ),
        _Seed(
            "Negative Sampling for Dense Passage Retrieval",
            "Negative sampling controls what a dense retriever learns to reject. "
            "In-batch and cross-batch negatives produce different recall profiles on long-tail queries.",
        ),
        _Seed(
            "When Retrieval Hurts Generation",
            "Retrieval can introduce distracting or contradictory evidence. "
            "We identify query types where an ungrounded model is more accurate and propose a gating rule.",
        ),
        _Seed(
            "Retrieval-Augmented Generation: A Reproduction",
            "We reproduce a retrieval-augmented generation pipeline with open models and public indexes. "
            "Ablations isolate the retriever, reranker, and prompt formatting effects.",
        ),
        _Seed(
            "Budgeted Context Assembly for Question Answering",
            "Context assembly chooses which passages fit a fixed token budget. "
            "Greedy selection by marginal answer likelihood beats concatenating the top retrieved results.",
        ),
    ),
    (
        _Seed(
            "Low-Rank Adapters for Parameter-Efficient Tuning",
            "Low-rank adapters update a frozen backbone through narrow trainable matrices. "
            "We compare rank choices across classification and generation tasks at equal parameter budgets.",
        ),
        _Seed(
            "Rank Allocation across Transformer Layers",
            "Different layers tolerate different adapter ranks. "
            "Allocating rank by gradient sensitivity improves accuracy relative to a uniform rank schedule.",
        ),
        _Seed(
            "LoRA with Adaptive Rank Budgets",
            "Adaptive rank budgets grow the adapter only when validation loss plateaus. "
            "The schedule matches fixed high-rank tuning with fewer trainable parameters.",
        ),
        _Seed(
            "Merging Multiple Adapters without Forgetting",
            "Task-specific adapters can be merged into one model. "
            "We test linear, orthogonal, and gated merges and measure interference on held-out tasks.",
        ),
        _Seed(
            "Low-Rank Updates for Vision Transformers",
            "Low-rank updates adapt a vision transformer to new domains. "
            "Patch-level features transfer well, but the final classifier still needs a small full-rank update.",
        ),
        _Seed(
            "Adapter Fusion for Multilingual Models",
            "Adapter fusion combines language-specific modules at inference time. "
            "A learned gate preserves cross-lingual transfer while avoiding negative interference.",
        ),
        _Seed(
            "Quantized Adapters for Edge Deployment",
            "Quantized adapters reduce memory for on-device fine-tuning. "
            "We study rank and bit-width jointly and report accuracy under a strict memory budget.",
        ),
        _Seed(
            "Rank Sensitivity in Instruction Tuning",
            "Instruction tuning may need more adapter capacity than classification. "
            "Rank sensitivity varies by task format, and low ranks struggle with long structured outputs.",
        ),
        _Seed(
            "Sharing Low-Rank Subspaces across Tasks",
            "Tasks can share a low-rank subspace while keeping small task-specific factors. "
            "Shared subspaces reduce storage and improve forward transfer between related datasets.",
        ),
        _Seed(
            "Low-Rank Adapter Initialization Matters",
            "Adapter initialization changes optimization speed and final accuracy. "
            "A scaled random initialization outperforms zero initialization on deep transformer stacks.",
        ),
        _Seed(
            "Parameter-Efficient Tuning of Retrieval Encoders",
            "Retrieval encoders can be adapted without full fine-tuning. "
            "A narrow learned update preserves embedding geometry and improves domain recall after a short training run.",
        ),
        _Seed(
            "A Rank Budget for Sequential Fine-Tuning",
            "Sequential task training accumulates adapter updates. "
            "A rank budget limits growth and reduces forgetting compared with adding a fresh adapter per task.",
        ),
        _Seed(
            "Gradient Subspace Analysis of Adapter Updates",
            "We analyze gradients inside low-rank adapters across layers. "
            "The dominant subspace stabilizes early in training, which suggests a smaller effective rank.",
        ),
        _Seed(
            "Composing Adapters at Inference Time",
            "Composition rules determine how multiple adapters combine. "
            "Weighted addition and per-layer routing produce different tradeoffs between specialization and general capability.",
        ),
        _Seed(
            "Low-Rank Adaptation for Speech Models",
            "Speech encoders have different parameter sharing than text models. "
            "Low-rank adaptation works on the encoder but needs a higher rank for acoustic front ends.",
        ),
        _Seed(
            "Sparse versus Dense Adapter Updates",
            "Sparse and dense adapter updates occupy different parameter budgets. "
            "We compare accuracy, memory, and merge behavior on the same pretrained backbone.",
        ),
        _Seed(
            "Catastrophic Forgetting in Adapter Stacks",
            "Stacking adapters across tasks can overwrite shared representations. "
            "We measure forgetting and test rehearsal and orthogonalization as mitigations.",
        ),
        _Seed(
            "Adapter Compression via Rank Truncation",
            "Trained adapters often contain redundant directions. "
            "Truncating small singular values preserves most of the accuracy gain and reduces serving memory.",
        ),
        _Seed(
            "Low-Rank Adapters: An Empirical Comparison",
            "We compare several low-rank adaptation methods under one training harness. "
            "Loss design and initialization explain more variance than the matrix factorization itself.",
        ),
        _Seed(
            "Task Arithmetic with Low-Rank Weights",
            "Task vectors can be added or subtracted to steer a model. "
            "Low-rank weights make task arithmetic cheaper but amplify interference between distant tasks.",
        ),
    ),
    (
        _Seed(
            "Dataset Distillation with Gradient Matching",
            "Gradient matching synthesizes samples whose training gradients resemble the full dataset. "
            "A small synthetic set reaches reasonable accuracy with orders of magnitude less training data.",
        ),
        _Seed(
            "Synthetic Samples for Fast Fine-Tuning",
            "Synthetic samples can warm-start a model before real data arrives. "
            "We measure transfer and find that diversity matters more than exact gradient matching.",
        ),
        _Seed(
            "A Coreset Baseline for Distillation",
            "Coreset selection is a strong baseline for dataset compression. "
            "We compare greedy selection with learned synthetic data under matched storage budgets.",
        ),
        _Seed(
            "Teacher Trajectory Matching for Small Datasets",
            "Trajectory matching aligns a student's optimization path with a teacher's. "
            "Matching intermediate checkpoints stabilizes distillation on small image datasets.",
        ),
        _Seed(
            "Dataset Distillation for Image Classification",
            "Distilled datasets compress image classification training into a few samples per class. "
            "We report accuracy across architectures and find limited cross-architecture transfer.",
        ),
        _Seed(
            "Distribution Matching without Bi-Level Optimization",
            "Distribution matching avoids expensive inner-loop optimization. "
            "Feature-space moments provide a stable objective, but the synthetic set can collapse to a few modes.",
        ),
        _Seed(
            "Prototype Selection for Dataset Compression",
            "Prototype selection keeps representative examples and removes redundant ones. "
            "Cluster-based prototypes preserve class coverage at a fraction of the storage cost.",
        ),
        _Seed(
            "Distilling Datasets for Language Model Training",
            "Dataset distillation is less explored for language models. "
            "Token-level matching is expensive, and curriculum order changes which synthetic examples survive.",
        ),
        _Seed(
            "Label Noise in Synthetic Distillation Sets",
            "Synthetic labels can encode teacher mistakes. "
            "We inject controlled label noise and measure how distillation amplifies or suppresses it during student training.",
        ),
        _Seed(
            "Dataset Distillation under Distribution Shift",
            "A distilled set may fail when the test distribution changes. "
            "We evaluate shift robustness and show that mixing a small real-data buffer helps.",
        ),
        _Seed(
            "Small Synthetic Corpora for Instruction Tuning",
            "Instruction tuning needs diverse demonstrations, not just correct answers. "
            "A compact synthetic corpus can cover task formats if generation is constrained by a taxonomy.",
        ),
        _Seed(
            "Coreset Selection for Efficient Pretraining",
            "Pretraining corpora are large and redundant. "
            "Coreset selection reduces tokens but can remove rare patterns that only appear in a few documents.",
        ),
        _Seed(
            "Matching Feature Statistics in Compressed Data",
            "Feature statistics summarize a dataset without storing examples. "
            "Matching first and second moments preserves linear probes but misses fine-grained decision boundaries.",
        ),
        _Seed(
            "A Study of Synthetic Sample Diversity",
            "Diversity determines whether distilled samples generalize. "
            "We measure coverage with clustering and find that mode collapse is the main failure mode.",
        ),
        _Seed(
            "Dataset Distillation for Medical Imaging",
            "Medical datasets are small and sensitive to acquisition differences. "
            "Distillation must preserve lesion prevalence, not only average pixel statistics.",
        ),
        _Seed(
            "Compression Ratios and Downstream Accuracy",
            "Compression ratios trade storage for accuracy. "
            "We sweep ratios on several datasets and identify where coreset and synthetic methods cross over.",
        ),
        _Seed(
            "Trajectory Matching with Learned Learning Rates",
            "Learned learning rates make trajectory matching more stable. "
            "The resulting synthetic sets transfer better across student initializations in our experiments.",
        ),
        _Seed(
            "Distillation beyond Image Classification",
            "Dataset distillation has focused on image classification. "
            "We test segmentation and retrieval, where spatial and ranking structure changes the objective.",
        ),
        _Seed(
            "Dataset Distillation: A Scalability Study",
            "We scale distillation to larger label spaces and longer training runs. "
            "Synthetic sets remain useful at moderate scale but lose their advantage on fine-grained tasks.",
        ),
        _Seed(
            "Synthetic Data Curation for Evaluation",
            "Synthetic examples can populate an evaluation suite. "
            "Curation filters duplicates and adversarial noise, and the resulting suite ranks models similarly to a held-out set.",
        ),
    ),
    (
        _Seed(
            "A Reproducible Evaluation Harness for NLP",
            "A harness fixes prompts, decoding, and scoring across model comparisons. "
            "Versioned task definitions make reported differences reproducible by an independent team.",
        ),
        _Seed(
            "Benchmark Contamination Detection",
            "Contamination inflates benchmark scores when test data leaks into training. "
            "We compare n-gram, embedding, and generation-based detectors on controlled leaks.",
        ),
        _Seed(
            "Ablation Harnesses for Model Comparisons",
            "Ablations need matched compute and data budgets. "
            "A harness that logs every factor removes hidden differences between baseline and treatment runs.",
        ),
        _Seed(
            "Scorer Calibration in Automatic Evaluation",
            "Automatic scorers can be miscalibrated across models and prompts. "
            "Calibration against a small human-labeled set makes threshold-based decisions more reliable.",
        ),
        _Seed(
            "Versioned Evaluation Suites for Research",
            "Evaluation suites change over time. "
            "Semantic versioning and frozen fixtures let researchers compare new results with historical leaderboard entries.",
        ),
        _Seed(
            "Measuring Variance across Benchmark Runs",
            "Benchmark scores vary with seeds, hardware, and decoding. "
            "We estimate variance components and report confidence intervals instead of single-point wins.",
        ),
        _Seed(
            "Evaluation Harness Design for Agentic Tasks",
            "Agentic tasks involve tools, state, and long horizons. "
            "A harness must record trajectories and isolate failures that single-turn scoring would hide.",
        ),
        _Seed(
            "Contamination-Aware Leaderboards",
            "Leaderboards rarely account for training data overlap. "
            "We propose a contamination flag and show how it changes model rankings on public benchmarks.",
        ),
        _Seed(
            "Reproducibility Checks for Reported Wins",
            "Many reported wins disappear under matched evaluation. "
            "A reproducibility checklist reruns the baseline with the same harness and reports effect sizes.",
        ),
        _Seed(
            "A Harness for Long-Context Evaluation",
            "Long-context evaluation needs tasks that require distant evidence. "
            "The harness controls prompt length and measures retrieval of facts placed far from the question.",
        ),
        _Seed(
            "Scoring Rubrics for Open-Ended Generation",
            "Open-ended generation lacks a single correct answer. "
            "A rubric-based scorer decomposes quality into coverage, faithfulness, and clarity, and we test agreement with experts.",
        ),
        _Seed(
            "Statistical Tests for Benchmark Differences",
            "Small benchmark differences may be noise. "
            "Paired tests and bootstrap intervals give a clearer view of whether an improvement is stable across examples.",
        ),
        _Seed(
            "Auditing Evaluation Pipelines",
            "Evaluation pipelines contain preprocessing and aggregation choices that affect scores. "
            "An audit traces each decision and finds silent label normalization bugs.",
        ),
        _Seed(
            "Prompt Sensitivity in Benchmark Scores",
            "Prompt wording can move benchmark scores by several points. "
            "We measure sensitivity across templates and recommend reporting the full template set.",
        ),
        _Seed(
            "Evaluating Retrieval-Augmented Systems",
            "Retrieval-augmented systems need joint evaluation of retrieval and generation. "
            "A harness reports evidence recall alongside answer correctness to expose failure modes.",
        ),
        _Seed(
            "Held-Out Tasks for Research Agents",
            "Research agents can overfit to public benchmarks. "
            "Held-out tasks with fresh instructions test whether an agent transfers its search and experimentation policy.",
        ),
        _Seed(
            "Harness Ablations for Retrieval Evaluation",
            "Retrieval ablations often change several settings at once. "
            "A harness that varies one factor at a time identifies whether chunking or reranking drives the gain.",
        ),
        _Seed(
            "From Scores to Decisions in Research Evaluation",
            "Evaluation scores must support a decision, not just a ranking. "
            "We connect effect sizes and uncertainty to a simple accept or reject rule for experiments.",
        ),
        _Seed(
            "Evaluation Harnesses: A Field Report",
            "We survey harnesses used in recent research papers. "
            "Missing seeds and undocumented preprocessing remain the most common reproducibility problems.",
        ),
        _Seed(
            "A Checklist for Reproducible Benchmarks",
            "A reproducible benchmark needs pinned data, code, and scoring rules. "
            "The checklist catches environment drift before a comparison is published.",
        ),
    ),
)

_AUTHOR_POOL: tuple[str, ...] = (
    "Ana Silva",
    "Bruno Costa",
    "Chen Wei",
    "Dana Kovac",
    "Eli Rubin",
    "Fatima Nasser",
    "Grace Kim",
    "Hugo Meyer",
    "Iris Tan",
    "Jonas Weber",
    "Lena Park",
    "Marco Rossi",
)

_TOPICS_PER_CORPUS = len(_TOPIC_SEEDS)
_PAPERS_PER_TOPIC = 20


def _dedupe(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def build_corpus() -> list[Paper]:
    """Build the deterministic 100-paper mock corpus."""
    topic_ids: list[list[str]] = []
    for topic_index in range(_TOPICS_PER_CORPUS):
        topic_ids.append(
            [f"p{topic_index * _PAPERS_PER_TOPIC + i + 1:03d}" for i in range(_PAPERS_PER_TOPIC)]
        )

    papers: list[Paper] = []
    for topic_index, seeds in enumerate(_TOPIC_SEEDS):
        ids = topic_ids[topic_index]
        for i, seed in enumerate(seeds):
            global_index = topic_index * _PAPERS_PER_TOPIC + i
            author_count = 1 if global_index % 4 == 0 else 2 if global_index % 4 in (1, 2) else 3
            authors = [
                _AUTHOR_POOL[(global_index * 5 + j) % len(_AUTHOR_POOL)] for j in range(author_count)
            ]

            references: list[str] = []
            if i >= 1:
                references.append(ids[i - 1])
            if i >= 3:
                references.append(ids[i - 3])
            if i == 7 and topic_index > 0:
                references.append(topic_ids[topic_index - 1][2])
            if topic_index == 0 and i == 18:
                references.append(ids[9])

            papers.append(
                Paper(
                    id=ids[i],
                    title=seed.title,
                    abstract=seed.abstract,
                    year=2015 + i // 2,
                    authors=authors,
                    references=_dedupe(references),
                    citations=[],
                    source="arxiv" if i < 10 else "s2",
                )
            )

    _link_citations(papers)
    return papers


def _link_citations(papers: list[Paper]) -> None:
    by_id = {paper.id: paper for paper in papers}
    for paper in papers:
        for reference in paper.references:
            cited = by_id.get(reference)
            if cited is not None and paper.id != cited.id:
                cited.citations.append(paper.id)
    for paper in papers:
        paper.citations.sort()


class ArxivRecord(TypedDict):
    id: str
    title: str
    abstract: str
    year: int
    authors: list[str]


class S2Record(TypedDict):
    id: str
    title: str
    abstract: str
    year: int
    authors: list[str]
    references: list[str]
    citations: list[str]


class S2EdgeRecord(TypedDict):
    id: str
    references: list[str]
    citations: list[str]


CorpusRecord: TypeAlias = Union[ArxivRecord, S2Record, S2EdgeRecord]


class CorpusClient(Protocol):
    def fetch_records(self) -> list[CorpusRecord]:
        """Return normalized records for one external catalog."""
        ...


class ArxivMockClient:
    def __init__(self, corpus: Sequence[Paper] | None = None) -> None:
        self._corpus = list(corpus) if corpus is not None else build_corpus()

    def fetch_records(self) -> list[CorpusRecord]:
        records: list[CorpusRecord] = []
        for paper in self._corpus:
            if paper.source == "arxiv":
                records.append(
                    ArxivRecord(
                        id=paper.id,
                        title=paper.title,
                        abstract=paper.abstract,
                        year=paper.year,
                        authors=list(paper.authors),
                    )
                )
        return records


class SemanticScholarMockClient:
    def __init__(self, corpus: Sequence[Paper] | None = None) -> None:
        self._corpus = list(corpus) if corpus is not None else build_corpus()

    def fetch_records(self) -> list[CorpusRecord]:
        records: list[CorpusRecord] = []
        for paper in self._corpus:
            if paper.source == "s2":
                records.append(
                    S2Record(
                        id=paper.id,
                        title=paper.title,
                        abstract=paper.abstract,
                        year=paper.year,
                        authors=list(paper.authors),
                        references=list(paper.references),
                        citations=list(paper.citations),
                    )
                )
            else:
                records.append(
                    S2EdgeRecord(
                        id=paper.id,
                        references=list(paper.references),
                        citations=list(paper.citations),
                    )
                )
        return records


def _record_id(record: Mapping[str, object]) -> str:
    value = record.get("id")
    if not isinstance(value, str) or not value:
        raise ValueError("record: missing id")
    return value


def _optional_text(record: Mapping[str, object], field: str, paper_id: str) -> str | None:
    value = record.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"record {paper_id!r}: {field} must be a string")
    return value if value and not value.isspace() else None


def _first_text(
    paper_id: str,
    field: str,
    arxiv_record: Mapping[str, object] | None,
    s2_record: Mapping[str, object] | None,
) -> str:
    for record in (arxiv_record, s2_record):
        if record is not None:
            value = _optional_text(record, field, paper_id)
            if value is not None:
                return value
    raise ValueError(f"record {paper_id!r}: missing {field}")


def _optional_year(record: Mapping[str, object], paper_id: str) -> int | None:
    value = record.get("year")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"record {paper_id!r}: year must be an integer")
    return value


def _first_year(
    paper_id: str,
    arxiv_record: Mapping[str, object] | None,
    s2_record: Mapping[str, object] | None,
) -> int:
    for record in (arxiv_record, s2_record):
        if record is not None:
            value = _optional_year(record, paper_id)
            if value is not None:
                return value
    raise ValueError(f"record {paper_id!r}: missing year")


def _string_list(
    record: Mapping[str, object] | None, field: str, paper_id: str
) -> list[str]:
    if record is None:
        return []
    value = record.get(field)
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"record {paper_id!r}: {field} must be a list of strings")
    items: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"record {paper_id!r}: {field} must be a list of strings")
        items.append(item)
    return items


def _first_string_list(
    paper_id: str,
    field: str,
    arxiv_record: Mapping[str, object] | None,
    s2_record: Mapping[str, object] | None,
) -> list[str]:
    present = False
    for record in (arxiv_record, s2_record):
        if record is not None and field in record:
            present = True
            values = _string_list(record, field, paper_id)
            if values:
                return values
    if not present:
        raise ValueError(f"record {paper_id!r}: missing {field}")
    return []


def _records_by_id(records: Iterable[Mapping[str, object]]) -> dict[str, Mapping[str, object]]:
    indexed: dict[str, Mapping[str, object]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("record must be a mapping")
        paper_id = _record_id(record)
        if paper_id in indexed:
            raise ValueError(f"duplicate record id: {paper_id!r}")
        indexed[paper_id] = record
    return indexed


def load_corpus(arxiv_client: CorpusClient, s2_client: CorpusClient) -> list[Paper]:
    """Union the two mock catalogs on stable paper id."""
    arxiv_records = _records_by_id(arxiv_client.fetch_records())
    s2_records = _records_by_id(s2_client.fetch_records())

    papers: list[Paper] = []
    for paper_id in sorted(arxiv_records.keys() | s2_records.keys()):
        arxiv_record = arxiv_records.get(paper_id)
        s2_record = s2_records.get(paper_id)
        papers.append(
            Paper(
                id=paper_id,
                title=_first_text(paper_id, "title", arxiv_record, s2_record),
                abstract=_first_text(paper_id, "abstract", arxiv_record, s2_record),
                year=_first_year(paper_id, arxiv_record, s2_record),
                authors=_first_string_list(paper_id, "authors", arxiv_record, s2_record),
                references=_string_list(s2_record, "references", paper_id),
                citations=_string_list(s2_record, "citations", paper_id),
                source="arxiv" if arxiv_record is not None else "s2",
            )
        )
    return papers


def tokenize(text: str) -> list[str]:
    """Lowercase and split on non-alphanumeric characters; no stemming."""
    return re.findall(r"[^\W_]+", text.lower())


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _validate_bm25_parameters(k1: object, b: object) -> tuple[float, float]:
    k1_value = _finite_number(k1, "k1")
    if k1_value < 0:
        raise ValueError("k1 must be finite and non-negative")
    b_value = _finite_number(b, "b")
    if not 0.0 <= b_value <= 1.0:
        raise ValueError("b must be finite and between 0 and 1")
    return k1_value, b_value


class BM25Index:
    """Okapi BM25 over paper abstracts using plain dictionaries."""

    def __init__(
        self, papers: Iterable[Paper], k1: float = 1.5, b: float = 0.75
    ) -> None:
        k1_value, b_value = _validate_bm25_parameters(k1, b)

        self.k1 = k1_value
        self.b = b_value
        self.n_docs = 0
        self.doc_freq: dict[str, int] = {}
        self.postings: dict[str, list[tuple[str, int]]] = {}
        self.doc_lengths: dict[str, int] = {}

        for paper in papers:
            if paper.id in self.doc_lengths:
                raise ValueError(f"duplicate paper id: {paper.id!r}")
            tokens = tokenize(paper.abstract)
            self.n_docs += 1
            self.doc_lengths[paper.id] = len(tokens)
            counts = Counter(tokens)
            for term, count in counts.items():
                self.doc_freq[term] = self.doc_freq.get(term, 0) + 1
                self.postings.setdefault(term, []).append((paper.id, count))

        self.avgdl = (
            math.fsum(self.doc_lengths.values()) / self.n_docs if self.n_docs else 0.0
        )
        # Derived tables assume this build-once index is not mutated after init.
        self._idf: dict[str, float] = {
            term: math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in self.doc_freq.items()
        }
        self._length_factor: dict[str, float] = (
            {
                paper_id: 1.0 - self.b + self.b * doc_length / self.avgdl
                for paper_id, doc_length in self.doc_lengths.items()
            }
            if self.avgdl > 0.0
            else {}
        )

    def search(self, query: str) -> list[tuple[str, float]]:
        if self.n_docs == 0 or self.avgdl == 0.0:
            return []

        query_terms = list(dict.fromkeys(tokenize(query)))
        k1 = self.k1
        k1_plus_1 = k1 + 1.0
        idf_by_term = self._idf
        length_factor = self._length_factor
        postings = self.postings
        scores: dict[str, float] = {}
        for term in query_terms:
            idf = idf_by_term.get(term)
            if idf is None:
                continue
            for paper_id, term_count in postings[term]:
                denominator = term_count + k1 * length_factor[paper_id]
                tf_norm = term_count * k1_plus_1 / denominator
                scores[paper_id] = scores.get(paper_id, 0.0) + idf * tf_norm

        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class CitationGraph:
    """Directed citation graph built from both references and citations."""

    def __init__(self, papers: Iterable[Paper]) -> None:
        paper_list = list(papers)
        self._ids = {paper.id for paper in paper_list}
        self._forward: dict[str, set[str]] = {paper_id: set() for paper_id in self._ids}
        self._backward: dict[str, set[str]] = {paper_id: set() for paper_id in self._ids}

        for paper in paper_list:
            for reference in paper.references:
                if reference in self._ids and reference != paper.id:
                    self._forward[paper.id].add(reference)
                    self._backward[reference].add(paper.id)
            for citation in paper.citations:
                if citation in self._ids and citation != paper.id:
                    self._backward[paper.id].add(citation)
                    self._forward[citation].add(paper.id)

    def expand(self, seed_ids: Iterable[str], max_hops: int = 2) -> dict[str, int]:
        if (
            isinstance(max_hops, bool)
            or not isinstance(max_hops, int)
            or not 0 <= max_hops <= 2
        ):
            raise ValueError("max_hops must be an integer between 0 and 2")

        distances: dict[str, int] = {}
        for paper_id in sorted(set(seed_ids)):
            if paper_id in self._ids:
                distances[paper_id] = 0

        frontier = sorted(distances)
        for hop in range(1, max_hops + 1):
            next_frontier: set[str] = set()
            for paper_id in frontier:
                for neighbor in self._forward[paper_id]:
                    if neighbor not in distances:
                        distances[neighbor] = hop
                        next_frontier.add(neighbor)
                for neighbor in self._backward[paper_id]:
                    if neighbor not in distances:
                        distances[neighbor] = hop
                        next_frontier.add(neighbor)
            if not next_frontier:
                break
            frontier = sorted(next_frontier)

        return dict(sorted(distances.items()))


GRAPH_SCORES: tuple[float, ...] = (1.0, 0.6, 0.3)


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    k1: float = 1.5
    b: float = 0.75
    max_hops: int = 2
    seed_k: int = 5
    w_bm25: float = 0.5
    w_graph: float = 0.3
    w_recency: float = 0.2

    def __post_init__(self) -> None:
        _validate_bm25_parameters(self.k1, self.b)
        if isinstance(self.max_hops, bool) or not isinstance(self.max_hops, int):
            raise ValueError("max_hops must be an integer between 0 and 2")
        if not 0 <= self.max_hops <= 2:
            raise ValueError("max_hops must be between 0 and 2")
        if isinstance(self.seed_k, bool) or not isinstance(self.seed_k, int) or self.seed_k < 1:
            raise ValueError("seed_k must be a positive integer")

        weights = tuple(
            _finite_number(weight, "weight")
            for weight in (self.w_bm25, self.w_graph, self.w_recency)
        )
        if any(weight < 0 for weight in weights):
            raise ValueError("weights must be finite and non-negative")
        if math.fsum(weights) <= 0:
            raise ValueError("weights must have a positive sum")


@dataclass(slots=True)
class ScoredPaper:
    paper: Paper
    bm25_score: float
    bm25_score_norm: float
    graph_distance: int
    graph_score: float
    recency_score: float
    final_score: float


@dataclass(slots=True)
class RetrievalMetrics:
    hit_count: int
    average_score: float
    top_score: float
    wall_time_ms: float


@dataclass(slots=True)
class RetrievalResult:
    query: str
    hits: list[ScoredPaper]
    metrics: RetrievalMetrics

    @property
    def lexical_hits(self) -> list[ScoredPaper]:
        return [hit for hit in self.hits if hit.graph_distance == 0]

    @property
    def graph_only_hits(self) -> list[ScoredPaper]:
        return [hit for hit in self.hits if hit.graph_distance > 0]


class RetrievalClient:
    """Own both retrieval passes, merge, and ranking."""

    def __init__(
        self,
        arxiv_client: CorpusClient,
        s2_client: CorpusClient,
        config: RetrievalConfig | None = None,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.config = config if config is not None else RetrievalConfig()
        self._clock = clock
        self.papers = load_corpus(arxiv_client, s2_client)
        self._by_id = {paper.id: paper for paper in self.papers}
        self._index = BM25Index(self.papers, self.config.k1, self.config.b)
        self._graph = CitationGraph(self.papers)
        self._min_year = min((paper.year for paper in self.papers), default=0)
        self._max_year = max((paper.year for paper in self.papers), default=0)
        self._year_span = self._max_year - self._min_year

    @property
    def year_range(self) -> tuple[int, int]:
        return self._min_year, self._max_year

    @property
    def source_counts(self) -> Counter[str]:
        return Counter(paper.source for paper in self.papers)

    def _build_hit(
        self,
        paper_id: str,
        lexical_scores: Mapping[str, float],
        distances: Mapping[str, int],
        max_bm25: float,
    ) -> ScoredPaper:
        paper = self._by_id[paper_id]
        bm25_score = lexical_scores.get(paper_id, 0.0)
        graph_distance = 0 if paper_id in lexical_scores else distances[paper_id]
        graph_score = GRAPH_SCORES[graph_distance]
        bm25_score_norm = bm25_score / max_bm25
        recency_score = (
            0.0
            if self._year_span == 0
            else (paper.year - self._min_year) / self._year_span
        )
        final_score = (
            self.config.w_bm25 * bm25_score_norm
            + self.config.w_graph * graph_score
            + self.config.w_recency * recency_score
        )
        return ScoredPaper(
            paper=paper,
            bm25_score=bm25_score,
            bm25_score_norm=bm25_score_norm,
            graph_distance=graph_distance,
            graph_score=graph_score,
            recency_score=recency_score,
            final_score=final_score,
        )

    def _build_result(
        self,
        query: str,
        hits: list[ScoredPaper],
        started: float,
    ) -> RetrievalResult:
        hits.sort(key=lambda hit: (-hit.final_score, hit.paper.id))
        elapsed = (self._clock() - started) * 1000.0
        hit_count = len(hits)
        average_score = (
            math.fsum(hit.final_score for hit in hits) / hit_count
            if hit_count
            else 0.0
        )
        top_score = hits[0].final_score if hits else 0.0
        return RetrievalResult(
            query=query,
            hits=hits,
            metrics=RetrievalMetrics(hit_count, average_score, top_score, elapsed),
        )

    def retrieve(self, query: str) -> RetrievalResult:
        started = self._clock()
        lexical = self._index.search(query)
        if not lexical:
            return self._build_result(query, [], started)

        lexical_scores = dict(lexical)
        if self.config.max_hops == 0:
            distances: dict[str, int] = {}
        else:
            seeds = [paper_id for paper_id, _ in lexical[: self.config.seed_k]]
            distances = self._graph.expand(seeds, self.config.max_hops)

        merged_ids = set(lexical_scores)
        for paper_id, distance in distances.items():
            if 1 <= distance <= self.config.max_hops:
                merged_ids.add(paper_id)

        max_bm25 = lexical[0][1]
        hits = [
            self._build_hit(paper_id, lexical_scores, distances, max_bm25)
            for paper_id in merged_ids
        ]
        return self._build_result(query, hits, started)


DEMO_QUERY = "sparse attention for long context inference"


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic literature retrieval demo")
    parser.add_argument("--query", default=DEMO_QUERY, help="research query")
    parser.add_argument(
        "--hops",
        type=int,
        choices=(0, 1, 2),
        default=2,
        help="citation-graph expansion depth",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=10,
        help="maximum rows to print",
    )
    args = parser.parse_args(argv)

    corpus = build_corpus()
    config = RetrievalConfig(max_hops=args.hops)
    client = RetrievalClient(
        ArxivMockClient(corpus), SemanticScholarMockClient(corpus), config
    )
    result = client.retrieve(args.query)

    lexical_hits = len(result.lexical_hits)
    graph_only = result.graph_only_hits
    sources = client.source_counts
    min_year, max_year = client.year_range

    lines = [
        "Literature Retrieval demo",
        f"Corpus: {len(client.papers)} papers | {min_year}-{max_year} | "
        f"arxiv={sources.get('arxiv', 0)} | s2={sources.get('s2', 0)}",
        f"Query: {args.query}",
        f"Hops: {config.max_hops} | seed_k: {config.seed_k} | "
        f"weights: bm25={config.w_bm25:.2f} graph={config.w_graph:.2f} "
        f"recency={config.w_recency:.2f}",
        f"Lexical hits: {lexical_hits} | graph-only hits: {len(graph_only)} | "
        f"merged: {result.metrics.hit_count}",
        f"Top score: {result.metrics.top_score:.4f} | "
        f"average: {result.metrics.average_score:.4f}",
    ]
    if graph_only:
        ids = ", ".join(f"{hit.paper.id}@{hit.graph_distance}" for hit in graph_only)
        lines.append(f"Graph-only ids: {ids}")
    else:
        lines.append("Graph-only ids: none")
    lines.append("")

    if not result.hits:
        lines.append("No papers matched.")
    else:
        lines.append("rank  id    year  final   bm25    gdist  source  title")
        for rank, hit in enumerate(result.hits[: args.limit], start=1):
            lines.append(
                f"{rank:>4}  {hit.paper.id}  {hit.paper.year}  "
                f"{hit.final_score:.4f}  {hit.bm25_score:.4f}  "
                f"{hit.graph_distance:>5}  {hit.paper.source:<6}  {hit.paper.title}"
            )

    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
