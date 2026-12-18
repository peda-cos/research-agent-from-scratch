# Hypothesis Generator

A deterministic research-ideation queue builder. One seed prompt drives six
temperature-ramped sampler passes; tagged drafts become typed `Hypothesis`
records; a hashed bag-of-words embedding rejects near-duplicates; and the
survivors are ranked by novelty, specificity, and testability. The same prompt,
seed, and configuration always produce the same queue.

This module implements the [Hypothesis Generator capstone
specification](https://aiengineeringfromscratch.com/learn/capstone-projects/hypothesis-generator)
in Python, the first language listed by the spec. It has no runtime or test
dependencies outside the standard library, makes no network calls, and needs no
GPU or API key. The sampler is a scripted fixture in the shipped demo; the
generation, parsing, filtering, and ranking mechanisms are the real
implementation.

## Quickstart

From a fresh clone, no install step is required beyond Python 3.10+:

```bash
cd 50-hypothesis-generator
python3 code/main.py
python3 code/main.py --seed 8
python3 -m unittest discover -s code/tests -t . -v
./verify.sh
```

`./verify.sh` compiles the package, runs all tests, and checks that two seeded
CLI runs are byte-for-byte identical. It is safe to run repeatedly and needs no
network.

## Architecture

```mermaid
flowchart TD
    A[seed prompt] --> B[GeneratorConfig.schedule]
    B --> C[LLM.sample at temperature T]
    C --> D[parse_response]
    D -->|HypothesisParseError| E[count parse failure]
    D --> F[embed claim + nearest_novelty]
    F -->|<= threshold| G[count duplicate rejection]
    F -->|> threshold| H[score and append survivor]
    H --> I{passes exhausted?}
    I -- no --> C
    I -- yes --> J[sort_queue by rank_score]
    E --> I
    G --> I
    J --> K[hypothesis queue]
```

| Component | Responsibility |
| --- | --- |
| `GeneratorConfig` | Validates the pass budget, temperature endpoints, novelty threshold, rank weights, and specificity target. Owns `schedule()`. |
| `MockLLM` | Scripted sampler keyed by canonical prompt signature and temperature band; selects a deterministic variant from the seed. |
| `parse_response` | Converts a tagged response into a `ParsedDraft`, rejecting missing or duplicate tags. |
| `embed`, `cosine_distance`, `nearest_novelty` | Stable hashed unigram embedding and cosine-based novelty measurement. |
| `HypothesisGenerator` | Runs the pass loop, filters duplicates, computes scores, assigns survivor IDs, and records a `GenerationReport`. |
| `sort_queue` | Sorts by descending rank score with a deterministic ascending-ID tie-break. |

## Tagged response contract

The parser requires one tag per line. Tag names are case-insensitive and must
start at column zero; unrelated lines are ignored.

```text
CLAIM: Retrieval augmentation lowers unsupported claims in compact models.
VARIABLES: model_scale, retrieval_corpus; question_domain
METRIC: unsupported_claim_rate
BASELINE: paper-2024
```

`CLAIM`, `VARIABLES`, and `METRIC` are required and non-empty. `CLAIM` must
contain at least one Unicode alphanumeric token (punctuation-only claims are a
`HypothesisParseError`), and a non-string sampler response is also a parse
failure. `BASELINE` is optional and becomes `None` when absent or empty.
Variables are split on commas or semicolons, trimmed, and de-duplicated in
first-seen order. A repeated tag is an error, not a silent overwrite.

| Field | Meaning |
| --- | --- |
| `id` | Monotonic survivor ID within one run, assigned in acceptance order. |
| `text` | The claim. |
| `variables` | The concrete conditions that vary between experiment arms. |
| `metric` | What the downstream runner will measure. |
| `baseline_ref` | Optional comparison paper or run. |
| `draft_pass` | 1-based sampler pass that produced the accepted draft. |
| `temperature` | Sampler temperature for that pass. |
| `novelty_score` | Minimum cosine distance to any prior survivor; `1.0` for the first survivor. |
| `rank_score` | Weighted blend of novelty, specificity, and testability. |

`HypothesisGenerator.last_report` is a `GenerationReport` with draft, parse,
duplicate, and acceptance counts. It satisfies
`parsed == accepted + duplicates_rejected` and
`drafts == parsed + parse_failures`. `last_report` is reset to `None` at the
start of every run, so a failed run cannot expose a previous report. Malformed
sampler responses are counted as parse failures; an exception raised by the
sampler/provider itself propagates rather than being swallowed. Integer and
numeric config fields reject booleans, and `embed(dimensions)` and
`specificity_score(..., target)` apply the same non-boolean positive-integer
checks. `testability_score` strips metric/baseline whitespace before scoring.

## Design decisions

### Temperature ramp

`GeneratorConfig.schedule()` returns `n_passes` values from `t_min` to `t_max`
inclusive using `(t_max - t_min) / (n_passes - 1)`, with the final endpoint set
exactly to `t_max` to avoid accumulated floating-point drift. The default is six
passes from `0.2` to `1.2`. A single-pass config returns `(t_min,)` rather than
dividing by zero.

`MockLLM` maps the six default temperatures to six half-open bands using
boundaries `(0.3, 0.5, 0.7, 0.9, 1.1)`. Each table key holds one or more
scripted responses; every variant must be a non-empty, non-whitespace string and
`seed % len(responses)` selects the variant. Temperatures
below `0.2` return the prompt itself (the spec's parrot behaviour), temperatures
above `1.2` return an untagged off-topic draft, and an unscripted prompt returns
a fixed untagged fallback. The fallback is deliberately parseable as nothing:
the generator counts it as a parse failure and continues.

### Novelty filter

Text is lowercased and tokenised into Unicode alphanumeric unigrams (underscores
are separators), matching the convention in lesson 51. Each token's 8-byte
BLAKE2b digest selects one of 256 buckets; the count vector is unit-normalised. `cosine_distance` is `1 - cosine similarity`, clamped to
`[0, 1]`, and a zero vector has distance `1.0`. BLAKE2b is used instead of
Python's built-in `hash()` because the latter is salted per process and would
break reproducibility across interpreter runs. A power-of-two bucket count
keeps modulo hashing evenly distributed, as recommended by scikit-learn's
feature-hashing documentation.

A draft survives only when its minimum distance from every prior survivor is
strictly greater than `novelty_threshold` (default `0.25`). Equality is a
duplicate. The first survivor receives novelty `1.0` because it has no priors.
Accepted embeddings are cached with their hypotheses, so later passes do not
re-embed earlier survivors.

### Rank score

```text
rank_score = w_novelty * novelty_score
           + w_specificity * specificity_score
           + w_testability * testability_score
```

Defaults are `0.4`, `0.3`, and `0.3`. `specificity_score` is the number of
unique variables divided by `specificity_target` (default `3`), capped at
`1.0`. `testability_score` is `1.0` with both a metric and a baseline, `0.5`
with only a metric, and `0.0` otherwise. Weights are validated non-negative with
a positive sum. The final queue is sorted by `(-rank_score, id)`, so ties never
depend on input ordering.

### Determinism

The full path uses only stable operations: a fixed schedule, a scripted table,
BLAKE2b token bucketing, `math.fsum` reductions, and an explicit tie-break. The
demo's output is compared byte-for-byte across two runs by `verify.sh`. Seed
selection is deterministic; different seeds change which table variant each
band chooses, not whether a valid draft exists.

## Offline and real-provider boundary

Everything shipped in this module runs offline. The `MockLLM` table contains
the demo's scripted drafts; `embed` is a lexical hashing model, not a neural
sentence encoder. No network client, provider SDK, credential, or GPU is
imported or required by the code or tests.

For a real provider, implement the small `LLM` protocol and inject it. The
provider must return the tagged response format above; parser and novelty
behaviour stay unchanged:

```python
from code.main import GeneratorConfig, HypothesisGenerator


class ProviderLLM:
    def __init__(self, complete):
        self._complete = complete

    def sample(self, prompt: str, temperature: float, seed: int) -> str:
        return self._complete(prompt=prompt, temperature=temperature, seed=seed)


generator = HypothesisGenerator(
    config=GeneratorConfig(),
    llm=ProviderLLM(my_provider_call),
    seed=42,
)
queue = generator.run("Your research question here")
```

Provider determinism is best-effort: a seed and fixed temperature reduce
variance, but hosted model outputs can still change with backend updates. The
generator treats malformed or missing tagged fields as parse failures rather
than fabricating records. Swap `embed` for a small sentence model only if
semantic synonym detection matters; the novelty interface stays the same.

## Measured results

Measured locally with Python 3.14.10 on Linux x86-64, using the default six-pass
schedule and the seeded demo fixture:

```text
Drafts: 6 | parsed: 6 | duplicates rejected: 1 | parse failures: 0 | accepted: 5
```

- `./verify.sh`: 24/24 tests pass; the two `--seed 7` CLI runs compare
  byte-for-byte identical.
- Seed `7`: 5 accepted, 1 duplicate rejected, 0 parse failures; rank scores
  range from `0.535` to `1.000`. The intended duplicate pair has cosine distance
  `0.0`; the closest pair among accepted hypotheses is `0.463`, safely above the
  `0.25` threshold.
- Seed `8`: still 5 accepted from 6 drafts, with different hypothesis texts;
  rank scores range from `0.764` to `1.000`.
- The run uses no network, no API key, and no third-party package.

These are measurements from the local fixture, not a benchmark of model
quality.

## Limitations

- The hashed unigram embedding catches lexical near-duplicates, not synonyms or
  paraphrases that share no tokens. Hash collisions can also blur unrelated
  text; 256 buckets is a deliberate small-footprint trade-off.
- `MockLLM` scripts only the demo prompt and six temperature bands. An
  unscripted prompt produces parse failures by design, which exercises the
  failure path rather than pretending to generate a real draft.
- Temperature bands are discrete. The mock can demonstrate the ramp contract
  but cannot reproduce the continuous sampling distribution of a real model.
- Rank weights and the specificity target are hand-set. There is no learned
  reward model or calibration against experimental outcomes.
- The queue is finite. This module stops at the output contract; running
  experiments, literature checks, and verdict writing belong to the adjacent
  research-loop lessons.
- Determinism is guaranteed for this module's scripted path within a Python
  runtime. Hosted providers offer best-effort, not guaranteed, reproducibility.

## References

1. [Hypothesis Generator capstone specification](https://aiengineeringfromscratch.com/learn/capstone-projects/hypothesis-generator) — requirements, record shape, ramp, novelty, and rank contracts.
2. [OpenAI Cookbook: reproducible outputs with the seed parameter](https://developers.openai.com/cookbook/examples/reproducible_outputs_with_the_seed_parameter) — motivated the real-provider caveat that fixed seeds and temperatures are best-effort.
3. [scikit-learn: 8.2. Feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html) — informed the hashed fixed-size embedding and power-of-two bucket choice.
4. [NVIDIA NeMo Curator: Semantic Deduplication](https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/deduplication/semdedup.html) — informed embedding-plus-cosine duplicate filtering and the production sentence-model swap.
5. [HARPA: A Testability-Driven, Literature-Grounded Framework for Research Ideation](https://arxiv.org/abs/2510.00620) — motivated testability (metric plus baseline) as a first-class ranking component.

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Pedro Monteiro.
