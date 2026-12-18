# Literature Retrieval

A hypothesis is cheap; finding out whether someone already tested it is the expensive part. This module is the retrieval layer that runs before an experiment: it answers a research query with two passes, returns a ranked set of papers with explainable scores, and exposes the record fields the downstream runner and evaluator consume.

The shipped implementation is Python and uses only the standard library. It contains a deterministic 100-paper mock corpus, two mock catalog clients, an Okapi BM25 index over abstracts, a forward/backward citation-graph walk, a merge/rank layer, and a repeatable CLI. No API key, network call, or GPU is needed.

## Quickstart

Requires Python 3.10 or newer. From a fresh clone:

```bash
cd 51-literature-retrieval
python3 code/main.py
python3 code/main.py --query "retrieval augmentation for question answering" --hops 1 --limit 5
python3 code/main.py --hops 0
python3 -m unittest discover -s code/tests -t . -v
./verify.sh
```

`verify.sh` creates a module-local `.venv`, installs the pinned dev-only `mypy`, runs a strict type check, runs the tests, and compares two demo runs byte for byte. The first verification run needs network access to install `mypy`; the demo and tests themselves never touch the network.

## Architecture

```mermaid
flowchart TD
    Q[query string] --> A[ArxivMockClient]
    Q --> S[SemanticScholarMockClient]
    A --> L[load_corpus: union on id]
    S --> L
    L --> B[BM25Index over abstracts]
    L --> G[CitationGraph]
    Q --> B
    B --> R1[lexical hits]
    R1 --> H[expand top seed_k by 1-2 hops]
    G --> H
    H --> R2[graph-only hits]
    R1 --> M[merge and deduplicate by id]
    R2 --> M
    M --> O[RetrievalResult: ranked hits + metrics]
```

| Component | Responsibility |
| --- | --- |
| `Paper` | Stable record shared with downstream lessons: id, title, abstract, year, authors, references, citations, source. |
| `ArxivMockClient` | Returns the bibliographic projection for `arxiv`-sourced papers. |
| `SemanticScholarMockClient` | Returns citation-graph fields for every paper and bibliographic fields for `s2`-sourced papers. |
| `load_corpus` | Unions the two catalogs on stable id, preferring Arxiv bibliographic values and taking S2 graph fields. |
| `BM25Index` | Okapi BM25 built from abstracts with plain dictionaries. |
| `CitationGraph` | Forward/backward adjacency and deterministic multi-source BFS. |
| `RetrievalClient` | Owns both passes, the seed set, merge, normalization, ranking, and metrics. |
| `RetrievalResult` | Ranked `ScoredPaper` entries plus hit count, average score, top score, and wall time. |

## Data model

```text
Paper
  id          : str           stable identifier, "p001" through "p100"
  title       : str
  abstract    : str
  year        : int
  authors     : list[str]
  references  : list[str]     paper ids this paper cites
  citations   : list[str]     paper ids that cite this paper
  source      : str           "arxiv" or "s2"
```

Each ranked entry is a `ScoredPaper` with the paper plus `bm25_score`, `bm25_score_norm`, `graph_distance`, `graph_score`, `recency_score`, and `final_score`. A downstream runner can read `paper.id`, `paper.title`, and the abstract for experimental context; an evaluator can read `paper.year` and `paper.references` to attribute a baseline.

`RetrievalResult.metrics` contains:

| Field | Meaning |
| --- | --- |
| `hit_count` | Number of entries in the ranked list. |
| `average_score` | Arithmetic mean of `final_score` over the ranked list. |
| `top_score` | `final_score` of the first entry, or `0.0` when empty. |
| `wall_time_ms` | Per-query retrieval wall time. Kept out of CLI output so the demo stays byte-reproducible. |

## Retrieval algorithm

### Lexical pass: BM25

The tokenizer lowercases text and finds runs of Unicode letters/digits with `re.findall(r"[^\W_]+", text.lower())`. Hyphens and punctuation split terms; an underscore is also a separator. There is no stemming and no stopword list.

The index stores:

- `doc_freq: term -> number of documents containing the term`
- `postings: term -> list of (paper_id, term_count)`
- `doc_lengths: paper_id -> token count`
- `avgdl: average token count, computed once at build time`

Only abstracts are indexed. For query term `t` and document `d`:

$$
\begin{aligned}
\text{idf}(t) &= \log\!\left(\frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5} + 1.0\right) \\
\text{tf\_norm}(t,d) &= \frac{f(t,d)\cdot(k_1+1)}
  {f(t,d) + k_1\left(1-b+b\cdot\frac{\text{dl}(d)}{\text{avgdl}}\right)} \\
\text{score}(d,q) &= \sum_{t\in q} \text{idf}(t)\cdot\text{tf\_norm}(t,d)
\end{aligned}
$$

Defaults are `k1=1.5` and `b=0.75`. `k1` and `b` must be non-boolean finite numbers in range; duplicate `Paper.id` values are rejected instead of silently overwriting postings or document lengths. Query terms are de-duplicated in first-occurrence order. Terms absent from the corpus contribute nothing. Results are sorted by `(-score, paper_id)`; zero-score papers are omitted.

### Graph pass

`CitationGraph` builds two adjacency maps from the corpus. References become forward edges and their reverse citations become backward edges; the `citations` field is incorporated symmetrically, so the graph tolerates either direction being present. Unknown ids and self-edges are dropped.

The traversal is a multi-source BFS seeded by the top `seed_k` BM25 hits (default `5`). It walks both directions and records the shortest hop distance. `expand(seed_ids, max_hops=2)` validates that `max_hops` is a non-boolean integer in `0..2`; lowering it tightens the pass without changing the caller.

### Merge and rank

The union of lexical ids and graph-only ids is deduplicated through a dictionary keyed by paper id. A paper that is both a lexical hit and a graph neighbor keeps distance `0` and the direct-hit graph score.

```text
final_score = w_bm25   * bm25_score_norm
            + w_graph  * graph_score
            + w_recency * recency_score
```

- `bm25_score_norm = bm25_score / max_bm25` over the merged set (graph-only papers have BM25 `0.0`).
- `graph_score` is `1.0` for direct lexical hits, `0.6` at one hop, and `0.3` at two hops.
- `recency_score = (year - corpus_min_year) / (corpus_max_year - corpus_min_year)`, or `0.0` when the corpus spans one year.
- Default weights are `0.5`, `0.3`, and `0.2`.

The ranked list is sorted by `(-final_score, paper_id)`, so equal scores never depend on dictionary or input order.

`RetrievalConfig` exposes `k1`, `b`, `max_hops`, `seed_k`, and the three weights. It rejects booleans, non-numeric, non-finite, or out-of-range values and weights that sum to zero.

## Mock corpus and API boundary

`build_corpus()` constructs 100 individually authored records in five 20-paper topic blocks:

| Ids | Topic |
| --- | --- |
| `p001`-`p020` | attention sparsity |
| `p021`-`p040` | retrieval augmentation |
| `p041`-`p060` | low-rank adapters |
| `p061`-`p080` | dataset distillation |
| `p081`-`p100` | evaluation harnesses |

Within each block, years run from 2015 through 2024 (two papers per year), and the first ten papers are `arxiv`-sourced while the last ten are `s2`-sourced. References form a connected chain inside each topic, with four cross-topic edges: `p028 -> p003`, `p048 -> p023`, `p068 -> p043`, and `p088 -> p063`. `citations` is the exact reverse adjacency, so the corpus has 185 directed reference edges and 185 matching citations.

The two clients expose different fields over the same corpus:

- `ArxivMockClient.fetch_records()` returns 50 bibliographic records: id, title, abstract, year, authors.
- `SemanticScholarMockClient.fetch_records()` returns 100 records with references and citations; for the 50 `s2` papers it also returns bibliographic fields.

`load_corpus()` unions on id, prefers Arxiv bibliographic values when both catalogs provide them, and takes the S2 graph fields. Cross-client field disagreement is deliberately not resolved here; the simple preference rule is the boundary for a later lesson.

The demo's rescue case is built into the data. `p019` ("Sparse Attention at Long Context: An Empirical Study") is a lexical match for the default query and cites `p010` ("Block Selection Routing for Transformer Inference"). `p010`'s abstract deliberately avoids the query vocabulary, so it can only enter through the graph pass; with the default two hops it appears at distance 1, and with `--hops 0` it disappears.

## Offline and real-provider mode

Everything shipped runs offline. There is no HTTP client, provider SDK, credential, API key, or GPU dependency. `ArxivMockClient` and `SemanticScholarMockClient` are deterministic projections of `build_corpus()`; the BM25, graph, merge, and ranking mechanisms are the real implementation.

Both clients satisfy a small protocol, so the upstream call site is unchanged when real adapters arrive:

```python
from typing import Protocol

from code.main import RetrievalClient


class CorpusClient(Protocol):
    def fetch_records(self) -> list[dict[str, object]]:
        ...


client = RetrievalClient(arxiv_adapter, semantic_scholar_adapter)
result = client.retrieve("sparse attention for long context inference")
```

A real adapter must return records with the keys `id`, `title`, `abstract`, `year`, `authors`, and, where available, `references` and `citations`. `id` must be stable and shared across both adapters; for example, map both providers to a canonical identifier before merging. Non-mapping records and duplicate ids within one client raise `ValueError`; the union loader does not overwrite records last-wins. `authors` must be present in at least one source record (an explicit empty list is valid), otherwise loading raises `ValueError` naming the missing field. `RetrievalClient` builds the BM25 index and citation graph at construction, so a live adapter must supply a complete candidate snapshot (or the application must construct a new client after refreshing it). Searching a live API per query would require a different index lifecycle and is not implemented here.

The real endpoints used by such an adapter are:

- **arXiv:** the Atom query API supports `search_query` and `id_list`, with `start`/`max_results` paging. The manual limits a single query to 30,000 results, recommends slices of at most 2,000, and asks clients to wait about three seconds between repeated calls.
- **Semantic Scholar:** the Academic Graph API exposes `paper/search` plus `paper/{id}/references` and `paper/{id}/citations`. Relevance search returns at most 1,000 results per query, and reference/citation endpoints are paginated; unauthenticated and authenticated requests are rate-limited.

No live retrieval endpoint was called by the module, its tests, or its measurements.

## Measured results

Measured locally with Python 3.14.10 on Linux x86-64, using the default deterministic corpus and configuration:

- `./verify.sh`: `mypy 2.4.1 --strict` reports no issues in 4 source files; **21/21 tests pass**; two default CLI runs compare byte-identical. Running the test file directly with `PYTHONPATH=.` registers all tests because the `unittest.main()` guard is at the end of the file.
- Default demo: 100 papers, lexical hits `36`, graph-only hits `10`, merged hits `46`; top score `1.0000`, average score `0.4519`.
- `p019` ranks first with `final_score = 1.0000`, `bm25_score = 15.8923`, and distance `0`.
- The graph-only rescue `p010` ranks 39th with `final_score = 0.2689`, `bm25_score = 0.0000`, distance `1`, and `graph_score = 0.6`. It is absent when the demo is run with `--hops 0`.
- Corpus construction produces 185 reference edges, 185 reverse citations, and four cross-topic edges.

These are local measurements on a synthetic corpus, not retrieval-quality or latency benchmarks against real literature.

## Limitations

- BM25 is lexical: it does not stem, expand synonyms, or understand paraphrase. A query and a relevant abstract that share no tokens will only connect through the citation graph.
- The corpus is synthetic and hand-authored. It exercises the retrieval mechanics but says nothing about performance on arXiv or Semantic Scholar.
- The corpus is small (100 papers), so document-frequency estimates and the default `k1`/`b` values are not tuned for a production collection.
- The two-hop ceiling is deliberate. Larger neighborhoods can drift across topics; the cross-topic edges in this corpus already introduce retrieval-augmentation and evaluation papers into a sparsity query.
- Recency is a simple min-max year ramp. A field with a skewed publication history, or a topic where older foundational work matters more, needs different weights.
- Cross-client field disagreement is handled by a fixed Arxiv preference, not by reconciliation or provenance tracking.
- `wall_time_ms` is measured per query but omitted from CLI output to keep the demo byte-reproducible; no latency benchmark is claimed.
- The real-provider boundary is documented, not shipped. Live APIs require pagination, rate-limit handling, canonical id mapping, and a defined index-refresh policy.

## References

1. [Literature Retrieval capstone specification](https://aiengineeringfromscratch.com/learn/capstone-projects/literature-retrieval) — requirements, paper shape, two-pass design, merge/rank contract, and corpus rules.
2. [Manning, Raghavan, and Schütze, *Introduction to Information Retrieval*, §11.4.3 Okapi BM25](https://nlp.stanford.edu/IR-book/html/htmledition/okapi-bm25-a-non-binary-model-1.html) — BM25 term-frequency saturation, length normalization, and the IDF form used here.
3. [Wohlin, *Guidelines for Snowballing in Systematic Literature Studies*, EASE 2014](https://www.wohlin.eu/ease14.pdf) — forward/backward citation chasing and bounded iterations as the rationale for the two-hop graph pass.
4. [Semantic Scholar Academic Graph API documentation](https://api.semanticscholar.org/api-docs) — paper fields, `paper/search`, and the paginated references/citations endpoints described in the adapter boundary.
5. [arXiv API User's Manual](https://info.arxiv.org/help/api/user-manual.html) — Atom metadata, paging parameters, result limits, and the recommendation to delay repeated requests.

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Pedro Monteiro.
