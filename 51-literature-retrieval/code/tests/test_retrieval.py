from __future__ import annotations

import io
import math
import unittest
from collections import Counter
from collections.abc import Sequence
from contextlib import redirect_stdout
from typing import Any, cast

from code.main import (
    ArxivMockClient,
    BM25Index,
    CitationGraph,
    CorpusRecord,
    DEMO_QUERY,
    Paper,
    RetrievalClient,
    RetrievalConfig,
    SemanticScholarMockClient,
    build_corpus,
    load_corpus,
    main,
    tokenize,
)


def paper(
    paper_id: str,
    abstract: str,
    *,
    title: str | None = None,
    year: int = 2020,
    authors: Sequence[str] = ("Test Author",),
    references: Sequence[str] = (),
    citations: Sequence[str] = (),
    source: str = "arxiv",
) -> Paper:
    return Paper(
        id=paper_id,
        title=title if title is not None else f"Title {paper_id}",
        abstract=abstract,
        year=year,
        authors=list(authors),
        references=list(references),
        citations=list(citations),
        source=source,
    )


class _ListClient:
    def __init__(self, records: Sequence[CorpusRecord]) -> None:
        self._records = list(records)

    def fetch_records(self) -> list[CorpusRecord]:
        return list(self._records)


def _tokens(text: str) -> set[str]:
    return set(tokenize(text))


class CorpusTests(unittest.TestCase):
    def test_corpus_contract(self) -> None:
        corpus = build_corpus()
        self.assertEqual(len(corpus), 100)
        self.assertEqual([p.id for p in corpus], [f"p{i:03d}" for i in range(1, 101)])
        self.assertEqual(len({p.title for p in corpus}), 100)
        self.assertEqual(len({p.abstract for p in corpus}), 100)
        self.assertTrue(all(len(p.abstract.split()) >= 12 for p in corpus))
        self.assertEqual(min(p.year for p in corpus), 2015)
        self.assertEqual(max(p.year for p in corpus), 2024)
        self.assertEqual(Counter(p.source for p in corpus), Counter({"arxiv": 50, "s2": 50}))

        by_id = {p.id: p for p in corpus}
        for item in corpus:
            self.assertIn(item.source, {"arxiv", "s2"})
            for reference in item.references:
                self.assertIn(reference, by_id)
                self.assertIn(item.id, by_id[reference].citations)
            for citation in item.citations:
                self.assertIn(citation, by_id)
                self.assertIn(item.id, by_id[citation].references)

        p010 = by_id["p010"]
        p019 = by_id["p019"]
        self.assertIn("p010", p019.references)
        query_tokens = {"sparse", "attention", "long", "context", "inference", "for"}
        self.assertEqual(_tokens(p010.abstract) & query_tokens, set())
        self.assertTrue(query_tokens <= _tokens(p019.abstract))
        self.assertEqual(build_corpus(), corpus)

    def test_union_loader(self) -> None:
        corpus = build_corpus()
        arxiv = ArxivMockClient(corpus)
        s2 = SemanticScholarMockClient(corpus)
        self.assertEqual(len(arxiv.fetch_records()), 50)
        self.assertEqual(len(s2.fetch_records()), 100)

        loaded = load_corpus(arxiv, s2)
        self.assertEqual(len(loaded), 100)
        self.assertEqual(Counter(p.source for p in loaded), Counter({"arxiv": 50, "s2": 50}))
        by_id = {p.id: p for p in loaded}
        self.assertEqual(by_id["p001"].source, "arxiv")
        self.assertEqual(by_id["p019"].source, "s2")
        self.assertIn("p010", by_id["p019"].references)
        self.assertIn("p011", by_id["p010"].citations)

    def test_union_prefers_arxiv_metadata_and_keeps_s2_edges(self) -> None:
        arxiv = _ListClient(
            cast(
                list[CorpusRecord],
                [
                    {
                        "id": "x1",
                        "title": "Arxiv title",
                        "abstract": "Arxiv abstract",
                        "year": 2020,
                        "authors": ["Arxiv Author"],
                    }
                ],
            )
        )
        s2 = _ListClient(
            cast(
                list[CorpusRecord],
                [
                    {
                        "id": "x1",
                        "title": "S2 title",
                        "abstract": "S2 abstract",
                        "year": 2021,
                        "authors": ["S2 Author"],
                        "references": ["x2"],
                        "citations": ["x3"],
                    }
                ],
            )
        )
        loaded = load_corpus(arxiv, s2)
        self.assertEqual(len(loaded), 1)
        item = loaded[0]
        self.assertEqual(item.title, "Arxiv title")
        self.assertEqual(item.abstract, "Arxiv abstract")
        self.assertEqual(item.year, 2020)
        self.assertEqual(item.authors, ["Arxiv Author"])
        self.assertEqual(item.references, ["x2"])
        self.assertEqual(item.citations, ["x3"])
        self.assertEqual(item.source, "arxiv")


class BM25Tests(unittest.TestCase):
    def test_tokenizer(self) -> None:
        self.assertEqual(tokenize("Low-Rank, Adapters!"), ["low", "rank", "adapters"])
        self.assertEqual(tokenize("a_b c9"), ["a", "b", "c9"])
        self.assertEqual(tokenize(""), [])

    def test_bm25_matches_hand_computed_scores(self) -> None:
        index = BM25Index(
            [
                paper("d1", "alpha beta beta"),
                paper("d2", "alpha gamma"),
                paper("d3", "delta", title="alpha"),
            ]
        )
        self.assertEqual(index.n_docs, 3)
        self.assertEqual(index.avgdl, 2.0)
        self.assertEqual(index.doc_freq["alpha"], 2)

        idf = math.log(1.6)
        tf_d1 = 2.5 / (1.0 + 1.5 * (0.25 + 0.75 * 3.0 / 2.0))
        tf_d2 = 2.5 / (1.0 + 1.5 * (0.25 + 0.75 * 2.0 / 2.0))
        scores = dict(index.search("alpha"))
        self.assertAlmostEqual(scores["d1"], idf * tf_d1)
        self.assertAlmostEqual(scores["d2"], idf * tf_d2)
        self.assertGreater(scores["d2"], scores["d1"])
        self.assertNotIn("d3", scores)

        self.assertEqual(index.search("unknown"), [])
        self.assertEqual(index.search(""), [])
        self.assertEqual(BM25Index([]).search("alpha"), [])


class CitationGraphTests(unittest.TestCase):
    def test_forward_and_backward_expansion(self) -> None:
        graph = CitationGraph(
            [
                paper("p1", "alpha", references=["p2"]),
                paper("p2", "beta"),
                paper("p3", "gamma", references=["p1"]),
            ]
        )
        self.assertEqual(graph.expand({"p1"}, 1), {"p1": 0, "p2": 1, "p3": 1})

    def test_hop_cap_and_unknown_ids(self) -> None:
        graph = CitationGraph(
            [
                paper("p1", "alpha", references=["p2", "missing"]),
                paper("p2", "beta", references=["p3"]),
                paper("p3", "gamma", references=["p4"]),
                paper("p4", "delta"),
            ]
        )
        self.assertEqual(graph.expand({"p1"}, 0), {"p1": 0})
        self.assertEqual(graph.expand({"p1"}, 1), {"p1": 0, "p2": 1})
        self.assertEqual(graph.expand({"p1"}, 2), {"p1": 0, "p2": 1, "p3": 2})
        self.assertEqual(graph.expand({"ghost"}, 2), {})
        with self.assertRaises(ValueError):
            graph.expand({"p1"}, -1)


def clients_for(papers: Sequence[Paper]) -> tuple[_ListClient, _ListClient]:
    arxiv_records: list[dict[str, object]] = []
    s2_records: list[dict[str, object]] = []
    for item in papers:
        if item.source == "arxiv":
            arxiv_records.append(
                {
                    "id": item.id,
                    "title": item.title,
                    "abstract": item.abstract,
                    "year": item.year,
                    "authors": list(item.authors),
                }
            )
        s2_record: dict[str, object] = {
            "id": item.id,
            "references": list(item.references),
            "citations": list(item.citations),
        }
        if item.source == "s2":
            s2_record.update(
                {
                    "title": item.title,
                    "abstract": item.abstract,
                    "year": item.year,
                    "authors": list(item.authors),
                }
            )
        s2_records.append(s2_record)
    return (
        _ListClient(cast(list[CorpusRecord], arxiv_records)),
        _ListClient(cast(list[CorpusRecord], s2_records)),
    )


class RetrievalClientTests(unittest.TestCase):
    def test_merge_dedup_and_graph_weights(self) -> None:
        papers = [
            paper("p1", "alpha", references=["p2", "p3"], year=2020),
            paper("p2", "alpha", year=2021),
            paper("p3", "beta", year=2022),
        ]
        config = RetrievalConfig(
            seed_k=1, max_hops=1, w_bm25=0.0, w_graph=1.0, w_recency=0.0
        )
        result = RetrievalClient(*clients_for(papers), config=config).retrieve("alpha")

        ids = [hit.paper.id for hit in result.hits]
        self.assertEqual(ids, ["p1", "p2", "p3"])
        self.assertEqual(len(ids), len(set(ids)))
        by_id = {hit.paper.id: hit for hit in result.hits}
        self.assertEqual(by_id["p2"].graph_distance, 0)
        self.assertEqual(by_id["p2"].graph_score, 1.0)
        self.assertEqual(by_id["p3"].graph_distance, 1)
        self.assertEqual(by_id["p3"].graph_score, 0.6)
        self.assertEqual(by_id["p3"].bm25_score, 0.0)

        default_result = RetrievalClient(*clients_for(papers)).retrieve("alpha")
        for hit in default_result.hits:
            expected = (
                0.5 * hit.bm25_score_norm
                + 0.3 * hit.graph_score
                + 0.2 * hit.recency_score
            )
            self.assertTrue(math.isclose(hit.final_score, expected))

    def test_two_hop_graph_score(self) -> None:
        papers = [
            paper("p1", "alpha", references=["p2"]),
            paper("p2", "beta", references=["p3"]),
            paper("p3", "gamma"),
        ]
        config = RetrievalConfig(
            seed_k=1, max_hops=2, w_bm25=0.0, w_graph=1.0, w_recency=0.0
        )
        result = RetrievalClient(*clients_for(papers), config=config).retrieve("alpha")
        self.assertEqual([hit.paper.id for hit in result.hits], ["p1", "p2", "p3"])
        by_id = {hit.paper.id: hit for hit in result.hits}
        self.assertEqual(by_id["p3"].graph_distance, 2)
        self.assertEqual(by_id["p3"].graph_score, 0.3)

    def test_recency_ramp(self) -> None:
        papers = [paper("p1", "alpha", year=2015), paper("p2", "alpha", year=2025)]
        config = RetrievalConfig(
            max_hops=0, w_bm25=0.0, w_graph=0.0, w_recency=1.0
        )
        result = RetrievalClient(*clients_for(papers), config=config).retrieve("alpha")
        by_id = {hit.paper.id: hit for hit in result.hits}
        self.assertEqual(by_id["p1"].final_score, 0.0)
        self.assertEqual(by_id["p2"].final_score, 1.0)
        self.assertEqual(result.hits[0].paper.id, "p2")

    def test_empty_query_returns_zeroed_metrics(self) -> None:
        corpus = build_corpus()
        client = RetrievalClient(
            ArxivMockClient(corpus), SemanticScholarMockClient(corpus)
        )
        result = client.retrieve("")
        self.assertEqual(result.hits, [])
        self.assertEqual(result.metrics.hit_count, 0)
        self.assertEqual(result.metrics.average_score, 0.0)
        self.assertEqual(result.metrics.top_score, 0.0)
        self.assertGreaterEqual(result.metrics.wall_time_ms, 0.0)

    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            RetrievalConfig(max_hops=3)
        with self.assertRaises(ValueError):
            RetrievalConfig(b=1.5)
        with self.assertRaises(ValueError):
            RetrievalConfig(seed_k=0)
        with self.assertRaises(ValueError):
            RetrievalConfig(w_bm25=-0.1)
        with self.assertRaises(ValueError):
            RetrievalConfig(w_bm25=0.0, w_graph=0.0, w_recency=0.0)
        with self.assertRaises(ValueError):
            RetrievalConfig(k1=-1.0)


class EndToEndTests(unittest.TestCase):
    def test_default_query_rescues_p010_from_graph_only(self) -> None:
        corpus = build_corpus()
        client = RetrievalClient(
            ArxivMockClient(corpus), SemanticScholarMockClient(corpus)
        )
        result = client.retrieve(DEMO_QUERY)
        by_id = {hit.paper.id: hit for hit in result.hits}

        self.assertIn("p019", by_id)
        self.assertGreater(by_id["p019"].bm25_score, 0.0)
        self.assertIn("p010", by_id)
        self.assertEqual(by_id["p010"].bm25_score, 0.0)
        self.assertEqual(by_id["p010"].bm25_score_norm, 0.0)
        self.assertEqual(by_id["p010"].graph_distance, 1)
        self.assertEqual(by_id["p010"].graph_score, 0.6)

        ids = [hit.paper.id for hit in result.hits]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(result.metrics.hit_count, len(result.hits))
        self.assertEqual(result.metrics.top_score, result.hits[0].final_score)
        expected_average = math.fsum(hit.final_score for hit in result.hits) / len(
            result.hits
        )
        self.assertTrue(math.isclose(result.metrics.average_score, expected_average))
        self.assertGreaterEqual(result.metrics.wall_time_ms, 0.0)

        no_hops = RetrievalClient(
            ArxivMockClient(corpus),
            SemanticScholarMockClient(corpus),
            RetrievalConfig(max_hops=0),
        ).retrieve(DEMO_QUERY)
        self.assertNotIn("p010", {hit.paper.id for hit in no_hops.hits})

    def test_retrieval_is_deterministic(self) -> None:
        corpus = build_corpus()
        client = RetrievalClient(
            ArxivMockClient(corpus), SemanticScholarMockClient(corpus)
        )

        def signature() -> list[tuple[object, ...]]:
            return [
                (
                    hit.paper.id,
                    hit.bm25_score,
                    hit.bm25_score_norm,
                    hit.graph_distance,
                    hit.graph_score,
                    hit.recency_score,
                    hit.final_score,
                )
                for hit in client.retrieve(DEMO_QUERY).hits
            ]

        self.assertEqual(signature(), signature())
        self.assertEqual(build_corpus(), build_corpus())

    def test_cli_hops_and_empty_results(self) -> None:
        output = _run_main(["--hops", "2"])
        self.assertIn("p010@1", output)
        self.assertIn("Graph-only ids:", output)

        output = _run_main(["--hops", "0"])
        self.assertNotIn("p010", output)
        self.assertIn("Graph-only ids: none", output)

        output = _run_main(["--query", "xyzzy"])
        self.assertIn("No papers matched.", output)


class HardeningTests(unittest.TestCase):
    def test_duplicate_record_ids_from_one_client_rejected(self) -> None:
        duplicate_records: list[dict[str, object]] = [
            {"id": "p1", "title": "One"},
            {"id": "p1", "title": "Two"},
        ]
        with self.assertRaisesRegex(ValueError, "duplicate record id"):
            load_corpus(
                _ListClient(cast(list[CorpusRecord], duplicate_records)),
                _ListClient([]),
            )

    def test_non_mapping_record_rejected(self) -> None:
        bad_records = cast(Any, [42])
        with self.assertRaises(ValueError):
            load_corpus(_ListClient(bad_records), _ListClient([]))

    def test_duplicate_paper_id_rejected_by_bm25(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate paper id"):
            BM25Index([paper("p1", "alpha beta"), paper("p1", "gamma delta")])

    def test_missing_authors_rejected_and_explicit_empty_accepted(self) -> None:
        missing = [
            {
                "id": "p1",
                "title": "Title",
                "abstract": "Abstract text",
                "year": 2020,
            }
        ]
        with self.assertRaisesRegex(ValueError, "missing authors"):
            load_corpus(
                _ListClient(cast(list[CorpusRecord], missing)),
                _ListClient([]),
            )

        explicit_empty = [dict(missing[0], authors=[])]
        loaded = load_corpus(
            _ListClient(cast(list[CorpusRecord], explicit_empty)),
            _ListClient([]),
        )
        self.assertEqual(loaded[0].authors, [])

    def test_bool_and_non_numeric_parameters_rejected(self) -> None:
        for kwargs in (
            {"k1": True},
            {"b": False},
            {"k1": "1.5"},
            {"b": cast(Any, None)},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    BM25Index([], **cast(Any, kwargs))
        for kwargs in (
            {"k1": True},
            {"b": False},
            {"w_bm25": True},
            {"w_graph": cast(Any, None)},
            {"k1": "1.5"},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RetrievalConfig(**cast(Any, kwargs))

    def test_graph_expand_defaults_to_two_hops_and_rejects_out_of_range(self) -> None:
        papers = [
            paper("p1", "a", references=("p2",)),
            paper("p2", "b", references=("p3",)),
            paper("p3", "c"),
            paper("p4", "d", references=("p5",)),
            paper("p5", "e"),
        ]
        graph = CitationGraph(papers)
        self.assertEqual(graph.expand(["p1"]), {"p1": 0, "p2": 1, "p3": 2})
        for invalid in (3, -1, True, 1.5):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    graph.expand(["p1"], cast(Any, invalid))


def _run_main(argv: Sequence[str]) -> str:
    stream = io.StringIO()
    with redirect_stdout(stream):
        exit_code = main(argv)
    if exit_code != 0:
        raise AssertionError(f"main returned {exit_code}")
    return stream.getvalue()


if __name__ == "__main__":
    unittest.main()
