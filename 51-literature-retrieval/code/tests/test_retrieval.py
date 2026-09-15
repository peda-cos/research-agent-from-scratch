from __future__ import annotations

import re
import unittest
from collections import Counter
from collections.abc import Sequence

from code.main import (
    ArxivMockClient,
    Paper,
    SemanticScholarMockClient,
    build_corpus,
    load_corpus,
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
    def __init__(self, records: Sequence[dict[str, object]]) -> None:
        self._records = list(records)

    def fetch_records(self) -> list[dict[str, object]]:
        return list(self._records)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.lower()))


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
            [
                {
                    "id": "x1",
                    "title": "Arxiv title",
                    "abstract": "Arxiv abstract",
                    "year": 2020,
                    "authors": ["Arxiv Author"],
                }
            ]
        )
        s2 = _ListClient(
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
            ]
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


if __name__ == "__main__":
    unittest.main()
