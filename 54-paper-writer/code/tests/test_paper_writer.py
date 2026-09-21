"""Contract tests for the Paper Writer."""

from __future__ import annotations

import unittest
from pathlib import Path

from code.main import BibEntry, Figure, Paper, Section, render_latex


def _paper(**overrides: object) -> Paper:
    values: dict[str, object] = {
        "title": "A Paper",
        "authors": ("Ada Example",),
        "abstract": "An abstract.",
        "sections": (),
        "figures": (),
        "bibliography": (),
    }
    values.update(overrides)
    return Paper(**values)  # type: ignore[arg-type]


class RenderTests(unittest.TestCase):
    def test_skeleton_render_with_no_sections(self) -> None:
        latex = render_latex(_paper())

        self.assertIn(r"\documentclass[11pt]{article}", latex)
        self.assertIn(r"\begin{abstract}", latex)
        self.assertIn("An abstract.", latex)
        self.assertIn(r"\tableofcontents", latex)
        self.assertIn(r"\date{}", latex)
        self.assertIn(r"\bibliography{references}", latex)
        self.assertIn(r"\end{document}", latex)
        self.assertNotIn(r"\section{", latex)
        self.assertTrue(latex.endswith("\n"))

    def test_full_render_section_and_figure_contract(self) -> None:
        paper = _paper(
            sections=(
                Section(
                    "introduction",
                    "Introduction",
                    body="Intro cites [[cite:key_1]] and shows [[fig:fig-a]].",
                    cites=("key_1",),
                    figures=("fig-a",),
                ),
                Section(
                    "results",
                    "Results",
                    body="Results show [[fig:fig-b]].",
                    figures=("fig-b",),
                ),
            ),
            figures=(
                Figure("fig-a", Path("figures/a.png"), "First figure."),
                Figure("fig-b", Path("figures/b.png"), "Second figure."),
            ),
            bibliography=(
                BibEntry(
                    "key_1",
                    {
                        "author": "Example, Ada",
                        "title": "A Reference",
                        "journal": "Journal",
                        "year": "2026",
                    },
                ),
            ),
        )

        latex = render_latex(paper)

        self.assertIn(r"\section{Introduction}" + "\n" + r"\label{sec:introduction}", latex)
        self.assertIn(r"\section{Results}" + "\n" + r"\label{sec:results}", latex)
        self.assertIn(r"\cite{key_1}", latex)
        self.assertIn(r"\ref{fig:fig-a}", latex)
        self.assertIn(r"\ref{fig:fig-b}", latex)
        self.assertEqual(latex.count(r"\begin{figure}"), 2)
        self.assertEqual(latex.count(r"\label{fig:fig-a}"), 1)
        self.assertEqual(latex.count(r"\label{fig:fig-b}"), 1)

        intro = latex.index(r"\label{sec:introduction}")
        first_figure = latex.index(r"\label{fig:fig-a}")
        results = latex.index(r"\label{sec:results}")
        second_figure = latex.index(r"\label{fig:fig-b}")
        bibliography = latex.index(r"\bibliography{references}")
        self.assertLess(intro, first_figure)
        self.assertLess(first_figure, results)
        self.assertLess(results, second_figure)
        self.assertLess(second_figure, bibliography)

    def test_escaping_neutralises_markup_and_preserves_declared_markers(self) -> None:
        paper = _paper(
            title=r"Costs 50% & $x_1$ # {a} ~ ^ \ \input{secret}",
            authors=("Ana & Bo",),
            abstract=r"Abstract with 100% and x_2.",
            sections=(
                Section(
                    "data",
                    "Data & Method",
                    body=(
                        r"Percent 50% & $x_1$ # {a} ~ ^ \ \input{secret} "
                        "See [[cite:key_1]] and [[fig:fig-1]]."
                    ),
                    cites=("key_1",),
                    figures=("fig-1",),
                ),
            ),
            figures=(Figure("fig-1", Path("figures/one.png"), r"Caption 50% & x_1"),),
            bibliography=(BibEntry("key_1", {"title": "T", "year": "2026"}),),
        )

        latex = render_latex(paper)

        self.assertIn(r"Costs 50\% \& \$x\_1\$ \# \{a\} \textasciitilde{} \textasciicircum{} \textbackslash{}", latex)
        self.assertIn(r"Ana \& Bo", latex)
        self.assertIn(r"Abstract with 100\% and x\_2.", latex)
        self.assertIn(r"\section{Data \& Method}", latex)
        self.assertIn(r"Caption 50\% \& x\_1", latex)
        self.assertNotIn(r"\input{secret}", latex)
        self.assertIn(r"\cite{key_1}", latex)
        self.assertIn(r"\ref{fig:fig-1}", latex)
        self.assertIn(r"\textbackslash{}input\{secret\}", latex)


if __name__ == "__main__":
    unittest.main()
