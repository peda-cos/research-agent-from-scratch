"""Contract tests for the Paper Writer."""

from __future__ import annotations

import base64
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from code.main import (
    BibEntry,
    Figure,
    MockProseGenerator,
    Paper,
    PaperValidationError,
    PaperWriter,
    Section,
    read_experiment_manifest,
    render_latex,
    validate_paper,
)

_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgwJ/lK3Q6wAAAABJRU5ErkJggg=="
)


def _write_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_PNG_1X1)


def _write_manifest(path: Path, name: str, artifacts: list[dict[str, str]]) -> None:
    path.write_text(
        json.dumps({"name": name, "artifacts": artifacts}),
        encoding="utf-8",
    )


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


class ValidationTests(unittest.TestCase):
    def test_missing_citation_gate(self) -> None:
        paper = _paper(
            sections=(
                Section("introduction", "Introduction", cites=("ghost2020",)),
            )
        )

        with self.assertRaisesRegex(
            PaperValidationError,
            r"section 'introduction' cites undeclared key 'ghost2020'",
        ):
            validate_paper(paper)
        with self.assertRaisesRegex(
            PaperValidationError,
            r"section 'introduction' cites undeclared key 'ghost2020'",
        ):
            render_latex(paper)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "out"
            with self.assertRaisesRegex(
                PaperValidationError,
                r"section 'introduction' cites undeclared key 'ghost2020'",
            ):
                PaperWriter().write(paper, output)
            self.assertFalse(output.exists())

    def test_duplicate_figure_id_gate(self) -> None:
        paper = _paper(
            figures=(
                Figure("duplicate", Path("figures/a.png"), "First."),
                Figure("duplicate", Path("figures/b.png"), "Second."),
            )
        )

        with self.assertRaisesRegex(
            PaperValidationError, r"duplicate figure id: 'duplicate'"
        ):
            validate_paper(paper)

    def test_duplicate_section_and_bibliography_keys(self) -> None:
        with self.subTest("section"):
            paper = _paper(
                sections=(Section("intro", "First"), Section("intro", "Second"))
            )
            with self.assertRaisesRegex(
                PaperValidationError, r"duplicate section id: 'intro'"
            ):
                validate_paper(paper)

        with self.subTest("bibliography"):
            paper = _paper(
                bibliography=(
                    BibEntry("key", {"title": "First", "year": "2026"}),
                    BibEntry("key", {"title": "Second", "year": "2026"}),
                )
            )
            with self.assertRaisesRegex(
                PaperValidationError, r"duplicate bibliography key: 'key'"
            ):
                validate_paper(paper)

    def test_empty_title_abstract_and_caption_gates(self) -> None:
        cases = (
            ("title", _paper(title="   "), r"title must be non-empty"),
            ("abstract", _paper(abstract="\n\t"), r"abstract must be non-empty"),
            (
                "caption",
                _paper(
                    figures=(Figure("empty", Path("figures/empty.png"), "  "),)
                ),
                r"figure 'empty' caption must be non-empty",
            ),
        )
        for label, paper, message in cases:
            with self.subTest(label):
                with self.assertRaisesRegex(PaperValidationError, message):
                    validate_paper(paper)

    def test_undeclared_placeholder_is_a_render_error(self) -> None:
        citation_paper = _paper(
            sections=(
                Section(
                    "intro",
                    "Introduction",
                    body="See [[cite:ghost]].",
                ),
            )
        )
        with self.assertRaisesRegex(
            PaperValidationError,
            r"section 'intro' body references undeclared citation 'ghost'",
        ):
            render_latex(citation_paper)

        figure_paper = _paper(
            sections=(
                Section(
                    "intro",
                    "Introduction",
                    body="See [[fig:ghost]].",
                ),
            )
        )
        with self.assertRaisesRegex(
            PaperValidationError,
            r"section 'intro' body references undeclared figure 'ghost'",
        ):
            render_latex(figure_paper)

    def test_additional_structural_rejections_are_precise(self) -> None:
        cases = (
            (
                "section id",
                _paper(sections=(Section("bad id", "Title"),)),
                r"invalid section id: 'bad id'",
            ),
            (
                "section title",
                _paper(sections=(Section("intro", "  "),)),
                r"section 'intro' title must be non-empty",
            ),
            (
                "figure suffix",
                _paper(
                    figures=(Figure("plot", Path("figures/plot.svg"), "Plot."),)
                ),
                r"figure 'plot' path has unsupported suffix: '.svg'",
            ),
            (
                "figure reference",
                _paper(
                    sections=(
                        Section("intro", "Introduction", figures=("missing",)),
                    )
                ),
                r"section 'intro' references undeclared figure 'missing'",
            ),
            (
                "bibliography key",
                _paper(bibliography=(BibEntry("bad key", {"title": "T"}),)),
                r"invalid bibliography key: 'bad key'",
            ),
            (
                "entry type",
                _paper(
                    bibliography=(
                        BibEntry("key", {"title": "T"}, entry_type="not a type"),
                    )
                ),
                r"invalid bibliography entry type: 'not a type'",
            ),
            (
                "field name",
                _paper(bibliography=(BibEntry("key", {"bad field": "T"}),)),
                r"invalid bibliography field name: 'bad field' on 'key'",
            ),
        )
        for label, paper, message in cases:
            with self.subTest(label):
                with self.assertRaisesRegex(PaperValidationError, message):
                    validate_paper(paper)


class ManifestTests(unittest.TestCase):
    def test_read_experiment_manifest_injects_figures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_png(root / "figures" / "a.png")
            _write_png(root / "figures" / "b.png")
            _write_png(root / "figures" / "c.png")

            first = root / "first.json"
            _write_manifest(
                first,
                "Sparsity Sweep",
                [
                    {"path": "figures/a.png", "caption": "  First caption.  "},
                    {"path": "figures/b.png", "caption": "Second caption."},
                ],
            )
            second = root / "second.json"
            _write_manifest(
                second,
                "Ablation",
                [{"path": "figures/c.png", "caption": "Third caption."}],
            )

            single = read_experiment_manifest(first)
            self.assertEqual(
                [figure.id for figure in single],
                ["sparsity-sweep-1", "sparsity-sweep-2"],
            )
            self.assertEqual(single[0].caption, "First caption.")
            self.assertEqual(single[0].path, (root / "figures" / "a.png").resolve())
            self.assertEqual(single[0].label, "fig:sparsity-sweep-1")

            combined = read_experiment_manifest([first, second])
            self.assertEqual(
                [figure.id for figure in combined],
                ["sparsity-sweep-1", "sparsity-sweep-2", "ablation-3"],
            )
            self.assertEqual(combined[2].caption, "Third caption.")
            self.assertEqual(combined[2].path, (root / "figures" / "c.png").resolve())

    def test_read_experiment_manifest_rejects_bad_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_png(root / "ok.png")

            with self.subTest("missing artifact"):
                manifest = root / "missing.json"
                _write_manifest(
                    manifest,
                    "Missing",
                    [{"path": "absent.png", "caption": "Absent."}],
                )
                with self.assertRaisesRegex(
                    PaperValidationError,
                    r"artifact 1 file not found",
                ):
                    read_experiment_manifest(manifest)

            with self.subTest("malformed JSON"):
                malformed = root / "malformed.json"
                malformed.write_text("{", encoding="utf-8")
                with self.assertRaisesRegex(
                    PaperValidationError,
                    r"invalid JSON in experiment manifest",
                ):
                    read_experiment_manifest(malformed)

            with self.subTest("unsupported suffix"):
                svg = root / "plot.svg"
                svg.write_text("<svg/>", encoding="utf-8")
                manifest = root / "svg.json"
                _write_manifest(
                    manifest,
                    "Vector",
                    [{"path": "plot.svg", "caption": "Vector."}],
                )
                with self.assertRaisesRegex(
                    PaperValidationError,
                    r"unsupported figure suffix: '.svg'",
                ):
                    read_experiment_manifest(manifest)

            with self.subTest("non-object root"):
                array = root / "array.json"
                array.write_text("[]", encoding="utf-8")
                with self.assertRaisesRegex(
                    PaperValidationError,
                    r"must be a JSON object",
                ):
                    read_experiment_manifest(array)

            with self.subTest("empty name"):
                manifest = root / "empty-name.json"
                _write_manifest(
                    manifest,
                    "   ",
                    [{"path": "ok.png", "caption": "Ok."}],
                )
                with self.assertRaisesRegex(
                    PaperValidationError,
                    r"non-empty 'name' string",
                ):
                    read_experiment_manifest(manifest)


class ProseTests(unittest.TestCase):
    def test_mock_generator_is_deterministic_and_exact(self) -> None:
        generator = MockProseGenerator()
        section = Section(
            "intro",
            "Introduction",
            cites=("a", "b"),
            figures=("f1",),
            outline="  Outline sentence.  ",
        )

        body = generator.generate(section)
        self.assertEqual(
            body.split("\n\n"),
            [
                "Introduction is generated from its outline. Outline sentence.",
                "The argument cites [[cite:a]] [[cite:b]] and shows [[fig:f1]].",
            ],
        )
        self.assertEqual(body, generator.generate(section))
        self.assertEqual(body.count("[[cite:a]]"), 1)
        self.assertEqual(body.count("[[cite:b]]"), 1)
        self.assertEqual(body.count("[[fig:f1]]"), 1)
        self.assertEqual(body.count("[[cite:"), 2)
        self.assertEqual(body.count("[[fig:"), 1)

        cases = (
            (
                Section("cites", "Cites", cites=("a",), outline="S."),
                "The argument cites [[cite:a]].",
            ),
            (
                Section("figures", "Figures", figures=("f1",), outline="S."),
                "The argument shows [[fig:f1]].",
            ),
            (
                Section("plain", "Plain", outline="S."),
                "No citation or figure slot is declared for this section.",
            ),
        )
        for case, expected_second in cases:
            with self.subTest(case.id):
                paragraphs = generator.generate(case).split("\n\n")
                self.assertEqual(len(paragraphs), 2)
                self.assertEqual(paragraphs[1], expected_second)

        fallback = generator.generate(Section("empty", "Empty Section"))
        self.assertIn(
            "This section records the current state of empty section.",
            fallback,
        )


class WriterTests(unittest.TestCase):
    def test_manifest_content_and_copied_figures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_png(root / "src" / "a.png")
            _write_png(root / "src" / "b.png")
            paper = _paper(
                sections=(
                    Section(
                        "introduction",
                        "Introduction",
                        cites=("alpha", "beta"),
                        figures=("fig-a",),
                        outline="Intro outline.",
                    ),
                    Section(
                        "results",
                        "Results",
                        cites=("alpha",),
                        figures=("fig-a", "fig-b"),
                        outline="Results outline.",
                    ),
                ),
                figures=(
                    Figure("fig-a", root / "src" / "a.png", "A figure."),
                    Figure("fig-b", root / "src" / "b.png", "B figure."),
                ),
                bibliography=(
                    BibEntry("alpha", {"title": "Alpha", "year": "2026"}),
                    BibEntry("beta", {"title": "Beta", "year": "2026"}),
                    BibEntry("unused", {"title": "Unused", "year": "2026"}),
                ),
            )
            output = root / "out"

            result = PaperWriter().write(paper, output)

            self.assertEqual(result, output)
            self.assertEqual(
                {entry.name for entry in output.iterdir()},
                {"paper.tex", "references.bib", "manifest.json", "figures"},
            )
            manifest: dict[str, Any] = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["artifacts"], ["paper.tex", "references.bib", "manifest.json"])
            self.assertEqual(manifest["citations"], ["alpha", "beta"])
            self.assertEqual(
                [section["id"] for section in manifest["sections"]],
                ["introduction", "results"],
            )
            self.assertEqual(
                manifest["figures"][0]["path"], "figures/01-fig-a.png"
            )
            self.assertEqual(
                manifest["figures"][1]["path"], "figures/02-fig-b.png"
            )
            self.assertEqual(
                manifest["figures"][0]["referenced_by"],
                ["introduction", "results"],
            )
            self.assertEqual(
                manifest["figures"][1]["referenced_by"], ["results"]
            )
            self.assertEqual(
                (output / "figures" / "01-fig-a.png").read_bytes(), _PNG_1X1
            )
            self.assertEqual(
                (output / "figures" / "02-fig-b.png").read_bytes(), _PNG_1X1
            )

            tex = (output / "paper.tex").read_text(encoding="utf-8")
            self.assertIn(
                r"\includegraphics[width=0.85\linewidth]"
                r"{figures/01-fig-a.png}",
                tex,
            )
            self.assertIn("Intro outline.", tex)
            self.assertNotIn("[[cite:", tex)
            self.assertNotIn("[[fig:", tex)

            first_tex = (output / "paper.tex").read_bytes()
            PaperWriter().write(paper, output)
            self.assertEqual((output / "paper.tex").read_bytes(), first_tex)

    def test_bibliography_contains_exactly_declared_entries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paper = _paper(
                bibliography=(
                    BibEntry(
                        "alpha",
                        {"title": "Alpha", "year": "2026"},
                    ),
                    BibEntry(
                        "unused",
                        {"title": "Unused", "year": "2026"},
                    ),
                )
            )
            output = root / "out"

            PaperWriter().write(paper, output)

            self.assertEqual(
                {entry.name for entry in output.iterdir()},
                {"paper.tex", "references.bib", "manifest.json"},
            )
            bibliography = (output / "references.bib").read_text(
                encoding="utf-8"
            )
            keys = re.findall(
                r"^@\w+\{([^,]+),$",
                bibliography,
                flags=re.MULTILINE,
            )
            self.assertEqual(keys, ["alpha", "unused"])
            manifest: dict[str, Any] = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["citations"], [])
            self.assertEqual(manifest["figures"], [])

    def test_writer_refuses_unrelated_output_and_missing_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            valid = _paper()

            with self.subTest("unrelated output entry"):
                output = root / "occupied"
                output.mkdir()
                (output / "notes.txt").write_text("keep", encoding="utf-8")
                with self.assertRaisesRegex(
                    PaperValidationError,
                    r"unexpected entry 'notes.txt'",
                ):
                    PaperWriter().write(valid, output)
                self.assertEqual(
                    (output / "notes.txt").read_text(encoding="utf-8"),
                    "keep",
                )
                self.assertFalse((output / "paper.tex").exists())

            with self.subTest("missing figure source"):
                output = root / "missing-figure"
                paper = _paper(
                    figures=(
                        Figure(
                            "gone",
                            root / "gone.png",
                            "Missing figure.",
                        ),
                    )
                )
                with self.assertRaisesRegex(
                    PaperValidationError,
                    r"figure 'gone' file not found",
                ):
                    PaperWriter().write(paper, output)
                self.assertFalse(output.exists())

            with self.subTest("failed gate"):
                output = root / "failed-gate"
                paper = _paper(
                    sections=(
                        Section(
                            "introduction",
                            "Introduction",
                            cites=("ghost",),
                        ),
                    )
                )
                with self.assertRaisesRegex(
                    PaperValidationError,
                    r"cites undeclared key 'ghost'",
                ):
                    PaperWriter().write(paper, output)
                self.assertFalse(output.exists())

    def test_write_rolls_back_when_atomic_swap_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "out"
            first = _paper(title="First Paper")
            PaperWriter().write(first, output)
            first_tex = (output / "paper.tex").read_text(encoding="utf-8")

            real_replace = os.replace
            calls = 0

            def flaky_replace(
                source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
                destination: str | bytes | os.PathLike[str] | os.PathLike[bytes],
            ) -> None:
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("injected swap failure")
                real_replace(source, destination)

            second = _paper(title="Second Paper")
            with mock.patch(
                "code.main.os.replace",
                side_effect=flaky_replace,
            ):
                with self.assertRaisesRegex(OSError, "injected swap failure"):
                    PaperWriter().write(second, output)

            self.assertEqual(
                (output / "paper.tex").read_text(encoding="utf-8"),
                first_tex,
            )
            self.assertIn(r"\title{First Paper}", first_tex)
            self.assertEqual(
                [
                    entry.name
                    for entry in root.iterdir()
                    if entry.name.startswith(".out.")
                ],
                [],
            )

    def test_custom_generator_fills_only_empty_bodies(self) -> None:
        class CustomGenerator:
            def generate(self, section: Section) -> str:
                return f"Custom prose for {section.id}."

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paper = _paper(
                sections=(
                    Section("authored", "Authored", body="Authored prose."),
                    Section("generated", "Generated"),
                )
            )
            output = root / "out"

            PaperWriter(CustomGenerator()).write(paper, output)

            tex = (output / "paper.tex").read_text(encoding="utf-8")
            self.assertIn("Authored prose.", tex)
            self.assertIn("Custom prose for generated.", tex)
            self.assertNotIn("is generated from its outline", tex)
            self.assertEqual(
                {entry.name for entry in output.iterdir()},
                {"paper.tex", "references.bib", "manifest.json"},
            )


class HardeningTests(unittest.TestCase):
    def test_bibtex_escaping_and_case_insensitive_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paper = _paper(
                sections=(Section("intro", "Introduction", body="Text."),),
                bibliography=(
                    BibEntry("Key", {"title": "Set {A, B", "note": "A } tail"}),
                ),
            )
            PaperWriter().write(paper, root / "out")
            bib = (root / "out" / "references.bib").read_text(encoding="utf-8")
            self.assertNotIn(r"\{", bib)
            self.assertNotIn(r"\}", bib)
            self.assertEqual(bib.count("{"), bib.count("}"))
            self.assertIn(r"\textbraceleft{}", bib)
            self.assertIn(r"\textbraceright{}", bib)

        duplicates = _paper(
            bibliography=(BibEntry("Key", {}), BibEntry("key", {}))
        )
        with self.assertRaisesRegex(PaperValidationError, "duplicate bibliography key"):
            validate_paper(duplicates)
        duplicate_field = _paper(
            bibliography=(BibEntry("key", {"title": "A", "Title": "B"}),)
        )
        with self.assertRaisesRegex(PaperValidationError, "duplicate bibliography field"):
            validate_paper(duplicate_field)
        reserved = _paper(bibliography=(BibEntry("key", {}, entry_type="Comment"),))
        with self.assertRaisesRegex(PaperValidationError, "reserved bibliography"):
            validate_paper(reserved)

    def test_unrelated_file_created_during_generation_is_not_clobbered(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "out"
            output.mkdir()

            class IntrudingGenerator:
                def generate(self, section: Section) -> str:
                    (output / "notes.txt").write_text("keep", encoding="utf-8")
                    return "Generated."

            paper = _paper(
                sections=(Section("intro", "Introduction", outline="Intro."),)
            )
            with self.assertRaisesRegex(PaperValidationError, "unexpected entry"):
                PaperWriter(IntrudingGenerator()).write(paper, output)
            self.assertEqual((output / "notes.txt").read_text(encoding="utf-8"), "keep")
            self.assertFalse((output / "paper.tex").exists())
            self.assertEqual(
                [entry for entry in root.iterdir() if entry.name.startswith(".out.")],
                [],
            )

    def test_first_rename_failure_leaves_no_backup_or_changed_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "out"
            PaperWriter().write(_paper(title="First"), output)
            first_tex = (output / "paper.tex").read_text(encoding="utf-8")
            real_replace = os.replace
            calls = 0

            def failing_replace(
                source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
                destination: str | bytes | os.PathLike[str] | os.PathLike[bytes],
            ) -> None:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise OSError("first rename failed")
                real_replace(source, destination)

            with mock.patch("code.main.os.replace", side_effect=failing_replace):
                with self.assertRaisesRegex(OSError, "first rename failed"):
                    PaperWriter().write(_paper(title="Second"), output)
            self.assertEqual(
                (output / "paper.tex").read_text(encoding="utf-8"), first_tex
            )
            self.assertEqual(
                [entry for entry in root.iterdir() if entry.name.startswith(".out.")],
                [],
            )

    def test_interrupt_in_swap_restores_previous_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "out"
            PaperWriter().write(_paper(title="First"), output)
            first_tex = (output / "paper.tex").read_text(encoding="utf-8")
            real_replace = os.replace
            calls = 0

            def interrupting_replace(
                source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
                destination: str | bytes | os.PathLike[str] | os.PathLike[bytes],
            ) -> None:
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise KeyboardInterrupt
                real_replace(source, destination)

            with mock.patch("code.main.os.replace", side_effect=interrupting_replace):
                with self.assertRaises(KeyboardInterrupt):
                    PaperWriter().write(_paper(title="Second"), output)
            self.assertEqual(
                (output / "paper.tex").read_text(encoding="utf-8"), first_tex
            )
            self.assertEqual(
                [entry for entry in root.iterdir() if entry.name.startswith(".out.")],
                [],
            )

    def test_invalid_paper_is_rejected_before_generator_runs(self) -> None:
        class RecordingGenerator:
            def __init__(self) -> None:
                self.calls = 0

            def generate(self, section: Section) -> str:
                self.calls += 1
                raise AssertionError("generator must not run for invalid paper")

        generator = RecordingGenerator()
        paper = _paper(
            sections=(
                Section("intro", "Introduction", cites=("missing",)),
            )
        )
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "out"
            with self.assertRaises(PaperValidationError):
                PaperWriter(generator).write(paper, output)
            self.assertFalse(output.exists())
        self.assertEqual(generator.calls, 0)

    def test_falsy_custom_generator_is_retained(self) -> None:
        class FalsyGenerator:
            def __bool__(self) -> bool:
                return False

            def generate(self, section: Section) -> str:
                return "Custom falsy prose."

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "out"
            paper = _paper(
                sections=(Section("intro", "Introduction", outline="Intro."),)
            )
            PaperWriter(FalsyGenerator()).write(paper, output)
            tex = (output / "paper.tex").read_text(encoding="utf-8")
        self.assertIn("Custom falsy prose.", tex)

    def test_invalid_paths_and_empty_manifest_raise_validation_error(self) -> None:
        with self.assertRaises(PaperValidationError):
            read_experiment_manifest([])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(PaperValidationError):
                PaperWriter().write(_paper(), root / "..")

            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "name": "x",
                        "artifacts": [
                            {"path": "bad\u0000.png", "caption": "bad"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(PaperValidationError):
                read_experiment_manifest(manifest)

            loop = root / "loop.png"
            loop.symlink_to(loop)
            loop_manifest = root / "loop.json"
            _write_manifest(
                loop_manifest,
                "loop",
                [{"path": "loop.png", "caption": "loop"}],
            )
            with self.assertRaises(PaperValidationError):
                read_experiment_manifest(loop_manifest)

        unsafe = _paper(
            figures=(Figure("f", Path("plots/fig_100%.png"), "Caption"),),
            sections=(
                Section("intro", "Introduction", body="Body.", figures=("f",)),
            ),
        )
        with self.assertRaisesRegex(PaperValidationError, "not safe for LaTeX"):
            render_latex(unsafe)


if __name__ == "__main__":
    unittest.main()
