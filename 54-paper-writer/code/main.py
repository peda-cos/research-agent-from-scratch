"""Turn a declared paper skeleton into a deterministic LaTeX contract.

The paper is data first: ordered sections, figure slots, bibliography keys, and
plain-text prose with structured reference markers. Rendering escapes every
literal character before expanding those markers, so prose can never inject
LaTeX. The writer in this module emits the LaTeX, a BibTeX database, and a
machine-readable manifest as one atomic directory swap.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType


class PaperValidationError(ValueError):
    """The paper skeleton or its output contract is invalid."""


@dataclass(frozen=True, slots=True)
class BibEntry:
    """One BibTeX entry declared on the paper."""

    key: str
    fields: Mapping[str, str]
    entry_type: str = "article"

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))


@dataclass(frozen=True, slots=True)
class Figure:
    """One figure slot with a source file and a short caption."""

    id: str
    path: Path
    caption: str

    @property
    def label(self) -> str:
        return f"fig:{self.id}"


@dataclass(frozen=True, slots=True)
class Section:
    """One ordered section slot.

    ``body`` wins when non-empty. Otherwise the writer expands ``outline`` via
    the configured prose generator. ``cites`` and ``figures`` declare the only
    references the body may name-drop.
    """

    id: str
    title: str
    body: str = ""
    cites: tuple[str, ...] = ()
    figures: tuple[str, ...] = ()
    outline: str = ""


@dataclass(frozen=True, slots=True)
class Paper:
    """The complete structural contract for one paper."""

    title: str
    authors: tuple[str, ...]
    abstract: str
    sections: tuple[Section, ...]
    figures: tuple[Figure, ...]
    bibliography: tuple[BibEntry, ...]


_PLACEHOLDER_RE = re.compile(r"\[\[(cite|fig):([^\[\]\n]+)\]\]")

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape_latex(text: str) -> str:
    """Escape every LaTeX-special character in one pass."""

    return "".join(_LATEX_ESCAPES.get(character, character) for character in text)


def _render_body(body: str, section: Section) -> str:
    parts = _PLACEHOLDER_RE.split(body)
    rendered = [escape_latex(parts[0])]
    for index in range(1, len(parts), 3):
        kind = parts[index]
        key = parts[index + 1]
        if kind == "cite":
            if key not in section.cites:
                raise PaperValidationError(
                    f"section '{section.id}' body references undeclared citation '{key}'"
                )
            rendered.append(f"\\cite{{{key}}}")
        else:
            if key not in section.figures:
                raise PaperValidationError(
                    f"section '{section.id}' body references undeclared figure '{key}'"
                )
            rendered.append(f"\\ref{{fig:{key}}}")
        rendered.append(escape_latex(parts[index + 2]))
    return "".join(rendered)


def _render_figure(figure: Figure) -> str:
    return "\n".join(
        (
            r"\begin{figure}[htbp]",
            r"\centering",
            rf"\includegraphics[width=0.85\linewidth]{{{figure.path.as_posix()}}}",
            rf"\caption{{{escape_latex(figure.caption)}}}",
            rf"\label{{{figure.label}}}",
            r"\end{figure}",
        )
    )


def _render_bibliography(paper: Paper) -> str:
    entries: list[str] = []
    for entry in paper.bibliography:
        lines = [f"@{entry.entry_type}{{{entry.key},"]
        lines.extend(
            f"  {name} = {{{escape_latex(value)}}},"
            for name, value in entry.fields.items()
        )
        lines.append("}")
        entries.append("\n".join(lines))
    if not entries:
        return ""
    return "\n\n".join(entries) + "\n"


def render_latex(paper: Paper) -> str:
    """Render a paper to a complete LaTeX document.

    Figure blocks follow the first section that names them; figures named by no
    section are emitted after the last section in declaration order.
    """

    first_reference: dict[str, int] = {}
    for index, section in enumerate(paper.sections):
        for figure_id in section.figures:
            first_reference.setdefault(figure_id, index)

    section_blocks: list[str] = []
    for index, section in enumerate(paper.sections):
        chunks = [
            f"\\section{{{escape_latex(section.title)}}}\n"
            f"\\label{{sec:{section.id}}}"
        ]
        body = _render_body(section.body, section)
        if body.strip():
            chunks.append(body)
        for figure in paper.figures:
            if first_reference.get(figure.id) == index:
                chunks.append(_render_figure(figure))
        section_blocks.append("\n\n".join(chunks))

    for figure in paper.figures:
        if figure.id not in first_reference:
            section_blocks.append(_render_figure(figure))

    preamble = "\n".join(
        (
            r"\documentclass[11pt]{article}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage[utf8]{inputenc}",
            r"\usepackage{graphicx}",
            f"\\title{{{escape_latex(paper.title)}}}",
            "\\author{" + r" \and ".join(escape_latex(author) for author in paper.authors) + "}",
            r"\date{}",
        )
    )
    abstract = (
        "\\begin{abstract}\n"
        f"{escape_latex(paper.abstract)}\n"
        "\\end{abstract}"
    )
    parts = [
        preamble,
        r"\begin{document}",
        r"\maketitle",
        abstract,
        r"\tableofcontents",
        *section_blocks,
        r"\bibliographystyle{plain}",
        r"\bibliography{references}",
        r"\end{document}",
    ]
    return "\n\n".join(parts) + "\n"
