"""Turn a declared paper skeleton into a deterministic LaTeX contract.

The paper is data first: ordered sections, figure slots, bibliography keys, and
plain-text prose with structured reference markers. Rendering escapes every
literal character before expanding those markers, so prose can never inject
LaTeX. The writer in this module emits the LaTeX, a BibTeX database, and a
machine-readable manifest as one atomic directory swap.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, TypedDict, cast

logger = logging.getLogger(__name__)

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    _fcntl = cast(Any, None)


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


class ProseGenerator(Protocol):
    """Callable prose source that fills one section slot at a time."""

    def generate(self, section: Section) -> str: ...


class MockProseGenerator:
    """Deterministic two-paragraph prose for tests and the demo."""

    def generate(self, section: Section) -> str:
        summary = section.outline.strip()
        if not summary:
            summary = (
                "This section records the current state of "
                f"{section.title.lower()}."
            )
        first = f"{section.title} is generated from its outline. {summary}"

        cite_markers = " ".join(
            f"[[cite:{key}]]" for key in section.cites
        )
        figure_markers = " ".join(
            f"[[fig:{figure_id}]]" for figure_id in section.figures
        )
        if cite_markers and figure_markers:
            second = (
                f"The argument cites {cite_markers} and shows {figure_markers}."
            )
        elif cite_markers:
            second = f"The argument cites {cite_markers}."
        elif figure_markers:
            second = f"The argument shows {figure_markers}."
        else:
            second = "No citation or figure slot is declared for this section."
        return f"{first}\n\n{second}"


_PLACEHOLDER_RE = re.compile(r"\[\[(cite|fig):([^\[\]\n]+)\]\]")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]*$")
_BIB_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
_ENTRY_TYPE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
_FIELD_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
_SUPPORTED_FIGURE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".pdf"})
_OUTPUT_ENTRIES = frozenset(
    {"manifest.json", "paper.tex", "references.bib", "figures"}
)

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
_BIBTEX_ESCAPES = {
    **_LATEX_ESCAPES,
    "{": r"\textbraceleft{}",
    "}": r"\textbraceright{}",
}
_LATEX_TRANSLATION = str.maketrans(_LATEX_ESCAPES)
_BIBTEX_TRANSLATION = str.maketrans(_BIBTEX_ESCAPES)


def escape_latex(text: str) -> str:
    """Escape every LaTeX-special character in one pass."""

    return text.translate(_LATEX_TRANSLATION)


def _escape_bibtex(text: str) -> str:
    return text.translate(_BIBTEX_TRANSLATION)


def _validate_identifier(identifier: str, seen: set[str], kind: str) -> None:
    if identifier in seen:
        raise PaperValidationError(f"duplicate {kind} id: '{identifier}'")
    seen.add(identifier)
    if not _ID_RE.fullmatch(identifier):
        raise PaperValidationError(f"invalid {kind} id: '{identifier}'")


def _require_supported_figure_suffix(suffix: str, message: str) -> None:
    if suffix.lower() not in _SUPPORTED_FIGURE_SUFFIXES:
        raise PaperValidationError(message)


def _validate_front_matter(paper: Paper) -> None:
    if not paper.title.strip():
        raise PaperValidationError("title must be non-empty")
    if not paper.abstract.strip():
        raise PaperValidationError("abstract must be non-empty")


def _validate_sections(paper: Paper) -> set[str]:
    seen_sections: set[str] = set()
    for section in paper.sections:
        _validate_identifier(section.id, seen_sections, "section")
        if not section.title.strip():
            raise PaperValidationError(
                f"section '{section.id}' title must be non-empty"
            )
    return seen_sections


def _validate_figures(paper: Paper) -> set[str]:
    seen_figures: set[str] = set()
    for figure in paper.figures:
        _validate_identifier(figure.id, seen_figures, "figure")
        if not figure.caption.strip():
            raise PaperValidationError(
                f"figure '{figure.id}' caption must be non-empty"
            )
        suffix = figure.path.suffix
        _require_supported_figure_suffix(
            suffix,
            f"figure '{figure.id}' path has unsupported suffix: '{suffix}'",
        )
    return seen_figures


def _validate_bibliography_entry(entry: BibEntry, seen_keys: set[str]) -> None:
    if not isinstance(entry.key, str):
        raise PaperValidationError("bibliography key must be a string")
    normalized_key = entry.key.casefold()
    if normalized_key in seen_keys:
        raise PaperValidationError(
            f"duplicate bibliography key: '{entry.key}'"
        )
    seen_keys.add(normalized_key)
    if not _BIB_KEY_RE.fullmatch(entry.key):
        raise PaperValidationError(
            f"invalid bibliography key: '{entry.key}'"
        )
    if not isinstance(entry.entry_type, str) or not _ENTRY_TYPE_RE.fullmatch(
        entry.entry_type
    ):
        raise PaperValidationError(
            f"invalid bibliography entry type: '{entry.entry_type}'"
        )
    if entry.entry_type.casefold() in {"comment", "preamble", "string"}:
        raise PaperValidationError(
            f"reserved bibliography entry type: '{entry.entry_type}'"
        )
    seen_fields: set[str] = set()
    for name, value in entry.fields.items():
        if not isinstance(name, str):
            raise PaperValidationError(
                f"bibliography field name on '{entry.key}' must be a string"
            )
        normalized_field = name.casefold()
        if normalized_field in seen_fields:
            raise PaperValidationError(
                f"duplicate bibliography field '{name}' on '{entry.key}'"
            )
        seen_fields.add(normalized_field)
        if not _FIELD_NAME_RE.fullmatch(name):
            raise PaperValidationError(
                f"invalid bibliography field name: '{name}' on '{entry.key}'"
            )
        if not isinstance(value, str):
            raise PaperValidationError(
                f"bibliography field '{name}' on '{entry.key}' must be a string"
            )


def _validate_bibliography(paper: Paper) -> set[str]:
    seen_keys: set[str] = set()
    for entry in paper.bibliography:
        _validate_bibliography_entry(entry, seen_keys)
    return seen_keys


def _validate_section_references(
    paper: Paper,
    figure_ids: set[str],
    cited_keys: set[str],
) -> tuple[str, ...]:
    rendered: list[str] = []
    for section in paper.sections:
        for key in section.cites:
            if key.casefold() not in cited_keys:
                raise PaperValidationError(
                    f"section '{section.id}' cites undeclared key '{key}'"
                )
        for figure_id in section.figures:
            if figure_id not in figure_ids:
                raise PaperValidationError(
                    f"section '{section.id}' references undeclared figure "
                    f"'{figure_id}'"
                )
        rendered.append(_render_body(section.body, section))
    return tuple(rendered)


def _validate_paper_and_render_bodies(paper: Paper) -> tuple[str, ...]:
    _validate_front_matter(paper)
    _validate_sections(paper)
    figure_ids = _validate_figures(paper)
    cited_keys = _validate_bibliography(paper)
    return _validate_section_references(paper, figure_ids, cited_keys)


def validate_paper(paper: Paper) -> None:
    """Check every structural contract before any file is written."""

    _validate_paper_and_render_bodies(paper)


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
    path = figure.path.as_posix()
    if (
        not re.fullmatch(r"[A-Za-z0-9._/-]+", path)
        or any(part == ".." for part in figure.path.parts)
    ):
        raise PaperValidationError(
            f"figure '{figure.id}' path is not safe for LaTeX: '{path}'"
        )
    return "\n".join(
        (
            r"\begin{figure}[htbp]",
            r"\centering",
            rf"\includegraphics[width=0.85\linewidth]{{{path}}}",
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
            f"  {name} = {{{_escape_bibtex(value)}}},"
            for name, value in entry.fields.items()
        )
        lines.append("}")
        entries.append("\n".join(lines))
    if not entries:
        return ""
    return "\n\n".join(entries) + "\n"


def _slug(text: str, fallback: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or fallback


def _require_json_object(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise PaperValidationError(f"{context} must be a JSON object")
    return cast(Mapping[str, object], value)


def _read_manifest_object(manifest_path: Path) -> Mapping[str, object]:
    try:
        text = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise PaperValidationError(
            f"cannot read experiment manifest '{manifest_path}': {exc}"
        ) from exc
    try:
        raw: object = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise PaperValidationError(
            f"invalid JSON in experiment manifest '{manifest_path}': {exc}"
        ) from exc
    return _require_json_object(raw, f"experiment manifest '{manifest_path}'")


def _figures_from_manifest(
    manifest_path: Path,
    root: Mapping[str, object],
    counter: int,
) -> tuple[list[Figure], int]:
    figures: list[Figure] = []
    name = root.get("name")
    if not isinstance(name, str) or not name.strip():
        raise PaperValidationError(
            f"experiment manifest '{manifest_path}' must contain a "
            "non-empty 'name' string"
        )
    experiment_slug = _slug(name, "experiment")
    artifacts = root.get("artifacts")
    if not isinstance(artifacts, list):
        raise PaperValidationError(
            f"experiment manifest '{manifest_path}' must contain an "
            "'artifacts' list"
        )

    for index, item in enumerate(artifacts, start=1):
        artifact = _require_json_object(
            item,
            f"experiment manifest '{manifest_path}' artifact {index}",
        )
        artifact_path = artifact.get("path")
        if not isinstance(artifact_path, str) or not artifact_path.strip():
            raise PaperValidationError(
                f"experiment manifest '{manifest_path}' artifact {index} "
                "must contain a non-empty 'path' string"
            )
        caption = artifact.get("caption")
        if not isinstance(caption, str) or not caption.strip():
            raise PaperValidationError(
                f"experiment manifest '{manifest_path}' artifact {index} "
                "must contain a non-empty 'caption' string"
            )

        source = Path(artifact_path)
        if not source.is_absolute():
            source = manifest_path.parent / source
        try:
            source = source.resolve(strict=True)
        except FileNotFoundError as exc:
            raise PaperValidationError(
                f"experiment manifest '{manifest_path}' artifact {index} "
                f"file not found: {source}"
            ) from exc
        except (OSError, RuntimeError, ValueError) as exc:
            raise PaperValidationError(
                f"experiment manifest '{manifest_path}' artifact {index} "
                f"invalid path: {source}"
            ) from exc
        try:
            is_file = source.is_file()
        except (OSError, ValueError) as exc:
            raise PaperValidationError(
                f"experiment manifest '{manifest_path}' artifact {index} "
                f"invalid path: {source}"
            ) from exc
        if not is_file:
            raise PaperValidationError(
                f"experiment manifest '{manifest_path}' artifact {index} "
                f"file not found: {source}"
            )
        _require_supported_figure_suffix(
            source.suffix,
            f"experiment manifest '{manifest_path}' artifact {index} "
            f"has unsupported figure suffix: '{source.suffix}'",
        )

        counter += 1
        figures.append(
            Figure(
                id=f"{experiment_slug}-{counter}",
                path=source,
                caption=caption.strip(),
            )
        )
    return figures, counter


def read_experiment_manifest(
    paths: Sequence[str | Path] | str | Path,
) -> list[Figure]:
    """Convert one or more experiment manifests into figure records.

    Relative artifact paths resolve against their manifest's directory. Ids use
    one counter across all supplied manifests so they stay unique and stable.
    """

    if isinstance(paths, (str, Path)):
        manifest_paths = [Path(paths)]
    else:
        manifest_paths = [Path(path) for path in paths]
    if not manifest_paths:
        raise PaperValidationError("at least one experiment manifest is required")

    figures: list[Figure] = []
    counter = 0
    for manifest_path in manifest_paths:
        root = _read_manifest_object(manifest_path)
        manifest_figures, counter = _figures_from_manifest(
            manifest_path, root, counter
        )
        figures.extend(manifest_figures)
    return figures


def render_latex(paper: Paper) -> str:
    """Render a paper to a complete LaTeX document.

    Figure blocks follow the first section that names them; figures named by no
    section are emitted after the last section in declaration order.
    """

    rendered_bodies = _validate_paper_and_render_bodies(paper)
    return _render_latex_validated(paper, rendered_bodies)


def _render_latex_validated(
    paper: Paper, rendered_bodies: tuple[str, ...]
) -> str:
    first_reference: dict[str, int] = {}
    for index, section in enumerate(paper.sections):
        for figure_id in section.figures:
            first_reference.setdefault(figure_id, index)

    figures_by_index: dict[int, list[Figure]] = {}
    unreferenced: list[Figure] = []
    for figure in paper.figures:
        reference_index = first_reference.get(figure.id)
        if reference_index is None:
            unreferenced.append(figure)
        else:
            figures_by_index.setdefault(reference_index, []).append(figure)

    section_blocks: list[str] = []
    for index, (section, body) in enumerate(
        zip(paper.sections, rendered_bodies)
    ):
        chunks = [
            f"\\section{{{escape_latex(section.title)}}}\n"
            f"\\label{{sec:{section.id}}}"
        ]
        if body.strip():
            chunks.append(body)
        section_figures = figures_by_index.get(index)
        if section_figures is not None:
            for figure in section_figures:
                chunks.append(_render_figure(figure))
        section_blocks.append("\n\n".join(chunks))

    for figure in unreferenced:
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


_OUTPUT_LOCKS_GUARD = threading.Lock()
_OUTPUT_LOCKS: dict[Path, threading.Lock] = {}


def _output_thread_lock(output: Path) -> threading.Lock:
    key = output.parent.resolve()
    with _OUTPUT_LOCKS_GUARD:
        return _OUTPUT_LOCKS.setdefault(key, threading.Lock())


@contextmanager
def _commit_lock(output: Path) -> Iterator[None]:
    with _output_thread_lock(output):
        if _fcntl is None:
            yield
            return
        fd = os.open(output.parent.resolve(), os.O_RDONLY)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
            yield
        finally:
            _fcntl.flock(fd, _fcntl.LOCK_UN)
            os.close(fd)


def _check_output_dir(output: Path) -> None:
    if output.name in {"", ".", ".."}:
        raise PaperValidationError(f"invalid output path: {output}")
    if output.is_symlink():
        raise PaperValidationError(f"output path is a symlink: {output}")
    if output.exists() and not output.is_dir():
        raise PaperValidationError(
            f"output path exists and is not a directory: {output}"
        )
    if output.is_dir():
        for entry in sorted(output.iterdir(), key=lambda path: path.name):
            if entry.name not in _OUTPUT_ENTRIES:
                raise PaperValidationError(
                    f"refusing to replace {output}: unexpected entry "
                    f"'{entry.name}'"
                )


class ManifestFigure(TypedDict):
    caption: str
    id: str
    label: str
    path: str
    referenced_by: list[str]


class ManifestSection(TypedDict):
    citations: list[str]
    figures: list[str]
    id: str
    title: str


class PaperManifest(TypedDict):
    artifacts: list[str]
    authors: list[str]
    citations: list[str]
    figures: list[ManifestFigure]
    sections: list[ManifestSection]
    title: str


def _cited_keys(paper: Paper) -> set[str]:
    return {key for section in paper.sections for key in section.cites}


def _build_manifest(paper: Paper) -> PaperManifest:
    citations = sorted(_cited_keys(paper))
    referenced_by: dict[str, list[str]] = {}
    for section in paper.sections:
        seen_figures: set[str] = set()
        for figure_id in section.figures:
            if figure_id in seen_figures:
                continue
            seen_figures.add(figure_id)
            referenced_by.setdefault(figure_id, []).append(section.id)
    figures: list[ManifestFigure] = []
    for figure in paper.figures:
        figures.append(
            ManifestFigure(
                caption=figure.caption,
                id=figure.id,
                label=figure.label,
                path=figure.path.as_posix(),
                referenced_by=referenced_by.get(figure.id, []),
            )
        )
    sections: list[ManifestSection] = [
        ManifestSection(
            citations=list(section.cites),
            figures=list(section.figures),
            id=section.id,
            title=section.title,
        )
        for section in paper.sections
    ]
    return PaperManifest(
        artifacts=["paper.tex", "references.bib", "manifest.json"],
        authors=list(paper.authors),
        citations=citations,
        figures=figures,
        sections=sections,
        title=paper.title,
    )


@dataclass(frozen=True, slots=True)
class _PreparedPaper:
    paper: Paper
    copies: tuple[tuple[Path, Path], ...]
    rendered_bodies: tuple[str, ...]


class PaperWriter:
    """Fill prose, validate, and emit one paper directory atomically."""

    def __init__(self, prose_generator: ProseGenerator | None = None) -> None:
        self._prose_generator = (
            prose_generator if prose_generator is not None else MockProseGenerator()
        )

    def write(self, paper: Paper, output_dir: str | Path) -> Path:
        output = Path(output_dir)
        _check_output_dir(output)
        prepared = self._prepare_paper(paper)
        tex = _render_latex_validated(prepared.paper, prepared.rendered_bodies)
        bibliography = _render_bibliography(prepared.paper)
        manifest = _build_manifest(prepared.paper)
        self._commit(output, tex, bibliography, manifest, prepared.copies)
        return output

    def _fill_empty_sections(self, paper: Paper) -> Paper:
        filled_sections = tuple(
            replace(section, body=self._prose_generator.generate(section))
            if not section.body.strip()
            else section
            for section in paper.sections
        )
        return replace(paper, sections=filled_sections)

    @staticmethod
    def _plan_figure_copies(
        paper: Paper,
    ) -> tuple[tuple[Figure, ...], tuple[tuple[Path, Path], ...]]:
        copies: list[tuple[Path, Path]] = []
        figures: list[Figure] = []
        for index, figure in enumerate(paper.figures, start=1):
            try:
                source = figure.path.expanduser()
                exists = source.is_file()
            except (OSError, RuntimeError, ValueError) as exc:
                raise PaperValidationError(
                    f"figure '{figure.id}' has an invalid path: {figure.path}"
                ) from exc
            if not exists:
                raise PaperValidationError(
                    f"figure '{figure.id}' file not found: {source}"
                )
            emitted = Path("figures") / (
                f"{index:02d}-{_slug(figure.id, 'figure')}"
                f"{source.suffix.lower()}"
            )
            figures.append(replace(figure, path=emitted))
            copies.append((source, emitted))
        return tuple(figures), tuple(copies)

    def _prepare_paper(self, paper: Paper) -> _PreparedPaper:
        rendered_bodies = list(_validate_paper_and_render_bodies(paper))
        prepared = self._fill_empty_sections(paper)
        for index, original in enumerate(paper.sections):
            if not original.body.strip():
                section = prepared.sections[index]
                rendered_bodies[index] = _render_body(section.body, section)
        figures, copies = self._plan_figure_copies(prepared)
        return _PreparedPaper(
            replace(prepared, figures=figures),
            copies,
            tuple(rendered_bodies),
        )

    @staticmethod
    def _write_stage(
        stage: Path,
        tex: str,
        bibliography: str,
        manifest: PaperManifest,
        copies: tuple[tuple[Path, Path], ...],
    ) -> None:
        (stage / "paper.tex").write_text(
            tex, encoding="utf-8", newline="\n"
        )
        (stage / "references.bib").write_text(
            bibliography, encoding="utf-8", newline="\n"
        )
        manifest_text = (
            json.dumps(
                manifest,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            )
            + "\n"
        )
        (stage / "manifest.json").write_text(
            manifest_text, encoding="utf-8", newline="\n"
        )
        if copies:
            (stage / "figures").mkdir()
            for source, relative in copies:
                shutil.copyfile(source, stage / relative)

    @staticmethod
    def _install_stage(output: Path, stage: Path) -> None:
        backup: Path | None = None
        with _commit_lock(output):
            _check_output_dir(output)
            try:
                if output.exists():
                    backup = Path(
                        tempfile.mkdtemp(
                            prefix=f".{output.name}.backup-",
                            dir=output.parent,
                        )
                    )
                    os.replace(output, backup)
                os.replace(stage, output)
            except BaseException as exc:
                if backup is not None and backup.exists():
                    if not output.exists():
                        try:
                            os.replace(backup, output)
                        except BaseException as restore_exc:
                            raise PaperValidationError(
                                f"failed to restore previous output from "
                                f"{backup}: {restore_exc}"
                            ) from restore_exc
                    elif not stage.exists():
                        try:
                            shutil.rmtree(backup)
                        except OSError as cleanup_exc:
                            raise PaperValidationError(
                                f"output committed but backup {backup} "
                                f"could not be removed: {cleanup_exc}"
                            ) from cleanup_exc
                        backup = None
                    elif backup.is_dir() and not any(backup.iterdir()):
                        try:
                            backup.rmdir()
                        except OSError as cleanup_exc:
                            logger.warning(
                                "failed to remove empty backup %s: %s",
                                backup,
                                cleanup_exc,
                            )
                        backup = None
                    else:
                        raise PaperValidationError(
                            f"could not install new output; previous output "
                            f"is preserved at {backup}"
                        ) from exc
                raise
            if backup is not None:
                cleanup_backup = backup
                backup = None
                try:
                    shutil.rmtree(cleanup_backup)
                except OSError as exc:
                    raise PaperValidationError(
                        f"new output committed but backup {cleanup_backup} "
                        f"could not be removed: {exc}"
                    ) from exc

    @staticmethod
    def _commit(
        output: Path,
        tex: str,
        bibliography: str,
        manifest: PaperManifest,
        copies: tuple[tuple[Path, Path], ...],
    ) -> None:
        output.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(
            tempfile.mkdtemp(
                prefix=f".{output.name}.stage-",
                dir=output.parent,
            )
        )
        try:
            PaperWriter._write_stage(stage, tex, bibliography, manifest, copies)
            PaperWriter._install_stage(output, stage)
        finally:
            shutil.rmtree(stage, ignore_errors=True)


def _demo_paper(manifest_path: Path) -> Paper:
    figures = read_experiment_manifest(manifest_path)
    figure_ids = tuple(figure.id for figure in figures)
    introduction_figures = figure_ids[:1]
    results_figures = figure_ids[:2]
    return Paper(
        title="Sparse Attention: A Skeleton Demonstration",
        authors=("Pedro Monteiro",),
        abstract=(
            "This demonstration paper exercises the skeleton contract: four "
            "declared sections, injected experiment figures, three "
            "bibliography keys, and a manifest written alongside the LaTeX "
            "source."
        ),
        sections=(
            Section(
                "introduction",
                "Introduction",
                cites=("vaswani2017", "tay2020"),
                figures=introduction_figures,
                outline=(
                    "The demonstration motivates sparse attention under a "
                    "fixed compute budget."
                ),
            ),
            Section(
                "method",
                "Method",
                cites=("hooker2020",),
                outline=(
                    "The method section describes the declarative skeleton "
                    "and its slots."
                ),
            ),
            Section(
                "results",
                "Results",
                cites=("tay2020",),
                figures=results_figures,
                outline=(
                    "The results section exercises figure injection from the "
                    "experiment manifest."
                ),
            ),
            Section(
                "conclusion",
                "Conclusion",
                outline=(
                    "The conclusion records that structure is validated "
                    "before prose is rendered."
                ),
            ),
        ),
        figures=tuple(figures),
        bibliography=(
            BibEntry(
                "vaswani2017",
                {
                    "author": "Vaswani, Ashish and others",
                    "title": "Attention Is All You Need",
                    "booktitle": "Advances in Neural Information Processing Systems",
                    "year": "2017",
                },
                entry_type="inproceedings",
            ),
            BibEntry(
                "tay2020",
                {
                    "author": (
                        "Tay, Yi and Dehghani, Mostafa and Bahri, Dara and "
                        "Metzler, Donald"
                    ),
                    "title": "Efficient Transformers: A Survey",
                    "journal": "arXiv preprint arXiv:2009.06732",
                    "year": "2020",
                },
            ),
            BibEntry(
                "hooker2020",
                {
                    "author": "Hooker, Sara",
                    "title": "The Hardware Lottery",
                    "journal": "arXiv preprint arXiv:2009.06489",
                    "year": "2020",
                },
            ),
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write a deterministic paper skeleton demonstration."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("demo-out"),
        help="output directory (default: demo-out)",
    )
    parser.add_argument(
        "--experiment",
        type=Path,
        default=Path("examples/experiment.json"),
        help="experiment manifest (default: examples/experiment.json)",
    )
    args = parser.parse_args(argv)
    output = cast(Path, args.output)
    experiment = cast(Path, args.experiment)

    try:
        paper = _demo_paper(experiment)
        PaperWriter().write(paper, output)
    except PaperValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    citations = _cited_keys(paper)
    print(f"sections: {len(paper.sections)}")
    print(f"figures: {len(paper.figures)}")
    print(f"citations: {len(citations)}")
    print("wrote paper.tex")
    print("wrote references.bib")
    print("wrote manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
