# Paper Writer

A paper is easier to finish when its structure is a contract instead of a side
effect of prose. This module declares the title, authors, abstract, ordered
sections, figure slots, and bibliography keys as plain Python data. A pure
renderer turns that data into LaTeX. A writer fills empty prose slots from a
deterministic outline generator and emits `paper.tex`, `references.bib`, and
`manifest.json` as one atomic directory swap.

The four required gates run before anything reaches the output directory: the
title and abstract must be non-empty, figure ids must be unique, and every
declared citation must have a bibliography entry. Additional checks cover
section and bibliography identifiers, figure references, captions, supported
image formats, and prose markers. A broken skeleton fails loudly. Nothing is
silently dropped.

This is module `54-paper-writer` of the
[Autonomous Research Agent From Scratch](https://aiengineeringfromscratch.com/learn/capstone-projects/paper-writer)
track. The capstone lists Python and TypeScript; this implementation is
Python-only because Python is the first listed language and the portfolio brief
forbids parallel ports. Runtime code uses only the standard library. The only
pinned development dependency is mypy.

## Quickstart

Requires Python 3.11 or newer. From a fresh clone:

```bash
cd 54-paper-writer
./verify.sh
.venv/bin/python code/main.py
find demo-out -maxdepth 2 -type f | sort
sed -n '1,80p' demo-out/paper.tex
python3 -m json.tool demo-out/manifest.json
```

`verify.sh` creates a module-local `.venv`, installs the pinned mypy version,
runs `compileall`, strict mypy, all tests, and two independent demo runs whose
stdout and output trees must match byte for byte. The first verification run
needs network access to download the mypy wheel; the tests and demo never touch
the network. The script is idempotent and safe to run repeatedly.

Run the tests directly with:

```bash
.venv/bin/python -m unittest discover -s code/tests -t . -v
```

The demo accepts a different output directory or experiment manifest:

```bash
.venv/bin/python code/main.py --output /tmp/paper-demo
.venv/bin/python code/main.py --experiment examples/experiment.json
```

## Architecture

```mermaid
flowchart LR
    M[experiment.json] --> R[read_experiment_manifest]
    R --> F[Figure records]
    O[section outlines] --> G[MockProseGenerator]
    G --> S[Section bodies]
    F --> P[Paper]
    S --> P
    P --> V[validate_paper]
    V --> L[render_latex]
    P --> W[PaperWriter.write]
    L --> T[paper.tex]
    W --> B[references.bib]
    W --> J[manifest.json]
    W --> C[figures/ copies]
```

| Symbol | Responsibility |
| --- | --- |
| `Paper`, `Section`, `Figure`, `BibEntry` | Immutable, plain-data description of the document contract. |
| `ProseGenerator` / `MockProseGenerator` | Protocol for prose sources and a deterministic two-paragraph implementation. |
| `read_experiment_manifest` | Reads one or more experiment JSON files and returns `Figure` records with stable ids and resolved source paths. |
| `validate_paper` | Runs every structural gate and raises `PaperValidationError` with a precise reason. |
| `render_latex` | Pure renderer from a validated `Paper` to a complete LaTeX document. |
| `PaperWriter` | Fills prose, validates, copies figures, renders all artifacts, and swaps the output directory atomically. |
| `main` | Deterministic four-section demo and CLI. |

The data model is deliberately small. `Paper` keeps the metadata flat rather
than hiding it behind a separate metadata object. `Figure.label` is derived as
`fig:<id>`, so a caller cannot supply a label that breaks the render contract.
`BibEntry` copies its field mapping into an immutable proxy.

`Section` adds two fields beyond the conceptual shape in the capstone:
`figures` declares which figure slots the section name-drops, and `outline`
holds the short pre-prose string the generator expands. Without them, figure
references and outlines would have no declarative home. `body` wins when
non-empty; otherwise the writer generates prose from `outline`, falling back to
a sentence built from the section title.

## Contracts

### The data contract

```python
Paper(title, authors, abstract, sections, figures, bibliography)
Section(id, title, body="", cites=(), figures=(), outline="")
Figure(id, path, caption)          # label is always f"fig:{id}"
BibEntry(key, fields, entry_type="article")
```

`Section.cites` and `Section.figures` are the only references a section may
name-drop. `Section.id` and `Figure.id` must match
`^[A-Za-z0-9][A-Za-z0-9.-]*$`; bibliography keys may additionally contain
`_`, `:`, and `.`. These restrictions keep generated labels and BibTeX keys
safe to emit. Section and figure paths emitted by direct `render_latex` calls
must match the ASCII-safe path alphabet and contain no `..` component; the
writer's own rewritten `figures/NN-<slug>.<ext>` paths always satisfy this.

### The render contract

`render_latex` guarantees three properties:

1. Every figure slot emits exactly one `\begin{figure}` block with a
   `\label{fig:<id>}` after the caption.
2. Every section emits one `\section{}` with a `\label{sec:<id>}` label.
3. The document ends with `\bibliographystyle{plain}` and
   `\bibliography{references}`; the writer's `references.bib` contains exactly
   the declared `BibEntry` records, no more and no fewer.

A violation is a `PaperValidationError`, never a warning and never a silently
dropped slot. Every document also sets `\date{}`, so its source does not depend
on the clock.

Figure blocks follow the body of the first section that names them. A figure
named by no section is emitted after the last section in `Paper.figures` order.
Every slot therefore appears exactly once, near its first reference where one
exists.

### Escaping and prose markers

All literal text is escaped in one pass before any marker is expanded. The escape table is `\` → `\textbackslash{}`, `&` → `\&`, `%` → `\%`,
`$` → `\$`, `#` → `\#`, `_` → `\_`, `{` → `\{`, `}` → `\}`,
`~` → `\textasciitilde{}`, and `^` → `\textasciicircum{}`. Bibliography field
values use the same table except that literal braces become brace-balanced
`\textbraceleft{}` and `\textbraceright{}`, because BibTeX does not treat
`\{`/`\}` as escaped field delimiters. Raw LaTeX in a title, author name,
abstract, caption, section body, or bibliography field therefore appears as
visible text instead of executing or corrupting the `.bib` file.

The only structured markup in prose is:

- `[[cite:key]]` → `\cite{key}`
- `[[fig:id]]` → `\ref{fig:id}`

The renderer splits the body on those markers, escapes each literal segment,
and expands a marker only when the section declares the corresponding key or
figure. Splitting before escaping is what lets citation keys containing `_`
survive. An undeclared marker raises `PaperValidationError` naming the section
and key. Anything that does not match the marker pattern stays literal text.

### Validation gates

The four required gates are:

1. `title` is non-empty after stripping whitespace.
2. `abstract` is non-empty after stripping whitespace.
3. Figure ids are unique.
4. Every entry in every `Section.cites` has a matching bibliography key.

Additional structural checks prevent other broken contracts:

- Section ids are unique and well formed; section titles are non-empty.
- Figure ids are well formed; captions are non-empty; paths use `.png`, `.jpg`,
  `.jpeg`, or `.pdf`.
- Bibliography keys are unique case-insensitively and well formed; field names
  are unique case-insensitively and well formed; entry types and field value
  types are valid. The reserved BibTeX types `comment`, `preamble`, and `string`
  are rejected case-insensitively. Citation references are matched
  case-insensitively against declared bibliography keys.
- Every `Section.figures` id exists on the paper.
- Every prose marker is declared by its section.

`validate_paper` performs no filesystem access, so `render_latex` stays pure.
`PaperWriter` validates the skeleton before invoking the prose generator and
validates the filled paper again afterwards, then checks that every figure
source exists before staging any output.

### Figure injection

An experiment manifest is JSON with a name and a list of artifacts. At least one
manifest path is required:

```json
{
  "name": "sparsity",
  "artifacts": [
    {
      "path": "figures/accuracy.png",
      "caption": "Accuracy as the sparsity budget increases."
    }
  ]
}
```

Relative artifact paths resolve against the manifest file's directory. Figure
ids are `<slug(name)>-<counter>`, with one counter starting at 1 across all
supplied manifests. Slugs lowercase the name and collapse every run outside
`[a-z0-9]` to `-`. Captions are stripped and must be non-empty. Malformed JSON (including invalid
UTF-8, oversized integers, and deep nesting), missing artifacts, path
resolution failures such as symlink loops or NUL bytes, and unsupported suffixes
are `PaperValidationError`s.

The writer copies each source into the output directory as
`figures/NN-<slug>.<ext>` and rewrites the `Figure.path` to that relative POSIX
path. The output directory is self-contained: moving experiment outputs does
not break the LaTeX, and two files with colliding slugs still get distinct
names because of the one-based index.

### The manifest

```json
{
  "artifacts": ["paper.tex", "references.bib", "manifest.json"],
  "authors": ["..."],
  "citations": ["used-key-a", "used-key-b"],
  "figures": [
    {
      "caption": "...",
      "id": "sparsity-1",
      "label": "fig:sparsity-1",
      "path": "figures/01-sparsity-1.png",
      "referenced_by": ["introduction", "results"]
    }
  ],
  "sections": [
    {
      "citations": ["used-key-a"],
      "figures": ["sparsity-1"],
      "id": "introduction",
      "title": "Introduction"
    }
  ],
  "title": "..."
}
```

`citations` is the sorted unique union of the keys actually cited by sections.
A bibliography entry that is declared but never cited remains in
`references.bib` but does not appear in this list. `figures` lists every
emitted slot, including unreferenced slots with an empty `referenced_by`.
`sections` preserves paper order. The manifest is the downstream interface:
a critic can inspect it without parsing LaTeX.

### Atomic output

`PaperWriter.write` stages every artifact in a sibling temporary directory,
including copied figures. The final check and directory swap are serialized by
an in-process lock plus an advisory `flock` on the output parent where available,
and the output safety check is repeated inside that lock so files created while
prose generation ran are not clobbered. If the target already exists, it is
renamed to a unique backup directory, the staged directory is renamed into
place, and the backup is removed on success. If the final rename fails, or a
`BaseException` such as `KeyboardInterrupt` arrives after the old output moved,
the backup is restored and the exception propagates. Cleanup failures are
reported as `PaperValidationError` naming the leftover backup instead of being
ignored. A failed validation, missing figure, or write error therefore never
leaves a half-written paper in the live directory.

Before doing any work, the writer refuses an empty, `.`, or `..` output name, a
symlink target, a non-directory target, or an existing directory containing
anything outside `paper.tex`, `references.bib`, `manifest.json`, and `figures`.
It will replace its own previous output but will not clobber unrelated user
files.

## Design decisions

- **Structure before prose.** Sections, figures, and citations are validated as
  data before a generator runs. The skeleton is the contract; prose fills slots.
- **Escape first, expand second.** Literal text can never inject LaTeX. Markers
  are the only structured markup and are checked against declarations.
- **Derived labels.** `fig:<id>` and `sec:<id>` are computed, not caller input,
  so cross-reference labels cannot drift from the ids.
- **Copy figures, rewrite paths.** The output directory is portable and does not
  depend on experiment output locations.
- **`\date{}` and sorted JSON.** Source artifacts are deterministic; no clock,
  absolute path, or set iteration order reaches the output.
- **Directory swap instead of per-file replacement.** The three files plus
  figures appear together or not at all under normal exception handling.
- **Manifest over LaTeX parsing.** Downstream tools read a stable JSON contract.
- **Standard library only.** No runtime dependency is needed for the model,
  reader, renderer, or writer.

Multi-format rendering (Markdown/HTML) and DOI-based citation enrichment from
the capstone's "Going further" section are intentionally not implemented. They
compose on the same `Paper` shape but are outside this module's ask.

## Deterministic demo

The demo builds a self-referential paper titled
`Sparse Attention: A Skeleton Demonstration`. It has four sections, three real
bibliography keys (`vaswani2017`, `tay2020`, `hooker2020`), and figure
references adapted from the supplied manifest. The shipped
`examples/experiment.json` contributes two artifacts. Their images are two
valid 1x1 RGB PNG fixtures generated with the standard library; they are visual
placeholders, not experimental results.

The CLI prints only counts and artifact names:

```text
sections: 4
figures: 2
citations: 3
wrote paper.tex
wrote references.bib
wrote manifest.json
```

The output tree is:

```text
demo-out/
├── figures/
│   ├── 01-sparsity-1.png
│   └── 02-sparsity-2.png
├── manifest.json
├── paper.tex
└── references.bib
```

The demo prose is generated by `MockProseGenerator` and makes no scientific
claims. The figures are fixture images, not plots.

## Offline and real-service/GPU boundary

Everything shipped here runs offline after the one-time mypy installation:
tests, the demo, manifest ingestion, validation, rendering, and writing. No
runtime code opens a network connection, calls a model, or requires a GPU.

What is simulated:

- The experiment manifest and its PNGs are synthetic fixtures.
- Prose comes from `MockProseGenerator`, not a language model.
- PDF compilation is not part of `verify.sh`; no TeX engine is installed in the
  verification environment.

To use a real prose model, implement `ProseGenerator`:

```python
from collections.abc import Callable

from code.main import Section


class ClientGenerator:
    def __init__(self, complete: Callable[[str], str]) -> None:
        self._complete = complete

    def generate(self, section: Section) -> str:
        return self._complete(
            f"Write the {section.title} section from: {section.outline}"
        )
```

The adapter returns plain text. If it wants citations or figures, it must emit
the exact `[[cite:key]]` and `[[fig:id]]` markers declared by that section; the
writer escapes everything else and rejects undeclared markers. Keep the client,
network calls, and credentials outside the test suite. Passing a model client
to `PaperWriter(ClientGenerator(...))` leaves the rest of the pipeline
unchanged.

Real figures work the same way: point manifest artifacts at real PNG/JPEG/PDF
files. No GPU path exists in this module because figure generation happens
upstream and prose generation is a callable boundary.

If TeX Live is available, the emitted directory can be compiled manually:

```bash
cd demo-out
pdflatex -interaction=nonstopmode paper.tex
bibtex paper
pdflatex -interaction=nonstopmode paper.tex
pdflatex -interaction=nonstopmode paper.tex
```

`bibtex paper` reads the `paper.aux` file, which references `references.bib`.
The two final `pdflatex` runs resolve the table of contents and cross-references.
This compilation was not run in this environment because `pdflatex` and
`bibtex` are absent; `verify.sh` does not claim a PDF build.

## Measured results

Measured locally with Python 3.14.10 and mypy 2.4.1:

| Check | Result |
| --- | --- |
| `./verify.sh` | exit 0 |
| Test suite | 17 tests, `OK` |
| Strict type check | no issues in 4 source files |
| Demo determinism | stdout and both output trees byte-identical across two runs |
| Demo shape | 4 sections, 2 figures, 3 unique citation keys |
| `paper.tex` | 65 lines, 1839 bytes |
| `references.bib` | 20 lines, 554 bytes |
| `manifest.json` | 75 lines, 1420 bytes |
| LaTeX structure | 4 `\section` commands, 2 figure environments, 4 `\cite` commands, 3 `\ref` commands |
| PDF compile | not run; no TeX engine installed |

The four `\cite` commands cover three unique keys because `tay2020` is cited by
two sections. The three `\ref` commands cover two figures because
`sparsity-1` is referenced by two sections.

## Limitations

- **No PDF compile gate.** Verification proves the structural contract and
  deterministic source output, not that a TeX distribution accepts the file.
- **Strict text escaping.** Raw LaTeX markup in prose, captions, or BibTeX
  fields is treated as literal text. This is deliberate, but it means authors
  cannot hand-write math or custom commands inside those slots.
- **Exception-atomic, not power-loss-atomic.** The directory swap and lock check
  have no `fsync` for the output tree; a power loss during the two-rename window
  can leave the backup directory on disk. The backup is recoverable but is not
  cleaned automatically after a crash.
- **Limited figure formats.** Only PNG, JPEG, and PDF paths are accepted. SVG
  and animated formats are rejected rather than silently emitted.
- **Fixed bibliography style.** The writer emits `\bibliographystyle{plain}`.
  There is no style parameter or biblatex mode.
- **Mock prose quality.** `MockProseGenerator` demonstrates the harness, not
  writing quality. Its output is intentionally repetitive and self-referential.
- **No sandbox around inputs.** Manifest paths and figure files are trusted
  local inputs. The writer copies them; it does not validate image contents or
  restrict reads to a directory.
- **No incremental update.** The writer replaces the whole output directory.
  It is not an editor for an existing paper tree.
- **Unicode depends on the engine.** The preamble uses T1 font encoding and
  `inputenc` for pdfLaTeX. Glyphs outside the configured font encoding may need
  XeLaTeX or LuaLaTeX.
- **No multi-format or DOI enrichment.** Markdown/HTML rendering and citation
  lookup are left to extensions, as the capstone suggests.

## References

1. [Paper Writer capstone specification](https://aiengineeringfromscratch.com/learn/capstone-projects/paper-writer) — the required data shape, render guarantees, figure injection, mocked generator, manifest, and four validation gates.
2. [Python `os.replace` documentation](https://docs.python.org/3/library/os.html#os.replace) — atomic rename semantics, rejection of non-empty destination directories, and the cross-filesystem caveat.
3. [Wikibooks: LaTeX/Special Characters](https://en.wikibooks.org/wiki/LaTeX/Special_Characters) — the escape table, including `\textasciitilde{}`, `\textasciicircum{}`, and `\textbackslash{}`.
4. [BibTeX format](https://www.bibtex.org/Format/) — entry and field syntax, required fields for standard types, and the recommended citation-key character set.
5. [Wikibooks: LaTeX/Floats, Figures and Captions](https://en.wikibooks.org/wiki/LaTeX/Floats,_Figures_and_Captions) — the `figure` environment, captions, and placing `\label` after the caption inside the float.

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Pedro Monteiro.
