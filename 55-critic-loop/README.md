# Critic Loop

A critic that returns "looks good" the first time is broken. A critic that always returns "needs work" is broken. This module builds the critic that converges, and makes convergence inspectable.

A paper draft is scored as a five-dimensional vector: clarity, novelty, evidence, methodology, and related work. A critique returns that vector plus structured suggestions. A reviser applies each suggestion as a targeted change to the draft. The harness owns the round counter, the convergence check, and the trace; the critic owns the score, and the reviser owns the diff.

This is module `55-critic-loop` of the [Autonomous Research Agent From Scratch](https://aiengineeringfromscratch.com/learn/capstone-projects/critic-loop) track. The capstone lists Python and TypeScript; this implementation is Python-only because Python is the first listed language and the portfolio brief forbids parallel ports. Runtime code uses only the standard library. The only pinned development dependency is mypy.

## Quickstart

Requires Python 3.11 or newer. From a fresh clone:

```bash
cd 55-critic-loop
./verify.sh
.venv/bin/python code/main.py
cat demo-out/trace.json
python3 -m json.tool demo-out/final-draft.json | sed -n '1,20p'
```

`verify.sh` creates a module-local `.venv`, installs the pinned mypy version, runs `compileall`, strict mypy, all tests, and two independent demo runs whose stdout and output trees must match byte for byte. The first verification run may need network access to download the mypy wheel; the tests and demo never touch the network. The script is idempotent and safe to run repeatedly.

Run the tests directly with:

```bash
.venv/bin/python -m unittest discover -s code/tests -t . -v
```

The demo accepts a different output directory or loop configuration:

```bash
.venv/bin/python code/main.py --output /tmp/critic-demo
.venv/bin/python code/main.py --target 9 --epsilon 0.2 --max-rounds 7
```

## Architecture

```mermaid
flowchart LR
    D[Paper draft] --> C[DeterministicCritic]
    C --> K[Critique: five scores + suggestions]
    K --> H[CriticLoop]
    H --> T[TraceEvent per round]
    K --> R[DeterministicReviser]
    R --> D2[Revised Paper]
    D2 --> H
    H --> O[LoopResult: final draft + trace]
    O --> J[trace.json / final-draft.json]
```

| Symbol | Responsibility |
| --- | --- |
| `Paper`, `Section` | Immutable draft: title, abstract, ordered sections, structured figure and citation references, originality tag. |
| `Suggestion` | One structured revision: dimension, target, edit. |
| `Critique` | Exactly five bounded scores, the suggestions, the round number, and a reason. |
| `Critic` / `Reviser` | Protocols. The harness never inspects participant internals. |
| `DeterministicCritic` | Scores structural signals and proposes ceiling-moving edits. |
| `DeterministicReviser` | Applies suggestions as targeted appends, section creation, and evidence references. |
| `CriticLoop` | Owns the round counter, target/plateau/budget precedence, and trace. |
| `TraceEvent`, `LoopResult` | Per-round audit record and the final draft-plus-trace result. |
| `build_demo_paper`, `main` | Synthetic draft and deterministic CLI/JSON demo. |

## Contracts

### The draft

```python
Paper(title, abstract, sections, originality_tag="medium")
Section(id, title, body="", figure_refs=(), citation_refs=())
```

`Section.id` and `Section.title` are the two targets a suggestion can name. One shared resolver checks the exact section id first and then the normalized title, so critic scoring and reviser targeting agree. Empty or duplicate section ids raise typed `CritiqueError`, `RevisionError`, or `CriticLoopError` before any edit is routed; the critic also rejects a paper with zero sections. `figure_refs` and `citation_refs` are tuples of symbolic references, not bibliography entries. `originality_tag` is one of `low`, `medium`, or `high` for scoring purposes; unknown tags score zero for novelty.

### The critique

```python
Suggestion(dimension, target, edit)
Critique(scores, suggestions, round, reason)
```

`scores` must contain exactly the five keys `clarity`, `novelty`, `evidence`, `methodology`, and `related_work`, each a finite number in `[0, 10]`. Missing or extra dimensions, out-of-range values, a non-integer or boolean round below one, an empty reason, or an empty suggestion target/edit raise `CritiqueError`. Scores are copied into an immutable mapping. Suggestions are copied into a tuple.

`Suggestion.target` is a section id or normalized section title. The one exception is novelty, whose target is the literal `metadata:originality_tag`. The deterministic reviser uses these rules:

- **clarity**: append `edit` to the target section's body.
- **evidence**: append `edit` to the body and record a figure reference if the section has none, otherwise a citation reference if it has none, otherwise another figure reference. A bare section gets two evidence suggestions, so the first records a figure and the second records a citation.
- **methodology**: append to an existing `Method` section, or create one with id `method` and the edit as its body.
- **related_work**: append to an existing `Related Work` section, or create one with id `related-work` and the edit as its body.
- **novelty**: set `originality_tag` to the edit, which must be `low`, `medium`, or `high`; the target must be `metadata:originality_tag`.

Unknown targets raise `RevisionError`; the reviser never silently drops a suggestion or mutates the input paper. Other dimensions only append the edit. Creating an unrelated section is not allowed; only the two canonical section titles can be created.

### The deterministic score

The shipped critic does not call a model. It scores five structural signals:

| Dimension | Signal | Formula |
| --- | --- | --- |
| `clarity` | average body length | `min(10, average_words / 12)` |
| `novelty` | `originality_tag` | `low=2`, `medium=5`, `high=10`, unknown `=0` |
| `evidence` | section coverage | `min(10, 10 * (0.6 * figure_coverage + 0.4 * citation_coverage))` |
| `methodology` | `Method` body | `min(10, Method_words / 4)`; missing section `=0` |
| `related_work` | `Related Work` body | `min(10, RelatedWork_words / 4)`; missing section `=0` |

Coverage is the fraction of sections with at least one figure or citation reference. Word counts use `\b\w+\b`. Scores are rounded to three decimals. The critic targets the ceiling (`10.0`), not the loop's `target_score`; the harness owns the target.

For each critique, the deterministic critic emits suggestions in this order: clarity for every section, novelty, evidence for every missing reference, methodology, then related work. Every dimension below `10.0` gets at least one suggestion. The critique's reason lists the dimensions below the ceiling.

### Convergence rules

The loop stops on the first rule that fires, in this order:

| Priority | Verdict | Trigger |
| --- | --- | --- |
| 1 | `target` | every one of the five dimensions is `>= target_score` (default `8.0`) |
| 2 | `plateau` | mean improvement over the previous round is below `plateau_epsilon` (default `0.1`) for two consecutive rounds |
| 3 | `budget` | the completed round is the last allowed round (`max_rounds`, default `5`) |

A high mean with one weak dimension is not target convergence. Plateau detection is over the arithmetic mean, not each dimension, because the capstone defines it that way. A regression also counts toward the plateau streak: a negative improvement is below the epsilon. `target` wins over `plateau`, which wins over `budget`. With `plateau_epsilon=0.0`, a flat score is not a plateau because `0 < 0` is false, so the budget can fire on flat scores.

Round boundary: the harness evaluates the stop rules on the critique at the **start** of a round, before that round's suggestions are applied. A revision's effect is visible in the next round's score vector. This keeps one critic call per round and makes each trace event the score of a draft that actually entered the loop. A terminal event can therefore carry a nonzero `suggestion_count` that was not applied.

### The trace

Each round appends one `TraceEvent` with the round number, the full score vector, the raw arithmetic mean, the unrounded improvement over the previous round (`None` on round one), the suggestion count, and the verdict. Plateau decisions and serialized trace use those same raw values; only the human-readable table formats to three decimals. The final `LoopResult` carries the last draft, the trace, and the final verdict. `rounds` is the trace length, `final_scores` is the last score vector, and `converged` is true for `target` and `plateau`.

`trace.json` is the downstream interface. The first event is shown; the file contains one event per round:

```json
{
  "config": {"target_score": 8.0, "plateau_epsilon": 0.1, "max_rounds": 5},
  "converged": true,
  "final_scores": {"clarity": 10.0, "novelty": 10.0, "evidence": 10.0,
                   "methodology": 10.0, "related_work": 10.0},
  "rounds": 3,
  "trace": [
    {"round": 1,
     "scores": {"clarity": 3.556, "novelty": 5.0, "evidence": 0.0,
                "methodology": 0.0, "related_work": 0.0},
     "mean_score": 1.711, "improvement": null,
     "suggestion_count": 12, "verdict": "continue"}
  ],
  "verdict": "target"
}
```

`final-draft.json` contains the paper shape: title, abstract, originality tag, and every section with body, figure references, and citation references. Both files are written with sorted keys, two-space indentation, a trailing newline, and no timestamps or absolute paths, so two runs produce identical bytes. `write_json` serializes first, writes and fsyncs a sibling temporary file, then `os.replace`s the target atomically; a failed write leaves the previous target untouched and removes the temporary file. Loop configuration (`target_score`, `plateau_epsilon`, `max_rounds`) rejects non-numeric, boolean, non-finite, and out-of-range values at construction with `CriticLoopError`.

## Deterministic demo

The demo draft has three short sections (`Introduction`, `Results`, `Discussion`), a `medium` originality tag, and no evidence references or method sections. The default loop produces:

```text
round  clarity  novelty  evidence  methodology  related_work    mean  suggestions verdict
    1    3.556    5.000     0.000        0.000         0.000   1.711           12 continue
    2    7.150   10.000     6.000        8.500         7.500   7.830           11 continue
    3   10.000   10.000    10.000       10.000        10.000  10.000            0 target
verdict: target
rounds: 3
sections: 5
originality_tag: high
```

Round one creates the missing `Method` and `Related Work` sections, sets novelty to `high`, and gives every original section a figure and a citation. Round two fills the evidence references on the two new sections and lengthens every body. Round three enters the loop already at the ceiling, so the loop stops without applying further suggestions. The final draft has five sections, 744 words, five figure references, and five citation references.

The demo prose is synthetic and makes no scientific claims. The scores describe structural signals, not the quality of an argument.

## Offline and real-provider/GPU boundary

Everything shipped here runs offline after the one-time mypy installation: tests, the demo, scoring, revision, convergence, and JSON serialization. No runtime code opens a network connection, calls a model, reads credentials, or requires a GPU.

What is simulated:

- The draft and its prose are synthetic fixtures.
- Scoring is deterministic structural scoring, not semantic judgment.
- Revision is append-only and section-creating, not a freeform rewrite.
- Figure and citation references are symbolic tuples; there is no bibliography or PDF parsing.

To use a real critic, implement the `Critic` protocol and return a validated `Critique`. The model adapter must map its output to the same five dimensions and the same suggestion fields:

```python
class ModelCritic:
    def __init__(self, complete: Callable[[str], str]) -> None:
        self._complete = complete

    def critique(self, draft: Paper, round: int) -> Critique:
        payload = json.loads(self._complete(render_prompt(draft, round)))
        return Critique(
            scores=payload["scores"],
            suggestions=tuple(Suggestion(**item) for item in payload["suggestions"]),
            round=round,
            reason=payload["reason"],
        )
```

`Critique` rejects missing dimensions, extra dimensions, non-finite or out-of-range scores, an empty reason, and empty suggestion targets. A model-driven reviser can interpret `edit` as a prompt and produce a new `Paper`; it must still return the same shape. Keep the client, network calls, and credentials outside the test suite. A GPU path is not provided because the shipped mechanism is text scoring and revision; a model adapter runs wherever the model runs.

The deterministic scorer is a harness fixture, not a claim that structural length and reference coverage measure paper quality. A production critic should use a rubric-grounded evaluator with human calibration, as discussed in the references.

## Design decisions

- **Score vector first.** The target check reads all five dimensions; the trace preserves each dimension even when the mean rises. A revision that trades evidence for clarity is visible.
- **Structured suggestions, not freeform critique.** Every suggestion names the dimension it improves, the section it targets, and the edit it applies. The reviser never guesses.
- **The harness owns termination.** The critic does not know the target, the epsilon, or the round budget. It scores and proposes; the loop decides.
- **Two-round plateau.** A one-round flat score is noise. Two consecutive sub-epsilon mean improvements are required before declaring a plateau.
- **Target over plateau over budget.** The precedence is explicit and tested: a target hit on the same round as a plateau is `target`; a target hit on the final allowed round is `target`, not `budget`.
- **Trace-first diagnosis.** A flat five-round trace ending in `budget` points at the critic, not the draft. A plateau after two flat rounds points at exhausted improvement. Surfacing only the final draft would hide both.
- **Deterministic output.** Sorted JSON keys, no clock, no absolute paths, and a stdout table with fixed columns make `verify.sh` a byte-level gate.
- **Standard library only.** No runtime dependency is needed for the model, critic, reviser, loop, or CLI.
- **One critic call per round.** Stop rules run on the start-of-round critique; the next round observes the revision. This is cheaper and simpler than re-critiquing every revision.

## Measured results

Measured locally with Python 3.14.10 and mypy 2.4.1:

| Check | Result |
| --- | --- |
| `./verify.sh` twice | exit 0 both times |
| Test suite | 16 tests, `OK` |
| Strict type check | no issues in 4 source files |
| Demo determinism | stdout and both output trees byte-identical across two runs |
| Demo verdict | `target` after 3 rounds |
| Mean trajectory | 1.711 → 7.830 → 10.000 |
| Final scores | all five dimensions `10.0` |
| Final draft | 5 sections, 744 words, 5 figure refs, 5 citation refs, tag `high` |
| `trace.json` | 61 lines, 1212 bytes |
| `final-draft.json` | 62 lines, 5830 bytes |

The demo's score trajectory is the proof of convergence: every dimension is at the ceiling by round three, and the loop exits with `target` before applying any round-three suggestions.

## Limitations

- **Structural scoring is a proxy.** Word counts and reference coverage do not measure argument quality. The demo is a harness proof, not a paper-quality benchmark.
- **Mean plateau can mask a regression.** A dimension can fall while the mean rises; the trace exposes it, but the termination rule only reads the mean, as the capstone specifies.
- **The deterministic reviser only appends.** It cannot delete, reorder, rewrite, or reconcile contradictory prose. A real reviser needs a diff or rewrite policy outside this module.
- **Creation is limited to two canonical sections.** Only `Method` and `Related Work` can be created. Other unknown targets are errors.
- **References are symbolic.** Figure and citation tuples are not checked against a bibliography, figure files, or a PDF.
- **Terminal suggestions are unapplied.** Because stop rules run at the start of a round, the final trace event can show a critique whose suggestions were never applied. This is deliberate; the trace is an audit of drafts that entered the loop.
- **No dimension weights or paired critic.** The capstone's "Going further" extensions are not implemented; the `Critique` shape leaves room for both.
- **No model or GPU path.** The shipped critic is deterministic. A real provider is an adapter, and its latency, cost, and calibration are outside this module.
- **No sandbox around inputs.** Drafts are trusted local data; there is no PDF parsing, filesystem ingestion, or untrusted-text boundary.
- **Two atomic files, not an atomic directory.** Each JSON artifact is replaced atomically, but the directory is not swapped as one unit; a crash between the two writes can leave one file newer than the other. The files are small and independently valid JSON.

## References

1. [Critic Loop capstone specification](https://aiengineeringfromscratch.com/learn/capstone-projects/critic-loop) — the five dimensions, critique and suggestion shapes, convergence precedence, deterministic signals, trace requirement, and budget rationale.
2. [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651) — Madaan et al., NeurIPS 2023. Used for the iterative feedback-and-refinement framing and the idea of refining until a desired condition is met.
3. [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) — Anthropic, 2024. Used for the evaluator-optimizer pattern, the requirement of clear evaluation criteria, and explicit stopping conditions such as iteration caps.
4. [G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment](https://arxiv.org/abs/2303.16634) — Liu et al., EMNLP 2023. Used for rubric-style, fixed-criterion scoring and the caution that model evaluators carry bias and need calibration.
5. [Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798) — Huang et al., ICLR 2024. Used for the distinction between intrinsic self-correction and critique grounded in external feedback, which motivates a separate deterministic scorer and an audit trace.

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Pedro Monteiro.
