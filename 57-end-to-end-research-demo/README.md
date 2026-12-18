# End-to-End Research Demo

A demo is where every contract you wrote earlier has to compose. This module
wires the six stages of an autonomous research loop into one self-terminating
run: three seeded hypotheses, a three-slot UCB scheduler, a deterministic
experiment runner, per-branch paper triggers, a best-result picker, a critic
loop, and the paper writer. The output is a single `DemoReport` plus LaTeX,
BibTeX, a manifest, a deterministic digest, and a reward chart.

This is module `57-end-to-end-research-demo` of the
[Autonomous Research Agent From Scratch](https://aiengineeringfromscratch.com/learn/capstone-projects/end-to-end-research-demo)
track. The capstone's Build It step is composition, so the demo imports the
real primitives from lessons 54–56 instead of copying them. Runtime code uses
only the Python standard library; the only pinned development dependency is
mypy.

## Architecture

```mermaid
flowchart LR
    Seed[Seed hypotheses] --> Sched[IterationScheduler]
    Sched --> Exp[Experiment runner]
    Exp --> Bus[Result fan-in]
    Bus --> Sched
    Bus --> Trig[PaperTrigger list]
    Trig --> Pick[Best-result picker]
    Pick --> Critic[CriticLoop]
    Critic --> Writer[PaperWriter]
    Writer --> Report[DemoReport]
```

| Stage | Implementation | Contract |
| --- | --- | --- |
| Seed | `seed_hypotheses`, `follow_up_hypothesis` (local) | Three seeds plus one fixed follow-up per branch; six trials total. |
| Scheduler | `IterationScheduler` (lesson 56) | UCB1 over branch statistics, three asyncio slots, budgets, typed stop reason. |
| Runner | `run_hypothesis` (local async function) | Validates `reward` in `[0, 1]`, non-negative `delay_ms`, and non-negative integer `generation` up front and per run; returns an upstream `Result`. Any failed experiment trace aborts the demo before output. |
| Trigger bus | `ScheduleReport.paper_triggers` (lesson 56) | One `PaperTrigger` per branch when that branch's mean crosses `0.7`. |
| Picker | `pick_best_branch` (local) | Highest trigger mean; ties break alphabetically by branch id. |
| Critic | `CriticLoop` with `DeterministicCritic`/`DeterministicReviser` (lesson 55) | Five scored dimensions, structured suggestions, target/plateau/budget verdict. |
| Writer | `PaperWriter` with `MockProseGenerator` (lesson 54) | Validates the full paper before an atomic directory swap; emits LaTeX, BibTeX, manifest. |
| Report | `DemoReport` (local) | Holds each upstream result verbatim plus the picked branch, reward, and stop reason. |

The report shape is:

```text
DemoReport
  scheduler_report : ScheduleReport   # events, triggers, branches, budgets, stop reason
  best_branch      : str
  best_reward      : float
  critic_result    : LoopResult       # revised draft, trace, verdict
  paper_manifest   : dict             # emitted paper/manifest.json, read back
  stop_reason      : str              # verbatim from the scheduler
```

`demo-report.json` contains the full serialized report, including the
scheduler's raw trace and `elapsed_s`. `demo-digest.json` is the stable
projection used by the determinism check. `paper/` is the writer's output
directory, and `reward-chart.png` is the figure source copied into it.

## Quickstart

Requires Python 3.11 or newer and the track checkout (lessons 54–56 must be
present next to this module). From a fresh clone:

```bash
cd 57-end-to-end-research-demo
./verify.sh
.venv/bin/python code/main.py --output demo-out
find demo-out -maxdepth 3 -type f | sort
python3 -m json.tool demo-out/demo-report.json | sed -n '1,80p'
```

The first verification run needs network access to download the pinned mypy
wheel. Tests and the demo never touch the network. The script reuses an
existing `.venv`, so a second `./verify.sh` only reinstalls/type-checks/tests
and exits 0 again.

Run only the tests:

```bash
.venv/bin/python -m unittest discover -s code/tests -t . -v
```

A fresh demo writes:

```text
stop: queue_empty
experiments: 6 run / 6 started
triggers: 3
best: distill (0.810)
critic: target after 3 rounds
paper: 4 sections / 1 figures / 4 citations
wrote: paper.tex, references.bib, manifest.json, demo-report.json, demo-digest.json, reward-chart.png
```

`demo-out` is ignored by git. Inspect `demo-out/paper/paper.tex`,
`demo-out/paper/references.bib`, `demo-out/paper/manifest.json`, and the two
JSON reports after a run.

## What runs offline

Everything at runtime is offline and deterministic:

- The scheduler, critic, paper writer, and report code are stdlib-only.
- Rewards, delays, prose bodies, citations, and the chart are fixtures, not
  provider calls.
- Tests use `tempfile` directories and no network.
- The LaTeX is rendered and structurally validated, not compiled; no TeX
  engine, GPU, API key, or external service is required.

The only network access in `verify.sh` is the pinned mypy install on the first
run. No secrets are read or written.

## Determinism

The demo is deterministic by construction:

- Three seeds have fixed rewards (`0.72`, `0.78`, `0.81`) and fixed delays;
  each one-step follow-up subtracts `0.08`. All six trials are queued before
  the scheduler starts, so the executed set cannot depend on completion order.
- UCB1 breaks ties on branch insertion order, not random choice (lesson 56).
- The critic and reviser walk the five dimensions in a fixed order (lesson 55).
- The full paper bodies are non-empty, so the mocked prose generator is never
  invoked; the writer only renders and copies the declared figure.
- The chart is a pure function of the trigger list and selected branch.

Two runs emit byte-identical `demo-digest.json`, `paper/manifest.json`,
`paper/paper.tex`, `paper/references.bib`, and `reward-chart.png`; the test
suite compares all five. `demo-report.json` is not compared byte-for-byte
because it keeps the scheduler's raw event interleaving and wall-clock
`elapsed_s`. Those are runtime metadata; `report_digest` sorts branches,
triggers, and dispatched ids and drops `elapsed_s` plus the raw trace. The
picker is order-independent; trigger means are stable because each branch
crosses the threshold on its seed result.

## Failure contracts

Each stage either returns its declared result or raises a typed error. A
failure short-circuits the remaining stages.

| Error | Raised by | Effect |
| --- | --- | --- |
| `UpstreamContractError` | Module loader | A lesson file or required public symbol is missing. Raised while importing `code.main`; `verify.sh` preflights the paths with a clearer message. |
| `DemoError` | Demo validation/seams | Invalid output path, invalid payload, failed experiment trace, wrong writer directory, unreadable or malformed manifest, or unsafe manifest figure path. Propagates before any live output changes. |
| `SchedulerError` (lesson 56) | Scheduler constructor/run | Duplicate hypothesis ids, invalid config, or a broken participant protocol. Propagates before any output. |
| `BestResultError` | `pick_best_branch` | The report is not a `ScheduleReport` or a trigger names an unknown branch. |
| `NoTriggerError` | `pick_best_branch` | No branch crossed the paper threshold. The writer is never constructed or invoked, and no output files are written. |
| `PaperValidationError` (lesson 54) | `PaperWriter.write` | A contract break such as a missing figure file or an undeclared citation. Previous complete output is preserved and no report or digest is published. |
| `CriticLoopError` (lesson 55) | Critic loop | A critic returned the wrong round or the loop was misconfigured. CLI exits 1 with a typed `error:` line and no traceback. |
| `CritiqueError` / `RevisionError` (lesson 55) | Critic loop | The critic or reviser broke its structured protocol. Propagates before the writer. |

`run_demo` validates hypothesis payloads before scheduling and scans the
scheduler trace for failed experiment events before picking a branch. All
artifacts are built in a sibling `.stage-*` directory; a successful run swaps
the complete stage into the output under an in-process lock plus advisory
`flock` and removes the backup. A failed run removes its stage and leaves a
previously published complete output byte-identical, so it never mixes new
chart/report files with an older paper. The tests pin the no-trigger
short-circuit, invalid payloads, failed traces, a forced writer validation
error, a forced publish failure, wrong writer directories, malformed manifests,
and stale/unrelated output paths.

## Stage walkthrough

### Seed and runner

`seed_hypotheses()` returns exactly three trials, one per branch:

| id | branch | reward | delay_ms |
| --- | --- | --- | --- |
| `sparse-1` | `sparse` | 0.72 | 12.0 |
| `quant-1` | `quant` | 0.78 | 8.0 |
| `distill-1` | `distill` | 0.81 | 4.0 |

`follow_up_hypothesis` creates `<id>.f1` on the same branch with reward
`max(0.0, reward - 0.08)` and `generation=1`. `demo_hypotheses()` returns the
six branch-grouped trials, so the scheduler receives a fixed work list and no
dynamic expander. The runner is an async function: it sleeps for the payload
delay and returns the payload reward. That is the local stand-in for lessons
50–53; replace those two functions with model-backed primitives and the wiring
does not change.

### Scheduler and trigger bus

The scheduler uses `slots=3`, `max_experiments=12` as a guard,
`max_seconds=10.0`, and the default `paper_threshold=0.7`. All six queued
trials run, so the stop reason is `queue_empty`. Upstream
`STOP_REASONS = ("queue_empty", "max_experiments", "max_seconds")`; the
capstone's "deadline" label maps to `max_seconds`.

Each branch's seed result crosses the threshold on its first run, producing
three `PaperTrigger` values: `distill=0.810`, `quant=0.780`,
`sparse=0.720`. The branch means at the end include both trials
(`0.77`, `0.74`, `0.68`), but the picker deliberately uses the trigger-time
means, which are the values the scheduler actually published.

### Best-result picker

`pick_best_branch` collapses multiple triggers per branch to the highest one,
selects the maximum trigger mean, and breaks ties alphabetically by branch id.
It returns the stored upstream `PaperTrigger`, not a reconstructed object.
Tests pin both the tie rule and the fact that a branch's later final mean
cannot override its published trigger mean.

### Critic loop

`build_mini_paper` uses the picked trigger to create the upstream critic's
`Paper` shape:

- Title `Best Scheduled Branch: <branch>`.
- Abstract naming the branch, trigger mean, and run count, plus an explicit
  "synthetic" disclaimer.
- Two sections: Introduction and Results.
- `originality_tag`: `high` at `>= 0.8`, `medium` at `>= 0.6`, `low` below.

The deterministic critic/reviser pair then adds its fixed clarity edits,
creates Method and Related Work sections, flips the originality tag to `high`,
and adds figure/citation references. With the fixed bodies the loop reaches
`target` in three rounds with every dimension at `10.0`; the loop reports
`converged=True` with verdict `target`.

### Full paper and writer

`mini_to_full_paper` maps the converged draft into the lesson-54 shape:

- Keeps every converged section and body.
- Converts the critic's `cite:` refs into BibTeX keys and appends one
  `[[cite:key]]` marker per key.
- Attaches exactly one real figure, `branch-distill`, to Results, with a
  `[[fig:branch-distill]]` marker.
- Builds one synthetic `@misc` bibliography entry per cite key and declares
  every citation on its section.
- Ignores the critic's abstract figure refs; they are structural evidence
  signals, not real files.

The writer validates the result and atomically swaps in `paper.tex`,
`references.bib`, `manifest.json`, and `figures/01-branch-distill.png`. The
chart is generated by the demo with a small stdlib PNG encoder: 480×240 RGB,
three bars for the trigger means, the selected branch highlighted, and a red
line at the `0.7` threshold. The chart has no glyphs; the LaTeX caption lists
every branch value and the selected branch.

### Report and digest

`run_demo` reads the emitted `manifest.json` back, validates that sections and
figures are non-empty lists, citations is a list, and every figure entry is an
object whose relative path resolves to an existing file inside `paper/`, then
puts it verbatim in the `DemoReport`. It stages `demo-report.json` (full) and
`demo-digest.json` (stable projection) beside the chart and paper before the
single atomic directory swap. The digest includes branch summaries, sorted
triggers, sorted dispatched ids, event-kind counts, critic payload, paper
manifest, and the chosen branch/reward. `verify.sh` compares the digest and the
paper artifacts across two independent runs.

The output path is expanded, made absolute, and checked before work starts:
empty/whitespace paths, `.`/`..`, symlinks, non-directory targets, and existing
directories containing anything outside `reward-chart.png`, `paper`,
`demo-report.json`, and `demo-digest.json` are rejected with `DemoError`.

## Measured results

Measured locally with Python 3.14.10 and mypy 2.4.1:

| Check | Result |
| --- | --- |
| `./verify.sh` | exit 0, twice |
| Test suite | 13 tests, `OK` |
| Strict type check | no issues in 4 source files |
| Determinism | stdout, digest, `paper.tex`, `references.bib`, manifest, and chart byte-identical across two runs |
| Scheduler | 6 started / 6 completed, 3 branches × 2 runs, 3 triggers, `queue_empty` |
| Trigger means | `distill=0.810`, `quant=0.780`, `sparse=0.720` |
| Picked result | `distill`, `0.810` |
| Critic | `target` after 3 rounds; final scores all `10.0`; final mean `10.000` |
| Paper | 4 sections, 1 figure, 4 citation keys |
| Artifact sizes | `paper.tex` 4.6 KB, `references.bib` 781 B, manifest 1.3 KB, chart 1.6 KB |
| Idempotent verify | second run about 0.8 s on this machine (mypy and tests only; deps cached) |

These are measurements of the deterministic fixture pipeline. They are not
benchmark results and say nothing about a real model's research quality.

## Design decisions

- **Import the lessons, do not copy them.** The capstone's point is that the
  stage primitives compose through plain Python. The demo imports the writer,
  critic, and scheduler lessons and uses a local seed/runner stub for the
  earlier stages. The loader reads each
  `../<lesson>/code/main.py` with `importlib.util.spec_from_file_location`,
  gives it a unique module name, and registers it in `sys.modules` before
  execution. Registration is required in Python 3.14 because dataclasses
  resolve `cls.__module__` through that mapping.
- **Pre-queue six trials.** A dynamic expander would make the executed set
  depend on async completion order. Three seeds plus three one-step follow-ups
  keep exactly six experiments while preserving the UCB branch loop.
- **Separate full and stable reports.** The scheduler's raw trace and
  `elapsed_s` are useful audit data but not deterministic. Keeping them in
  `demo-report.json` and publishing `demo-digest.json` avoids pretending
  wall-clock timing is reproducible.
- **Stdlib figure generation.** A real PNG chart with no Pillow/matplotlib
  dependency keeps the runtime install-free. The LaTeX caption carries the
  labels the glyph-free chart omits.
- **Typed short-circuits.** The picker and writer errors are distinct classes,
  so a caller can tell "no result worth writing" from "the paper contract is
  broken" without inspecting messages.

## Limitations

- The rewards are synthetic fixture values. The demo proves composition and
  contracts, not a scientific claim.
- The critic scores structural signals (word counts, evidence refs, section
  presence), not argument quality. It is the lesson-55 deterministic critic.
- LaTeX is rendered and structurally validated but not compiled to PDF; there
  is no TeX engine in the verification path.
- The chart has no text glyphs; its caption is the label source.
- This module imports lessons 54–56 from the track checkout. A copy of module
  57 alone is not self-contained; the composition is the deliverable. The
  loader and `verify.sh` fail with an explicit path error when the lessons are
  absent.
- No real LLM, provider call, GPU path, or network request ships. The local
  runner and mocked prose generator are deliberate fixtures.
- `demo-report.json` is not byte-stable across runs because it includes
  scheduler event interleaving and `elapsed_s`; the digest and paper artifacts
  are the stable outputs.

## Optional real-provider / GPU mode

The wiring is deliberately replaceable at three seams; none of these paths
ship enabled:

1. **Experiments**: replace `run_hypothesis` with an async
   `ExperimentRunner` that calls a provider or a local GPU job, then returns an
   upstream `Result` with a normalized reward in `[0, 1]`. Keep the same
   `hypothesis_id` and `branch`; the scheduler validates both.
2. **Critic**: replace `make_deterministic_critic_pair()` with classes that
   implement lesson 55's `Critic` and `Reviser` protocols. The loop, trace,
   verdicts, and `LoopResult` shape stay unchanged.
3. **Prose**: pass a lesson-54 `ProseGenerator` implementation to
   `PaperWriter` instead of `MockProseGenerator`. In this demo every section
   body is already non-empty, so the generator is not invoked; a real writer
   would leave selected bodies empty for the provider to fill.

A GPU or paid API changes only the runner/prose/critic implementations; the
scheduler, picker, report, and validation contracts do not change. No
credentials, network calls, or GPU code are included.

## References

1. Auer, P., Cesa-Bianchi, N., and Fischer, P. (2002).
   *Finite-time Analysis of the Multiarmed Bandit Problem.* Machine Learning
   47, 235–256. Used for the UCB1 selection rule that lesson 56 and this demo
   compose. <https://link.springer.com/article/10.1023/A:1013689704352>
2. Anthropic. *Building effective agents.* Used for the plain-workflow
   composition stance: fixed stages with explicit contracts rather than an
   agent framework. <https://www.anthropic.com/engineering/building-effective-agents>
3. The Turing Way. *Guide for Reproducible Research.* Used for the
   deterministic-artifact and provenance practices behind the digest and
   fixed fixtures.
   <https://book.the-turing-way.org/reproducible-research/reproducible-research>
4. Python documentation. *importlib — The implementation of import.* Used for
   loading each lesson's `main.py` by file path and registering it in
   `sys.modules`. <https://docs.python.org/3/library/importlib.html>
5. Python documentation. *Coroutines and tasks.* Used for the scheduler's
   `create_task`/`asyncio.wait` concurrency and cancellation semantics inherited
   from lesson 56. <https://docs.python.org/3/library/asyncio-task.html>

## License

MIT. Copyright (c) 2026 Pedro Monteiro. See `LICENSE`.
