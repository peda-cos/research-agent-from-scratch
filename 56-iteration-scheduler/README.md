# Iteration Scheduler

A research loop without a scheduler is a queue with delusions. A flat worklist
runs jobs in submission order; it cannot notice that experiment three just made
branch four more promising than branch five. This module is the fan-in point
where a research loop reads finished results, updates branch-level statistics,
prunes directions that have stopped paying, triggers a paper write when a
branch is strong enough, and re-queues follow-up hypotheses.

The scheduler runs three experiment slots concurrently with asyncio. Each branch
is scored with UCB1, so untried branches are explored first and a high-mean
branch keeps its lead only until the confidence bonus of less-run branches
catches up. Pruning is a separate absolute gate, not part of the picker: a
branch is removed from future scheduling after a minimum number of trials when
its mean reward is below a floor. Every pick, dispatch, result, prune, and
fan-out decision is recorded with the current branch scores and slot occupancy.

This is module `56-iteration-scheduler` of the
[Autonomous Research Agent From Scratch](https://aiengineeringfromscratch.com/learn/capstone-projects/iteration-scheduler)
track. The capstone lists Python; this implementation is Python-only. Runtime
code uses only the standard library. The only pinned development dependency is
mypy. The deterministic runner and expander make the mechanism reproducible;
the scheduler itself accepts any async experiment runner and any pure expander.

## Quickstart

Requires Python 3.11 or newer. From a fresh clone:

```bash
cd 56-iteration-scheduler
./verify.sh
.venv/bin/python code/main.py
cat demo-out/trace.json
python3 -m json.tool demo-out/report.json | sed -n '1,80p'
```

`verify.sh` creates a module-local `.venv`, installs pinned mypy, runs
`compileall`, strict mypy, all 15 tests, and two independent demo runs. It
compares stdout byte for byte, the deterministic report summary, and a canonical
trace decision digest. The first verification run needs network access to
download the mypy wheel; tests and demos never touch the network. The script is
idempotent and safe to run repeatedly.

Run the tests directly with:

```bash
.venv/bin/python -m unittest discover -s code/tests -t . -v
```

The demo accepts a different output directory and scheduler shape:

```bash
.venv/bin/python code/main.py --output /tmp/iteration-demo
.venv/bin/python code/main.py --slots 2 --max-experiments 8 --delay-ms 20
```

`trace.json` is the event stream (config, events, paper triggers).
`report.json` is the final report and includes the same trace plus per-branch
statistics and measured wall time. The output directory is created if missing.

## Architecture

```mermaid
flowchart LR
    Q[Hypothesis queue] --> P[UCB1 picker]
    P --> S1[Slot 1]
    P --> S2[Slot 2]
    P --> S3[Slot 3]
    S1 --> B[Result fan-in]
    S2 --> B
    S3 --> B
    B --> U[Branch stats]
    U --> R[Prune gate]
    U --> T[Paper trigger]
    U --> X[Expander]
    X --> Q
    R --> P
    U --> P
    T --> O[paper.trigger list]
```

| Symbol | Responsibility |
| --- | --- |
| `Hypothesis` | Immutable trial: id, branch, payload. Multiple hypotheses share a branch. |
| `Result` | Normalized outcome: hypothesis id, branch, reward in `[0, 1]`, payload. |
| `BranchStats` | Completed runs and cumulative reward for one branch; UCB reads both. |
| `ucb_score` | UCB1 score with `+inf` for an untried branch. |
| `PaperTrigger` | One branch-level signal for the downstream paper writer. |
| `TraceEvent` | One decision with sequence, kind, scores, occupancy, and detail. |
| `BranchReport`, `ScheduleReport` | Final per-branch state and the complete audit result. |
| `IterationScheduler` | Owns queues, in-flight tasks, budgets, pruning, fan-out, and the trace. |
| `make_deterministic_runner` | Async runner reading fixed `reward`/`delay_ms` from the payload and echoing a validated non-negative integer `generation` (default 0). |
| `make_deterministic_expander` | Two same-branch follow-ups with decaying rewards. |
| `build_demo_scheduler`, `main` | Three-branch scenario and the CLI/JSON demo. |

## Contracts

```text
Hypothesis
  id      : str
  branch  : str
  payload : Mapping[str, object]

Result
  hypothesis_id : str
  branch        : str
  reward        : float       # finite, 0 <= reward <= 1
  payload       : Mapping[str, object]

BranchStats
  branch     : str
  runs       : int            # completed experiments
  reward_sum : float

PaperTrigger
  branch, mean_reward, runs, hypothesis_id
  serialized with "event": "paper.trigger"

TraceEvent
  seq, kind, branch, hypothesis_id, occupancy, scores, detail
  kind in {pick, dispatch, result, prune, fan-out}

ScheduleReport
  events, paper_triggers, branches, experiments_started, experiments_run,
  follow_ups_enqueued, hypotheses_remaining, stop_reason, elapsed_s
  stop_reason in {queue_empty, max_experiments, max_seconds}
```

`Hypothesis` and `Result` strip and validate ids, copy their payload mapping, and
reject empty ids. `Result.reward` is finite and bounded to `[0, 1]`; UCB1's
bounded-support assumption is the reason, and the same scale gives the `0.7`
paper threshold and `0.2` prune floor a stable meaning. Out-of-range rewards are
rejected, never clamped. Numeric configuration and payload fields reject
booleans, non-numbers, non-finite values, and integers too large for `float`
conversion, raising `SchedulerError` instead of an uncaught overflow.

A branch is the research direction; a hypothesis is one trial inside it. UCB
statistics live in `BranchStats` keyed by branch, not on individual hypotheses.
Initial hypothesis order is preserved inside each branch, and branch insertion
order is the deterministic tie-break. Hypothesis ids are globally unique,
including against follow-ups.

`IterationScheduler` is single-use: a second `run()` raises `SchedulerError`.
This prevents a new budget silently reusing statistics from a previous run.
Checkpointing those statistics is discussed under limitations.

## UCB scoring and pruning

For each branch with at least one completed run:

```text
ucb(branch) = mean_reward(branch) + c * sqrt(ln(total_runs) / runs(branch))
```

`total_runs` is the number of completed experiments across every branch, `c` is
the exploration weight (default `sqrt(2)`), and `mean_reward` is
`reward_sum / runs`. A branch with zero completed runs scores `+inf`, so every
untried branch is scheduled before any tried branch. Once all branches have
been tried, a high mean keeps a branch ahead until its shrinking exploration
bonus lets less-run branches catch up.

The pruning gate is independent of the picker. After each completion, a branch
is marked pruned when `runs >= prune_after_runs` (default `3`) and
`mean_reward < prune_floor` (default `0.2`). Pruning clears that branch's queued
hypotheses, records how many were dropped in the trace, and excludes the branch
from all future picks. In-flight experiments on that branch are still awaited
and counted. A pruned branch is not revived by a later result.

### Choosing a slot

The picker considers queued, unpruned branches. It uses the concurrency guard:

1. If at least one candidate branch has no in-flight run, choose the highest-UCB
   branch among those, breaking ties by branch insertion order.
2. Otherwise every candidate is already busy, so choose the highest-UCB branch
   among all candidates, again with insertion-order ties.
3. Pop the oldest hypothesis from the winning branch.

The guard exists because all untried branches tie at `+inf`; without it, three
slots can all go to one multi-hypothesis branch while other branches wait. It
does not change UCB statistics, which update only on completion, and a branch
with the only work still receives every free slot.

## Asynchronous loop and budgets

`run()` is a coroutine. It fills slots with `asyncio.create_task` and waits on
the in-flight set with `asyncio.wait(..., return_when=FIRST_COMPLETED)`, so the
main loop never blocks on one experiment. Tasks are held in a dictionary for the
whole lifetime; the Python docs explicitly warn that the loop keeps only weak
references to tasks. When multiple tasks finish in one wait, they are processed
in dispatch order, not in set order, so budgets and traces do not depend on
hash iteration.

Two budgets bound the loop:

- `max_experiments` counts dispatched experiments. Once the cap is reached, no
  new task starts, but every in-flight task is awaited and processed.
- `max_seconds` is a wall-clock cap measured with the running event loop's
  `time()`. Once it fires, no new task starts; in-flight tasks drain.
  `elapsed_s` in the report is measured, not synthesized.

Same-phase precedence is experiment cap, then wall clock. The stop reason that
ended dispatch survives draining. Zero budgets are legal and dispatch nothing:
`max_experiments=0` reports `max_experiments`; `max_seconds=0` reports
`max_seconds`. `queue_empty` means no schedulable hypotheses remain and no task
is in flight, including the case where all remaining queued branches were
pruned. `hypotheses_remaining` counts hypotheses still queued after draining,
including follow-ups enqueued during the drain.

A runner exception is a failed experiment, not a scheduler crash: it becomes a
zero-reward `Result` whose trace detail has `failed: true` and an error string,
and it counts toward the experiment budget. A runner that returns a result for
a different hypothesis or branch is a protocol breach and raises
`SchedulerError`. A cancellation or other `BaseException` is not swallowed.
Completed tasks are removed from the in-flight map one at a time immediately
before that result is processed. If an unexpected protocol error escapes while
processing one result, later completed tasks remain tracked and the `finally`
path cancels and gathers every remaining task before re-raising, so sibling
exceptions are retrieved and never orphaned.

## Fan-out: papers and follow-ups

After a branch's statistics are updated:

- **Paper trigger.** If the branch mean is at or above `paper_threshold`
  (default `0.7`) and that branch has never triggered before, one
  `PaperTrigger` is appended. The comparison is `>=`, so reaching exactly
  `0.7` counts. A branch triggers at most once; later results cannot emit a
  second paper event.
- **Follow-up hypotheses.** If an expander is configured and the individual
  result reward is **strictly greater than** `paper_threshold`, the scheduler
  calls `expander(result)`. The spec says "exceeds" for follow-ups, hence `>`.
  Every returned item must be a `Hypothesis` on the same branch with an unused
  id. The whole batch is validated before any item is enqueued; a violation
  raises `SchedulerError` and enqueues nothing.
- Pruning happens before either fan-out. If the result's branch was just pruned,
  no paper trigger and no follow-ups are produced for that result.

The shipped expander produces two decaying follow-ups for any high-yield result:
ids `<parent>.f1` and `<parent>.f2`, same branch, rewards
`max(0, parent_reward - 0.1 * index)`, plus `parent` and incremented
`generation` in the payload. The deterministic runner validates the input
`generation` and echoes it in its result payload, so a second-generation
follow-up reports `generation == 2` rather than resetting the lineage.
High-yield branches therefore stop producing new high-yield generations
naturally; the experiment cap remains the hard bound.

The paper writer from module 54 is not invoked in-process. The trigger list is
the interface: `paper_triggers` is available on `ScheduleReport` and is written
to both JSON artifacts with `"event": "paper.trigger"`. A downstream writer can
read the branch and the triggering result without depending on scheduler
internals.

## Trace and report

Every scheduling decision appends one immutable `TraceEvent`:

| Kind | When | Detail |
| --- | --- | --- |
| `pick` | A branch/hypothesis wins a free slot. | UCB score, queue depth. |
| `dispatch` | The task is created. | Count of experiments started. |
| `result` | A completion is processed. | Reward, branch runs/mean, failure flag/error. |
| `prune` | A branch crosses the prune gate. | Mean, runs, dropped hypotheses. |
| `fan-out` | A trigger and/or follow-ups were produced. | Trigger flag, follow-up count. |

Each event carries a score snapshot for every branch and the current in-flight
occupancy. JSON serialization rounds floats to six decimals, uses sorted keys
and two-space indentation, writes a trailing newline, and rejects non-finite
numbers. `write_json` writes and fsyncs a sibling temporary file before
atomically replacing the target; a failed write leaves the previous JSON intact
and removes the temporary file. An untried branch's `+inf` UCB appears as `null`
in JSON; the field stays `null` rather than emitting non-standard `Infinity`.

The demo's stdout, final report summary, and trace decision digest are
deterministic. Raw event interleaving follows real completion timing; `verify.sh`
therefore compares a canonical digest (event-kind counts, sorted dispatched ids,
pruned branches, trigger branches, follow-up total) rather than raw
`trace.json` bytes. In practice equal-delay demo runs also produce identical
raw traces.

## Deterministic demo

The demo has three branches and eight initial hypotheses. The first wave uses
one slot per branch: calibration reward `0.86`, retrieval `0.12`, decoding
`0.55`. Calibration crosses the paper threshold and expands. Retrieval keeps
producing low results until its third trial prunes it. The experiment cap stops
calibration's follow-up growth after twelve total runs.

Measured stdout:

```text
branch         runs     mean       ucb  status
calibration       7    0.786     1.628  active
retrieval         3    0.100     1.387  pruned
decoding          2    0.605     2.181  active
experiments: 12 run / 12 started
follow-ups enqueued: 10
hypotheses remaining: 6
paper triggers: 1
  calibration: mean=0.860 at cal-1
stop_reason: max_experiments
```

The decoding UCB is greater than calibration's despite fewer runs and a lower
mean: that is the exploration bonus doing its job. The final calibration mean is
`5.50 / 7 = 0.785714`; retrieval is exactly `0.10` and is pruned; decoding is
`0.605`. The trigger is recorded at `cal-1` with mean `0.86`. Ten follow-ups are
enqueued; four are dispatched before the cap and six remain queued.

The demo prose and rewards are synthetic. Nothing here measures research
quality; it measures whether the scheduler's decisions and audit trail are the
ones the mechanism specifies.

## Offline and real-service/GPU boundary

Everything shipped here runs offline after the one-time mypy installation:
tests, the deterministic runner, UCB scoring, pruning, fan-out, budgets, the
demo, and JSON serialization. No runtime code opens a network connection, reads
credentials, calls a model, or requires a GPU.

What is simulated:

- Experiment execution is an `asyncio.sleep` with a fixed reward from the
  hypothesis payload.
- Rewards are hand-authored in the demo, not measured from an experiment.
- The expander is a deterministic decaying function, not a model.
- The paper stage is represented by trigger records; no paper is written.
- Stats are in memory for one scheduler run.

To plug in a real experiment service, implement the `ExperimentRunner` shape and
return a normalized `Result`:

```python
async def run_real(hypothesis: Hypothesis) -> Result:
    outcome = await execute_experiment(hypothesis.payload)  # your service
    reward = score_outcome(outcome)  # normalize to [0, 1]
    return Result(
        hypothesis_id=hypothesis.id,
        branch=hypothesis.branch,
        reward=reward,
        payload={"outcome_id": outcome.id},
    )

scheduler = IterationScheduler(
    hypotheses,
    run_real,
    slots=3,
    max_experiments=20,
    max_seconds=600.0,
    expander=your_expander,
)
report = await scheduler.run()
```

If the real work is CPU-bound or blocking, offload it inside the runner with
`asyncio.to_thread` or a subprocess; a synchronous call blocks the event loop and
therefore the wall-clock budget and every other slot. A GPU path is not provided
because the scheduler does not touch devices; GPU experiments run behind the
same runner contract. A real expander is also a pure function from `Result` to a
sequence of `Hypothesis` objects; it may call a model, but that call belongs
outside the test suite.

## Design decisions

- **UCB1 with a separate prune gate.** The picker explores via the confidence
  bonus; pruning applies an absolute yield floor after a minimum number of
  trials. Mixing the two would make a low-yield branch look artificially
  promising.
- **Branch stats are not stored on hypotheses.** Multiple hypotheses share one
  research direction; duplicating runs/reward sums per hypothesis would create
  inconsistent copies.
- **Unit rewards.** UCB1's bound assumes reward support in `[0, 1]`, and the
  thresholds are meaningful only on that scale. Invalid rewards fail loudly.
- **A concurrency guard.** Untried branches tie at `+inf`. Preferring a branch
  with no in-flight run, when one exists, keeps all slots useful. Normal UCB
  ranking resumes when every candidate is already busy.
- **One paper trigger per branch.** A trigger is a stage boundary, not a
  per-result notification. The branch is marked before the next result arrives.
- **Prune before fan-out.** A branch that just fell below the floor should not
  enqueue new work or claim a paper opportunity from the result that killed it.
- **Sorted completions.** Tasks finish as a set; dispatch order is the stable
  order for processing a batch, and `create_task` strong references are kept for
  the whole run.
- **Measured time, deterministic decisions.** The report carries real elapsed
  time; stdout and decision summaries do not, so verification does not pretend a
  wall-clock measurement is reproducible.
- **Strict JSON.** Scores use `null` instead of `Infinity`; sorted keys and fixed
  rounding make artifacts diffable.
- **Failures are data.** A crashed experiment yields reward zero and a trace
  event rather than taking down the orchestrator; a protocol breach still
  raises.
- **Single-use scheduler.** A new run would otherwise inherit spent exploration
  budget silently. Re-running requires a new scheduler; checkpointing is a
  deliberate extension point, not hidden state.

## Measured results

Measured locally with Python 3.14.10 and mypy 2.4.1:

| Check | Result |
| --- | --- |
| `./verify.sh` | exit 0, twice |
| Test suite | 15 tests, `OK` |
| Strict type check | no issues in 4 source files |
| Demo runs | 12 experiments, `stop_reason="max_experiments"` |
| Branch results | calibration 7 runs / 5.50 sum / 0.785714 mean; retrieval 3 / 0.30 / 0.10 / pruned; decoding 2 / 1.21 / 0.605 |
| Paper triggers | 1, calibration at `cal-1`, mean 0.86 |
| Follow-ups | 10 enqueued, 6 remaining at the cap |
| Trace shape | 42 events: 12 pick, 12 dispatch, 12 result, 5 fan-out, 1 prune |
| Demo wall time | 0.021501 s and 0.021862 s in two timed runs |
| `trace.json` | 709 lines, 14,810 bytes |
| `report.json` | 730 lines, 15,219 bytes |
| Demo determinism | stdout byte-identical; report summary and trace digest equal across runs; raw trace also matched in two observed runs |

The test suite covers an actual three-slot barrier (all three tasks must be
active before any returns), so concurrency is proven rather than inferred from
elapsed time. The wall-clock budget test uses a 25 ms cap and a 60 ms runner and
asserts that the two in-flight experiments finish after the cap before the
report returns.

## Limitations

- **UCB1 assumes stationary bounded rewards.** A branch whose true yield drifts
  over time can be pruned or over-exploited based on stale evidence. Contextual
  or sliding-window variants would change the scorer contract.
- **Scalar rewards only.** Multi-objective results need a Pareto or vector UCB;
  the current picker compares one float.
- **No persistent statistics.** Each scheduler is single-use and keeps UCB stats
  in memory. A restart loses the exploration budget already spent; checkpointing
  would need a schema and a load path.
- **The deterministic scenario is a harness fixture.** The rewards are
  hand-authored. No scientific claim is made about the branches or the paper
  trigger.
- **Paper writing is downstream.** The module emits `paper.trigger` records; it
  does not generate a paper, call module 54, or validate a bibliography.
- **Budget drains can overrun the wall clock.** By design, `max_seconds` stops
  new dispatch but awaits in-flight experiments, so the final report can be
  later than the cap by the duration of those experiments.
- **Pruning is irreversible in a run.** Dropped hypotheses are counted in the
  prune event but not retained for later resumption.
- **The scheduler assumes a cooperative runner.** A blocking coroutine stalls
  the event loop and therefore all slots; real runners must offload blocking
  work. There is no sandbox, timeout, or resource limit inside the scheduler.
- **Raw trace event order is timing-dependent.** The final summary and decision
  digest are the deterministic gate; interleaving of simultaneous completions is
  not a byte-level contract.
- **No GPU or model integration ships here.** Those belong behind the runner and
  expander protocols; their latency, cost, and calibration are outside this
  module.

## References

1. [Iteration Scheduler capstone specification](https://aiengineeringfromscratch.com/learn/capstone-projects/iteration-scheduler) — hypothesis queue, parallel slots, UCB1 formula, prune gate, fan-out shapes, budgets, and trace requirements.
2. [Auer, Cesa-Bianchi & Fischer, *Finite-time Analysis of the Multiarmed Bandit Problem*](https://cesa-bianchi.di.unimi.it/Pubblicazioni/ml-02.pdf) — Machine Learning 47:235–256, 2002. UCB1, the `sqrt(2 ln n / n)` confidence term, and the bounded-reward assumption behind the unit reward contract.
3. [Python 3.14 asyncio documentation: Coroutines and Tasks](https://docs.python.org/3.14/library/asyncio-task.html) — `asyncio.create_task`, strong task references, `asyncio.wait(..., return_when=FIRST_COMPLETED)`, cancellation, and task-group alternatives.
4. [Thananjeyan et al., *Resource Allocation in Multi-armed Bandit Exploration: Overcoming Sublinear Scaling with Adaptive Parallelism*](https://proceedings.mlr.press/v139/thananjeyan21a.html) — ICML/PMLR 139, 2021. Parallel bandit pulls and fixed-deadline allocation, motivating slot concurrency plus an explicit wall-clock cap.

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Pedro Monteiro.
