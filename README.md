# Autonomous Research Agent From Scratch

A collection of 8 tested projects built from scratch, one module per capstone lesson.

Each module has its own `README.md`, `verify.sh`, tests, and a deterministic offline demo.

## Modules

| # | Module | What it demonstrates | Verify |
|---:|---|---|---|
| 50 | [Hypothesis Generator](50-hypothesis-generator/) | A research agent that asks the same question twice is wasting tokens. The trick is forcing each draft to land somewhere new. | `cd 50-hypothesis-generator && ./verify.sh` |
| 51 | [Literature Retrieval](51-literature-retrieval/) | A hypothesis is cheap. Knowing whether someone already proved it is the expensive part. Build the retrieval layer that answers that question before the runner spins up a sandbox. | `cd 51-literature-retrieval && ./verify.sh` |
| 52 | [Experiment Runner](52-experiment-runner/) | The loop is only as honest as its measurements. Build the runner that takes a spec, executes it in a sandboxed subprocess, and emits a json metrics blob the evaluator can trust. | `cd 52-experiment-runner && ./verify.sh` |
| 53 | [Result Evaluator](53-result-evaluator/) | The runner produced numbers. The evaluator decides whether those numbers are an improvement, a regression, or noise. Build the verdict path that turns metrics into a one line conclusion. | `cd 53-result-evaluator && ./verify.sh` |
| 54 | [Paper Writer](54-paper-writer/) | A LaTeX skeleton is a contract between the researcher and the typesetter. If the contract is broken the document does not compile, and the failure is loud. Build the skeleton first, then fill it. | `cd 54-paper-writer && ./verify.sh` |
| 55 | [Critic Loop](55-critic-loop/) | A critic that returns "looks good" the first time is broken. A critic that always returns "needs work" is broken. The interesting critic is the one that converges, and you have to engineer convergence. | `cd 55-critic-loop && ./verify.sh` |
| 56 | [Iteration Scheduler](56-iteration-scheduler/) | A research loop without a scheduler is a queue with delusions. The scheduler is where the loop decides what to stop exploring, and that decision is the whole game. | `cd 56-iteration-scheduler && ./verify.sh` |
| 57 | [End-to-End Research Demo](57-end-to-end-research-demo/) | A demo is the place where every contract you wrote earlier has to compose. If any one of them leaks, the demo is the lesson that catches it. | `cd 57-end-to-end-research-demo && ./verify.sh` |

## Requirements

- Python 3.12+ and `uv` for Python modules
- Node 22+ / Bun 1.4 for TypeScript modules
- No API keys, GPU, or network needed for the test suites

## Verify all

```bash
make verify
```

## References

- Capstone source: https://github.com/rohitg00/ai-engineering-from-scratch/tree/main/phases/19-capstone-projects
