#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"

"$PYTHON" - <<'PY'
import sys

if sys.version_info < (3, 11):
    raise SystemExit("Python 3.11 or newer is required")
print(f"Using Python {sys.version.split()[0]}")
PY

for lesson in 54-paper-writer 55-critic-loop 56-iteration-scheduler; do
    if [ ! -f "../${lesson}/code/main.py" ]; then
        echo "error: module 57 is the track capstone and imports lessons 54-56; run from the track checkout" >&2
        exit 1
    fi
done

if [ ! -x .venv/bin/python ]; then
    if command -v uv >/dev/null 2>&1; then
        uv venv --python "$PYTHON" .venv
    else
        "$PYTHON" -m venv .venv
    fi
fi

if command -v uv >/dev/null 2>&1; then
    uv pip install --python .venv/bin/python -r requirements-dev.txt
else
    .venv/bin/python -m pip install -q -r requirements-dev.txt
fi

.venv/bin/python -m compileall -q code
.venv/bin/python -m mypy --strict --explicit-package-bases code
.venv/bin/python -m unittest discover -s code/tests -t . -v

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

.venv/bin/python code/main.py --output "$tmpdir/one" > "$tmpdir/one.txt"
.venv/bin/python code/main.py --output "$tmpdir/two" > "$tmpdir/two.txt"
cmp "$tmpdir/one.txt" "$tmpdir/two.txt"

.venv/bin/python - "$tmpdir/one" "$tmpdir/two" <<'PY'
import json
import re
import sys
from pathlib import Path

one = Path(sys.argv[1])
two = Path(sys.argv[2])

for relative in (
    "demo-digest.json",
    "paper/paper.tex",
    "paper/references.bib",
    "paper/manifest.json",
    "reward-chart.png",
):
    if (one / relative).read_bytes() != (two / relative).read_bytes():
        raise SystemExit(f"deterministic artifact differs: {relative}")

report = json.loads((one / "demo-report.json").read_text(encoding="utf-8"))
required = {
    "best_branch",
    "best_reward",
    "critic_result",
    "paper_manifest",
    "scheduler_report",
    "stop_reason",
}
if set(report) != required:
    raise SystemExit(f"demo report keys differ: {sorted(report)}")

scheduler = report["scheduler_report"]
if report["stop_reason"] != "queue_empty" or scheduler["stop_reason"] != "queue_empty":
    raise SystemExit("expected the queue_empty stop reason")
if report["best_branch"] != "distill":
    raise SystemExit(f"unexpected best branch: {report['best_branch']!r}")
if scheduler["experiments_started"] != 6 or scheduler["experiments_run"] != 6:
    raise SystemExit("expected six started and six completed experiments")

critic = report["critic_result"]
if len(critic["trace"]) > 5:
    raise SystemExit("critic exceeded its round budget")
if critic["verdict"] != "target":
    raise SystemExit(f"unexpected critic verdict: {critic['verdict']!r}")

manifest = report["paper_manifest"]
figures = manifest["figures"]
if len(figures) != 1:
    raise SystemExit(f"expected one figure, got {len(figures)}")
figure = figures[0]
if figure["referenced_by"] != ["results"]:
    raise SystemExit("the picked-branch figure must be referenced by results")
if not (one / "paper" / figure["path"]).is_file():
    raise SystemExit("the copied figure is missing")

tex = (one / "paper" / "paper.tex").read_text(encoding="utf-8")
bib = (one / "paper" / "references.bib").read_text(encoding="utf-8")
if r"\includegraphics" not in tex:
    raise SystemExit("the LaTeX output has no figure include")
for key in re.findall(r"\\cite\{([^}]+)\}", tex):
    if f"{{{key}," not in bib:
        raise SystemExit(f"citation key missing from BibTeX: {key}")

if json.loads((one / "paper" / "manifest.json").read_text(encoding="utf-8")) != manifest:
    raise SystemExit("demo report manifest differs from the emitted manifest")

print("Deterministic artifacts, report shape, figure, and citations agree.")
PY

echo "Verification passed."
