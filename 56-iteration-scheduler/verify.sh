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

.venv/bin/python - \
    "$tmpdir/one/report.json" "$tmpdir/two/report.json" \
    "$tmpdir/one/trace.json" "$tmpdir/two/trace.json" <<'PY'
import json
import sys
from pathlib import Path

one_report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
two_report = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
one_trace = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
two_trace = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))

for label, report in (("one", one_report), ("two", two_report)):
    elapsed = report.pop("elapsed_s", None)
    if not isinstance(elapsed, (int, float)) or elapsed < 0:
        raise SystemExit(f"{label} report has an invalid elapsed_s")
    report.pop("trace", None)
if one_report != two_report:
    raise SystemExit("deterministic report summary differs between demo runs")


def digest(trace: dict[str, object]) -> dict[str, object]:
    events = trace["events"]
    if not isinstance(events, list):
        raise SystemExit("trace events must be a list")
    kinds: dict[str, int] = {}
    dispatched: list[str] = []
    pruned: list[str] = []
    follow_ups = 0
    for event in events:
        kind = event["kind"]
        kinds[kind] = kinds.get(kind, 0) + 1
        if kind == "dispatch":
            dispatched.append(event["hypothesis_id"])
        if kind == "prune":
            pruned.append(event["branch"])
        if kind == "fan-out":
            follow_ups += int(event["detail"]["follow_ups"])
    triggers = sorted(
        trigger["branch"] for trigger in trace["paper_triggers"]
    )
    return {
        "config": trace["config"],
        "kinds": kinds,
        "dispatched": sorted(dispatched),
        "pruned": sorted(pruned),
        "triggers": triggers,
        "follow_ups": follow_ups,
    }


if digest(one_trace) != digest(two_trace):
    raise SystemExit("trace decision digest differs between demo runs")
print("Demo stdout, report summary, and trace decision digest are deterministic.")
PY

echo "Verification passed."
