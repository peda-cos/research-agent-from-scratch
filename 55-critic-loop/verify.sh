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
diff -r "$tmpdir/one" "$tmpdir/two"
echo "CLI demo is byte-identical across two independent output directories."
echo "Verification passed."
