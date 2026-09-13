#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"

"$PYTHON" - <<'PY'
import sys

if sys.version_info < (3, 10):
    raise SystemExit("Python 3.10 or newer is required")
print(f"Using Python {sys.version.split()[0]}")
PY

# This module has no third-party runtime or test dependencies, so there is
# nothing to install into a local environment. The gate runs fully offline.
"$PYTHON" -m compileall -q code
"$PYTHON" -m unittest discover -s code/tests -t . -v

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT
"$PYTHON" code/main.py --seed 7 > "$tmpdir/first.txt"
"$PYTHON" code/main.py --seed 7 > "$tmpdir/second.txt"
cmp "$tmpdir/first.txt" "$tmpdir/second.txt"
echo "CLI demo is byte-identical across two runs."
