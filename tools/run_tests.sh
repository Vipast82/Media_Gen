#!/usr/bin/env bash
# Run every mcp/tests/check_*.py with a fresh state folder each (some checks create libraries and fail on a reused
# one). Prints the failures and a count. Usage: bash tools/run_tests.sh [name-filter]
set -uo pipefail
cd "$(dirname "$0")/../mcp/tests"
logs=$(mktemp -d)
pass=0; fail=0
for f in check_*${1:-}*.py; do
    d=$(mktemp -d)
    if STATE_DIR="$d/st" OUTPUT_ROOT="$d/out" timeout 900 python3 "$f" >"$logs/$f.log" 2>&1; then
        pass=$((pass + 1))
    else
        fail=$((fail + 1)); echo "FAIL $f: $(tail -2 "$logs/$f.log" | cut -c1-300)"
    fi
    rm -rf "$d"
done
echo "pass=$pass fail=$fail (logs in $logs)"
[ "$fail" -eq 0 ]
