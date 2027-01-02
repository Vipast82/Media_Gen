#!/usr/bin/env bash
# Run every mcp/tests/check_*.py with a fresh state folder each (some checks create libraries and fail on a reused
# one). Prints the failures and a count. Usage: bash tools/run_tests.sh [name-filter]
# JOBS=4 runs four at a time (5.74.0). SKIP="check_a.py check_b.py" leaves files out, and says so.
set -uo pipefail
cd "$(dirname "$0")/../mcp/tests"
logs=$(mktemp -d)
export logs
one() {
    local d; d=$(mktemp -d)
    if STATE_DIR="$d/st" OUTPUT_ROOT="$d/out" timeout 900 python3 "$1" >"$logs/$1.log" 2>&1; then
        echo "$1" >>"$logs/passed"
    else
        echo "$1" >>"$logs/failed"; echo "FAIL $1: $(tail -2 "$logs/$1.log" | cut -c1-300)"
    fi
    rm -rf "$d"
}
export -f one
: >"$logs/passed"; : >"$logs/failed"
for f in check_*${1:-}*.py; do
    case " ${SKIP:-} " in *" $f "*) echo "skipped $f" >&2; continue ;; esac
    printf '%s\0' "$f"
done | xargs -0 -r -n1 -P "${JOBS:-1}" bash -c 'one "$1"' _
pass=$(wc -l <"$logs/passed"); fail=$(wc -l <"$logs/failed")
echo "pass=$pass fail=$fail (logs in $logs)"
[ "$fail" -eq 0 ] && [ "$pass" -gt 0 ]
