#!/usr/bin/env bash
# Build dist/media-gen-v<version>.tar.gz from the tracked files, after checking that no private string is in them.
# The strings to look for are one extended regular expression in scan-patterns.txt at the repo root. That file is not
# tracked (it would match itself): the owner keeps it. Usage: bash tools/package.sh 5.66.0
set -euo pipefail
cd "$(dirname "$0")/.."
ver="${1:?usage: bash tools/package.sh <version>}"
[ -f scan-patterns.txt ] || { echo "scan-patterns.txt is missing: nothing is packaged without the scan"; exit 1; }
pat="$(grep -v '^#' scan-patterns.txt | grep -v '^$' | paste -sd'|')"
[ -n "$pat" ] || { echo "scan-patterns.txt holds no pattern"; exit 1; }
grep -q "SERVER_VERSION = \"$ver\"" mcp/build/server.py || { echo "SERVER_VERSION in mcp/build/server.py is not $ver"; exit 1; }
list=$(mktemp); git ls-files > "$list"
hits=$(grep -v '\.onnx$' "$list" | tr '\n' '\0' | xargs -0 grep -I -l -E "$pat" 2>/dev/null || true)
[ -z "$hits" ] || { echo "private strings in tracked files:"; echo "$hits"; exit 1; }
keys=$(grep -v '\.onnx$' "$list" | tr '\n' '\0' | xargs -0 grep -I -n -E 'PROMPT_LLM_KEY=[^[$" #]' 2>/dev/null || true)
[ -z "$keys" ] || { echo "a PROMPT_LLM_KEY value is in a tracked file:"; echo "$keys" | cut -c1-80; exit 1; }
mkdir -p dist
out="dist/media-gen-v$ver.tar.gz"
# the showcase's demo files (about 45 MB) are for GitHub only; the server does not need them
grep -v '^docs/demos/' "$list" > "$list.pack"
tar czf "$out" -T "$list.pack"
chk=$(mktemp -d); tar xzf "$out" -C "$chk"
hits=$(grep -r -I -l -E "$pat" "$chk" --exclude='*.onnx' || true)
rm -rf "$chk" "$list" "$list.pack"
[ -z "$hits" ] || { rm -f "$out"; echo "private strings in the package:"; echo "$hits"; exit 1; }
echo "$out ($(du -h "$out" | cut -f1)): scans clean"
