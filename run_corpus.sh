#!/usr/bin/env bash
# Run the upstream quickjs test corpus against our qjs CLI.
# Usage: ./run_corpus.sh [N]   — run first N tests (default: all)
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN="$ROOT/target/release/qjs"
CORPUS="${1:-$ROOT/../quickjs/tests}"
LIMIT="${2:-9999}"

[ -x "$BIN" ] || { echo "build first: cargo build --release"; exit 1; }

pass=0; fail=0; skip=0
declare -a failures=()

shopt -s nullglob
files=("$CORPUS"/*.js)
for f in "${files[@]:0:LIMIT}"; do
  name="$(basename "$f")"
  case "$name" in
    assert.js|microbench.js) continue ;;
  esac
  # tests that print huge output or drive the engine in ways we scope out
  if grep -qE "^(import |export |.*BigInt|.*WeakRef|.*FinalizationRegistry)" "$f" 2>/dev/null; then
    skip=$((skip+1)); continue
  fi
  if timeout 10 "$BIN" "$f" >/dev/null 2>/tmp/qjs_err; then
    pass=$((pass+1))
  else
    fail=$((fail+1))
    msg="$(head -c 160 /tmp/qjs_err | tr '\n' ' ')"
    failures+=("$name :: $msg")
  fi
done

echo "== corpus: pass=$pass fail=$fail skip=$skip =="
for x in "${failures[@]}"; do echo "FAIL $x"; done
[ "$fail" -eq 0 ]
