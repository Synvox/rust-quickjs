#!/usr/bin/env bash
# Run the upstream quickjs test corpus against our qjs CLI.
# Usage: ./run_corpus.sh [corpus_dir] [limit]
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN="$ROOT/target/release/qjs"
CORPUS="${1:-$ROOT/../quickjs/tests}"
LIMIT="${2:-9999}"

[ -x "$BIN" ] || { echo "build first: cargo build --release"; exit 1; }

# portable 10s watchdog (macOS has no `timeout`)
run10() {
  if command -v timeout >/dev/null 2>&1; then
    timeout 10 "$@"
    return $?
  fi
  "$@" &
  local pid=$!
  local n=0
  while kill -0 "$pid" 2>/dev/null; do
    n=$((n+1))
    if [ "$n" -ge 100 ]; then
      kill -9 "$pid" 2>/dev/null
      wait "$pid" 2>/dev/null
      return 124
    fi
    sleep 0.1
  done
  wait "$pid"
  return $?
}

pass=0; fail=0; skip=0
declare -a failures=()

shopt -s nullglob
files=("$CORPUS"/*.js)
for f in "${files[@]:0:LIMIT}"; do
  name="$(basename "$f")"
  case "$name" in
    assert.js|microbench.js) continue ;;
  esac
  # out of scope: std/os modules, BigInt, WeakRef/FinalizationRegistry, async-await
  if grep -qE "qjs:std|qjs:os|from ['\"]std|from ['\"]os|BigInt|WeakRef|FinalizationRegistry|for await|async function|await " "$f" 2>/dev/null; then
    skip=$((skip+1)); continue
  fi
  if run10 "$BIN" "$f" >/dev/null 2>/tmp/qjs_err; then
    pass=$((pass+1))
  else
    fail=$((fail+1))
    msg="$(head -c 200 /tmp/qjs_err | tr '\n' ' ')"
    failures+=("$name :: $msg")
  fi
done

echo "== corpus: pass=$pass fail=$fail skip=$skip =="
for x in "${failures[@]}"; do echo "FAIL $x"; done
[ "$fail" -eq 0 ]
