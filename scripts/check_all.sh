#!/usr/bin/env bash
# Runs every local check for the native app, in order, and stops at the first failure:
#   1. release build with warnings as errors
#   2. workspace tests (release)
#   3. clippy (warnings as errors)
#   4. cross-checks for Windows (x86_64-pc-windows-msvc) and Linux (x86_64-unknown-linux-gnu),
#      when those std targets are installed (`rustup target add ...`)
#   5. with --parity: the parity suites against the Python reference libraries
#      (needs .venv with torch/transformers; builds tiny random models under native/.work/)
#
# Usage: scripts/check_all.sh [--parity] [--no-cross] [--quick]
#   --quick   debug build + tests only (no clippy, no cross-checks)
# Environment: CARGO (default cargo), PYTHON (default .venv/bin/python), MODELDIVE_SETTINGS_DIR
# (defaults to a scratch folder so tests never touch your real settings).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NATIVE="$ROOT/native"
WORK="$NATIVE/.work/check"
mkdir -p "$WORK/tmp" "$WORK/settings"
export TMPDIR="${TMPDIR_OVERRIDE:-$WORK/tmp}"
export MODELDIVE_SETTINGS_DIR="${MODELDIVE_SETTINGS_DIR:-$WORK/settings}"
CARGO="${CARGO:-cargo}"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"

PARITY=0; CROSS=1; QUICK=0
for a in "$@"; do
  case "$a" in
    --parity) PARITY=1 ;;
    --no-cross) CROSS=0 ;;
    --quick) QUICK=1; CROSS=0 ;;
    -h|--help) sed -n 2,15p "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

step() { printf '\n==> %s\n' "$*"; }
cd "$NATIVE"
# Warnings fail the run, but without RUSTFLAGS=-D warnings (which would rebuild everything and
# keep a second cache): the build output is scanned instead.
no_warnings() {
  local log="$WORK/last.log"
  "$@" 2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || exit "$rc"
  if grep -qE '^warning' "$log"; then echo "FAIL: warnings above" >&2; exit 1; fi
}

if [ "$QUICK" = 1 ]; then
  step "build (debug)"; "$CARGO" build --workspace
  step "tests (debug)"; "$CARGO" test --workspace
  exit 0
fi

step "README tables match the code"
python3 -I "$ROOT/scripts/gen_readme_tables.py" --check

step "build (release, warnings are errors)"
no_warnings "$CARGO" build --release --workspace

step "tests (release)"
"$CARGO" test --release --workspace

step "clippy"
"$CARGO" clippy --release --workspace --all-targets -- -D warnings

if [ "$CROSS" = 1 ]; then
  # Ask the rustc that cargo will use (rustup may be missing, or a different install than the
  # toolchain on PATH): a std target is installed when its rustlib folder exists.
  sysroot="$(rustc --print sysroot 2>/dev/null || true)"
  for t in x86_64-pc-windows-msvc x86_64-unknown-linux-gnu; do
    if [ -n "$sysroot" ] && [ -d "$sysroot/lib/rustlib/$t/lib" ]; then
      step "cargo check --target $t"
      no_warnings "$CARGO" check --release --workspace --target "$t"
    else
      echo "skip $t (rustup target add $t)"
    fi
  done
fi

if [ "$PARITY" = 1 ]; then
  cd "$ROOT"
  if [ ! -x "$PYTHON" ]; then echo "parity: no Python at $PYTHON (set PYTHON=...)" >&2; exit 1; fi
  TINY="$NATIVE/.work/check/tiny"
  step "parity: tiny random models"
  "$PYTHON" -I "$NATIVE/tools/tiny_models.py" "$TINY"
  "$PYTHON" -I "$NATIVE/tools/parity_tiny.py" "$TINY"
  step "parity: GGUF conversion of the tiny models"
  "$PYTHON" -I "$NATIVE/tools/tiny_gguf.py" "$TINY" "$TINY/gguf"
  step "parity: core readers on the test fixtures"
  MODEL_DIRS=()
  for d in "$NATIVE"/crates/engine/tests/fixtures/runners2/*/; do
    case "$(basename "$d")" in tok_*) continue ;; esac
    MODEL_DIRS+=("$d")
  done
  "$PYTHON" -I "$NATIVE/tools/parity.py" "${MODEL_DIRS[@]}"
fi

step "all checks passed"
