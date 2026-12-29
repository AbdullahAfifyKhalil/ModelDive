#!/usr/bin/env bash
# Runs every local check for the native app, in order, and stops at the first failure:
#   1. generated README tables match the code; the headset page's script parses and its
#      placement tests pass (needs node; said when missing)
#   2. release build with warnings as errors
#   3. the CLI and off-screen smoke tests CI runs, and docs/api.md against the built binary
#   4. workspace tests (release)
#   5. clippy (warnings as errors)
#   6. cross-checks for the other systems (Windows x86_64 MSVC, Linux x86_64, macOS arm64), when
#      those std targets are installed (`rustup target add ...`)
# What only CI does: the tests themselves on the other systems, and the Wayland / X11 window probe.
#
# Usage: scripts/check_all.sh [--no-cross] [--quick] [--write-docs]
#   --quick       debug build + tests only (no clippy, no cross-checks)
#   --write-docs  build, rewrite the generated docs (README tables, native/docs/api.md), and stop
# Environment: CARGO (default cargo), MODELDIVE_SETTINGS_DIR
# (defaults to a scratch folder so tests never touch your real settings).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NATIVE="$ROOT/native"
WORK="$NATIVE/.work/check"
mkdir -p "$WORK/tmp" "$WORK/settings"
export TMPDIR="${TMPDIR_OVERRIDE:-$WORK/tmp}"
export MODELDIVE_SETTINGS_DIR="${MODELDIVE_SETTINGS_DIR:-$WORK/settings}"
CARGO="${CARGO:-cargo}"

CROSS=1; QUICK=0; WRITE_DOCS=0
for a in "$@"; do
  case "$a" in
    --no-cross) CROSS=0 ;;
    --quick) QUICK=1; CROSS=0 ;;
    --write-docs) WRITE_DOCS=1 ;;
    -h|--help) sed -n 2,17p "$0"; exit 0 ;;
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

BIN="$NATIVE/target/release/modeldive"
if [ "$WRITE_DOCS" = 1 ]; then
  step "generated docs"
  "$CARGO" build --release -p modeldive-cli
  "$BIN" capabilities --markdown > "$WORK/api.md"
  mv "$WORK/api.md" docs/api.md
  MODELDIVE_WRITE_RUNS=1 "$CARGO" test --release -p modeldive-engine --test upstream_manifest
  python3 -I "$ROOT/scripts/gen_readme_tables.py"
  exit 0
fi

if [ "$QUICK" = 1 ]; then
  step "build (debug)"; "$CARGO" build --workspace
  step "tests (debug)"; "$CARGO" test --workspace
  exit 0
fi

step "README tables match the code"
python3 -I "$ROOT/scripts/gen_readme_tables.py" --check

if command -v node >/dev/null 2>&1; then
  step "headset page script"
  cat crates/studio/src/xr/client/js/*.js | node --check -
  node "$ROOT/scripts/test_xr.mjs"
else
  echo "skip headset page script (node is not installed)"
fi

step "build (release, warnings are errors)"
no_warnings "$CARGO" build --release --workspace

step "smoke tests"
"$BIN" --version | grep '^modeldive '
"$BIN" capabilities --json >/dev/null
rm -f "$WORK/welcome.png"
"$BIN" snapshot - welcome "$WORK/welcome.png" 640x400
test -s "$WORK/welcome.png"

step "docs/api.md matches the binary"
"$BIN" capabilities --markdown > "$WORK/api.md"
if ! cmp -s "$WORK/api.md" docs/api.md; then
  echo "FAIL: native/docs/api.md is out of date; run scripts/check_all.sh --write-docs" >&2
  exit 1
fi

step "tests (release)"
"$CARGO" test --release --workspace

step "clippy"
"$CARGO" clippy --release --workspace --all-targets -- -D warnings

if [ "$CROSS" = 1 ]; then
  # Ask the rustc that cargo will use (rustup may be missing, or a different install than the
  # toolchain on PATH): a std target is installed when its rustlib folder exists.
  sysroot="$(rustc --print sysroot 2>/dev/null || true)"
  host="$(rustc -vV 2>/dev/null | sed -n "s/^host: //p")"
  for t in x86_64-pc-windows-msvc x86_64-unknown-linux-gnu aarch64-apple-darwin; do
    [ "$t" = "$host" ] && continue
    if [ -n "$sysroot" ] && [ -d "$sysroot/lib/rustlib/$t/lib" ]; then
      step "cargo check --target $t"
      no_warnings "$CARGO" check --release --workspace --target "$t"
    else
      echo "skip $t (rustup target add $t)"
    fi
  done
fi

step "all checks passed"
