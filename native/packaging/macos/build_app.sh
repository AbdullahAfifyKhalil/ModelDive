#!/bin/sh
# Build an unsigned ModelDive.app and a .dmg from the native workspace.
#
#   packaging/macos/build_app.sh [OUT_DIR]          (default: native/dist)
#
# Env: CARGO_TARGET_DIR (default native/target), MODELDIVE_BUILD (build stamp; default
# UTC date-time), SKIP_BUILD=1 (reuse the release binary), NO_DMG=1.
#
# Not signed and not notarised: Gatekeeper will say the app is from an unidentified developer
# (right-click → Open the first time). Signing needs a Developer ID certificate:
#   codesign --deep --options runtime --sign "Developer ID Application: …" ModelDive.app
#   xcrun notarytool submit ModelDive.dmg --keychain-profile … --wait && xcrun stapler staple …
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
NATIVE=$(cd "$HERE/../.." && pwd)
OUT=${1:-$NATIVE/dist}
case "$OUT" in
    /*) ;;
    *) OUT="$(pwd)/$OUT" ;;
esac
TARGET=${CARGO_TARGET_DIR:-$NATIVE/target}
case "$TARGET" in
    /*) ;;
    *) TARGET="$(pwd)/$TARGET" ;;
esac
if [ -d "$TARGET" ]; then
    TARGET=$(cd "$TARGET" && pwd)
fi
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' "$NATIVE/Cargo.toml" | head -1)
STAMP=${MODELDIVE_BUILD:-$(date -u +%Y%m%d.%H%M)}

ICONS=""
STAGE=""
cleanup() {
    if [ -n "$ICONS" ]; then rm -rf "$ICONS"; fi
    if [ -n "$STAGE" ]; then rm -rf "$STAGE"; fi
}
trap cleanup EXIT HUP INT TERM

esc_sed() {
    printf '%s\n' "$1" | sed -e 's/[\\&|]/\\&/g'
}

if [ "${SKIP_BUILD:-}" != 1 ]; then
    (cd "$NATIVE" && MODELDIVE_BUILD="$STAMP" CARGO_TARGET_DIR="$TARGET" cargo build --release -p modeldive-cli)
fi
BIN="$TARGET/release/modeldive"
[ -x "$BIN" ] || { echo "no binary at $BIN" >&2; exit 1; }

APP="$OUT/ModelDive.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$APP/Contents/MacOS/modeldive"
# No `strip` here: on Apple silicon it invalidates the linker's ad-hoc signature and the
# kernel kills the binary (SIGKILL). Strip at link time instead (profile `strip = true`).

if [ -f "$NATIVE/../LICENSE" ]; then
    cp "$NATIVE/../LICENSE" "$APP/Contents/Resources/LICENSE"
fi
if [ -f "$NATIVE/THIRD_PARTY_NOTICES.md" ]; then
    cp "$NATIVE/THIRD_PARTY_NOTICES.md" "$APP/Contents/Resources/THIRD_PARTY_NOTICES.md"
fi

# Icon: drawn by the app itself (studio/src/icon.rs) → .iconset → .icns (iconutil).
ICONS=$(mktemp -d "${TMPDIR:-/tmp}/modeldive-icon.XXXXXX")
"$BIN" icon "$ICONS" >/dev/null
if [ -f "$ICONS/ModelDive.icns" ]; then
    cp "$ICONS/ModelDive.icns" "$APP/Contents/Resources/ModelDive.icns"
else
    echo "warning: iconutil did not make an .icns; the bundle has no icon" >&2
fi
rm -rf "$ICONS"
ICONS=""

VERSION_ESC=$(esc_sed "$VERSION")
STAMP_ESC=$(esc_sed "$STAMP")
sed -e "s|@VERSION@|$VERSION_ESC|g" -e "s|@BUILD@|$STAMP_ESC|g" "$HERE/Info.plist.in" > "$APP/Contents/Info.plist"
printf 'APPL????' > "$APP/Contents/PkgInfo"
plutil -lint "$APP/Contents/Info.plist" >/dev/null
# Bind Info.plist (CFBundleIdentifier = com.afify.modeldive) into an ad-hoc bundle signature so
# macOS LaunchServices, Stage Manager, and WindowManager identify the app cleanly.
codesign --force --deep --sign - "$APP" >/dev/null

# The bundle must start: one real frame, then quit (MODELDIVE_STARTUP_PROBE prints timings).
if [ "${SKIP_LAUNCH_CHECK:-}" != 1 ]; then
    "$APP/Contents/MacOS/modeldive" --version
fi

if [ "${NO_DMG:-}" != 1 ]; then
    DMG="$OUT/ModelDive-$VERSION.dmg"
    STAGE=$(mktemp -d "${TMPDIR:-/tmp}/modeldive-dmg.XXXXXX")
    cp -R "$APP" "$STAGE/"
    ln -s /Applications "$STAGE/Applications"
    rm -f "$DMG"
    hdiutil create -quiet -volname "ModelDive $VERSION" -srcfolder "$STAGE" -fs HFS+ -format UDZO "$DMG"
    rm -rf "$STAGE"
    STAGE=""
    echo "$DMG"
fi
echo "$APP"
