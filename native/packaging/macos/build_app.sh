#!/bin/sh
# Build ModelDive.app and a .dmg from the native workspace.
#
#   packaging/macos/build_app.sh [OUT_DIR]          (default: native/dist)
#
# Env: CARGO_TARGET_DIR (default native/target), MODELDIVE_BUILD (build stamp; default
# UTC date-time), UNIVERSAL=1 (build fat arm64+x86_64 binary via lipo), SKIP_BUILD=1 (reuse
# the dist binary), NO_DMG=1, PACK_DMG_ONLY=1 (package an existing ModelDive.app into a .dmg),
# APPLE_SIGN_IDENTITY (optional Developer ID certificate),
# APPLE_NOTARY_PROFILE (optional notarytool keychain profile).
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
export MACOSX_DEPLOYMENT_TARGET=12.0

ICONS=""
STAGE=""
FAT_DIR=""
APP_ZIP=""
cleanup() {
    if [ -n "$ICONS" ]; then rm -rf "$ICONS"; fi
    if [ -n "$STAGE" ]; then rm -rf "$STAGE"; fi
    if [ -n "$FAT_DIR" ]; then rm -rf "$FAT_DIR"; fi
    if [ -n "$APP_ZIP" ]; then rm -f "$APP_ZIP"; fi
}
trap cleanup EXIT HUP INT TERM

esc_sed() {
    printf '%s\n' "$1" | sed -e 's/[\\&|]/\\&/g'
}

if [ "${UNIVERSAL:-}" = 1 ]; then
    DMG_SUFFIX="-macos-universal"
else
    DMG_SUFFIX=""
fi

APP="$OUT/ModelDive.app"

if [ "${PACK_DMG_ONLY:-}" != 1 ]; then
    if [ "${UNIVERSAL:-}" = 1 ]; then
        if [ "${SKIP_BUILD:-}" != 1 ]; then
            (cd "$NATIVE" && MODELDIVE_BUILD="$STAMP" CARGO_TARGET_DIR="$TARGET" cargo build --profile dist -p modeldive-cli --target aarch64-apple-darwin)
            (cd "$NATIVE" && MODELDIVE_BUILD="$STAMP" CARGO_TARGET_DIR="$TARGET" cargo build --profile dist -p modeldive-cli --target x86_64-apple-darwin)
        fi
        ARM_BIN="$TARGET/aarch64-apple-darwin/dist/modeldive"
        X64_BIN="$TARGET/x86_64-apple-darwin/dist/modeldive"
        [ -x "$ARM_BIN" ] || { echo "no arm64 binary at $ARM_BIN" >&2; exit 1; }
        [ -x "$X64_BIN" ] || { echo "no x86_64 binary at $X64_BIN" >&2; exit 1; }
        FAT_DIR=$(mktemp -d "${TMPDIR:-/tmp}/modeldive-uni.XXXXXX")
        BIN="$FAT_DIR/modeldive"
        lipo -create "$ARM_BIN" "$X64_BIN" -output "$BIN"
        chmod +x "$BIN"
    else
        if [ "${SKIP_BUILD:-}" != 1 ]; then
            (cd "$NATIVE" && MODELDIVE_BUILD="$STAMP" CARGO_TARGET_DIR="$TARGET" cargo build --profile dist -p modeldive-cli)
        fi
        BIN="$TARGET/dist/modeldive"
    fi
    [ -x "$BIN" ] || { echo "no binary at $BIN" >&2; exit 1; }

    rm -rf "$APP"
    mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
    cp "$BIN" "$APP/Contents/MacOS/modeldive"
    # No post-link `strip` here: on Apple silicon it invalidates the linker's ad-hoc signature
    # and the kernel kills the binary (SIGKILL). Symbols are stripped at link time via [profile.dist].

    if [ -f "$NATIVE/../LICENSE" ]; then
        cp "$NATIVE/../LICENSE" "$APP/Contents/Resources/LICENSE"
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
    ENTITLEMENTS="$HERE/entitlements.plist"
    plutil -lint "$ENTITLEMENTS" >/dev/null
    # Bind Info.plist (CFBundleIdentifier = com.afify.modeldive) into the bundle signature so
    # macOS LaunchServices, Stage Manager, and WindowManager identify the app cleanly.
    # Sign inside-out (inner binary first, then outer .app bundle) without deprecated --deep.
    if [ -n "${APPLE_SIGN_IDENTITY:-}" ]; then
        codesign --force --options runtime --entitlements "$ENTITLEMENTS" --timestamp --sign "$APPLE_SIGN_IDENTITY" "$APP/Contents/MacOS/modeldive" >/dev/null
        codesign --force --options runtime --entitlements "$ENTITLEMENTS" --timestamp --sign "$APPLE_SIGN_IDENTITY" "$APP" >/dev/null
    else
        codesign --force --options runtime --entitlements "$ENTITLEMENTS" --sign - "$APP/Contents/MacOS/modeldive" >/dev/null
        codesign --force --options runtime --entitlements "$ENTITLEMENTS" --sign - "$APP" >/dev/null
    fi

    # The bundle must start: verify binary executes cleanly.
    if [ "${SKIP_LAUNCH_CHECK:-}" != 1 ]; then
        "$APP/Contents/MacOS/modeldive" --version
    fi

    # When local notarization profile is set, notarize and staple ModelDive.app before packing .dmg
    # so the extracted .app works completely offline under Gatekeeper.
    if [ -n "${APPLE_SIGN_IDENTITY:-}" ] && [ -n "${APPLE_NOTARY_PROFILE:-}" ]; then
        APP_ZIP=$(mktemp "${TMPDIR:-/tmp}/modeldive-app.XXXXXX.zip")
        rm -f "$APP_ZIP"
        ditto -c -k --keepParent "$APP" "$APP_ZIP"
        xcrun notarytool submit "$APP_ZIP" --keychain-profile "$APPLE_NOTARY_PROFILE" --wait
        xcrun stapler staple "$APP"
        rm -f "$APP_ZIP"
        APP_ZIP=""
    fi
fi

if [ "${NO_DMG:-}" != 1 ]; then
    [ -d "$APP" ] || { echo "no app bundle at $APP" >&2; exit 1; }
    DMG="$OUT/ModelDive-$VERSION$DMG_SUFFIX.dmg"
    STAGE=$(mktemp -d "${TMPDIR:-/tmp}/modeldive-dmg.XXXXXX")
    ditto "$APP" "$STAGE/ModelDive.app"
    ln -s /Applications "$STAGE/Applications"
    rm -f "$DMG"
    hdiutil create -quiet -volname "ModelDive $VERSION" -srcfolder "$STAGE" -fs HFS+ -format UDZO "$DMG"
    if [ -n "${APPLE_SIGN_IDENTITY:-}" ]; then
        codesign --force --timestamp --sign "$APPLE_SIGN_IDENTITY" "$DMG" >/dev/null
        if [ -n "${APPLE_NOTARY_PROFILE:-}" ]; then
            xcrun notarytool submit "$DMG" --keychain-profile "$APPLE_NOTARY_PROFILE" --wait
            xcrun stapler staple "$DMG"
        fi
    fi
    rm -rf "$STAGE"
    STAGE=""
    echo "$DMG"
fi
echo "$APP"
