#!/bin/sh
# Linux packages for ModelDive (x86_64): a .deb and an AppImage. Unsigned. NOT RUN by the
# packaging pass on macOS (recipe only; run on a Linux machine).
#
#   packaging/linux/build_linux.sh deb|appimage|both [OUT_DIR]
#
# Needs: Rust stable, X11/FreeType/fontconfig development packages are NOT needed (the app
# loads them at run time), dpkg-deb for the .deb, appimagetool on PATH for the AppImage
# (https://github.com/AppImage/appimagetool; not downloaded by this script).
# Runtime dependencies: libc6, libx11-6, libxkbcommon0, libfontconfig1, libfreetype6,
# libharfbuzz0b, libssl3 | libssl1.1, curl, openssl;
# recommended: zenity | kdialog, xdg-utils, alsa-utils | pulseaudio-utils.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
NATIVE=$(cd "$HERE/../.." && pwd)
WHAT=${1:-both}
case "$WHAT" in
    deb|appimage|tarball|both|all) ;;
    *) echo "usage: $0 deb|appimage|tarball|both|all [OUT_DIR]" >&2; exit 2 ;;
esac
OUT=${2:-$NATIVE/dist}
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
UNAME_ARCH=$(uname -m)
case "$UNAME_ARCH" in
    x86_64|amd64)
        DEB_ARCH=amd64
        APPIMAGE_ARCH=x86_64
        ;;
    aarch64|arm64)
        DEB_ARCH=arm64
        APPIMAGE_ARCH=aarch64
        ;;
    *)
        echo "unsupported architecture: $UNAME_ARCH" >&2
        exit 1
        ;;
esac

ICONS=""
DEB_STAGE=""
APPDIR=""
TAR_STAGE=""
cleanup() {
    if [ -n "$ICONS" ]; then rm -rf "$ICONS"; fi
    if [ -n "$DEB_STAGE" ]; then rm -rf "$DEB_STAGE"; fi
    if [ -n "$APPDIR" ]; then rm -rf "$APPDIR"; fi
    if [ -n "$TAR_STAGE" ]; then rm -rf "$TAR_STAGE"; fi
}
trap cleanup EXIT HUP INT TERM

VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' "$NATIVE/Cargo.toml" | head -1)
export MODELDIVE_BUILD=${MODELDIVE_BUILD:-$(date -u +%Y%m%d.%H%M)}
(cd "$NATIVE" && CARGO_TARGET_DIR="$TARGET" cargo build --profile dist -p modeldive-cli)
BIN="$TARGET/dist/modeldive"
[ -x "$BIN" ] || { echo "no binary at $BIN" >&2; exit 1; }
"$BIN" --version
ICONS=$(mktemp -d)
"$BIN" icon "$ICONS" >/dev/null
mkdir -p "$OUT"

stage() { # $1 = root
    install -Dm755 "$BIN" "$1/usr/bin/modeldive"
    install -Dm644 "$HERE/modeldive.desktop" "$1/usr/share/applications/modeldive.desktop"
    install -Dm644 "$HERE/modeldive-mime.xml" "$1/usr/share/mime/packages/modeldive.xml"
    for s in 16 32 128 256 512; do
        install -Dm644 "$ICONS/ModelDive.iconset/icon_${s}x${s}.png" "$1/usr/share/icons/hicolor/${s}x${s}/apps/modeldive.png"
    done
    install -Dm644 "$NATIVE/../LICENSE" "$1/usr/share/doc/modeldive/copyright"
}

if [ "$WHAT" = deb ] || [ "$WHAT" = both ] || [ "$WHAT" = all ]; then
    DEB_STAGE=$(mktemp -d)
    stage "$DEB_STAGE"
    mkdir -p "$DEB_STAGE/DEBIAN"
    cat > "$DEB_STAGE/DEBIAN/control" <<CTL
Package: modeldive
Version: $VERSION
Section: devel
Priority: optional
Architecture: $DEB_ARCH
Depends: libc6, libx11-6, libxkbcommon0, libfontconfig1, libfreetype6, libharfbuzz0b, libssl3 | libssl1.1, curl, openssl
Recommends: zenity | kdialog, xdg-utils, alsa-utils | pulseaudio-utils
Maintainer: Afify Enterprises <hello@afify.co>
Description: Look inside machine-learning models
 Reads model files in place and runs them with its own zero-dependency engine.
CTL
    dpkg-deb --build --root-owner-group "$DEB_STAGE" "$OUT/modeldive_${VERSION}_${DEB_ARCH}.deb"
    rm -rf "$DEB_STAGE"
    DEB_STAGE=""
fi

if [ "$WHAT" = appimage ] || [ "$WHAT" = both ] || [ "$WHAT" = all ]; then
    APPDIR="$OUT/ModelDive.AppDir"
    rm -rf "$APPDIR"
    stage "$APPDIR"
    cp "$HERE/modeldive.desktop" "$APPDIR/modeldive.desktop"
    cp "$ICONS/ModelDive.iconset/icon_256x256.png" "$APPDIR/modeldive.png"
    printf '#!/bin/sh\nexec "$(dirname "$(readlink -f "$0")")/usr/bin/modeldive" "$@"\n' > "$APPDIR/AppRun"
    chmod +x "$APPDIR/AppRun"
    APPIMAGE_EXTRACT_AND_RUN=1 ARCH="$APPIMAGE_ARCH" appimagetool --no-appstream "$APPDIR" "$OUT/ModelDive-$VERSION-$APPIMAGE_ARCH.AppImage"
    rm -rf "$APPDIR"
    APPDIR=""
fi

if [ "$WHAT" = tarball ] || [ "$WHAT" = all ]; then
    TAR_STAGE=$(mktemp -d)
    PKG_DIR="$TAR_STAGE/ModelDive-$VERSION-linux-$APPIMAGE_ARCH"
    mkdir -p "$PKG_DIR"
    cp "$BIN" "$PKG_DIR/modeldive"
    cp "$NATIVE/../LICENSE" "$PKG_DIR/LICENSE"
    tar -C "$TAR_STAGE" -czf "$OUT/ModelDive-$VERSION-linux-$APPIMAGE_ARCH.tar.gz" "ModelDive-$VERSION-linux-$APPIMAGE_ARCH"
    rm -rf "$TAR_STAGE"
fi
rm -rf "$ICONS"
ICONS=""
