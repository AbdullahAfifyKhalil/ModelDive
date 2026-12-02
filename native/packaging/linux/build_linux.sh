#!/bin/sh
# Linux packages for ModelDive (x86_64): a .deb and an AppImage. Unsigned. NOT RUN by the
# packaging pass on macOS (recipe only; run on a Linux machine).
#
#   packaging/linux/build_linux.sh deb|appimage|both [OUT_DIR]
#
# Needs: Rust stable, X11/FreeType/fontconfig development packages are NOT needed (the app
# loads them at run time), dpkg-deb for the .deb, appimagetool on PATH for the AppImage
# (https://github.com/AppImage/appimagetool; not downloaded by this script).
# Runtime dependencies: libx11-6, libfreetype6, libfontconfig1; optional libpulse0 / libasound2.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
NATIVE=$(cd "$HERE/../.." && pwd)
WHAT=${1:-both}
OUT=${2:-$NATIVE/dist}
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' "$NATIVE/Cargo.toml" | head -1)
export MODELDIVE_BUILD=${MODELDIVE_BUILD:-$(date -u +%Y%m%d.%H%M)}
(cd "$NATIVE" && cargo build --release -p modeldive-cli)
BIN="${CARGO_TARGET_DIR:-$NATIVE/target}/release/modeldive"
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
    install -Dm644 "$NATIVE/THIRD_PARTY_NOTICES.md" "$1/usr/share/doc/modeldive/THIRD_PARTY_NOTICES.md"
    install -Dm644 "$NATIVE/../LICENSE" "$1/usr/share/doc/modeldive/copyright"
}

if [ "$WHAT" = deb ] || [ "$WHAT" = both ]; then
    R=$(mktemp -d)
    stage "$R"
    mkdir -p "$R/DEBIAN"
    cat > "$R/DEBIAN/control" <<CTL
Package: modeldive
Version: $VERSION
Section: devel
Priority: optional
Architecture: amd64
Depends: libx11-6, libfreetype6, libfontconfig1
Recommends: libpulse0 | libasound2
Maintainer: ModelDive maintainers
Description: Look inside machine-learning models
 Reads model files in place and runs them with its own engine.
CTL
    dpkg-deb --build --root-owner-group "$R" "$OUT/modeldive_${VERSION}_amd64.deb"
    rm -rf "$R"
fi

if [ "$WHAT" = appimage ] || [ "$WHAT" = both ]; then
    A="$OUT/ModelDive.AppDir"
    rm -rf "$A"
    stage "$A"
    cp "$HERE/modeldive.desktop" "$A/modeldive.desktop"
    cp "$ICONS/ModelDive.iconset/icon_256x256.png" "$A/modeldive.png"
    printf '#!/bin/sh\nexec "$(dirname "$(readlink -f "$0")")/usr/bin/modeldive" "$@"\n' > "$A/AppRun"
    chmod +x "$A/AppRun"
    ARCH=x86_64 appimagetool "$A" "$OUT/ModelDive-$VERSION-x86_64.AppImage"
fi
rm -rf "$ICONS"
