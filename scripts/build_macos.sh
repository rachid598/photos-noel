#!/usr/bin/env bash
# Compilation macOS (.app + .dmg) pour l'architecture de la machine courante
# (arm64 = Apple Silicon, x86_64 = Intel).   bash scripts/build_macos.sh
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=$(python3 -c "import photostudio; print(photostudio.__version__)")
ARCH=$(uname -m)
python3 scripts/fetch_models.py
python3 scripts/make_icons.py
pyinstaller packaging/photostudio.spec --noconfirm --clean
APP="dist/PhotoStudio École.app"
QT_QPA_PLATFORM=offscreen "$APP/Contents/MacOS/PhotoStudioEcole" --self-test
# Signature ad hoc (pas de certificat Apple Developer) : voir docs/distribution.md
codesign --force --deep --sign - "$APP" || echo "Signature ad hoc impossible"
NAME="PhotoStudioEcole-${VERSION}-macOS-$([ "$ARCH" = arm64 ] && echo AppleSilicon || echo Intel)"
rm -rf dist/dmg && mkdir -p dist/dmg
cp -R "$APP" dist/dmg/
ln -s /Applications dist/dmg/Applications
hdiutil create -volname "PhotoStudio École" -srcfolder dist/dmg -ov -format UDZO "dist/${NAME}.dmg"
ls -la dist
