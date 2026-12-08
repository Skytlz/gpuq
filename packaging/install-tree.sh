#!/bin/sh
# Lay out gpuq under DESTDIR exactly as the distro packages ship it (.deb, .rpm, PKGBUILD):
#   /usr/lib/gpuq/{bin,gpuq,pyhook,data}   the program (bin/gpuq finds the package via realpath)
#   /usr/bin/gpuq                          -> ../lib/gpuq/bin/gpuq
#   desktop entry, app icon, docs.         Licenses are left to each package format.
set -eu
DESTDIR=${1:?usage: install-tree.sh DESTDIR}
SRC=$(cd "$(dirname "$0")/.." && pwd)
LIB=$DESTDIR/usr/lib/gpuq
ICON=data/icons/hicolor/scalable/apps/io.gpuq.Monitor.svg

install -d "$LIB/bin" "$LIB/gpuq/gui" "$LIB/pyhook" "$LIB/$(dirname "$ICON")" "$DESTDIR/usr/bin"
install -m755 "$SRC/bin/gpuq" "$LIB/bin/gpuq"
install -m644 "$SRC"/gpuq/*.py "$LIB/gpuq/"
install -m644 "$SRC"/gpuq/gui/*.py "$SRC/gpuq/gui/style.css" "$LIB/gpuq/gui/"
install -m644 "$SRC/pyhook/sitecustomize.py" "$LIB/pyhook/"
ln -sfn ../gpuq "$LIB/pyhook/gpuq"
install -m644 "$SRC/$ICON" "$LIB/$ICON"
ln -sfn ../lib/gpuq/bin/gpuq "$DESTDIR/usr/bin/gpuq"

install -Dm644 "$SRC/packaging/io.gpuq.Monitor.desktop" "$DESTDIR/usr/share/applications/io.gpuq.Monitor.desktop"
install -Dm644 "$SRC/$ICON" "$DESTDIR/usr/share/icons/hicolor/scalable/apps/io.gpuq.Monitor.svg"
install -Dm644 "$SRC/README.md" "$DESTDIR/usr/share/doc/gpuq/README.md"
install -Dm644 "$SRC/docs/claude-gpu-policy.md" "$DESTDIR/usr/share/doc/gpuq/claude-gpu-policy.md"
