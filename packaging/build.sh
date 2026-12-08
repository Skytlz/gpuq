#!/bin/sh
# Build the .deb and .rpm into dist/ (needs dpkg-deb and rpmbuild; CI runs this on Ubuntu).
#   packaging/build.sh [deb|rpm|all]
set -eu
cd "$(dirname "$0")/.."
WHAT=${1:-all}
VERSION=$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' gpuq/__init__.py)        # 0.1.0rc1 (PEP 440)
PKGVER=$(printf %s "$VERSION" | sed -E 's/(a|b|rc)([0-9]+)$/~\1\2/')           # 0.1.0~rc1: sorts before 0.1.0
mkdir -p dist
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

build_deb() {
    root=$WORK/deb
    sh packaging/install-tree.sh "$root"
    install -Dm644 packaging/deb/copyright "$root/usr/share/doc/gpuq/copyright"
    printf 'gpuq (%s-1) unstable; urgency=medium\n\n  * Release %s.\n\n -- Skytlz <Skytlz@users.noreply.github.com>  %s\n' \
        "$PKGVER" "$VERSION" "$(date -uR -d "@$(git log -1 --format=%ct 2>/dev/null || date +%s)")" \
        | gzip -9n > "$root/usr/share/doc/gpuq/changelog.Debian.gz"
    install -d "$root/DEBIAN"
    install -m755 packaging/deb/postinst packaging/deb/prerm "$root/DEBIAN/"
    size=$(du -sk --exclude=DEBIAN "$root" | cut -f1)
    sed -e "s/@VERSION@/$PKGVER-1/" -e "s/@SIZE@/$size/" packaging/deb/control.in > "$root/DEBIAN/control"
    (cd "$root" && find usr -type f -print0 | sort -z | xargs -0 md5sum) > "$root/DEBIAN/md5sums"
    dpkg-deb --root-owner-group -Zxz --build "$root" "dist/gpuq_${PKGVER}-1_all.deb"
}

build_rpm() {
    top=$WORK/rpm
    mkdir -p "$top/SOURCES"
    tar --exclude=./.git --exclude=./dist --exclude='__pycache__' -czf "$top/SOURCES/gpuq-$VERSION.tar.gz" \
        --transform "s,^\.,gpuq-$VERSION,S" .
    rpmbuild -bb --define "_topdir $top" --define "pkg_version $PKGVER" --define "src_version $VERSION" \
        packaging/rpm/gpuq.spec
    cp "$top"/RPMS/noarch/*.rpm dist/
}

case "$WHAT" in
    deb) build_deb ;;
    rpm) build_rpm ;;
    all) build_deb; build_rpm ;;
    *) echo "usage: $0 [deb|rpm|all]" >&2; exit 2 ;;
esac
(cd dist && sha256sum ./*.deb ./*.rpm 2>/dev/null | sed 's, \./, ,' > SHA256SUMS)
ls -l dist
