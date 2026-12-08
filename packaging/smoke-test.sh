#!/bin/sh
# Smoke-test an installed gpuq package. Run as root in a throwaway container (CI).
# EXPECT_GUI=1: the package's recommended / optional GUI dependencies must be importable.
set -eux
gpuq --version
test -x /usr/lib/gpuq/bin/gpuq
test -f /usr/share/applications/io.gpuq.Monitor.desktop
test -f /usr/share/icons/hicolor/scalable/apps/io.gpuq.Monitor.svg

# A real job through the queue, on a fake GPU (CI has none).
export GPUQ_HOME="$(mktemp -d)" GPUQ_FAKE_GPU='{"total_mb": 12288, "used_mb": 512}'
gpuq status
gpuq run --name smoke --vram 1G --util 10 --time 1m -- python3 -c "print('ran through the queue')"
gpuq history | grep smoke

# Per-user setup from a package install: the guard only, no ~/.local/bin link, no
# per-user app entry (the package ships both). su -l: a clean login environment.
useradd -m gpuqtester
su -l gpuqtester -c 'set -e; gpuq install; grep -q /usr/lib/gpuq/pyhook ~/.bashrc;
  test ! -e ~/.local/bin/gpuq; test ! -e ~/.local/share/applications/io.gpuq.Monitor.desktop;
  gpuq doctor || true'

if [ "${EXPECT_GUI:-0}" = 1 ]; then
    python3 -c "
import gi
gi.require_version('Gtk', '4.0'); gi.require_version('Adw', '1')
from gi.repository import Adw, Gtk
v = (Adw.MAJOR_VERSION, Adw.MINOR_VERSION)
print('GTK', Gtk.MAJOR_VERSION, Gtk.MINOR_VERSION, '/ libadwaita', *v)
assert v >= (1, 5), 'gpuq gui needs libadwaita >= 1.5'
"
fi
echo "smoke test passed"
