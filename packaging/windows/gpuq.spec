# PyInstaller spec for the Windows build (run from the repository root):
#
#     pyinstaller --noconfirm packaging/windows/gpuq.spec
#
# One folder, dist/gpuq, holding:
#   gpuq.exe       the CLI (console program)
#   gpuq-gui.exe   the app (no console window)
#   gpuq/, pyhook/ plain source: the guard that users' own Pythons load through PYTHONPATH
#   data/          the app icon
# plus the Python runtime and the GTK 4 / libadwaita stack the app needs. The flat layout
# (contents_directory=".") keeps that folder the root the code expects when frozen.
import os

ROOT = os.path.abspath(os.path.join(SPECPATH, "..", ".."))


def tree(src, exts):
    """(file, destination folder) pairs for the files under src with these extensions."""
    out = []
    base = os.path.join(ROOT, src)
    for folder, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        rel = os.path.relpath(folder, ROOT)
        out += [(os.path.join(folder, f), rel) for f in files if f.endswith(exts)]
    return out


DATAS = tree("gpuq", (".py", ".css")) + tree("pyhook", (".py",)) + tree("data", (".svg",))
GI = {"gi": {"module-versions": {"Gtk": "4.0", "Gdk": "4.0", "Gsk": "4.0", "Adw": "1"},
             "icons": ["Adwaita", "hicolor"], "themes": ["Adwaita"], "languages": ["en_US"]}}

cli = Analysis([os.path.join(SPECPATH, "launch_cli.py")], pathex=[ROOT], datas=DATAS,
               excludes=["tkinter", "gi"], noarchive=False)
# cairo (pycairo): gi imports it only when it first hands a Cairo context to Python (every
# chart's draw function), so the analysis can't see it.
gui = Analysis([os.path.join(SPECPATH, "launch_gui.py")], pathex=[ROOT], hooksconfig=GI,
               hiddenimports=["cairo"], excludes=["tkinter"], noarchive=False)

cli_exe = EXE(PYZ(cli.pure), cli.scripts, [], exclude_binaries=True, name="gpuq", console=True,
              contents_directory=".")
gui_exe = EXE(PYZ(gui.pure), gui.scripts, [], exclude_binaries=True, name="gpuq-gui", console=False,
              contents_directory=".")
coll = COLLECT(cli_exe, cli.binaries, cli.datas, gui_exe, gui.binaries, gui.datas, name="gpuq")
