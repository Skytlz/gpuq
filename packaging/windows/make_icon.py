"""Make packaging/windows/gpuq.ico from the app's SVG icon.

    python3 packaging/windows/make_icon.py      # needs rsvg-convert (librsvg)

The .ico holds PNG images at the sizes Windows asks for (Explorer, taskbar, Start menu,
installer). Run it again when the SVG changes and commit the result.
"""
import os
import struct
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SVG = os.path.join(HERE, "..", "..", "data", "icons", "hicolor", "scalable", "apps", "io.gpuq.Monitor.svg")
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def ico(pngs):
    """An ICO file from (size, PNG bytes) pairs (PNG entries: Windows Vista and later)."""
    head = struct.pack("<HHH", 0, 1, len(pngs))
    offset = len(head) + 16 * len(pngs)
    entries, data = b"", b""
    for size, png in pngs:
        dim = 0 if size >= 256 else size  # 0 means 256
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png), offset + len(data))
        data += png
    return head + entries + data


def main():
    pngs = []
    with tempfile.TemporaryDirectory() as tmp:
        for size in SIZES:
            out = os.path.join(tmp, "%d.png" % size)
            subprocess.run(["rsvg-convert", "-w", str(size), "-h", str(size), SVG, "-o", out], check=True)
            with open(out, "rb") as f:
                pngs.append((size, f.read()))
    path = os.path.join(HERE, "gpuq.ico")
    with open(path, "wb") as f:
        f.write(ico(pngs))
    print("wrote %s (%d bytes, sizes %s)" % (path, os.path.getsize(path), ", ".join(map(str, SIZES))))


if __name__ == "__main__":
    main()
