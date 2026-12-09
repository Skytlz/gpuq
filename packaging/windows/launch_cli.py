"""Entry point of gpuq.exe (the Windows build)."""
import os
import sys

if os.name == "nt":  # while this exists, the installer asks to close gpuq first (AppMutex in gpuq.iss)
    import ctypes

    _RUNNING = ctypes.WinDLL("kernel32").CreateMutexW(None, False, "gpuq.Running")

from gpuq.cli import main  # noqa: E402

sys.exit(main())
