"""Process helpers: liveness with PID-reuse protection, ancestry, names.

Linux reads /proc (proc_linux.py); Windows uses the Win32 API (winapi.py). A process is
identified by its PID plus its start time, so a reused PID is never mistaken for it.
"""

from __future__ import annotations

import os
import time
from typing import Iterable

if os.name == "nt":
    from .winapi import ancestors, cmdline, is_alive, parent, start_time
    from .winapi import process_name as comm
else:
    from .proc_linux import ancestors, cmdline, comm, is_alive, parent, start_time

__all__ = ["ancestors", "belongs_to", "boot_time", "cmdline", "comm", "is_alive", "parent", "start_time"]


def boot_time() -> float:
    """When the machine last started (Unix time; 0 if unknown). GPUQ_FAKE_BOOT_TIME
    overrides it, for tests. On Windows with Fast Startup, a shutdown that only logs the
    user off and hibernates the system does not change it."""
    fake = os.environ.get("GPUQ_FAKE_BOOT_TIME")
    if fake:
        return float(fake)
    if os.name == "nt":
        import ctypes

        k = ctypes.WinDLL("kernel32")
        k.GetTickCount64.restype = ctypes.c_uint64
        return time.time() - k.GetTickCount64() / 1000.0
    try:
        with open("/proc/stat") as f:
            for line in f:
                if line.startswith("btime "):
                    return float(line.split()[1])
    except (OSError, ValueError):
        pass
    return 0.0


def belongs_to(pid: int, roots: Iterable[int]) -> bool:
    """Is ``pid`` one of ``roots`` or a descendant of one of them?"""
    rs = set(r for r in roots if r)
    return bool(rs) and any(p in rs for p in ancestors(pid))
