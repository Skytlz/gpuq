"""Process helpers: liveness with PID-reuse protection, ancestry, names.

Linux reads /proc (proc_linux.py); Windows uses the Win32 API (winapi.py). A process is
identified by its PID plus its start time, so a reused PID is never mistaken for it.
"""

from __future__ import annotations

import os
from typing import Iterable

if os.name == "nt":
    from .winapi import ancestors, cmdline, is_alive, parent, start_time
    from .winapi import process_name as comm
else:
    from .proc_linux import ancestors, cmdline, comm, is_alive, parent, start_time

__all__ = ["ancestors", "belongs_to", "cmdline", "comm", "is_alive", "parent", "start_time"]


def belongs_to(pid: int, roots: Iterable[int]) -> bool:
    """Is ``pid`` one of ``roots`` or a descendant of one of them?"""
    rs = set(r for r in roots if r)
    return bool(rs) and any(p in rs for p in ancestors(pid))
