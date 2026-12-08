"""Linux /proc helpers: liveness with PID-reuse protection, process ancestry."""

from __future__ import annotations

import os
from typing import Iterable, List, Optional


def _stat_fields(pid: int) -> Optional[List[str]]:
    """Fields of /proc/<pid>/stat after the ``(comm)`` field.

    Index 0 is field 3 (state), 1 is ppid, 19 is starttime (field 22).
    """
    try:
        with open("/proc/%d/stat" % pid, "rb") as f:
            data = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return None
    close = data.rfind(")")
    if close < 0:
        return None
    return data[close + 2 :].split()


def start_time(pid: int) -> Optional[int]:
    f = _stat_fields(pid)
    return int(f[19]) if f and len(f) > 19 else None


def parent(pid: int) -> Optional[int]:
    f = _stat_fields(pid)
    return int(f[1]) if f and len(f) > 1 else None


def is_alive(pid: Optional[int], start: Optional[int] = None) -> bool:
    """True if ``pid`` exists, is not a zombie, and (if given) started at ``start``."""
    if not pid:
        return False
    f = _stat_fields(pid)
    if not f or f[0] in ("Z", "X", "x"):
        return False
    if start is not None and len(f) > 19 and int(f[19]) != int(start):
        return False  # the PID was reused by an unrelated process
    return True


def ancestors(pid: int, limit: int = 128) -> List[int]:
    """``pid`` followed by its parent, grandparent, ... up to (excluding) PID 0."""
    chain: List[int] = []
    cur: Optional[int] = pid
    while cur and cur > 0 and len(chain) < limit:
        chain.append(cur)
        if cur == 1:
            break
        cur = parent(cur)
    return chain


def belongs_to(pid: int, roots: Iterable[int]) -> bool:
    """Is ``pid`` one of ``roots`` or a descendant of one of them?"""
    rs = set(r for r in roots if r)
    return bool(rs) and any(p in rs for p in ancestors(pid))


def comm(pid: int) -> str:
    """Short program name. The kernel cuts comm at 15 chars, so a cut name is
    completed from the executable in argv[0] (gnome-remote-de -> gnome-remote-desktop-daemon)."""
    try:
        with open("/proc/%d/comm" % pid, "rb") as f:
            name = f.read().decode("utf-8", "replace").strip()
    except OSError:
        return ""
    if len(name) == 15:
        try:
            with open("/proc/%d/cmdline" % pid, "rb") as f:
                argv0 = f.read().split(b"\0", 1)[0].decode("utf-8", "replace")
        except OSError:
            return name
        base = os.path.basename(argv0.split(" ", 1)[0])
        if base.startswith(name):
            return base
    return name


def cmdline(pid: int) -> str:
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            return f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
    except OSError:
        return ""
