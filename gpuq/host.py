"""The computer's CPU and memory, for admitting CPU-heavy jobs.

Linux reads /proc. Elsewhere nothing is known yet: ``read`` returns None, jobs' usage
reads as 0, and the queue doesn't hold jobs back for cores or RAM.

``GPUQ_FAKE_HOST`` (JSON: ``ncpu``, ``busy`` cores, ``mem_total_mb``, ``mem_avail_mb``)
replaces the machine-wide readings, for tests. Jobs' own usage is always read from their
processes.

A job's CPU is counted over its process tree: each live process's own CPU time plus that
of the children it has already waited for (utime + stime + cutime + cstime), so a child
that exits keeps counting through its parent. Its memory is the tree's private resident
memory (RssAnon + RssShmem): what it can't give back when RAM runs short. Shared library
pages, which every process maps, are left out, so five copies of a program that each map
400 MB of the same libraries aren't charged 2 GB for them.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Set, Tuple

try:
    CLK_TCK = os.sysconf("SC_CLK_TCK")
except (AttributeError, ValueError, OSError):  # Windows
    CLK_TCK = 100

LINUX = os.path.isdir("/proc/self") and os.name != "nt"

# Libraries that size their thread pools from these: `gpuq run --cpus N` sets them to N
# (unless the job sets them itself), so a job keeps to the cores it asked for.
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS")


@dataclass
class HostReading:
    ts: float
    ncpu: int
    mem_total_mb: int
    mem_avail_mb: int
    busy_s: Optional[float] = None    # CPU-seconds spent busy since boot, all CPUs together
    total_s: Optional[float] = None   # CPU-seconds since boot, all CPUs together
    busy_cpus: Optional[float] = None  # cores busy on average since the previous reading (None: unknown)
    psi_some: Optional[float] = None   # % of the last 10 s some task waited for a CPU

    @property
    def mem_used_mb(self) -> int:
        return max(0, self.mem_total_mb - self.mem_avail_mb)


def ncpu() -> int:
    return os.cpu_count() or 1


def _fake() -> Optional[dict]:
    raw = os.environ.get("GPUQ_FAKE_HOST")
    if raw is None:
        return None
    try:
        d = json.loads(raw) if raw.strip() else {}
    except ValueError:
        d = {}
    return d if isinstance(d, dict) else {}


def _cpu_times() -> Optional[Tuple[float, float]]:
    """(busy, total) CPU-seconds since boot over all CPUs, from /proc/stat."""
    try:
        with open("/proc/stat") as f:
            line = f.readline()
    except OSError:
        return None
    parts = line.split()
    if not parts or parts[0] != "cpu":
        return None
    v = [int(x) for x in parts[1:9]]  # user nice system idle iowait irq softirq steal
    while len(v) < 8:
        v.append(0)
    idle = v[3] + v[4]
    total = sum(v)
    return (total - idle) / CLK_TCK, total / CLK_TCK


def _meminfo() -> Optional[Tuple[int, int]]:
    """(MemTotal, MemAvailable) in MiB."""
    vals = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, rest = line.partition(":")
                if k in ("MemTotal", "MemAvailable"):
                    vals[k] = int(rest.split()[0]) // 1024
                    if len(vals) == 2:
                        break
    except (OSError, ValueError, IndexError):
        return None
    if "MemTotal" not in vals:
        return None
    return vals["MemTotal"], vals.get("MemAvailable", vals["MemTotal"])


def _psi_cpu() -> Optional[float]:
    try:
        with open("/proc/pressure/cpu") as f:
            for line in f:
                if line.startswith("some "):
                    for kv in line.split()[1:]:
                        if kv.startswith("avg10="):
                            return float(kv[6:])
    except (OSError, ValueError):
        pass
    return None


def read_raw() -> Optional[HostReading]:
    """One reading of the whole computer (busy_cpus unknown: it takes two)."""
    fake = _fake()
    now = time.time()
    if fake is not None:
        total = int(fake.get("mem_total_mb", 65536))
        return HostReading(ts=now, ncpu=int(fake.get("ncpu", 16)), mem_total_mb=total,
                           mem_avail_mb=int(fake.get("mem_avail_mb", total)),
                           busy_cpus=float(fake.get("busy", 0.0)))
    if not LINUX:
        return None
    times, mem = _cpu_times(), _meminfo()
    if times is None or mem is None:
        return None
    return HostReading(ts=now, ncpu=ncpu(), mem_total_mb=mem[0], mem_avail_mb=mem[1],
                       busy_s=times[0], total_s=times[1], psi_some=_psi_cpu())


def busy_between(a: HostReading, b: HostReading) -> Optional[float]:
    """Cores busy on average from reading ``a`` to the later reading ``b``."""
    if a.busy_s is None or b.busy_s is None or a.total_s is None or b.total_s is None:
        return None
    dt = b.total_s - a.total_s
    if dt <= 0:
        return None
    return max(0.0, min(1.0, (b.busy_s - a.busy_s) / dt)) * b.ncpu


class HostProbe:
    """Readings of the whole computer, with the cores busy since this probe's previous one.
    Never raises."""

    MIN_GAP_S = 0.5   # closer readings say little (the counters tick every 10 ms)
    MAX_GAP_S = 60.0  # an average over longer than this is too old to act on

    def __init__(self) -> None:
        self.prev: Optional[HostReading] = None

    def read(self, settle: float = 0.0) -> Optional[HostReading]:
        """A reading. ``settle``: if the busy cores aren't known from a recent previous
        reading, take a second one this many seconds later to find them."""
        try:
            r = read_raw()
            if r is None or r.busy_cpus is not None:
                return r
            prev = self.prev
            gap = None if prev is None else r.ts - prev.ts
            if gap is not None and self.MIN_GAP_S <= gap <= self.MAX_GAP_S:
                r.busy_cpus = busy_between(prev, r)
                self.prev = r
                return r
            if gap is not None and 0 <= gap < self.MIN_GAP_S:
                r.busy_cpus = prev.busy_cpus  # just read: the same figure, and the base stays
                if r.busy_cpus is not None or settle <= 0:
                    return r
                base = prev
            else:
                base = self.prev = r
                if settle <= 0:
                    return r
            time.sleep(settle)
            r2 = read_raw()
            if r2 is None:
                return r
            r2.busy_cpus = busy_between(base, r2)
            if r2.psi_some is None:
                r2.psi_some = r.psi_some
            self.prev = r2
            return r2
        except Exception:
            return None


# --------------------------------------------------------------- processes


def process_table() -> Dict[int, Tuple[int, int]]:
    """pid -> (parent pid, CPU ticks of it and its waited-for children), every process."""
    table: Dict[int, Tuple[int, int]] = {}
    if not LINUX:
        return table
    try:
        names = os.listdir("/proc")
    except OSError:
        return table
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % name, "rb") as f:
                data = f.read()
        except OSError:
            continue
        close = data.rfind(b")")
        if close < 0:
            continue
        f = data[close + 2 :].split()
        try:  # f[0] is field 3 (state): ppid is field 4, utime..cstime fields 14-17
            table[int(name)] = (int(f[1]), int(f[11]) + int(f[12]) + int(f[13]) + int(f[14]))
        except (IndexError, ValueError):
            continue
    return table


def tree(roots: Iterable[Optional[int]], table: Dict[int, Tuple[int, int]]) -> Set[int]:
    """The live processes among ``roots`` and all their descendants."""
    kids: Dict[int, list] = {}
    for pid, (ppid, _t) in table.items():
        kids.setdefault(ppid, []).append(pid)
    out: Set[int] = set()
    todo = [r for r in roots if r and r in table]
    while todo:
        p = todo.pop()
        if p in out:
            continue
        out.add(p)
        todo.extend(kids.get(p, ()))
    return out


def tree_cpu_s(pids: Iterable[int], table: Dict[int, Tuple[int, int]]) -> float:
    return sum(table[p][1] for p in pids if p in table) / float(CLK_TCK)


def _private_kb(pid: int) -> int:
    try:
        with open("/proc/%d/status" % pid) as f:
            kb = 0
            for line in f:
                if line.startswith(("RssAnon:", "RssShmem:")):
                    kb += int(line.split()[1])
            return kb
    except (OSError, ValueError, IndexError):
        return 0


def tree_mem_mb(pids: Iterable[int]) -> int:
    """Private resident memory of the processes ``pids`` (MiB)."""
    return sum(_private_kb(p) for p in pids) // 1024


def tree_threads(pids: Iterable[int]) -> int:
    n = 0
    for p in pids:
        try:
            n += len(os.listdir("/proc/%d/task" % p))
        except OSError:
            pass
    return n


def run_wait_ns(pids: Iterable[int]) -> Tuple[int, int]:
    """(ns on a CPU, ns ready to run but waiting for one) over every thread of ``pids``
    (/proc/PID/task/TID/schedstat; zeros where the kernel doesn't keep them)."""
    run = wait = 0
    for p in pids:
        try:
            tids = os.listdir("/proc/%d/task" % p)
        except OSError:
            continue
        for t in tids:
            try:
                with open("/proc/%d/task/%s/schedstat" % (p, t)) as f:
                    a = f.read().split()
                run += int(a[0])
                wait += int(a[1])
            except (OSError, ValueError, IndexError):
                continue
    return run, wait


def _program(pid: int) -> str:
    """A short name for what a process runs: a Python script's file, a module (-m), else the program."""
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            argv = [a.decode("utf-8", "replace") for a in f.read().split(b"\0") if a]
    except OSError:
        argv = []
    if argv and os.path.basename(argv[0]).startswith("python"):
        for i, a in enumerate(argv[1:], 1):
            if a == "-m" and i + 1 < len(argv):
                return argv[i + 1]
            if a == "-c":
                return "python -c"
            if not a.startswith("-"):
                return os.path.basename(a)
    try:
        with open("/proc/%d/comm" % pid) as f:
            return f.read().strip()
    except OSError:
        return os.path.basename(argv[0]) if argv else "?"


def _claude_env(pid: int) -> bool:
    """Was ``pid`` started with Claude Code's environment (CLAUDECODE=1)? Programs keep it
    when a session sends them to the background, detached from it (nohup, setsid, a
    daemon's double fork), where the parent processes no longer lead to Claude."""
    try:
        with open("/proc/%d/environ" % pid, "rb") as f:
            return b"\0CLAUDECODE=1\0" in b"\0" + f.read() + b"\0"
    except OSError:  # (gone, or another user's)
        return False


def _in_claude(pid: int, table: Dict[int, Tuple[int, int]]) -> bool:
    """Did a Claude Code session start ``pid``: does it have Claude's environment, or a
    `claude` process among its parents?"""
    if _claude_env(pid):
        return True
    cur, seen = table.get(pid, (0, 0))[0], 0
    while cur > 1 and seen < 64:
        try:
            with open("/proc/%d/comm" % cur) as f:
                if f.read().strip() == "claude":
                    return True
        except OSError:
            return False
        cur, seen = table.get(cur, (0, 0))[0], seen + 1
    return False


def busiest(before: Dict[int, Tuple[int, int]], after: Dict[int, Tuple[int, int]], seconds: float,
            exclude: Set[int], top: int = 6, min_cpus: float = 0.2) -> list:
    """What kept the CPU busy between two process tables ``seconds`` apart, leaving out the
    processes in ``exclude`` (the queue's jobs): programs grouped by what they run and the
    folder they run in, busiest first. Each: {program, cwd, count, cpus, mem_mb, claude}."""
    if seconds <= 0:
        return []
    groups: Dict[Tuple[str, str], dict] = {}
    for pid, (_ppid, ticks) in after.items():
        if pid in exclude or pid not in before:
            continue
        cpus = (ticks - before[pid][1]) / float(CLK_TCK) / seconds
        if cpus < 0.02:
            continue
        try:
            cwd = os.readlink("/proc/%d/cwd" % pid)
        except OSError:
            cwd = "?"
        key = (_program(pid), cwd)
        g = groups.setdefault(key, {"program": key[0], "cwd": cwd, "count": 0, "cpus": 0.0, "mem_mb": 0,
                                    "claude": False, "pids": []})
        g["count"] += 1
        g["cpus"] += cpus
        g["pids"].append(pid)
    out = sorted((g for g in groups.values() if g["cpus"] >= min_cpus), key=lambda g: -g["cpus"])[:top]
    for g in out:
        g["mem_mb"] = tree_mem_mb(g["pids"])
        g["claude"] = any(_in_claude(p, after) for p in g["pids"][:3])
        del g["pids"]
    return out


def thread_env(env: dict, cpus: float) -> Dict[str, str]:
    """Thread-count variables to give a job that asked for ``cpus`` cores: the ones it
    doesn't set itself, and GPUQ_CPUS, always (for `make -j$GPUQ_CPUS`). Whole cores,
    rounded up."""
    n = str(max(1, int(-(-cpus // 1))))
    out = {k: n for k in THREAD_VARS if not env.get(k)}
    out["GPUQ_CPUS"] = n
    return out
