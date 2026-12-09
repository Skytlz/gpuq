"""Admission policy: a pure function of (queue, GPU state, policy).

Resources per job: declared VRAM (MiB), declared utilization (% "GPU-Util",
i.e. share of time kernels are running) and declared runtime.

A waiting job *fits* when, together with everything already running:
  * VRAM:  sum(max(declared, measured)) + new <= total - external - headroom
           where "external" is VRAM used by non-queued processes (desktop, ...)
  * util:  sum(declared util) + new <= util_cap        (no time-slicing pile-up)
  * count: running < max_running
  * nobody exclusive is running, and the job itself is not exclusive
Progress guarantee: when nothing queued is running, the head job is always
admitted (even if its estimate exceeds what is free), so the queue never wedges.

Order: the queue position (``queue_pos``, lowest first). A new job is placed after
the last waiting job of equal or higher priority, so without manual moves this is
priority (high first), then FIFO; `gpuq move` changes positions afterwards. Jobs
without a position (queued by an older gpuq) come last, by priority then FIFO.
If the head job does not fit, later jobs may *backfill* (EASY backfilling):
start now only if they fit now *and*
their declared runtime ends before the head job's earliest possible start
("shadow time", computed from running jobs' declared runtimes). If any running
job has no runtime estimate the shadow time is unknown and nothing backfills.

Thermal: while the GPU is at/above ``max_temp_c`` no *additional* job starts
next to running ones, so co-scheduling never pushes the card into throttling.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional


@dataclass
class JobView:
    id: int
    priority: int = 0
    submit_ts: float = 0.0
    start_ts: Optional[float] = None
    vram_mb: Optional[int] = None
    util: int = 100
    time_s: Optional[float] = None
    exclusive: bool = False
    actual_mb: int = 0
    pos: Optional[float] = None  # queue position (lower first); None: queued by an older gpuq

    def charge_mb(self) -> int:
        return max(self.vram_mb or 0, self.actual_mb or 0)

    def expected_end(self) -> Optional[float]:
        if self.start_ts is None or self.time_s is None:
            return None
        return self.start_ts + self.time_s


@dataclass
class Policy:
    headroom_mb: int = 512
    util_cap: int = 100
    max_running: int = 4
    max_temp_c: Optional[int] = 83
    backfill: bool = True

    @classmethod
    def from_config(cls, cfg: dict) -> "Policy":
        return cls(
            headroom_mb=int(cfg.get("headroom_mb", 512)),
            util_cap=int(cfg.get("util_cap", 100)),
            max_running=int(cfg.get("max_running", 4)),
            max_temp_c=cfg.get("max_temp_c"),
            backfill=bool(cfg.get("backfill", True)),
        )


def order(waiting: Iterable[JobView]) -> List[JobView]:
    """Queue order. Must match ``client.WAITING_ORDER`` (the same order in SQL)."""
    return sorted(waiting, key=lambda j: (j.pos is None, j.pos or 0.0, -j.priority, j.submit_ts, j.id))


def queue_capacity_mb(total_mb: int, used_mb: int, running: Iterable[JobView], policy: Policy) -> int:
    """VRAM the queue may hand out in total (running jobs' charges included)."""
    queued_actual = sum(j.actual_mb or 0 for j in running)
    external = max(0, used_mb - queued_actual)
    return total_mb - external - policy.headroom_mb


class _Load:
    def __init__(self, cap_mb: int, running: Iterable[JobView], policy: Policy):
        running = list(running)
        self.cap = cap_mb
        self.policy = policy
        self.vram = sum(j.charge_mb() for j in running)
        self.util = sum(j.util for j in running)
        self.n = len(running)
        self.exclusive = any(j.exclusive for j in running)

    def fits(self, j: JobView) -> bool:
        if self.n == 0:
            return True  # progress guarantee
        if self.exclusive or j.exclusive or self.n >= self.policy.max_running:
            return False
        return self.vram + (j.vram_mb or 0) <= self.cap and self.util + j.util <= self.policy.util_cap

    def add(self, j: JobView) -> None:
        self.vram += j.charge_mb()
        self.util += j.util
        self.n += 1
        self.exclusive = self.exclusive or j.exclusive


def shadow_time(now: float, head: JobView, running: List[JobView], cap_mb: int, policy: Policy) -> Optional[float]:
    """Earliest time ``head`` fits, assuming running jobs end as declared."""
    ends = []
    for r in running:
        e = r.expected_end()
        if e is None:
            return None
        ends.append((max(e, now), r.id))
    ends.sort()
    remaining = {r.id: r for r in running}
    for t, rid in ends:
        del remaining[rid]
        if _Load(cap_mb, remaining.values(), policy).fits(head):
            return t
    return now


def plan_with_cap(
    now: float,
    running: List[JobView],
    waiting: List[JobView],
    cap_mb: int,
    temp_c: Optional[float],
    policy: Policy,
) -> List[int]:
    load = _Load(cap_mb, running, policy)
    hot = temp_c is not None and policy.max_temp_c is not None and temp_c >= policy.max_temp_c
    admitted: List[int] = []
    active = list(running)
    head: Optional[JobView] = None
    shadow: Optional[float] = None
    for j in order(waiting):
        if hot and load.n > 0:
            break
        if load.fits(j):
            if head is None:
                pass
            elif not (policy.backfill and j.time_s is not None and shadow is not None and now + j.time_s <= shadow):
                continue
            admitted.append(j.id)
            load.add(j)
            started = copy.copy(j)
            started.start_ts = now
            active.append(started)
        elif head is None:
            head = j
            shadow = shadow_time(now, head, active, cap_mb, policy)
    return admitted


def plan(now: float, running: List[JobView], waiting: List[JobView], total_mb: int, used_mb: int,
         temp_c: Optional[float], policy: Policy) -> List[int]:
    """Ids of waiting jobs to admit right now."""
    cap = queue_capacity_mb(total_mb, used_mb, running, policy)
    return plan_with_cap(now, running, waiting, cap, temp_c, policy)


def simulate(now: float, running: List[JobView], waiting: List[JobView], total_mb: int, used_mb: int,
             policy: Policy) -> Dict[int, Optional[float]]:
    """Estimated start time per waiting job (None = unknowable from estimates).

    Replays ``plan`` forward in time, ending running jobs at their declared
    runtimes. Jobs without a runtime estimate are assumed to never end, so an
    ETA that depends on them is reported as unknown.
    """
    cap = queue_capacity_mb(total_mb, used_mb, running, policy)
    run = [copy.copy(r) for r in running]
    wait = {w.id: copy.copy(w) for w in waiting}
    est: Dict[int, Optional[float]] = {w.id: None for w in waiting}
    t = now
    for _ in range(10 * (len(waiting) + len(running)) + 10):
        for jid in plan_with_cap(t, run, list(wait.values()), cap, None, policy):
            j = wait.pop(jid)
            j.start_ts, j.actual_mb = t, 0
            est[jid] = t
            run.append(j)
        if not wait:
            break
        ends = [e for e in (r.expected_end() for r in run) if e is not None]
        if not ends:
            break
        t = max(t, min(ends))
        run = [r for r in run if r.expected_end() is None or r.expected_end() > t]
    return est
