"""Admission policy: a pure function of (queue, GPU state, computer's load, policy).

Resources per job: declared VRAM (MiB), declared utilization (% "GPU-Util",
i.e. share of time kernels are running), declared cores and RAM, and declared runtime.
A CPU-only job (``gpu`` false) uses no GPU: it has cores, RAM and a runtime only.

A waiting job *fits* when, together with everything already running:
  * VRAM:  sum(max(declared, measured)) + new <= total - external - headroom
           where "external" is VRAM used by non-queued processes (desktop, ...)
  * util:  sum(declared util) + new <= util_cap        (no time-slicing pile-up)
  * count: running GPU jobs < max_running
  * no exclusive job is running, and the job itself is not exclusive
    (these four count GPU jobs only: a CPU-only job skips them, and an exclusive job
    has the GPU to itself but may run next to CPU-only jobs)
  * cores: sum(max(declared, measured)) + new <= cpu_cap - cores busy outside the queue
    (CPU-only jobs only: a GPU job doesn't wait for cores, since on a busy computer it
    still runs, if slower, and an idle GPU helps no one; its cores count all the same,
    so CPU-only jobs leave them free)
  * RAM:   sum(max(declared, measured)) + new <= total - used outside the queue - mem_headroom
    (cores and RAM only when the computer's load is known: Linux)
Progress guarantee: when nothing queued is running, the head job is always
admitted (even if its estimate exceeds what is free), so the queue never wedges.

Order: the queue position (``queue_pos``, lowest first). A new job is placed after
the last waiting job of equal or higher priority, so without manual moves this is
priority (high first), then FIFO; `gpuq move` changes positions afterwards. Jobs
without a position (queued by an older gpuq) come last, by priority then FIFO.
If the head job does not fit, later jobs may *backfill* (EASY backfilling):
start now only if they fit now *and*
their declared runtime ends before the head job's earliest possible start
("shadow time", computed from running jobs' declared runtimes). A running job with
no runtime estimate is taken never to end: if the head job can't start before one
of those ends, the shadow time is unknown and nothing backfills.
GPU jobs and CPU-only jobs each keep their order among themselves: the first GPU job
that doesn't fit is the head of the GPU jobs, the first CPU-only job that doesn't fit
the head of the CPU-only jobs, and each head may only be backfilled by jobs of its own
kind. Across kinds: a GPU job may pass a waiting CPU-only job (that job waits for cores
or RAM, and a GPU job needs at most a few cores), and a CPU-only job may pass a waiting
GPU job when it ends before that job could start or leaves it the RAM it needs.

Thermal: while the GPU is at/above ``max_temp_c`` no *additional* GPU job starts
next to running ones, so co-scheduling never pushes the card into throttling.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

DEFAULT_CPUS = 1.0  # a job that doesn't say how many cores it keeps busy: one (a GPU job's feeder)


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
    gpu: bool = True             # False: a CPU-only job (no VRAM, no saturation, no GPU slot)
    cpus: Optional[float] = None  # declared cores (None: DEFAULT_CPUS)
    mem_mb: Optional[int] = None  # declared RAM (None: unknown, charged as measured)
    actual_cpus: float = 0.0
    actual_mem_mb: int = 0

    def charge_mb(self) -> int:
        return max(self.vram_mb or 0, self.actual_mb or 0) if self.gpu else 0

    def want_cpus(self) -> float:
        return DEFAULT_CPUS if self.cpus is None else self.cpus

    def charge_cpus(self) -> float:
        return max(self.want_cpus(), self.actual_cpus or 0.0)

    def charge_mem(self) -> int:
        return max(self.mem_mb or 0, self.actual_mem_mb or 0)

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
    cpu_cap: float = 0.0       # cores the queue may fill, outside load included (0: all but CPU_SPARE)
    mem_headroom_mb: int = 4096  # RAM always left free

    @classmethod
    def from_config(cls, cfg: dict) -> "Policy":
        return cls(
            headroom_mb=int(cfg.get("headroom_mb", 512)),
            util_cap=int(cfg.get("util_cap", 100)),
            max_running=int(cfg.get("max_running", 4)),
            max_temp_c=cfg.get("max_temp_c"),
            backfill=bool(cfg.get("backfill", True)),
            cpu_cap=float(cfg.get("cpu_cap", 0) or 0),
            mem_headroom_mb=int(cfg.get("mem_headroom_mb", 4096)),
        )

    def cores(self, ncpu: int) -> float:
        """The cores the queue may fill on a computer with ``ncpu`` logical CPUs."""
        return self.cpu_cap if self.cpu_cap > 0 else float(max(1, ncpu - CPU_SPARE))


CPU_SPARE = 2  # with cpu_cap 0: logical CPUs kept for the desktop and interactive work


@dataclass
class HostLoad:
    """The computer as the scheduler sees it: its CPUs and RAM, and what processes outside
    the queue use of them (cores averaged over the last half minute)."""
    ncpu: int
    outside_cpus: float
    mem_total_mb: int
    outside_mem_mb: int


@dataclass
class Cap:
    """What the queue may hand out in total, running jobs' charges included. None: no limit."""
    vram_mb: int
    cpus: Optional[float] = None
    mem_mb: Optional[int] = None


def host_capacity(host: Optional[HostLoad], policy: Policy) -> Tuple[Optional[float], Optional[int]]:
    """(cores, RAM MiB) the queue may hand out, or (None, None) when the load is unknown."""
    if host is None:
        return None, None
    return (policy.cores(host.ncpu) - host.outside_cpus,
            host.mem_total_mb - host.outside_mem_mb - policy.mem_headroom_mb)


def order(waiting: Iterable[JobView]) -> List[JobView]:
    """Queue order. Must match ``client.WAITING_ORDER`` (the same order in SQL)."""
    return sorted(waiting, key=lambda j: (j.pos is None, j.pos or 0.0, -j.priority, j.submit_ts, j.id))


def queue_capacity_mb(total_mb: int, used_mb: int, running: Iterable[JobView], policy: Policy) -> int:
    """VRAM the queue may hand out in total (running jobs' charges included)."""
    queued_actual = sum(j.actual_mb or 0 for j in running if j.gpu)
    external = max(0, used_mb - queued_actual)
    return total_mb - external - policy.headroom_mb


def _cap(cap, host: Optional[HostLoad] = None, policy: Optional[Policy] = None) -> Cap:
    if isinstance(cap, Cap):
        return cap
    cpus, mem = host_capacity(host, policy) if policy is not None else (None, None)
    return Cap(int(cap), cpus, mem)


class _Load:
    def __init__(self, cap, running: Iterable[JobView], policy: Policy):
        running = list(running)
        self.cap = _cap(cap)
        self.policy = policy
        gpu = [j for j in running if j.gpu]
        self.vram = sum(j.charge_mb() for j in gpu)
        self.util = sum(j.util for j in gpu)
        self.ngpu = len(gpu)
        self.n = len(running)
        self.exclusive = any(j.exclusive for j in gpu)
        self.cpus = sum(j.charge_cpus() for j in running)
        self.mem = sum(j.charge_mem() for j in running)

    def fits(self, j: JobView) -> bool:
        if self.n == 0:
            return True  # progress guarantee
        if j.gpu:  # an exclusive job has the GPU to itself; CPU-only jobs may run beside it
            if self.exclusive or (j.exclusive and self.ngpu > 0) or self.ngpu >= self.policy.max_running:
                return False
            if self.vram + (j.vram_mb or 0) > self.cap.vram_mb or self.util + j.util > self.policy.util_cap:
                return False
        elif self.cap.cpus is not None and self.cpus + j.want_cpus() > self.cap.cpus + 1e-9:
            return False  # (a GPU job doesn't wait for cores)
        if self.cap.mem_mb is not None and self.mem + (j.mem_mb or 0) > self.cap.mem_mb:
            return False
        return True

    def leaves_room(self, j: JobView, head: JobView) -> bool:
        """With ``j`` added, would the cores (if it waits for them) and RAM ``head`` needs
        still be free?"""
        if (not head.gpu and self.cap.cpus is not None
                and self.cpus + j.want_cpus() + head.want_cpus() > self.cap.cpus + 1e-9):
            return False
        if self.cap.mem_mb is not None and self.mem + (j.mem_mb or 0) + (head.mem_mb or 0) > self.cap.mem_mb:
            return False
        return True

    def add(self, j: JobView) -> None:
        if j.gpu:
            self.vram += j.charge_mb()
            self.util += j.util
            self.ngpu += 1
            self.exclusive = self.exclusive or j.exclusive
        self.n += 1
        self.cpus += j.charge_cpus()
        self.mem += j.charge_mem()


def shadow_time(now: float, head: JobView, running: List[JobView], cap, policy: Policy) -> Optional[float]:
    """Earliest time ``head`` fits, assuming running jobs end as declared and jobs without
    a runtime never do (None: not before one of those ends, or never)."""
    if not running:
        return now
    ends = sorted((max(r.expected_end(), now), r.id) for r in running if r.expected_end() is not None)
    remaining = {r.id: r for r in running}
    for t, rid in ends:
        del remaining[rid]
        if _Load(cap, remaining.values(), policy).fits(head):
            return t
    return None


def plan_with_cap(
    now: float,
    running: List[JobView],
    waiting: List[JobView],
    cap,
    temp_c: Optional[float],
    policy: Policy,
) -> List[int]:
    """``cap``: a Cap, or the VRAM (MiB) alone, with no limit on cores and RAM."""
    cap = _cap(cap)
    load = _Load(cap, running, policy)
    hot = temp_c is not None and policy.max_temp_c is not None and temp_c >= policy.max_temp_c
    admitted: List[int] = []
    active = list(running)
    gpu_head: Optional[JobView] = None  # the first GPU job that doesn't fit
    gpu_shadow: Optional[float] = None
    cpu_head: Optional[JobView] = None  # the first CPU-only job that doesn't fit
    cpu_shadow: Optional[float] = None

    def ends_before(j: JobView, t: Optional[float]) -> bool:
        return policy.backfill and j.time_s is not None and t is not None and now + j.time_s <= t

    for j in order(waiting):
        if hot and load.ngpu > 0 and j.gpu:
            continue  # no GPU job starts next to running ones; CPU-only jobs still may
        if load.fits(j):
            if j.gpu:  # GPU jobs pass waiting CPU-only jobs
                if gpu_head is not None and not ends_before(j, gpu_shadow):
                    continue
            else:
                if cpu_head is not None and not ends_before(j, cpu_shadow):
                    continue
                if gpu_head is not None and not (ends_before(j, gpu_shadow) or load.leaves_room(j, gpu_head)):
                    continue
            admitted.append(j.id)
            load.add(j)
            started = copy.copy(j)
            started.start_ts = now
            active.append(started)
        elif j.gpu and gpu_head is None:
            gpu_head = j
            gpu_shadow = shadow_time(now, j, active, cap, policy)
        elif not j.gpu and cpu_head is None:
            cpu_head = j
            cpu_shadow = shadow_time(now, j, active, cap, policy)
    return admitted


def plan(now: float, running: List[JobView], waiting: List[JobView], total_mb: int, used_mb: int,
         temp_c: Optional[float], policy: Policy, host: Optional[HostLoad] = None) -> List[int]:
    """Ids of waiting jobs to admit right now. ``host``: the computer's load (None: unknown,
    so cores and RAM don't limit anything)."""
    cap = _cap(queue_capacity_mb(total_mb, used_mb, running, policy), host, policy)
    return plan_with_cap(now, running, waiting, cap, temp_c, policy)


def simulate(now: float, running: List[JobView], waiting: List[JobView], total_mb: int, used_mb: int,
             policy: Policy, host: Optional[HostLoad] = None) -> Dict[int, Optional[float]]:
    """Estimated start time per waiting job (None = unknowable from estimates).

    Replays ``plan`` forward in time, ending running jobs at their declared
    runtimes. Jobs without a runtime estimate are assumed to never end, so an
    ETA that depends on them is reported as unknown.
    """
    cap = _cap(queue_capacity_mb(total_mb, used_mb, running, policy), host, policy)
    run = [copy.copy(r) for r in running]
    wait = {w.id: copy.copy(w) for w in waiting}
    est: Dict[int, Optional[float]] = {w.id: None for w in waiting}
    t = now
    for _ in range(10 * (len(waiting) + len(running)) + 10):
        for jid in plan_with_cap(t, run, list(wait.values()), cap, None, policy):
            j = wait.pop(jid)
            j.start_ts, j.actual_mb, j.actual_cpus, j.actual_mem_mb = t, 0, 0.0, 0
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
