"""Queue operations shared by the CLI and the CUDA-init guard."""

from __future__ import annotations

import json
import math
import os
import signal
import sqlite3
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple, Union

from . import config, energy_repair, host, metrics, procs
from .db import DB
from .energy import day_of, day_start, hour_start, split_days, split_hours
from .nvml import GpuSnapshot, get_probe
from .scheduler import HostLoad, JobView, Policy, host_capacity, plan, simulate
from .units import fmt_cpus, fmt_mb

TERMINAL = ("done", "failed", "cancelled", "lost", "interrupted")

# Two boot times closer than this are the same boot (Windows derives it from an uptime).
BOOT_SLACK_S = 60.0
PARKED_NOTE = "its gpuq process ended while it waited; it restarts when the queue is started"

# The queue order in SQL: must match scheduler.order(). Jobs without a position were
# queued by an older gpuq (still loaded in a long-running process); they go last.
WAITING_ORDER = "queue_pos IS NULL, queue_pos, priority DESC, submit_ts, id"


class QueueError(ValueError):
    """A queue operation that can't be done (no such job, not waiting, bad position)."""


def log(msg: str) -> None:
    if os.environ.get("GPUQ_QUIET") != "1":
        sys.stderr.write("[gpuq] %s\n" % msg)
        sys.stderr.flush()


def in_claude() -> bool:
    return os.environ.get("CLAUDECODE") == "1"


def _view(row: sqlite3.Row, actual_mb: int = 0, actual_cpus: float = 0.0, actual_mem_mb: int = 0) -> JobView:
    return JobView(
        id=row["id"],
        priority=row["priority"],
        submit_ts=row["submit_ts"],
        start_ts=row["start_ts"],
        vram_mb=row["vram_mb"],
        util=row["util"],
        time_s=row["time_s"],
        exclusive=bool(row["exclusive"]),
        actual_mb=actual_mb,
        pos=row["queue_pos"],
        gpu=bool(row["gpu"]),
        cpus=row["cpus"],
        mem_mb=row["mem_mb"],
        actual_cpus=actual_cpus or 0.0,
        actual_mem_mb=actual_mem_mb or 0,
    )


def _running_view(row: sqlite3.Row, actual_mb: Optional[int] = None) -> JobView:
    """A running job, charged what it uses when that's more than it declared."""
    return _view(row, row["cur_vram_mb"] or 0 if actual_mb is None else actual_mb,
                 row["cur_cpus"] or 0.0, row["cur_mem_mb"] or 0)


def _waiting(c: sqlite3.Connection) -> List[sqlite3.Row]:
    return c.execute("SELECT id, priority, queue_pos FROM jobs WHERE state='waiting' ORDER BY " + WAITING_ORDER).fetchall()


def _renumber(c: sqlite3.Connection, ids: List[int]) -> None:
    """Give the waiting jobs ``ids`` the positions 1..n, in that order."""
    for pos, jid in enumerate(ids, 1):
        c.execute("UPDATE jobs SET queue_pos=? WHERE id=? AND queue_pos IS NOT ?", (float(pos), jid, float(pos)))


def _not_waiting(row: Optional[sqlite3.Row]) -> QueueError:
    return QueueError("no such job" if row is None else "already %s" % row["state"])


def _add_note(c: sqlite3.Connection, job_id: int, text: str) -> None:
    c.execute(
        """UPDATE jobs SET note = CASE WHEN COALESCE(note, '') = '' THEN :t
                                       WHEN instr(note, :t) > 0 THEN note
                                       ELSE note || '; ' || :t END
           WHERE id = :id""",
        {"t": text, "id": job_id},
    )


# ------------------------------------------------- restarting a waiting job
# `gpuq run` saves what it takes to start its command again: if the gpuq process holding
# a waiting job ends (shutdown, logout, a closed terminal, a kill), the job is parked
# rather than lost, and `gpuq resume` starts a new holder for it. The environment can
# hold secrets, so the file is the user's alone, and it is deleted once the job starts.


def spec_path(job_id: int) -> str:
    return os.path.join(config.home(), "jobs", "%d.json" % job_id)


def save_spec(job_id: int, spec: dict) -> None:
    path = spec_path(job_id)
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    fd = os.open(path + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(spec, f)
    os.replace(path + ".tmp", path)


def load_spec(job_id: int) -> Optional[dict]:
    try:
        with open(spec_path(job_id)) as f:
            spec = json.load(f)
        return spec if isinstance(spec, dict) and spec.get("argv") else None
    except (OSError, ValueError):
        return None


def drop_spec(job_id: int) -> None:
    try:
        os.unlink(spec_path(job_id))
    except OSError:
        pass


def _qs_get(c: sqlite3.Connection, key: str) -> Optional[str]:
    row = c.execute("SELECT value FROM queue_state WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def _qs_set(c: sqlite3.Connection, key: str, value: Optional[str]) -> None:
    if value is None:
        c.execute("DELETE FROM queue_state WHERE key=?", (key,))
    else:
        c.execute("INSERT OR REPLACE INTO queue_state (key, value) VALUES (?, ?)", (key, value))


def _set_paused(c: sqlite3.Connection, reason: str) -> bool:
    """Pause the queue (reason: user | restart). False if it already was."""
    if _qs_get(c, "paused") == "1":
        return False
    _qs_set(c, "paused", "1")
    _qs_set(c, "paused_since", repr(time.time()))
    _qs_set(c, "paused_reason", reason)
    return True


def _job_alive(row: sqlite3.Row) -> bool:
    return procs.is_alive(row["pid"], row["pid_start"]) or (
        bool(row["child_pid"]) and procs.is_alive(row["child_pid"], row["child_start"])
    )


def _attribute(snap: GpuSnapshot, running: List[sqlite3.Row]) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Map GPU processes to running jobs' process trees.

    Returns (VRAM MiB per job id, job id per GPU pid that belongs to a job).
    """
    roots = {}
    for r in running:
        for p in (r["pid"], r["child_pid"]):
            if p:
                roots[p] = r["id"]
    usage: Dict[int, int] = {r["id"]: 0 for r in running}
    owner: Dict[int, int] = {}
    for gpu_pid, mb in snap.procs.items():
        for anc in procs.ancestors(gpu_pid):
            if anc in roots:
                usage[roots[anc]] += mb
                owner[gpu_pid] = roots[anc]
                break
    return usage, owner


SAMPLE_EVERY_S = 2.0
SAMPLE_RETENTION_DAYS = 30
GPU_SAMPLE_EVERY_S = 5.0          # the whole GPU (gpu_samples), for the app's long chart ranges
GPU_SAMPLE_KEEP_S = 25 * 3600     # a full 24 h window, and some


ENERGY_GAP_S = 30.0  # without an energy counter, power is integrated over gaps up to this long only
ENERGY_STALE_S = 5.0  # a counter this many seconds' worth of power below the last one counted: an older reading
ENERGY_MAX_W = 1000.0  # the most power a GPU is taken to draw when it doesn't report its limit
ENERGY_HOURS_KEEP_S = 32 * 86400


def _account_energy(c: sqlite3.Connection, snap: GpuSnapshot, running: List[sqlite3.Row],
                    weights: Dict[int, float]) -> None:
    """Add the GPU energy used since the previous pass (by any client) to the day's total
    and to the running jobs.

    The energy counter keeps counting while no gpuq process is around, so its difference
    covers any gap; it restarts with the driver (a reboot), and then counts from there.
    Without a counter, the power reading is integrated over short gaps only. Jobs running
    together split the energy by ``weights`` (their SM %), equally when there are none;
    each gets only the part of the span since it started. No pass counts more than the GPU
    could draw at its power limit (or ENERGY_MAX_W) over the span, or over a minute.

    Clients read the GPU outside the lock, so readings can be counted out of order: one
    that is older than the last one counted, by its time or by its counter, is ignored.
    (A counter a little below the last one is such a reading, not a restart: counting it as
    a restart added the whole counter, megajoules, each time.)
    """
    now = snap.ts
    last_ts = _qs_get(c, "energy_ts")
    last_ts = float(last_ts) if last_ts else None
    if last_ts is not None and now <= last_ts:
        return  # read before another client's newer reading was counted
    max_w = snap.power_limit_w if snap.power_limit_w and snap.power_limit_w > 0 else ENERGY_MAX_W
    last_e = _qs_get(c, "energy_mj")
    joules = 0.0
    if snap.energy_mj is not None:
        if last_e is not None and last_ts is not None:
            diff = snap.energy_mj - int(last_e)
            if diff < 0 and -diff <= max_w * ENERGY_STALE_S * 1000:
                return  # read before the last one counted, though stamped later
            joules = (diff if diff >= 0 else snap.energy_mj) / 1000.0
        _qs_set(c, "energy_mj", str(snap.energy_mj))
    elif snap.power_w is not None:
        if last_ts is not None and 0 < now - last_ts <= ENERGY_GAP_S:
            joules = snap.power_w * (now - last_ts)
        _qs_set(c, "energy_mj", None)
    else:
        return
    _qs_set(c, "energy_ts", repr(now))
    if joules <= 0 or last_ts is None or now <= last_ts:
        return
    span = now - last_ts
    # (a backstop: never megajoules again. The counter moves in steps, so short spans get a minute's room.)
    joules = min(joules, 1.5 * max_w * max(span, 60.0))
    to_jobs = 0.0
    if running:
        w = {r["id"]: max(0.0, float(weights.get(r["id"]) or 0)) for r in running}
        total = sum(w.values())
        for r in running:
            share = w[r["id"]] / total if total > 0 else 1.0 / len(running)
            ran = (now - max(last_ts, r["start_ts"] or last_ts)) / span
            part = joules * share * max(0.0, min(1.0, ran))
            if part > 0:
                c.execute("UPDATE jobs SET energy_j = COALESCE(energy_j, 0) + ? WHERE id=?", (part, r["id"]))
                to_jobs += part
    for day, frac in split_days(last_ts, now):
        c.execute(
            """INSERT INTO energy_days (day, gpu_j, jobs_j) VALUES (?, ?, ?)
               ON CONFLICT(day) DO UPDATE SET gpu_j = gpu_j + excluded.gpu_j, jobs_j = jobs_j + excluded.jobs_j""",
            (day, joules * frac, to_jobs * frac),
        )
    for hour, frac in split_hours(last_ts, now):
        _add_hour(c, hour, joules * frac, to_jobs * frac)
    _hours_follow_day(c, now)
    # A gpuq process from before this fix, still running, can still add a whole counter: an
    # hour holding more than the card can draw is rebuilt from the samples (energy_repair).
    if c.execute("SELECT 1 FROM energy_hours WHERE gpu_j > ? LIMIT 1",
                 (max_w * 3600 * energy_repair.IMPOSSIBLE,)).fetchone():
        energy_repair.repair(c, max_w)
    c.execute("DELETE FROM energy_hours WHERE hour < ?", (now - ENERGY_HOURS_KEEP_S,))


def _add_hour(c: sqlite3.Connection, hour: int, gpu_j: float, jobs_j: float) -> None:
    c.execute(
        """INSERT INTO energy_hours (hour, gpu_j, jobs_j) VALUES (?, ?, ?)
           ON CONFLICT(hour) DO UPDATE SET gpu_j = gpu_j + excluded.gpu_j, jobs_j = jobs_j + excluded.jobs_j""",
        (hour, gpu_j, jobs_j),
    )


def _hours_follow_day(c: sqlite3.Connection, now: float) -> None:
    """Keep today's hours adding up to today's total. Energy counted before there were
    hours, or by a gpuq that keeps days only (a process started before an update), goes
    to the current hour."""
    day = c.execute("SELECT gpu_j, jobs_j FROM energy_days WHERE day=?", (day_of(now),)).fetchone()
    if day is None:
        return
    hours = c.execute("SELECT COALESCE(SUM(gpu_j), 0), COALESCE(SUM(jobs_j), 0) FROM energy_hours WHERE hour >= ?",
                      (int(day_start(now)),)).fetchone()
    more_gpu, more_jobs = day[0] - hours[0], day[1] - hours[1]
    if more_gpu > 0.5 or more_jobs > 0.5:
        _add_hour(c, hour_start(now), max(0.0, more_gpu), max(0.0, more_jobs))


def _record_gpu(c: sqlite3.Connection, snap: GpuSnapshot, queued_mb: int) -> None:
    """At most one GPU-wide sample every GPU_SAMPLE_EVERY_S, whichever client records it."""
    gap = GPU_SAMPLE_EVERY_S - 0.25
    cur = c.execute(
        """INSERT INTO gpu_samples (ts, util, used_mb, queued_mb, temp_c, power_w)
           SELECT ?, ?, ?, ?, ?, ? WHERE NOT EXISTS
             (SELECT 1 FROM gpu_samples WHERE ts > ? AND ts < ?)""",
        (snap.ts, snap.util, snap.used_mb, queued_mb, snap.temp_c, snap.power_w, snap.ts - gap, snap.ts + gap),
    )
    if cur.rowcount:
        c.execute("DELETE FROM gpu_samples WHERE ts < ?", (snap.ts - GPU_SAMPLE_KEEP_S,))


# ----------------------------------------------------------- cores and RAM
OUTSIDE_TAU_S = 30.0       # the load outside the queue is averaged over about this long
JOB_CPU_TAU_S = 10.0       # a job's cores, likewise
MEASURE_EVERY_S = 1.0      # jobs' process trees are read at most this often, whichever client does it
OUTSIDE_STALE_S = 15.0     # an average older than this is renewed before it is used
HOST_SAMPLE_EVERY_S = 5.0  # host_samples, like gpu_samples
HOST_SAMPLE_KEEP_S = 25 * 3600


def _ewma(prev: Optional[float], x: float, dt: float, tau: float) -> float:
    if prev is None or dt <= 0:
        return x
    return prev + (x - prev) * (1.0 - math.exp(-min(dt, 10 * tau) / tau))


def _job_pids(row: sqlite3.Row, table: Dict[int, Tuple[int, int]]) -> set:
    roots = [p for p, st in ((row["pid"], row["pid_start"]), (row["child_pid"], row["child_start"]))
             if p and procs.is_alive(p, st)]
    return host.tree(roots, table)


def _measure_jobs(c: sqlite3.Connection, running: List[sqlite3.Row], now: float,
                  force: bool = False) -> Dict[int, Tuple[float, int]]:
    """Read the running jobs' process trees (at most every MEASURE_EVERY_S, by any client,
    unless ``force``): their cores, CPU time and memory go into their rows. Returns
    {job id: (cores, RAM MiB)} for every running job, as measured or as last stored."""
    out = {r["id"]: (r["cur_cpus"] or 0.0, r["cur_mem_mb"] or 0) for r in running}
    if not running or not host.LINUX:
        return out
    last = _qs_get(c, "jobs_measured_ts")
    if not force and last is not None and 0 <= now - float(last) < MEASURE_EVERY_S:
        return out
    _qs_set(c, "jobs_measured_ts", repr(now))
    table = host.process_table()
    trees = {r["id"]: _job_pids(r, table) for r in running}
    for r in running:
        pids = trees[r["id"]]
        if not pids or any(o != r["id"] and pids <= t for o, t in trees.items() if len(t) > len(pids)):
            continue  # started inside another job (`gpuq run` or the guard in its tree): counted there
        raw, mem = host.tree_cpu_s(pids, table), host.tree_mem_mb(pids)
        cur, used = r["cur_cpus"], r["cpu_s"] or 0.0
        last_raw, last_ts = r["cpu_raw_s"], r["cpu_raw_ts"]
        if last_raw is not None and last_ts is not None and now - last_ts < 0.2 and not force:
            continue
        if last_raw is not None and last_ts is not None and now > last_ts:
            # A process that left the tree (reparented when its parent died) takes its
            # time with it: never count backwards.
            used_now = max(0.0, raw - last_raw)
            cur = _ewma(cur, used_now / (now - last_ts), now - last_ts, JOB_CPU_TAU_S)
            used += used_now
        # The first reading is the baseline: what the processes used before the job
        # started (the guard's program before its first CUDA use, gpuq's own wait) isn't the job's.
        c.execute(
            """UPDATE jobs SET cpu_raw_s=?, cpu_raw_ts=?, cur_cpus=?, cpu_s=?, cur_mem_mb=?,
                   peak_mem_mb=MAX(COALESCE(peak_mem_mb, 0), ?) WHERE id=?""",
            (raw, now, cur, used, mem, mem, r["id"]),
        )
        out[r["id"]] = (cur or 0.0, mem)
    return out


def _baseline(c: sqlite3.Connection, ids: List[int], now: float) -> None:
    """Jobs that have just started: what their processes used before (gpuq's own wait, the
    guard's program before its first CUDA use) isn't theirs, so it is read now, as the base."""
    if ids and host.LINUX:
        rows = c.execute("SELECT * FROM jobs WHERE state='running' AND cpu_raw_ts IS NULL AND id IN (%s)"
                         % ",".join("?" * len(ids)), list(ids)).fetchall()
        if rows:
            _measure_jobs(c, rows, now, force=True)


def _host_load(c: sqlite3.Connection, hr: Optional[host.HostReading],
               jobs_now: Dict[int, Tuple[float, int]]) -> Optional[HostLoad]:
    """The load outside the queue: what the whole computer uses less what the queue's jobs
    use. Cores are averaged over OUTSIDE_TAU_S in queue_state, shared by every client, so
    one busy second doesn't hold a job back and one quiet second doesn't let a pile start."""
    if hr is None:
        return None
    q_cpus = sum(v[0] for v in jobs_now.values())
    q_mem = sum(v[1] for v in jobs_now.values())
    avg = _qs_get(c, "outside_cpus")
    avg = float(avg) if avg is not None else None
    if hr.busy_cpus is not None:
        ts = _qs_get(c, "outside_ts")
        dt = hr.ts - float(ts) if ts is not None else None
        if avg is None or dt is None or dt >= 0.5:
            avg = _ewma(avg, max(0.0, hr.busy_cpus - q_cpus), dt or 0.0, OUTSIDE_TAU_S)
            _qs_set(c, "outside_cpus", repr(avg))
            _qs_set(c, "outside_ts", repr(hr.ts))
        _record_host(c, hr, q_cpus, q_mem)
    return HostLoad(ncpu=hr.ncpu, outside_cpus=avg or 0.0, mem_total_mb=hr.mem_total_mb,
                    outside_mem_mb=max(0, hr.mem_used_mb - q_mem))


def _record_host(c: sqlite3.Connection, hr: host.HostReading, q_cpus: float, q_mem: int) -> None:
    gap = HOST_SAMPLE_EVERY_S - 0.25
    cur = c.execute(
        """INSERT INTO host_samples (ts, ncpu, busy_cpus, queued_cpus, mem_total_mb, mem_used_mb, queued_mem_mb)
           SELECT ?, ?, ?, ?, ?, ?, ? WHERE NOT EXISTS
             (SELECT 1 FROM host_samples WHERE ts > ? AND ts < ?)""",
        (hr.ts, hr.ncpu, hr.busy_cpus, q_cpus, hr.mem_total_mb, hr.mem_used_mb, q_mem, hr.ts - gap, hr.ts + gap),
    )
    if cur.rowcount:
        c.execute("DELETE FROM host_samples WHERE ts < ?", (hr.ts - HOST_SAMPLE_KEEP_S,))


def _summarize(c: sqlite3.Connection, job_id: int) -> None:
    """Fold a job's usage samples into its row (peak VRAM, mean utilization). A CPU-only job's
    mean is of its own processes' SM % only (an older gpuq sampled the whole GPU's for it)."""
    c.execute(
        """UPDATE jobs SET
             peak_vram_mb = MAX(COALESCE(peak_vram_mb, 0),
                                COALESCE((SELECT MAX(vram_mb) FROM job_samples WHERE job_id=:id), 0)),
             mean_util = COALESCE((SELECT AVG(COALESCE(sm_util, CASE WHEN jobs.gpu THEN gpu_util END))
                                   FROM job_samples WHERE job_id=:id),
                                  mean_util)
           WHERE id=:id""",
        {"id": job_id},
    )


class Queue:
    def __init__(self, db: Optional[DB] = None):
        self.cfg = config.load()
        self.db = db or DB()
        self.policy = Policy.from_config(self.cfg)
        self.probe = get_probe(int(self.cfg.get("device_index", 0)))
        self.host = host.HostProbe()
        self.last_host: Optional[HostLoad] = None
        self.last_reading: Optional[host.HostReading] = None

    def read_host(self) -> Optional[host.HostReading]:
        """The computer's CPU and RAM now. When the shared average of the load outside the
        queue is old (no gpuq process has looked lately) and this process can't tell the
        busy cores from a recent reading of its own, it takes two readings 0.25 s apart."""
        hr = self.host.read()
        if hr is not None and hr.busy_cpus is None:
            try:
                ts = _qs_get(self.db.conn, "outside_ts")
            except sqlite3.OperationalError:
                ts = None
            if ts is None or hr.ts - float(ts) > OUTSIDE_STALE_S:
                hr = self.host.read(settle=0.25)
        self.last_reading = hr
        return hr

    def reload_config(self) -> None:
        """Pick up policy changes made by `gpuq config` or the GUI."""
        self.cfg = config.load()
        self.policy = Policy.from_config(self.cfg)

    # ------------------------------------------------------------------ submit
    def submit(
        self,
        *,
        name: str,
        cmd: str,
        source: str,
        vram_mb: Optional[int],
        util: int,
        time_s: Optional[float],
        exclusive: bool,
        priority: int = 0,
        pid: Optional[int] = None,
        note: Optional[str] = None,
        log_path: Optional[str] = None,
        gpu: bool = True,
        cpus: Optional[float] = None,
        mem_mb: Optional[int] = None,
    ) -> int:
        """Queue a job. ``gpu`` False: a CPU-only job (its VRAM and saturation are 0, and
        it never takes the whole GPU). ``cpus``/``mem_mb``: the cores and RAM it needs."""
        pid = pid or os.getpid()
        if not gpu:
            vram_mb, util, exclusive = 0, 0, False
        with self.db.tx() as c:
            cur = c.execute(
                """INSERT INTO jobs (name, cmd, cwd, source, state, priority, exclusive, vram_mb, util,
                                     time_s, submit_ts, pid, pid_start, claude, note, log_path, gpu, cpus, mem_mb)
                   VALUES (?,?,?,?, 'waiting', ?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (name, cmd, os.getcwd(), source, priority, int(exclusive), vram_mb, util, time_s,
                 time.time(), pid, procs.start_time(pid), int(in_claude()), note, log_path, int(gpu), cpus, mem_mb),
            )
            jid = int(cur.lastrowid)
            # Place it after the last waiting job of equal or higher priority.
            others = [r for r in _waiting(c) if r["id"] != jid]
            at = max((i + 1 for i, r in enumerate(others) if r["priority"] >= priority), default=0)
            ids = [r["id"] for r in others]
            _renumber(c, ids[:at] + [jid] + ids[at:])
        # A new job's curve files start empty. Ids are never reused within one queue.db, but
        # files left by a queue whose queue.db was deleted would otherwise join this job.
        metrics.forget(jid)
        return jid

    # -------------------------------------------------------------- scheduling
    def _reap(self, c: sqlite3.Connection) -> List[int]:
        """End the jobs whose processes are gone. A waiting job that can be started again
        is parked instead. Returns the ids it parked."""
        parked = []
        boot = procs.boot_time()
        for row in c.execute("SELECT * FROM jobs WHERE state IN ('waiting','running') AND parked_ts IS NULL").fetchall():
            if _job_alive(row):
                continue
            jid, now = row["id"], time.time()
            if row["cancel_ts"]:  # stopped by `gpuq cancel`, as asked
                c.execute("UPDATE jobs SET state='cancelled', end_ts=? WHERE id=?", (now, jid))
            elif row["state"] == "waiting" and os.path.exists(spec_path(jid)):
                c.execute("UPDATE jobs SET pid=NULL, pid_start=NULL, parked_ts=? WHERE id=?", (now, jid))
                _add_note(c, jid, PARKED_NOTE)
                parked.append(jid)
                continue
            elif row["state"] == "running" and boot and (row["start_ts"] or now) < boot - BOOT_SLACK_S:
                # It was running when the computer shut down: record that, don't rerun it.
                last = c.execute("SELECT MAX(ts) FROM job_samples WHERE job_id=?", (jid,)).fetchone()[0]
                c.execute("UPDATE jobs SET state='interrupted', end_ts=? WHERE id=?",
                          (min(boot, last or row["start_ts"] or boot), jid))
                _add_note(c, jid, "the computer shut down or restarted while it ran")
            else:
                c.execute(
                    "UPDATE jobs SET state='lost', end_ts=?, note=COALESCE(note,'') || ? WHERE id=?",
                    (now, "owner process exited without releasing", jid),
                )
            drop_spec(jid)
            _summarize(c, jid)
        return parked

    def _note_boot(self, c: sqlite3.Connection) -> bool:
        """Record the current boot; True if it differs from the last one the queue saw."""
        bid = procs.boot_id()
        if bid is not None:
            seen = _qs_get(c, "boot_id")
            if seen != bid:
                _qs_set(c, "boot_id", bid)
                return seen is not None
            return False
        boot = procs.boot_time()
        seen = _qs_get(c, "boot")
        if boot and (seen is None or abs(float(seen) - boot) > BOOT_SLACK_S):
            _qs_set(c, "boot", repr(boot))
            return seen is not None
        return False

    def schedule_pass(self) -> Tuple[GpuSnapshot, List[int]]:
        """Reap dead jobs, refresh measurements, admit whatever fits. Returns admitted ids."""
        hr = self.read_host()  # (first: it may wait a moment, and the GPU's reading should be fresh)
        snap = self.probe.snapshot()
        with self.db.tx() as c:
            restarted = self._note_boot(c)
            self._reap(c)
            if restarted and c.execute("SELECT 1 FROM jobs WHERE state='waiting' AND parked_ts IS NOT NULL").fetchone():
                # Jobs survived a restart: they wait for `gpuq resume` (or the login autostart).
                _set_paused(c, "restart")
            if c.execute("SELECT 1 FROM jobs WHERE state='waiting' AND queue_pos IS NULL LIMIT 1").fetchone():
                _renumber(c, [r["id"] for r in _waiting(c)])  # jobs queued by an older gpuq
            running = c.execute("SELECT * FROM jobs WHERE state='running'").fetchall()
            # Parked jobs keep their place but have no process to run them until restarted.
            waiting = c.execute("SELECT * FROM jobs WHERE state='waiting' AND parked_ts IS NULL").fetchall()
            usage, owner = _attribute(snap, running)
            sm: Dict[int, int] = {}
            for pid, jid in owner.items():
                if pid in snap.proc_util:
                    sm[jid] = min(100, sm.get(jid, 0) + snap.proc_util[pid])
            jobs_now = _measure_jobs(c, running, time.time())
            for r in running:
                mb = usage[r["id"]]
                c.execute(
                    "UPDATE jobs SET cur_vram_mb=?, peak_vram_mb=MAX(COALESCE(peak_vram_mb,0), ?) WHERE id=?",
                    (mb, mb, r["id"]),
                )
                if snap.source != "none" or hr is not None:
                    # At most one sample per job every SAMPLE_EVERY_S, whichever client records it.
                    gpu_ok = snap.source != "none"
                    sm_util = sm.get(r["id"], 0 if (snap.proc_util and mb) else None) if gpu_ok else None
                    # The whole GPU's GPU-Util stands in for a GPU job's own, not for a CPU-only job's.
                    gpu_util = snap.util if gpu_ok and r["gpu"] else None
                    cpus, mem = jobs_now.get(r["id"], (None, None))
                    ts = snap.ts if gpu_ok else hr.ts
                    c.execute(
                        """INSERT INTO job_samples (job_id, ts, vram_mb, sm_util, gpu_util, cpus, mem_mb)
                           SELECT ?, ?, ?, ?, ?, ?, ? WHERE NOT EXISTS
                             (SELECT 1 FROM job_samples WHERE job_id=? AND ts > ?)""",
                        (r["id"], ts, mb if gpu_ok else None, sm_util, gpu_util,
                         round(cpus, 3) if cpus is not None and hr is not None else None,
                         mem if hr is not None else None, r["id"], ts - SAMPLE_EVERY_S + 0.25),
                    )
            if snap.source != "none":
                _record_gpu(c, snap, sum(usage[r["id"]] for r in running))
                _account_energy(c, snap, [r for r in running if r["gpu"]], sm if snap.proc_util else {})
            self.last_host = _host_load(c, hr, jobs_now)
            if not waiting or _qs_get(c, "paused") == "1":
                return snap, []
            now = time.time()
            admit = plan(
                now,
                [_view(r, usage[r["id"]], *jobs_now.get(r["id"], (0.0, 0))) for r in running],
                [_view(w) for w in waiting],
                snap.total_mb,
                snap.used_mb,
                snap.temp_c,
                self.policy,
                self.last_host,
            )
            for jid in admit:
                c.execute("UPDATE jobs SET state='running', start_ts=? WHERE id=? AND state='waiting'", (now, jid))
            _baseline(c, admit, now)
            return snap, admit

    def position(self, job_id: int) -> Tuple[int, int]:
        """(1-based position among waiting jobs, number of running jobs)."""
        rows = self.db.conn.execute("SELECT id FROM jobs WHERE state='waiting' ORDER BY " + WAITING_ORDER).fetchall()
        ids = [r["id"] for r in rows]
        nrun = self.db.conn.execute("SELECT COUNT(*) FROM jobs WHERE state='running'").fetchone()[0]
        return (ids.index(job_id) + 1 if job_id in ids else 0), nrun

    def wait_admitted(
        self,
        job_id: int,
        on_wait: Optional[Callable[[int, int, float], None]] = None,
        timeout: Optional[float] = None,
    ) -> str:
        """Block until the job is running. Returns its final state ('running' on success)."""
        poll = float(self.cfg.get("poll_interval_s", 1.0))
        t0 = time.time()
        last_note = -1e9
        while True:
            try:
                self.schedule_pass()
            except sqlite3.OperationalError as e:  # very busy DB: just retry
                log("scheduler pass deferred: %s" % e)
            row = self.db.job(job_id)
            if row is None:
                return "cancelled"
            if row["state"] != "waiting":
                return row["state"]
            if row["pid"] != os.getpid():  # parked, or another gpuq took it over: not ours to run
                return "handed"
            if timeout is not None and time.time() - t0 > timeout:
                self.cancel(job_id, reason="wait timeout")
                return "timeout"
            if on_wait is not None and time.time() - last_note >= 30:
                pos, nrun = self.position(job_id)
                on_wait(pos, nrun, time.time() - t0)
                last_note = time.time()
            time.sleep(poll)

    # ------------------------------------------------------------- lifecycle
    def set_child(self, job_id: int, pid: int) -> None:
        with self.db.tx() as c:
            c.execute("UPDATE jobs SET child_pid=?, child_start=? WHERE id=?", (pid, procs.start_time(pid), job_id))

    def finish(
        self,
        job_id: int,
        exit_code: Optional[int],
        peak_vram_mb: Optional[int] = None,
        mean_util: Optional[float] = None,
        torch_peak_mb: Optional[int] = None,
        interrupted: bool = False,
    ) -> None:
        """Record a job's end. ``interrupted``: its gpuq process was told to stop (shutdown,
        logout, a closed terminal), not by `gpuq cancel`."""
        drop_spec(job_id)
        try:  # the CPU time since the last pass: its processes have ended, into ours (we waited for them)
            with self.db.tx() as c:
                _measure_jobs(c, c.execute("SELECT * FROM jobs WHERE id=? AND state='running'", (job_id,)).fetchall(),
                              time.time(), force=True)
        except sqlite3.OperationalError:
            pass
        try:  # the energy since the last pass still belongs to the job
            snap = self.probe.snapshot()
            if snap.source != "none":
                with self.db.tx() as c:
                    _account_energy(c, snap, c.execute("SELECT * FROM jobs WHERE state='running' AND gpu").fetchall(), {})
        except sqlite3.OperationalError:
            pass
        state = "done" if exit_code in (0, None) else ("interrupted" if interrupted else "failed")
        with self.db.tx() as c:
            row = c.execute("SELECT state, cancel_ts FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is not None and (row["state"] == "cancelled" or (row["cancel_ts"] and state in ("failed", "interrupted"))):
                state = "cancelled"  # it stopped because it was asked to; a job that still succeeded stays done
            c.execute(
                """UPDATE jobs SET state=?,
                       end_ts=?, exit_code=?,
                       peak_vram_mb=MAX(COALESCE(peak_vram_mb,0), COALESCE(?,0)),
                       mean_util=COALESCE(?, mean_util),
                       torch_peak_mb=COALESCE(?, torch_peak_mb)
                   WHERE id=?""",
                (state, time.time(), exit_code, peak_vram_mb, mean_util, torch_peak_mb, job_id),
            )
            _summarize(c, job_id)
            c.execute(
                "DELETE FROM job_samples WHERE job_id IN (SELECT id FROM jobs WHERE end_ts < ?)",
                (time.time() - SAMPLE_RETENTION_DAYS * 86400,),
            )
        if interrupted:
            return  # the session is ending: start nothing new now
        try:
            self.schedule_pass()  # hand the freed capacity to the next jobs right away
        except sqlite3.OperationalError:
            pass

    def mark_interrupted(self, job_id: int, why: str) -> None:
        """Record now that a running job is being interrupted (Windows is logging off or
        shutting down, and may end this process before the job's end is recorded)."""
        with self.db.tx() as c:
            c.execute("UPDATE jobs SET state='interrupted', end_ts=? WHERE id=? AND state='running'", (time.time(), job_id))
            _add_note(c, job_id, why)
        drop_spec(job_id)

    def cancel(self, job_id: int, reason: str = "cancelled") -> str:
        """Cancel a waiting job, or SIGTERM a running one. Returns what happened."""
        with self.db.tx() as c:
            row = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                return "no such job"
            if row["state"] == "waiting":
                c.execute(
                    "UPDATE jobs SET state='cancelled', end_ts=?, note=? WHERE id=?",
                    (time.time(), reason, job_id),
                )
                drop_spec(job_id)
                return "cancelled (was waiting)"
            if row["state"] != "running":
                return "already %s" % row["state"]
            target = row["child_pid"] if row["child_pid"] and procs.is_alive(row["child_pid"], row["child_start"]) else row["pid"]
            if os.name == "nt" and row["source"] in ("run", "profile") and procs.is_alive(row["pid"], row["pid_start"]):
                # No signals on Windows: the job's gpuq run polls this and stops the job
                # gracefully (Ctrl+Break, then terminating it after a grace period).
                c.execute("UPDATE jobs SET note=?, cancel_ts=? WHERE id=?", (reason, time.time(), job_id))
                return "asked job %d's gpuq (pid %d) to stop it" % (job_id, row["pid"])
            c.execute("UPDATE jobs SET note=?, cancel_ts=? WHERE id=?", (reason, time.time(), job_id))
        try:
            os.kill(target, signal.SIGTERM)  # Windows: TerminateProcess
            return ("terminated pid %d" if os.name == "nt" else "sent SIGTERM to pid %d") % target
        except OSError as e:
            return "could not signal pid %d: %s" % (target, e)

    def cancel_requested(self, job_id: int) -> bool:
        row = self.db.conn.execute("SELECT cancel_ts FROM jobs WHERE id=?", (job_id,)).fetchone()
        return bool(row and row["cancel_ts"])

    # ---------------------------------------------------------- queue order
    def move(self, job_id: int, where: Union[str, int], ref: Optional[int] = None) -> str:
        """Move a waiting job: ``where`` is top | bottom | up | down | a 1-based position,
        or before | after the waiting job ``ref``. Returns its new place; raises QueueError."""
        with self.db.tx() as c:
            ids = [r["id"] for r in _waiting(c)]
            if job_id not in ids:
                raise _not_waiting(c.execute("SELECT state FROM jobs WHERE id=?", (job_id,)).fetchone())
            i, n = ids.index(job_id), len(ids)
            if where in ("before", "after"):
                if ref == job_id:
                    raise QueueError("can't move a job %s itself" % where)
                if ref not in ids:
                    err = _not_waiting(c.execute("SELECT state FROM jobs WHERE id=?", (ref,)).fetchone())
                    raise QueueError("job %s: %s" % (ref, err))
            rest = [x for x in ids if x != job_id]
            if where == "top":
                at = 0
            elif where == "bottom":
                at = n - 1
            elif where == "up":
                at = max(0, i - 1)
            elif where == "down":
                at = min(n - 1, i + 1)
            elif where == "before":
                at = rest.index(ref)
            elif where == "after":
                at = rest.index(ref) + 1
            else:
                try:
                    at = int(where) - 1
                except (TypeError, ValueError):
                    raise QueueError("unknown position %r (top, bottom, up, down or a number)" % (where,))
                if not 0 <= at < n:
                    raise QueueError("position %s is out of range: %d job%s waiting" % (where, n, "" if n == 1 else "s"))
            _renumber(c, rest[:at] + [job_id] + rest[at:])
        if at == i:
            return "already at position %d of %d" % (i + 1, n)
        return "moved to position %d of %d" % (at + 1, n)

    def start_now(self, job_id: int, reason: str = "started ahead of the queue") -> Tuple[str, List[str]]:
        """Start a waiting job right away, whatever is running and whatever fits.

        Its waiting process (gpuq run, profile or the guard) sees the state change and
        goes ahead. Returns (what happened, warnings); raises QueueError.
        """
        snap = self.probe.snapshot()
        with self.db.tx() as c:
            self._reap(c)
            row = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None or row["state"] != "waiting":
                raise _not_waiting(row)
            if row["parked_ts"]:
                raise QueueError("its gpuq process has ended; `gpuq resume` (Start in the app) restarts it")
            running = c.execute("SELECT COUNT(*) FROM jobs WHERE state='running'").fetchone()[0]
            _qs_set(c, "start_by_hand", str(job_id))  # lets it past a paused queue (the trigger in db.py)
            c.execute(
                """UPDATE jobs SET state='running', start_ts=?,
                       note=CASE WHEN COALESCE(note, '')='' THEN ? ELSE note || '; ' || ? END
                   WHERE id=? AND state='waiting'""",
                (time.time(), reason, reason, job_id),
            )
            _qs_set(c, "start_by_hand", None)
            _baseline(c, [job_id], time.time())
        msg = "started ahead of the queue"
        if running:
            msg += ", next to %d running job%s" % (running, "" if running == 1 else "s")
        warnings = []
        free = snap.total_mb - snap.used_mb if snap.source != "none" else None
        if row["exclusive"]:
            warnings.append("it asked for the whole GPU: nothing else starts until it ends")
        elif row["vram_mb"] and free is not None and row["vram_mb"] > free:
            warnings.append("it expects %s of VRAM but %s is free right now, so the GPU may run out of memory"
                            % (fmt_mb(row["vram_mb"]), fmt_mb(max(0, free))))
        if row["source"] == "profile" and running:
            warnings.append("it is a profiling run: the jobs running next to it skew its measurements")
        try:  # the cores and RAM now, this job counted
            self.schedule_pass()
        except sqlite3.OperationalError:
            pass
        st = self._host_status(self.db.conn.execute("SELECT * FROM jobs WHERE state='running'").fetchall())
        if st is not None and st["free_cpus"] < -0.5:
            warnings.append("the computer's cores are oversubscribed by %s: every job on them runs slower"
                            % fmt_cpus(-st["free_cpus"]))
        if st is not None and st["free_mem_mb"] < 0:
            warnings.append("it may need %s more RAM than is free beyond the headroom: if RAM runs out, the "
                            "kernel stops a program" % fmt_mb(-st["free_mem_mb"]))
        return msg, warnings

    def energy_summary(self) -> dict:
        """GPU energy today, this month and since gpuq started measuring (joules, all of it
        and the part jobs used), with the price settings."""
        now = time.time()
        today, month = day_of(now), day_of(now)[:7]
        out = {k: {"gpu_j": 0.0, "jobs_j": 0.0} for k in ("today", "month", "total")}
        first = None
        for day, gpu_j, jobs_j in self.db.conn.execute("SELECT day, gpu_j, jobs_j FROM energy_days"):
            first = day if first is None or day < first else first
            for key, hit in (("today", day == today), ("month", day.startswith(month)), ("total", True)):
                if hit:
                    out[key]["gpu_j"] += gpu_j
                    out[key]["jobs_j"] += jobs_j
        out.update(since=first, energy_price=float(self.cfg.get("energy_price") or 0),
                   currency=self.cfg.get("currency", "$"))
        return out

    def energy_hours(self, since: float) -> List[tuple]:
        """(hour start, gpu_j, jobs_j) for the hours since ``since``, oldest first."""
        return [tuple(r) for r in self.db.conn.execute(
            "SELECT hour, gpu_j, jobs_j FROM energy_hours WHERE hour >= ? ORDER BY hour", (int(since),))]

    def energy_days(self, days: int) -> List[sqlite3.Row]:
        """The last ``days`` days with energy recorded, newest first."""
        return self.db.conn.execute(
            "SELECT day, gpu_j, jobs_j FROM energy_days ORDER BY day DESC LIMIT ?", (days,)).fetchall()

    def gpu_history(self, since: float) -> List[tuple]:
        """GPU-wide samples newer than ``since``, oldest first:
        (ts, util, used_mb, queued_mb, temp_c, power_w)."""
        return [tuple(r) for r in self.db.conn.execute(
            "SELECT ts, util, used_mb, queued_mb, temp_c, power_w FROM gpu_samples WHERE ts > ? ORDER BY ts",
            (since,))]

    # ------------------------------------------------------- the whole queue
    def queue_state(self) -> dict:
        """paused, since, reason (user | restart), and how many waiting jobs are parked."""
        kv = {r[0]: r[1] for r in self.db.conn.execute("SELECT key, value FROM queue_state").fetchall()}
        parked = self.db.conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE state='waiting' AND parked_ts IS NOT NULL").fetchone()[0]
        paused = kv.get("paused") == "1"
        return {"paused": paused, "since": float(kv["paused_since"]) if paused and kv.get("paused_since") else None,
                "reason": kv.get("paused_reason") if paused else None, "parked": parked}

    def pause(self, reason: str = "user") -> bool:
        """Stop starting jobs; running ones carry on. False if it already was paused. A
        pause by the user stays one: the login autostart lifts only a restart's pause."""
        with self.db.tx() as c:
            if _set_paused(c, reason):
                return True
            if reason == "user":
                _qs_set(c, "paused_reason", "user")
            return False

    def unpause(self) -> bool:
        with self.db.tx() as c:
            was = _qs_get(c, "paused") == "1"
            for k in ("paused", "paused_since", "paused_reason"):
                _qs_set(c, k, None)
            return was

    def parked_ids(self) -> List[int]:
        return [r["id"] for r in self.db.conn.execute(
            "SELECT id FROM jobs WHERE state='waiting' AND parked_ts IS NOT NULL ORDER BY " + WAITING_ORDER)]

    def park(self, job_id: int, pid: int) -> bool:
        """Leave job ``job_id`` waiting with no process (its holder ``pid`` is stopping)."""
        with self.db.tx() as c:
            cur = c.execute("UPDATE jobs SET pid=NULL, pid_start=NULL, parked_ts=? WHERE id=? AND state='waiting' AND pid=?",
                            (time.time(), job_id, pid))
            if cur.rowcount:
                _add_note(c, job_id, PARKED_NOTE)
            return cur.rowcount == 1

    def claim(self, job_id: int, pid: int) -> bool:
        """Make ``pid`` the holder of parked job ``job_id``. False if it isn't parked
        (already restarted by someone else, started, or ended)."""
        with self.db.tx() as c:
            cur = c.execute(
                "UPDATE jobs SET pid=?, pid_start=?, parked_ts=NULL WHERE id=? AND state='waiting' AND parked_ts IS NOT NULL",
                (pid, procs.start_time(pid), job_id))
            return cur.rowcount == 1

    def holder_for(self, pid: int) -> Optional[sqlite3.Row]:
        """The running job whose process tree contains ``pid`` (nested call / child)."""
        chain = set(procs.ancestors(pid))
        for row in self.db.conn.execute("SELECT * FROM jobs WHERE state='running'").fetchall():
            for p, st in ((row["pid"], row["pid_start"]), (row["child_pid"], row["child_start"])):
                if p and p in chain and procs.is_alive(p, st):
                    return row
        return None

    # ------------------------------------------------------------------ views
    def _host_status(self, running: List[sqlite3.Row]) -> Optional[dict]:
        """The computer's cores and RAM as the last pass saw them (None: unknown here)."""
        hl, hr = self.last_host, self.last_reading
        if hl is None or hr is None:
            return None
        q_cpus = sum(r["cur_cpus"] or 0.0 for r in running)
        q_mem = sum(r["cur_mem_mb"] or 0 for r in running)
        cpus_left, mem_left = host_capacity(hl, self.policy)
        load = [_running_view(r) for r in running]
        busy = hr.busy_cpus
        if busy is None:  # another gpuq process read it a moment ago: its sample
            row = self.db.conn.execute("SELECT busy_cpus FROM host_samples WHERE ts > ? ORDER BY ts DESC LIMIT 1",
                                       (hr.ts - OUTSIDE_STALE_S,)).fetchone()
            busy = row[0] if row else None
        return {
            "ncpu": hl.ncpu,
            "cpu_cap": self.policy.cores(hl.ncpu),
            "busy_cpus": busy,
            "queued_cpus": q_cpus,
            "outside_cpus": hl.outside_cpus,
            "free_cpus": cpus_left - sum(j.charge_cpus() for j in load),
            "psi_some": hr.psi_some,
            "mem_total_mb": hl.mem_total_mb,
            "mem_used_mb": hr.mem_used_mb,
            "queued_mem_mb": q_mem,
            "outside_mem_mb": hl.outside_mem_mb,
            "free_mem_mb": mem_left - sum(j.charge_mem() for j in load),
            "mem_headroom_mb": self.policy.mem_headroom_mb,
        }

    def host_history(self, since: float) -> List[tuple]:
        """The computer's samples newer than ``since``, oldest first: (ts, ncpu, busy_cpus,
        queued_cpus, mem_total_mb, mem_used_mb, queued_mem_mb)."""
        return [tuple(r) for r in self.db.conn.execute(
            """SELECT ts, ncpu, busy_cpus, queued_cpus, mem_total_mb, mem_used_mb, queued_mem_mb
               FROM host_samples WHERE ts > ? ORDER BY ts""", (since,))]

    def busiest_outside(self, running: List[sqlite3.Row], settle: float = 0.3) -> list:
        """What keeps the CPU busy outside the queue now (host.busiest), over the time since
        this process last looked, or over ``settle`` seconds the first time."""
        if not host.LINUX:
            return []
        before, t0 = getattr(self, "_proc_table", None) or ({}, 0.0)
        if not before or not 0.3 <= time.time() - t0 <= 60:
            before, t0 = host.process_table(), time.time()
            time.sleep(settle)
        after, t1 = host.process_table(), time.time()
        self._proc_table = (after, t1)
        mine = set()
        for r in running:
            mine |= _job_pids(r, after)
        return host.busiest(before, after, t1 - t0, mine)

    def status(self, busiest: bool = False) -> dict:
        """The queue, the GPU and the computer. ``busiest``: also what keeps the CPU busy
        outside the queue (a second reading of every process, so not for every poll)."""
        snap, _ = self.schedule_pass()
        conn = self.db.conn
        running = conn.execute("SELECT * FROM jobs WHERE state='running' ORDER BY start_ts").fetchall()
        waiting = conn.execute("SELECT * FROM jobs WHERE state='waiting' ORDER BY " + WAITING_ORDER).fetchall()
        now = time.time()
        qstate = self.queue_state()
        eta = {} if qstate["paused"] else simulate(
            now,
            [_running_view(r) for r in running],
            [_view(w) for w in waiting if not w["parked_ts"]],
            snap.total_mb,
            snap.used_mb,
            self.policy,
            self.last_host,
        )
        queued_actual = sum(r["cur_vram_mb"] or 0 for r in running)
        _usage, owner = _attribute(snap, running)
        names = {r["id"]: r["name"] for r in running}
        processes = []
        for pid, mb in sorted(snap.procs.items(), key=lambda kv: -kv[1]):
            jid = owner.get(pid)
            processes.append({
                "pid": pid,
                "vram_mb": mb,
                "kind": snap.proc_kind.get(pid, "compute"),
                "sm_util": snap.proc_util.get(pid),
                "name": procs.comm(pid) or "pid %d" % pid,
                "cmdline": procs.cmdline(pid)[:400],
                "job_id": jid,
                "job_name": names.get(jid) if jid else None,
            })
        return {
            "now": now,
            "gpu": {
                "name": snap.name,
                "source": snap.source,
                "total_mb": snap.total_mb,
                "used_mb": snap.used_mb,
                "external_mb": max(0, snap.used_mb - queued_actual),
                "util": snap.util,
                "temp_c": snap.temp_c,
                "power_w": snap.power_w,
                "power_limit_w": snap.power_limit_w,
                "throttle": snap.throttle,
                "probe_error": self.probe.error,
                "per_process_util": bool(snap.proc_util),
                "ts": snap.ts,
            },
            "processes": processes,
            "host": self._host_status(running),
            "busiest": self.busiest_outside(running) if busiest else None,
            "queue": qstate,
            "energy": self.energy_summary(),
            "policy": dict(self.policy.__dict__),
            "running": [dict(r) for r in running],
            "waiting": [dict(w, est_start=eta.get(w["id"]), position=i + 1) for i, w in enumerate(waiting)],
        }
