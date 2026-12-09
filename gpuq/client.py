"""Queue operations shared by the CLI and the CUDA-init guard."""

from __future__ import annotations

import os
import signal
import sqlite3
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple, Union

from . import config, procs
from .db import DB
from .nvml import GpuSnapshot, get_probe
from .scheduler import JobView, Policy, plan, simulate
from .units import fmt_mb

TERMINAL = ("done", "failed", "cancelled", "lost")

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


def _view(row: sqlite3.Row, actual_mb: int = 0) -> JobView:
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
    )


def _waiting(c: sqlite3.Connection) -> List[sqlite3.Row]:
    return c.execute("SELECT id, priority, queue_pos FROM jobs WHERE state='waiting' ORDER BY " + WAITING_ORDER).fetchall()


def _renumber(c: sqlite3.Connection, ids: List[int]) -> None:
    """Give the waiting jobs ``ids`` the positions 1..n, in that order."""
    for pos, jid in enumerate(ids, 1):
        c.execute("UPDATE jobs SET queue_pos=? WHERE id=? AND queue_pos IS NOT ?", (float(pos), jid, float(pos)))


def _not_waiting(row: Optional[sqlite3.Row]) -> QueueError:
    return QueueError("no such job" if row is None else "already %s" % row["state"])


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


def _summarize(c: sqlite3.Connection, job_id: int) -> None:
    """Fold a job's usage samples into its row (peak VRAM, mean utilization)."""
    c.execute(
        """UPDATE jobs SET
             peak_vram_mb = MAX(COALESCE(peak_vram_mb, 0),
                                COALESCE((SELECT MAX(vram_mb) FROM job_samples WHERE job_id=:id), 0)),
             mean_util = COALESCE((SELECT AVG(COALESCE(sm_util, gpu_util)) FROM job_samples WHERE job_id=:id),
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
    ) -> int:
        pid = pid or os.getpid()
        with self.db.tx() as c:
            cur = c.execute(
                """INSERT INTO jobs (name, cmd, cwd, source, state, priority, exclusive, vram_mb, util,
                                     time_s, submit_ts, pid, pid_start, claude, note, log_path)
                   VALUES (?,?,?,?, 'waiting', ?,?,?,?,?,?,?,?,?,?,?)""",
                (name, cmd, os.getcwd(), source, priority, int(exclusive), vram_mb, util, time_s,
                 time.time(), pid, procs.start_time(pid), int(in_claude()), note, log_path),
            )
            jid = int(cur.lastrowid)
            # Place it after the last waiting job of equal or higher priority.
            others = [r for r in _waiting(c) if r["id"] != jid]
            at = max((i + 1 for i, r in enumerate(others) if r["priority"] >= priority), default=0)
            ids = [r["id"] for r in others]
            _renumber(c, ids[:at] + [jid] + ids[at:])
            return jid

    # -------------------------------------------------------------- scheduling
    def _reap(self, c: sqlite3.Connection) -> None:
        for row in c.execute("SELECT * FROM jobs WHERE state IN ('waiting','running')").fetchall():
            if not _job_alive(row):
                if row["cancel_ts"]:  # stopped by `gpuq cancel`, as asked
                    c.execute("UPDATE jobs SET state='cancelled', end_ts=? WHERE id=?", (time.time(), row["id"]))
                else:
                    c.execute(
                        "UPDATE jobs SET state='lost', end_ts=?, note=COALESCE(note,'') || ? WHERE id=?",
                        (time.time(), "owner process exited without releasing", row["id"]),
                    )
                _summarize(c, row["id"])

    def schedule_pass(self) -> Tuple[GpuSnapshot, List[int]]:
        """Reap dead jobs, refresh measurements, admit whatever fits. Returns admitted ids."""
        snap = self.probe.snapshot()
        with self.db.tx() as c:
            self._reap(c)
            if c.execute("SELECT 1 FROM jobs WHERE state='waiting' AND queue_pos IS NULL LIMIT 1").fetchone():
                _renumber(c, [r["id"] for r in _waiting(c)])  # jobs queued by an older gpuq
            running = c.execute("SELECT * FROM jobs WHERE state='running'").fetchall()
            waiting = c.execute("SELECT * FROM jobs WHERE state='waiting'").fetchall()
            usage, owner = _attribute(snap, running)
            sm: Dict[int, int] = {}
            for pid, jid in owner.items():
                if pid in snap.proc_util:
                    sm[jid] = min(100, sm.get(jid, 0) + snap.proc_util[pid])
            for r in running:
                mb = usage[r["id"]]
                c.execute(
                    "UPDATE jobs SET cur_vram_mb=?, peak_vram_mb=MAX(COALESCE(peak_vram_mb,0), ?) WHERE id=?",
                    (mb, mb, r["id"]),
                )
                if snap.source != "none":
                    # At most one sample per job every SAMPLE_EVERY_S, whichever client records it.
                    sm_util = sm.get(r["id"], 0 if (snap.proc_util and mb) else None)
                    c.execute(
                        """INSERT INTO job_samples (job_id, ts, vram_mb, sm_util, gpu_util)
                           SELECT ?, ?, ?, ?, ? WHERE NOT EXISTS
                             (SELECT 1 FROM job_samples WHERE job_id=? AND ts > ?)""",
                        (r["id"], snap.ts, mb, sm_util, snap.util, r["id"], snap.ts - SAMPLE_EVERY_S + 0.25),
                    )
            if not waiting:
                return snap, []
            now = time.time()
            admit = plan(
                now,
                [_view(r, usage[r["id"]]) for r in running],
                [_view(w) for w in waiting],
                snap.total_mb,
                snap.used_mb,
                snap.temp_c,
                self.policy,
            )
            for jid in admit:
                c.execute("UPDATE jobs SET state='running', start_ts=? WHERE id=? AND state='waiting'", (now, jid))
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
    ) -> None:
        state = "done" if exit_code in (0, None) else "failed"
        with self.db.tx() as c:
            row = c.execute("SELECT state, cancel_ts FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is not None and (row["state"] == "cancelled" or (row["cancel_ts"] and state == "failed")):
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
        try:
            self.schedule_pass()  # hand the freed capacity to the next jobs right away
        except sqlite3.OperationalError:
            pass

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
            running = c.execute("SELECT COUNT(*) FROM jobs WHERE state='running'").fetchone()[0]
            c.execute(
                """UPDATE jobs SET state='running', start_ts=?,
                       note=CASE WHEN COALESCE(note, '')='' THEN ? ELSE note || '; ' || ? END
                   WHERE id=? AND state='waiting'""",
                (time.time(), reason, reason, job_id),
            )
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
        return msg, warnings

    def holder_for(self, pid: int) -> Optional[sqlite3.Row]:
        """The running job whose process tree contains ``pid`` (nested call / child)."""
        chain = set(procs.ancestors(pid))
        for row in self.db.conn.execute("SELECT * FROM jobs WHERE state='running'").fetchall():
            for p, st in ((row["pid"], row["pid_start"]), (row["child_pid"], row["child_start"])):
                if p and p in chain and procs.is_alive(p, st):
                    return row
        return None

    # ------------------------------------------------------------------ views
    def status(self) -> dict:
        snap, _ = self.schedule_pass()
        conn = self.db.conn
        running = conn.execute("SELECT * FROM jobs WHERE state='running' ORDER BY start_ts").fetchall()
        waiting = conn.execute("SELECT * FROM jobs WHERE state='waiting' ORDER BY " + WAITING_ORDER).fetchall()
        now = time.time()
        eta = simulate(
            now,
            [_view(r, r["cur_vram_mb"] or 0) for r in running],
            [_view(w) for w in waiting],
            snap.total_mb,
            snap.used_mb,
            self.policy,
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
            "policy": dict(self.policy.__dict__),
            "running": [dict(r) for r in running],
            "waiting": [dict(w, est_start=eta.get(w["id"]), position=i + 1) for i, w in enumerate(waiting)],
        }
