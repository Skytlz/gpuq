"""Queue operations shared by the CLI and the CUDA-init guard."""

from __future__ import annotations

import os
import signal
import sqlite3
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

from . import config, procs
from .db import DB
from .nvml import GpuSnapshot, get_probe
from .scheduler import JobView, Policy, plan, simulate

TERMINAL = ("done", "failed", "cancelled", "lost")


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
    )


def _job_alive(row: sqlite3.Row) -> bool:
    return procs.is_alive(row["pid"], row["pid_start"]) or (
        bool(row["child_pid"]) and procs.is_alive(row["child_pid"], row["child_start"])
    )


def _attribute(snap: GpuSnapshot, running: List[sqlite3.Row]) -> Dict[int, int]:
    """Measured VRAM (MiB) per running job: GPU processes mapped to job trees."""
    roots = {}
    for r in running:
        for p in (r["pid"], r["child_pid"]):
            if p:
                roots[p] = r["id"]
    usage: Dict[int, int] = {r["id"]: 0 for r in running}
    for gpu_pid, mb in snap.procs.items():
        for anc in procs.ancestors(gpu_pid):
            if anc in roots:
                usage[roots[anc]] += mb
                break
    return usage


class Queue:
    def __init__(self, db: Optional[DB] = None):
        self.cfg = config.load()
        self.db = db or DB()
        self.policy = Policy.from_config(self.cfg)
        self.probe = get_probe(int(self.cfg.get("device_index", 0)))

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
    ) -> int:
        pid = pid or os.getpid()
        with self.db.tx() as c:
            cur = c.execute(
                """INSERT INTO jobs (name, cmd, cwd, source, state, priority, exclusive, vram_mb, util,
                                     time_s, submit_ts, pid, pid_start, claude, note)
                   VALUES (?,?,?,?, 'waiting', ?,?,?,?,?,?,?,?,?,?)""",
                (name, cmd, os.getcwd(), source, priority, int(exclusive), vram_mb, util, time_s,
                 time.time(), pid, procs.start_time(pid), int(in_claude()), note),
            )
            return int(cur.lastrowid)

    # -------------------------------------------------------------- scheduling
    def _reap(self, c: sqlite3.Connection) -> None:
        for row in c.execute("SELECT * FROM jobs WHERE state IN ('waiting','running')").fetchall():
            if not _job_alive(row):
                c.execute(
                    "UPDATE jobs SET state='lost', end_ts=?, note=COALESCE(note,'') || ? WHERE id=?",
                    (time.time(), "owner process exited without releasing", row["id"]),
                )

    def schedule_pass(self) -> Tuple[GpuSnapshot, List[int]]:
        """Reap dead jobs, refresh measurements, admit whatever fits. Returns admitted ids."""
        snap = self.probe.snapshot()
        with self.db.tx() as c:
            self._reap(c)
            running = c.execute("SELECT * FROM jobs WHERE state='running'").fetchall()
            waiting = c.execute("SELECT * FROM jobs WHERE state='waiting'").fetchall()
            usage = _attribute(snap, running)
            for r in running:
                mb = usage[r["id"]]
                c.execute(
                    "UPDATE jobs SET cur_vram_mb=?, peak_vram_mb=MAX(COALESCE(peak_vram_mb,0), ?) WHERE id=?",
                    (mb, mb, r["id"]),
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
        rows = self.db.conn.execute(
            "SELECT id FROM jobs WHERE state='waiting' ORDER BY priority DESC, submit_ts, id"
        ).fetchall()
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
            c.execute(
                """UPDATE jobs SET state=CASE WHEN state='cancelled' THEN state ELSE ? END,
                       end_ts=?, exit_code=?,
                       peak_vram_mb=MAX(COALESCE(peak_vram_mb,0), COALESCE(?,0)),
                       mean_util=COALESCE(?, mean_util),
                       torch_peak_mb=COALESCE(?, torch_peak_mb)
                   WHERE id=?""",
                (state, time.time(), exit_code, peak_vram_mb, mean_util, torch_peak_mb, job_id),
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
            c.execute("UPDATE jobs SET note=? WHERE id=?", (reason, job_id))
        try:
            os.kill(target, signal.SIGTERM)
            return "sent SIGTERM to pid %d" % target
        except OSError as e:
            return "could not signal pid %d: %s" % (target, e)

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
        waiting = conn.execute(
            "SELECT * FROM jobs WHERE state='waiting' ORDER BY priority DESC, submit_ts, id"
        ).fetchall()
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
            },
            "policy": dict(self.policy.__dict__),
            "running": [dict(r) for r in running],
            "waiting": [dict(w, est_start=eta.get(w["id"])) for w in waiting],
        }
