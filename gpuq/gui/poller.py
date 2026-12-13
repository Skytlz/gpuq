"""Background data thread: all SQLite/NVML work happens off the GTK main loop.

Each tick it runs a normal scheduling pass (``Queue.status()``: reaps dead
jobs, admits waiting ones, records usage samples), reads the job log and the
profiles, and hands an immutable snapshot to the UI via ``GLib.idle_add``.
Actions from the UI (cancel, load a job's samples) run on this thread too, so
the UI never touches the database connection.
"""

from __future__ import annotations

import queue as _queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from gi.repository import GLib

from ..client import GPU_SAMPLE_KEEP_S, Queue


@dataclass
class Snapshot:
    ts: float
    status: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = field(default_factory=list)
    profiles: List[Dict[str, Any]] = field(default_factory=list)
    # GPU-wide samples of the last 25 h, oldest first: (ts, util, used_mb, queued_mb, temp_c, power_w)
    telemetry: List[tuple] = field(default_factory=list)
    error: Optional[str] = None
    # GPU energy for the app's chart: (hour, gpu_j, jobs_j) of the last 25 h, (day, gpu_j, jobs_j) of 31 days
    energy_hours: List[tuple] = field(default_factory=list)
    energy_days: List[tuple] = field(default_factory=list)
    # The computer's samples of the last 25 h, oldest first:
    # (ts, ncpu, busy_cpus, queued_cpus, mem_total_mb, mem_used_mb, queued_mem_mb)
    host_telemetry: List[tuple] = field(default_factory=list)


class Poller(threading.Thread):
    def __init__(self, on_snapshot: Callable[[Snapshot], None], interval: float = 1.0):
        super().__init__(name="gpuq-poller", daemon=True)
        self.on_snapshot = on_snapshot
        self.interval = interval
        self._wake = threading.Event()
        self._halt = threading.Event()
        self._actions: "_queue.Queue" = _queue.Queue()
        self._telemetry: List[tuple] = []  # read incrementally: only rows newer than the last
        self._host_telemetry: List[tuple] = []

    def _read_telemetry(self, q: Queue, rows: Optional[List[tuple]] = None, read=None) -> List[tuple]:
        rows = self._telemetry if rows is None else rows
        now = time.time()
        last = rows[-1][0] if rows else now - GPU_SAMPLE_KEEP_S
        rows.extend((read or q.gpu_history)(last))
        cut = 0
        while cut < len(rows) and rows[cut][0] < now - GPU_SAMPLE_KEEP_S:
            cut += 1
        if cut:
            del rows[:cut]
        return list(rows)  # the UI thread gets its own copy

    def stop(self) -> None:
        self._halt.set()
        self._wake.set()

    def refresh_now(self) -> None:
        self._wake.set()

    def call(self, fn: Callable[[Queue], Any], done: Optional[Callable[[Any, Optional[str]], None]] = None) -> None:
        """Run ``fn(queue)`` on the poller thread; ``done(result, error)`` on the UI thread."""
        self._actions.put((fn, done))
        self._wake.set()

    def run(self) -> None:
        q: Optional[Queue] = None
        while not self._halt.is_set():
            try:
                if q is None:
                    q = Queue()
                else:
                    q.reload_config()
                while True:
                    try:
                        fn, done = self._actions.get_nowait()
                    except _queue.Empty:
                        break
                    try:
                        result, err = fn(q), None
                    except Exception as e:  # report to the UI, keep polling
                        result, err = None, str(e)
                    if done is not None:
                        GLib.idle_add(done, result, err)
                status = q.status()
                conn = q.db.conn
                history = [dict(r) for r in conn.execute(
                    "SELECT * FROM jobs WHERE state NOT IN ('waiting','running') ORDER BY id DESC LIMIT 500")]
                profiles = [dict(r) for r in conn.execute("SELECT * FROM profiles ORDER BY id DESC LIMIT 200")]
                snap = Snapshot(time.time(), status, history, profiles, self._read_telemetry(q),
                                energy_hours=q.energy_hours(time.time() - 25 * 3600),
                                energy_days=[tuple(r) for r in q.energy_days(31)],
                                host_telemetry=self._read_telemetry(q, self._host_telemetry, q.host_history))
            except Exception as e:
                snap = Snapshot(time.time(), error="%s: %s" % (type(e).__name__, e))
                if q is not None:
                    q.db.close()
                q = None
            GLib.idle_add(self.on_snapshot, snap)
            self._wake.wait(self.interval)
            self._wake.clear()
        if q is not None:
            q.db.close()


def load_samples(job_id: int) -> Callable[[Queue], List[Dict[str, Any]]]:
    def fn(q: Queue) -> List[Dict[str, Any]]:
        return [dict(r) for r in q.db.conn.execute(
            "SELECT ts, vram_mb, sm_util, gpu_util, cpus, mem_mb FROM job_samples WHERE job_id=? ORDER BY ts",
            (job_id,))]
    return fn
