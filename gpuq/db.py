"""SQLite store. One file, WAL mode, shared by every gpuq client process.

There is no daemon: each client (``gpuq run``, ``gpuq profile``, the guard,
``gpuq status``) runs scheduling passes inside ``BEGIN IMMEDIATE``
transactions, so passes are serialized and all clients agree on the queue.
"""

from __future__ import annotations

import os
import sqlite3
import time
from contextlib import contextmanager
from typing import Iterator, Optional

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT,
    cmd           TEXT,
    cwd           TEXT,
    source        TEXT,             -- run | profile | guard
    state         TEXT NOT NULL,    -- waiting | running | done | failed | cancelled | lost | interrupted
    priority      INTEGER NOT NULL DEFAULT 0,
    exclusive     INTEGER NOT NULL DEFAULT 0,
    vram_mb       INTEGER,          -- declared estimate (NULL = whole GPU when exclusive)
    util          INTEGER NOT NULL DEFAULT 100,
    time_s        REAL,             -- declared expected runtime (NULL = unknown)
    submit_ts     REAL NOT NULL,
    start_ts      REAL,
    end_ts        REAL,
    pid           INTEGER,          -- owner process (wrapper or guarded process)
    pid_start     INTEGER,          -- process start time (/proc starttime, Windows creation time): PID reuse guard
    child_pid     INTEGER,
    child_start   INTEGER,
    exit_code     INTEGER,
    cur_vram_mb   INTEGER,          -- last measured VRAM of the job's process tree
    peak_vram_mb  INTEGER,          -- peak measured VRAM
    mean_util     REAL,             -- measured mean device util while running
    torch_peak_mb INTEGER,          -- torch.cuda.max_memory_reserved() at exit
    claude        INTEGER NOT NULL DEFAULT 0,  -- submitted from a Claude Code session
    note          TEXT,
    log_path      TEXT,             -- where `--log` sent the job's output
    cancel_ts     REAL,             -- cancel requested for a running job (Windows: its gpuq run stops it)
    queue_pos     REAL,             -- order among waiting jobs, lower first (`gpuq move`)
    parked_ts     REAL,             -- a waiting job whose gpuq process ended: restarts with the queue
    energy_j      REAL,             -- GPU energy while it ran (shared with jobs running beside it), joules
    gpu           INTEGER NOT NULL DEFAULT 1,  -- 0: a CPU-only job (no VRAM, no saturation, no GPU slot)
    cpus          REAL,             -- declared cores it keeps busy (NULL: one)
    mem_mb        INTEGER,          -- declared peak RAM (NULL: unknown)
    cur_cpus      REAL,             -- measured cores of its process tree (averaged over ~10 s)
    cpu_s         REAL,             -- CPU-seconds its process tree used while it ran
    cpu_raw_s     REAL,             -- the tree's CPU counters at the last measurement (to take differences)
    cpu_raw_ts    REAL,
    cur_mem_mb    INTEGER,          -- private resident memory of its process tree
    peak_mem_mb   INTEGER
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state);

-- The queue as a whole: paused / paused_since / paused_reason, and boot_id or boot (the last boot seen).
CREATE TABLE IF NOT EXISTS queue_state (
    key   TEXT PRIMARY KEY,
    value TEXT
);

-- Kept here rather than in the scheduler, so that gpuq processes still running code from
-- before pausing existed (it stays in memory until they exit) obey them too:
-- while the queue is paused, a waiting job starts only when started by hand (`gpuq start`,
-- `--now`, the app: start_now names it in start_by_hand for its own transaction)...
CREATE TRIGGER IF NOT EXISTS paused_queue_holds_jobs
BEFORE UPDATE OF state ON jobs
WHEN OLD.state = 'waiting' AND NEW.state = 'running'
 AND (SELECT value FROM queue_state WHERE key = 'paused') = '1'
 AND COALESCE((SELECT value FROM queue_state WHERE key = 'start_by_hand'), '') <> CAST(OLD.id AS TEXT)
BEGIN
    SELECT RAISE(IGNORE);
END;

-- ...and a parked job (its gpuq process ended; it restarts with the queue) is not lost.
CREATE TRIGGER IF NOT EXISTS parked_jobs_are_not_lost
BEFORE UPDATE OF state ON jobs
WHEN OLD.parked_ts IS NOT NULL AND NEW.state = 'lost'
BEGIN
    SELECT RAISE(IGNORE);
END;

-- Usage of each running job over time (recorded by scheduling passes, <= 1 per 2 s).
CREATE TABLE IF NOT EXISTS job_samples (
    job_id   INTEGER NOT NULL,
    ts       REAL NOT NULL,
    vram_mb  INTEGER,               -- VRAM of the job's process tree
    sm_util  INTEGER,               -- SM % of the job's processes (NVML per-process; NULL if unsupported)
    gpu_util INTEGER,               -- device-wide GPU-Util % at that moment
    cpus     REAL,                  -- cores the job's processes kept busy
    mem_mb   INTEGER                -- their private resident memory
);
CREATE INDEX IF NOT EXISTS job_samples_job ON job_samples(job_id, ts);

-- The whole GPU over time, for the app's long chart ranges: one row every few seconds
-- while any gpuq process runs scheduling passes (the app, waiting or running jobs). 25 h.
CREATE TABLE IF NOT EXISTS gpu_samples (
    ts        REAL NOT NULL,
    util      INTEGER,                -- device GPU-Util %
    used_mb   INTEGER,                -- VRAM in use, all programs
    queued_mb INTEGER,                -- of which gpuq's running jobs
    temp_c    INTEGER,
    power_w   REAL
);
CREATE INDEX IF NOT EXISTS gpu_samples_ts ON gpu_samples(ts);

-- The computer's CPU and RAM over time, like gpu_samples: one row every few seconds. 25 h.
CREATE TABLE IF NOT EXISTS host_samples (
    ts            REAL NOT NULL,
    ncpu          INTEGER,
    busy_cpus     REAL,               -- cores busy, all programs
    queued_cpus   REAL,               -- of which gpuq's running jobs
    mem_total_mb  INTEGER,
    mem_used_mb   INTEGER,            -- RAM in use (total - available), all programs
    queued_mem_mb INTEGER             -- of which gpuq's running jobs
);
CREATE INDEX IF NOT EXISTS host_samples_ts ON host_samples(ts);

-- GPU energy per local hour (its start, epoch seconds), kept 32 days, for the app's chart.
CREATE TABLE IF NOT EXISTS energy_hours (
    hour    INTEGER PRIMARY KEY,
    gpu_j   REAL NOT NULL DEFAULT 0,
    jobs_j  REAL NOT NULL DEFAULT 0
);

-- GPU energy per local day (YYYY-MM-DD), all of it and the part that went to jobs, in joules.
CREATE TABLE IF NOT EXISTS energy_days (
    day     TEXT PRIMARY KEY,
    gpu_j   REAL NOT NULL DEFAULT 0,
    jobs_j  REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS profiles (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id          INTEGER,
    cmd             TEXT,
    cwd             TEXT,
    ts              REAL,
    exit_code       INTEGER,
    truncated       INTEGER,
    duration_s      REAL,
    startup_s       REAL,           -- launch -> first GPU memory
    peak_vram_mb    INTEGER,        -- NVML, whole process tree (incl. CUDA context)
    torch_reserved_mb INTEGER,
    torch_alloc_mb  INTEGER,
    util_mean       REAL,
    util_p90        REAL,
    util_max        REAL,
    max_temp_c      INTEGER,
    max_power_w     REAL,
    throttle        TEXT,
    extrapolate     TEXT,
    rec_vram_mb     INTEGER,
    rec_util        INTEGER,
    rec_time_s      REAL,
    gpu             INTEGER NOT NULL DEFAULT 1,  -- 0: profiled as a CPU-only job (--no-gpu)
    cpus_mean       REAL,           -- cores the process tree kept busy
    cpus_p90        REAL,
    peak_mem_mb     INTEGER,        -- private resident memory of the process tree
    threads         INTEGER,        -- most threads at once
    cpu_wait        REAL,           -- share of its ready time spent waiting for a CPU (contention)
    rec_cpus        REAL,
    rec_mem_mb      INTEGER
);
"""

# Columns added after the first release, by name. Versions 4 (jobs.cancel_ts, Windows
# port branch) and 5 (jobs.queue_pos) were used on separate branches; 6 has both, so a
# database at either version gets the column it lacks. 7: jobs.parked_ts, queue_state.
# 8: gpu_samples. 9: energy_days, jobs.energy_j. 10: energy_hours. 11: triggers holding a
# paused queue and parked jobs against older gpuq processes. 12: cores and RAM (jobs,
# job_samples, profiles, host_samples). 13: no new columns; CPU-only jobs' GPU readings
# corrected (see _initialize).
SCHEMA_VERSION = 13
ADDED_COLUMNS = (("log_path", "TEXT"), ("cancel_ts", "REAL"), ("queue_pos", "REAL"), ("parked_ts", "REAL"),
                 ("energy_j", "REAL"), ("gpu", "INTEGER NOT NULL DEFAULT 1"), ("cpus", "REAL"),
                 ("mem_mb", "INTEGER"), ("cur_cpus", "REAL"), ("cpu_s", "REAL"), ("cpu_raw_s", "REAL"),
                 ("cpu_raw_ts", "REAL"), ("cur_mem_mb", "INTEGER"), ("peak_mem_mb", "INTEGER"))
# The same for the other tables.
ADDED_ELSEWHERE = {
    "job_samples": (("cpus", "REAL"), ("mem_mb", "INTEGER")),
    "profiles": (("gpu", "INTEGER NOT NULL DEFAULT 1"), ("cpus_mean", "REAL"), ("cpus_p90", "REAL"),
                 ("peak_mem_mb", "INTEGER"), ("threads", "INTEGER"), ("cpu_wait", "REAL"),
                 ("rec_cpus", "REAL"), ("rec_mem_mb", "INTEGER")),
}


def _lock(f) -> None:
    """Exclusive lock on an open file (blocking), on Linux and Windows."""
    if os.name == "nt":
        import msvcrt

        f.seek(0)
        deadline = time.time() + 60
        while True:
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if time.time() > deadline:
                    raise
                time.sleep(0.05)
    else:
        import fcntl

        fcntl.flock(f, fcntl.LOCK_EX)


def _unlock(f) -> None:
    if os.name == "nt":
        import msvcrt

        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(f, fcntl.LOCK_UN)


class DB:
    def __init__(self, path: Optional[str] = None):
        if path is None:
            config.ensure_home()
            path = config.db_path()
        self.path = path
        self.conn = sqlite3.connect(path, timeout=60, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout=60000")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        if self.conn.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
            self._initialize()

    def _initialize(self) -> None:
        # Switching to WAL / creating tables can fail fast with SQLITE_BUSY (no busy
        # handler) when several processes create the DB at once, so serialize on a lock file.
        with open(self.path + ".init.lock", "a") as lock:
            _lock(lock)
            try:
                if self.conn.execute("PRAGMA user_version").fetchone()[0] >= SCHEMA_VERSION:
                    return
                self.conn.execute("PRAGMA journal_mode=WAL")
                self.conn.executescript(SCHEMA)
                # Idempotent: CREATE IF NOT EXISTS above adds missing tables (job_samples, v3);
                # missing columns are added here by name, whatever the version says.
                cols = {r[1] for r in self.conn.execute("PRAGMA table_info(jobs)")}
                for name, decl in ADDED_COLUMNS:
                    if name not in cols:
                        self.conn.execute("ALTER TABLE jobs ADD COLUMN %s %s" % (name, decl))
                for table, added in ADDED_ELSEWHERE.items():
                    have = {r[1] for r in self.conn.execute("PRAGMA table_info(%s)" % table)}
                    for name, decl in added:
                        if name not in have:
                            self.conn.execute("ALTER TABLE %s ADD COLUMN %s %s" % (table, name, decl))
                # 13: up to 12, a CPU-only job's samples held the whole GPU's GPU-Util as its own,
                # and its mean_util was their mean. Keep what its own processes did on the GPU.
                self.conn.execute("UPDATE job_samples SET gpu_util=NULL WHERE gpu_util IS NOT NULL"
                                  " AND job_id IN (SELECT id FROM jobs WHERE NOT gpu)")
                self.conn.execute("UPDATE jobs SET mean_util=(SELECT AVG(sm_util) FROM job_samples WHERE job_id=jobs.id)"
                                  " WHERE NOT gpu AND mean_util IS NOT NULL")
                self.conn.execute("PRAGMA user_version=%d" % SCHEMA_VERSION)
                try:
                    os.chmod(self.path, 0o600)
                except OSError:
                    pass
            finally:
                _unlock(lock)

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """Exclusive-writer transaction (serializes scheduling passes)."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        else:
            self.conn.execute("COMMIT")

    def job(self, job_id: int) -> Optional[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
