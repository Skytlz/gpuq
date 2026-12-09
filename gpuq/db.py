"""SQLite store. One file, WAL mode, shared by every gpuq client process.

There is no daemon: each client (``gpuq run``, ``gpuq profile``, the guard,
``gpuq status``) runs scheduling passes inside ``BEGIN IMMEDIATE``
transactions, so passes are serialized and all clients agree on the queue.
"""

from __future__ import annotations

import fcntl
import os
import sqlite3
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
    state         TEXT NOT NULL,    -- waiting | running | done | failed | cancelled | lost
    priority      INTEGER NOT NULL DEFAULT 0,
    exclusive     INTEGER NOT NULL DEFAULT 0,
    vram_mb       INTEGER,          -- declared estimate (NULL = whole GPU when exclusive)
    util          INTEGER NOT NULL DEFAULT 100,
    time_s        REAL,             -- declared expected runtime (NULL = unknown)
    submit_ts     REAL NOT NULL,
    start_ts      REAL,
    end_ts        REAL,
    pid           INTEGER,          -- owner process (wrapper or guarded process)
    pid_start     INTEGER,          -- /proc starttime, guards against PID reuse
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
    queue_pos     REAL              -- order among waiting jobs, lower first (`gpuq move`)
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state);

-- Usage of each running job over time (recorded by scheduling passes, <= 1 per 2 s).
CREATE TABLE IF NOT EXISTS job_samples (
    job_id   INTEGER NOT NULL,
    ts       REAL NOT NULL,
    vram_mb  INTEGER,               -- VRAM of the job's process tree
    sm_util  INTEGER,               -- SM % of the job's processes (NVML per-process; NULL if unsupported)
    gpu_util INTEGER                -- device-wide GPU-Util % at that moment
);
CREATE INDEX IF NOT EXISTS job_samples_job ON job_samples(job_id, ts);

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
    rec_time_s      REAL
);
"""

# 4 was used by the Windows port branch (jobs.cancel_ts); this is 5, so databases at either
# version get the columns they lack. Columns added after the first release, by name:
SCHEMA_VERSION = 5
ADDED_COLUMNS = (("log_path", "TEXT"), ("queue_pos", "REAL"))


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
            fcntl.flock(lock, fcntl.LOCK_EX)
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
                self.conn.execute("PRAGMA user_version=%d" % SCHEMA_VERSION)
                try:
                    os.chmod(self.path, 0o600)
                except OSError:
                    pass
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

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
