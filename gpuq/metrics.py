"""Training curves: where each job's metrics are kept.

A job's own processes never touch the queue database. What they record goes to files
in ``<gpuq home>/metrics/``, and gpuq (the CLI and the app) reads those files:

* ``<job>.sources``: where the job's curves are, one JSON object per line, e.g.
  ``{"kind": "tb", "path": "/abs/events.out.tfevents...", "pid": 1234, "ts": ...}``
  for a TensorBoard event file the guard saw a writer open, or
  ``{"kind": "tbdir", "path": "/abs/dir", "ts": ...}`` from ``gpuq run --tb DIR``.

This module runs inside training processes (the guard imports it when a TensorBoard
writer opens), so it stays light: the standard library and ``gpuq.config`` only, and
nothing in it may raise into the user's program.
"""

from __future__ import annotations

import json
import os
import sys
import time

from . import config


def _debug(msg: str) -> None:
    if os.environ.get("GPUQ_DEBUG"):
        try:
            sys.stderr.write("[gpuq] metrics: %s\n" % msg)
        except Exception:  # no stderr (pythonw), or it is closed
            pass


# --------------------------------------------------------------------- paths


def metrics_dir() -> str:
    return os.path.join(config.home(), "metrics")


def sources_path(job_id) -> str:
    """The sources file of job ``job_id`` (an int, or the digits of one as in GPUQ_JOB_ID)."""
    return os.path.join(metrics_dir(), "%d.sources" % int(job_id))


def _append_line(path: str, line: str) -> None:
    """Append one line with a single write, so lines from several processes of a job
    don't interleave (O_APPEND on a local disk)."""
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)


def note_source(job_id, kind: str, path: str, **extra) -> None:
    """Record that job ``job_id``'s curves are (also) in ``path``: one line in its
    sources file. ``extra`` adds fields, e.g. ``pid``. Never raises."""
    try:
        rec = {"kind": kind, "path": os.path.abspath(path), "ts": time.time()}
        for k, v in extra.items():
            rec.setdefault(k, v)
        _append_line(sources_path(job_id), json.dumps(rec) + "\n")
    except Exception as e:
        _debug("could not note %s %r for job %r: %r" % (kind, path, job_id, e))
