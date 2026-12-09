"""Training curves: where each job's metrics are kept, and ``log()`` for scripts.

A job's own processes never touch the queue database. What they record goes to files
in ``<gpuq home>/metrics/``, and gpuq (the CLI and the app) reads those files:

* ``<job>.sources``: where the job's curves are, one JSON object per line, e.g.
  ``{"kind": "tb", "path": "/abs/events.out.tfevents...", "pid": 1234, "ts": ...}``
  for a TensorBoard event file the guard saw a writer open, or
  ``{"kind": "tbdir", "path": "/abs/dir", "ts": ...}`` from ``gpuq run --tb DIR``.
* ``<job>.<pid>.jsonl``: numbers a training script sends with ``log()``, one file per
  process (processes never share one), one JSON object per call:
  ``{"step": 1200, "ts": 1765300000.0, "values": {"loss/entropy": 1.37, "kl": 0.0047}}``.
  A value that isn't a finite number (nan, inf) is written as null.

``log()`` is optional: TensorBoard writers are found without it. A training script that
wants to send its own numbers (instead of TensorBoard, or as well) does::

    try:
        from gpuq import metrics
    except ImportError:  # gpuq not installed, or Python started with -I
        metrics = None
    ...
    if metrics:
        metrics.log(step, {"loss/entropy": ent}, kl=kl)

The import fails where gpuq's ``pyhook`` folder isn't on ``PYTHONPATH`` (and always
with ``python -I``, which ignores it), hence the ``try``. Outside a gpuq job ``log()``
does nothing at all.

This module runs inside training processes (the guard imports it when a TensorBoard
writer opens; scripts import it to call ``log()``), so it stays light: the standard
library and ``gpuq.config`` only, and nothing in it may raise into the user's program.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time

from . import config

# A process's .jsonl file is not written past this size: a script that logs every
# micro-step for days can't fill the disk.
MAX_FILE_BYTES = 128 * 2**20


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


def jsonl_path(job_id, pid: int) -> str:
    """The file ``log()`` writes in process ``pid`` of job ``job_id``."""
    return os.path.join(metrics_dir(), "%d.%d.jsonl" % (int(job_id), pid))


def _open_append(path: str) -> int:
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    return os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)


def forget(job_id) -> None:
    """Delete job ``job_id``'s metrics files (its sources and its .jsonl files), for a new
    job whose id an earlier queue (since deleted) had already used. Never raises."""
    try:
        prefix = "%d." % int(job_id)
        folder = metrics_dir()
        for name in os.listdir(folder):
            rest = name[len(prefix):] if name.startswith(prefix) else ""
            if rest == "sources" or (rest.endswith(".jsonl") and rest[:-len(".jsonl")].isdigit()):
                try:
                    os.unlink(os.path.join(folder, name))
                except OSError as e:
                    _debug("could not delete %s (%r)" % (name, e))
    except FileNotFoundError:
        pass
    except Exception as e:
        _debug("could not forget job %r's files (%r)" % (job_id, e))


def _append_line(path: str, line: str) -> None:
    """Append one line with a single write, so lines from several processes of a job
    don't interleave (O_APPEND on a local disk)."""
    fd = _open_append(path)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)


def note_source(job_id, kind: str, path: str, **extra) -> None:
    """Record that job ``job_id``'s curves are (also) in ``path``: one line in its
    sources file. ``extra`` adds fields, e.g. ``pid``. Never raises."""
    try:
        add_source(job_id, kind, path, **extra)
    except Exception as e:
        _debug("could not note %s %r for job %r: %r" % (kind, path, job_id, e))


def add_source(job_id, kind: str, path: str, **extra) -> None:
    """``note_source()`` that raises OSError if the line can't be written: for a folder
    someone adds to a job by hand (``gpuq metrics --tb``, the app), who should hear of it."""
    rec = {"kind": kind, "path": os.path.abspath(path), "ts": time.time()}
    for k, v in extra.items():
        rec.setdefault(k, v)
    _append_line(sources_path(job_id), json.dumps(rec) + "\n")


# ---------------------------------------------------------------------- log()


def log(step, values=None, **kw) -> None:
    """Record the numbers of training step ``step`` for gpuq's training curves.

    ``values`` is a dict, for names that aren't Python identifiers (``"loss/entropy"``);
    keyword arguments are for plain names (``kl=0.0047``). Both may be given: they are
    merged, and a keyword wins over the same name in the dict. (Names ``step`` and
    ``values`` can only go in the dict.) Names are converted with ``str()``.

    A value is anything ``float()`` takes: Python numbers and bools, numpy scalars,
    one-element torch tensors. Others are skipped; nan and inf are written as null.
    ``step`` is converted with ``int()``; if it can't be, the call does nothing, as does
    a call with no value left.

    Only inside a gpuq job (``GPUQ_JOB_ID``, read at each call): elsewhere, and with
    ``GPUQ_DISABLE=1``, it does nothing. A program the guard queues on its own joins its
    job at its first CUDA use; calls made before that are dropped.

    Each call appends one line to ``<gpuq home>/metrics/<job>.<pid>.jsonl``, kept open
    between calls; a forked process writes its own file. Writing stops once the file
    would pass ``MAX_FILE_BYTES``. Thread-safe, and never raises: if anything goes
    wrong, the numbers are dropped (with a message on stderr under ``GPUQ_DEBUG=1``).
    """
    try:
        if os.environ.get("GPUQ_DISABLE") == "1":
            return
        job = os.environ.get("GPUQ_JOB_ID") or _guard_job()
        if not job:
            return
        job = int(job)
        try:
            step = int(step)
        except Exception as e:
            _debug("step %r is not a whole number (%r); nothing recorded" % (step, e))
            return
        vals = {}
        for items in (values.items() if values is not None else (), kw.items()):
            for name, v in items:
                try:
                    name = str(name)
                    x = float(v)
                except Exception as e:
                    _debug("step %d: %r is not a number (%r); skipped" % (step, name, e))
                    continue
                vals[name] = x if math.isfinite(x) else None
        if vals:
            line = json.dumps({"step": step, "ts": time.time(), "values": vals}) + "\n"
            _write(job, line.encode("utf-8"))
    except Exception as e:
        _debug("log() failed: %r" % (e,))


def _guard_job():
    """The job the guard found this process in: a job's descendant whose environment
    lost GPUQ_JOB_ID. Looked up only if the guard is loaded already."""
    guard = sys.modules.get("gpuq.guard")
    return getattr(guard, "_STATE", {}).get("job") if guard is not None else None


# This process's .jsonl file. key: the (pid, job) it is for; fd: open, or None before
# the first call and once writing it has stopped; size: bytes in it.
_OUT = {"key": None, "fd": None, "size": 0}
_LOCK = threading.RLock()  # reentrant: a signal handler may log in the middle of a call


def _write(job: int, data: bytes) -> None:
    key = (os.getpid(), job)
    with _LOCK:
        if _OUT["key"] != key:
            _open(key)
        fd = _OUT["fd"]
        if fd is None:
            return
        if _OUT["size"] + len(data) > MAX_FILE_BYTES:
            _stop("has reached the %d MiB gpuq keeps per process; later metrics are dropped"
                  % (MAX_FILE_BYTES // 2**20))
            return
        try:
            n = os.write(fd, data)
        except OSError as e:
            _stop("could not be written (%r); later metrics are dropped" % (e,))
            return
        _OUT["size"] += n
        if n < len(data):  # the disk is full: the line is cut short, and so would the next be
            _stop("could not be written whole (disk full?); later metrics are dropped")


def _open(key) -> None:
    """Switch to the file of ``key`` = (pid, job). The process forked, or (rarely) joined
    another job: open the new file once, with no retry if that fails."""
    old, old_key = _OUT["fd"], _OUT["key"]
    _OUT.update(key=key, fd=None, size=0)  # (out of _OUT before it is closed, as in _stop)
    if old is not None and old_key[0] == key[0]:  # ours, not a forked parent's: done with it
        _close(old)
    path = jsonl_path(key[1], key[0])
    try:
        fd = _open_append(path)
    except OSError as e:
        _debug("could not open %s (%r); this process's metrics are dropped" % (path, e))
        return
    try:
        size = os.fstat(fd).st_size  # 0, unless a process with the same pid ran in this job
    except OSError:
        size = 0
    _OUT.update(fd=fd, size=size)


def _stop(why: str) -> None:
    """Stop writing this process's file (for good: no retry on every call)."""
    _debug("%s %s" % (jsonl_path(_OUT["key"][1], _OUT["key"][0]), why))
    # Out of _OUT before it is closed: _reset() in a forked child closes what _OUT holds,
    # and the number of a closed fd may already be another file's.
    fd, _OUT["fd"] = _OUT["fd"], None
    _close(fd)


def _close(fd) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _reset() -> None:
    """Forget this process's file (closing it) and start with a new lock. Run in the child
    of a fork: its file is the parent's, and the parent's lock may be held by a thread
    that the child doesn't have."""
    global _LOCK
    try:
        _LOCK = threading.RLock()
        fd = _OUT["fd"]
        _OUT.update(key=None, fd=None, size=0)
        if fd is not None:
            _close(fd)
    except Exception:
        pass


if hasattr(os, "register_at_fork"):  # POSIX
    os.register_at_fork(after_in_child=_reset)
