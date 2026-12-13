"""CUDA-init guard: makes every CUDA Python process go through the queue.

``pyhook/sitecustomize.py`` calls :func:`install` at interpreter startup in
every Python that has ``pyhook`` on its PYTHONPATH. Installing is cheap: it
only adds a meta-path finder. Nothing else happens until a gated module is
imported:

* ``torch`` - gated lazily: after ``import torch`` the guard wraps
  ``torch.cuda._lazy_init``, the single choke point that both Python
  (``torch.cuda.*``) and C++ (``tensor.cuda()``, ``device="cuda"``) go through
  on first CUDA use. CPU-only torch code is never blocked.
* frameworks that grab the GPU eagerly (cupy, jax, tensorflow, ...;
  ``gated_imports`` in config) - gated at import time.

TensorBoard writer modules (``WATCHED``) are not gated: importing them never queues
anything. Their ``EventFileWriter`` is patched after import so that each event file
it opens is recorded among the job's training-curve sources (``gpuq/metrics.py``).

On first gated use the process is matched against running jobs: if it (or an
ancestor, e.g. ``gpuq run`` or a launcher) already holds a slot, it proceeds.
Otherwise it is submitted as a new job - with estimates from ``GPUQ_VRAM`` /
``GPUQ_UTIL`` / ``GPUQ_TIME`` if set, else as an *exclusive* job - and blocks
until admitted. The slot is released at interpreter exit (or reaped if the
process dies).

On Windows, Ctrl+Break acts like Ctrl+C (KeyboardInterrupt) in programs started by
``gpuq run`` (it sets ``GPUQ_BREAK_INTERRUPT=1``) and in a process waiting for a slot:
that is how gpuq stops a job gracefully there, since Windows has no SIGTERM to send.

Escape hatch for emergencies only: ``GPUQ_DISABLE=1``.
"""

from __future__ import annotations

import os
import sys

_INSTALLED = False
_STATE = {"acquired": False, "job": None, "owned": False, "owner_pid": None, "torch_patched": False,
          "stats_done": False, "torch_peak_mb": None}
_LOCK = None

# Modules whose EventFileWriter opens TensorBoard event files: tensorboard's is used by
# torch.utils.tensorboard, PyTorch Lightning, the Hugging Face Trainer and Stable-Baselines3.
WATCHED = ("tensorboard.summary.writer.event_file_writer", "tensorboardX.event_file_writer")
# (path, pid) of event files opened before the process was in a job, noted once it joins one.
_PENDING = []
_PENDING_MAX = 100


def install() -> None:
    global _INSTALLED
    if _INSTALLED or os.environ.get("GPUQ_DISABLE") == "1":
        return
    _INSTALLED = True
    targets = {"torch"}
    try:
        from . import config  # stdlib-only, cheap

        targets.update(config.load().get("gated_imports") or [])
    except Exception:
        pass
    targets.difference_update(WATCHED)  # watching a writer never queues anything
    sys.meta_path.insert(0, _Finder(targets, WATCHED))
    if os.name == "nt" and os.environ.get("GPUQ_BREAK_INTERRUPT") == "1":
        _break_as_interrupt()


_BREAK_HANDLER = None


def _break_as_interrupt():
    """Windows: make Ctrl+Break act like Ctrl+C.

    A console control handler turns Ctrl+Break into a real SIGINT. Unlike a Python-level
    SIGBREAK handler, that wakes the main thread from time.sleep() and other waits, and
    it runs the program's own SIGINT handling (KeyboardInterrupt by default).
    Returns a function that undoes it, or None if it was already in place.
    """
    global _BREAK_HANDLER
    if os.name != "nt" or _BREAK_HANDLER is not None:
        return None
    import ctypes
    import signal
    from ctypes import wintypes

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
    def handler(event):
        if event != 1:  # CTRL_BREAK_EVENT
            return False
        try:
            signal.raise_signal(signal.SIGINT)  # runs Python's C handler: sets the flag, wakes sleep()
        except Exception:
            return False
        return True

    k32 = ctypes.WinDLL("kernel32")
    if not k32.SetConsoleCtrlHandler(handler, True):
        return None
    _BREAK_HANDLER = handler  # keep the callback alive

    def undo():
        global _BREAK_HANDLER
        k32.SetConsoleCtrlHandler(handler, False)
        _BREAK_HANDLER = None

    return undo


def _cuda_hidden() -> bool:
    v = os.environ.get("CUDA_VISIBLE_DEVICES")
    return v is not None and v.strip() in ("", "-1")


class _Finder:
    """Meta-path finder that wraps the real loader of gated and watched modules."""

    def __init__(self, targets, watched=()):
        self.targets = set(targets)
        self.watched = set(watched)
        self._busy = set()

    def find_spec(self, fullname, path=None, target=None):
        if (fullname not in self.targets and fullname not in self.watched) or fullname in self._busy:
            return None
        self._busy.add(fullname)
        try:
            spec = None
            for finder in sys.meta_path:
                if finder is self:
                    continue
                fs = getattr(finder, "find_spec", None)
                if fs is None:
                    continue
                spec = fs(fullname, path, target)
                if spec is not None:
                    break
        finally:
            self._busy.discard(fullname)
        loader = getattr(spec, "loader", None)
        if spec is None or loader is None or not hasattr(loader, "exec_module"):
            return spec
        orig_exec = loader.exec_module

        def exec_module(module, _orig=orig_exec, _name=fullname, _watched=fullname in self.watched):
            if _name == "torch":
                _orig(module)
                _safe(_patch_torch)
            elif _watched:
                _orig(module)
                _safe(_watch_writer, module)
            else:
                acquire("import %s" % _name)
                _orig(module)

        try:
            loader.exec_module = exec_module
        except Exception:
            pass
        return spec

    def invalidate_caches(self):
        pass


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception as e:  # never break the user's program because of the guard
        if os.environ.get("GPUQ_DEBUG"):
            sys.stderr.write("[gpuq] guard error in %s: %r\n" % (getattr(fn, "__name__", fn), e))


def _patch_torch() -> None:
    if _STATE["torch_patched"]:
        return
    cuda = sys.modules.get("torch.cuda")
    orig = getattr(cuda, "_lazy_init", None)
    if orig is None or getattr(orig, "_gpuq", False):
        return

    def _lazy_init(*args, **kwargs):
        if not _STATE["acquired"]:
            acquire("torch CUDA init")
            if _STATE["acquired"]:
                result = orig(*args, **kwargs)
                _safe(_after_torch_init, cuda)
                return result
        return orig(*args, **kwargs)

    _lazy_init._gpuq = True
    _lazy_init.__wrapped__ = orig
    # torch.cuda submodules did `from torch.cuda import _lazy_init`; patch those names too.
    for name, mod in list(sys.modules.items()):
        if (name == "torch.cuda" or name.startswith("torch.cuda.")) and getattr(mod, "_lazy_init", None) is orig:
            setattr(mod, "_lazy_init", _lazy_init)
    _STATE["torch_patched"] = True


def _after_torch_init(cuda) -> None:
    import atexit

    atexit.register(_torch_exit_stats)
    limit = os.environ.get("GPUQ_HARD_LIMIT_MB")
    if limit:
        total = cuda.get_device_properties(cuda.current_device()).total_memory / 2**20
        context_mb = 400  # CUDA context + cuBLAS workspace live outside the caching allocator
        frac = max(0.01, min(1.0, (float(limit) - context_mb) / total))
        cuda.set_per_process_memory_fraction(frac)


def _torch_exit_stats() -> None:
    torch = sys.modules.get("torch")
    if _STATE["stats_done"] or torch is None or not torch.cuda.is_initialized():
        return
    _STATE["stats_done"] = True
    stats = {
        "pid": os.getpid(),
        "max_reserved_mb": int(torch.cuda.max_memory_reserved() // 2**20),
        "max_alloc_mb": int(torch.cuda.max_memory_allocated() // 2**20),
    }
    out = os.environ.get("GPUQ_PROFILE_OUT")
    if out:
        import json

        with open(os.path.join(out, "torch-%d.json" % os.getpid()), "w") as f:
            json.dump(stats, f)
    if _STATE["owned"] and _STATE["job"]:
        _STATE["torch_peak_mb"] = stats["max_reserved_mb"]


# ------------------------------------------------- TensorBoard event files
# Each event file a watched writer opens is noted in the job's metrics sources, so gpuq
# can show the job's training curves. The writer itself is left alone: its __init__ runs
# first and unchanged (its exceptions reach the program as before), and noting the file
# can't fail.


def _watch_writer(module) -> None:
    """Wrap ``module.EventFileWriter.__init__`` (at most once per class)."""
    cls = getattr(module, "EventFileWriter", None)
    init = getattr(cls, "__init__", None)
    if not isinstance(cls, type) or init is None or getattr(init, "_gpuq", False):
        return
    import functools
    import time

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        t0 = time.time()
        init(self, *args, **kwargs)
        _safe(_writer_opened, self, args, kwargs, t0)

    __init__._gpuq = True
    cls.__init__ = __init__


def _writer_opened(writer, args, kwargs, t0) -> None:
    path = getattr(writer, "_file_name", None)  # tensorboard
    if not path:  # tensorboardX: its EventsWriter names the file
        path = getattr(getattr(writer, "_ev_writer", None), "_file_name", None)
    if not path:
        logdir = args[0] if args else kwargs.get("logdir", getattr(writer, "_logdir", None))
        path = _new_event_file(logdir, t0)
    if not path:
        return
    path = os.fspath(path)
    if not isinstance(path, str) or "://" in path:  # a remote file system (gs://, s3://): gpuq can't read it
        return
    path = os.path.abspath(path)
    job = os.environ.get("GPUQ_JOB_ID") or _STATE["job"]
    if job:
        from . import metrics

        metrics.note_source(job, "tb", path, pid=os.getpid())
    elif len(_PENDING) < _PENDING_MAX:  # not in a job yet: maybe once the guard queues this process
        _PENDING.append((path, os.getpid()))


def _new_event_file(logdir, t0):
    """The event file this process's writer just opened in ``logdir``, for a writer that
    doesn't say. Event file names hold the writer's pid: events.out.tfevents.<time>.<host>.<pid>.<n>."""
    if logdir is None:
        return None
    import glob

    logdir = os.fspath(logdir)
    best = None
    for p in glob.glob(os.path.join(glob.escape(logdir), "events.out.tfevents.*.%d.*" % os.getpid())):
        try:
            mtime = os.stat(p).st_mtime
        except OSError:
            continue
        # Opened just now, not left behind by an earlier process that had the same pid.
        if mtime >= t0 - 2 and (best is None or mtime > best[0]):
            best = (mtime, p)
    return best[1] if best else None


def _flush_pending(job) -> None:
    """This process has just joined job ``job``: note the event files it opened before."""
    items = _PENDING[:]
    del _PENDING[: len(items)]
    mine = [path for path, pid in items if pid == os.getpid()]  # not a forked parent's
    if mine:
        from . import metrics

        for path in mine:
            metrics.note_source(job, "tb", path, pid=os.getpid())


def _env_estimates():
    from .units import parse_duration_s, parse_size_mb, parse_util

    vram = os.environ.get("GPUQ_VRAM")
    util = os.environ.get("GPUQ_UTIL")
    tim = os.environ.get("GPUQ_TIME")
    exclusive = os.environ.get("GPUQ_EXCLUSIVE") == "1" or not vram
    return {
        "vram_mb": parse_size_mb(vram) if vram else None,
        "util": parse_util(util) if util else 100,
        "time_s": parse_duration_s(tim) if tim else None,
        "exclusive": exclusive,
        "priority": int(os.environ.get("GPUQ_PRIORITY", "0") or 0),
    }


def acquire(reason: str = "CUDA") -> None:
    """Block until this process holds a queue slot (idempotent, thread-safe)."""
    global _LOCK
    if _STATE["acquired"] or os.environ.get("GPUQ_DISABLE") == "1" or _cuda_hidden():
        _STATE["acquired"] = True
        return
    if _LOCK is None:
        import threading

        _LOCK = threading.RLock()
    with _LOCK:
        if _STATE["acquired"]:
            return
        import time

        for attempt in range(5):
            try:
                _acquire_locked(reason)
                return
            except _Refused:
                raise
            except KeyboardInterrupt:
                raise
            except Exception as e:
                if attempt < 4 and "locked" in str(e).lower():
                    time.sleep(0.5 * (attempt + 1))  # transient SQLite contention: retry
                    continue
                # Fail open: a broken queue must not make the user's program unusable.
                sys.stderr.write("[gpuq] WARNING: queue unavailable (%r); running unqueued\n" % (e,))
                _STATE["acquired"] = True
                return


class _Refused(RuntimeError):
    pass


def _acquire_locked(reason: str) -> None:
    import atexit
    import time

    from . import client
    from .units import fmt_dur, fmt_mb

    q = client.Queue()
    holder = q.holder_for(os.getpid())
    if holder is not None and holder["gpu"]:
        _STATE.update(acquired=True, job=holder["id"], owned=False)
        _safe(_flush_pending, holder["id"])
        return
    if holder is not None:
        client.log("%s inside CPU-only job %d (`--no-gpu`): queued for the GPU on its own" % (reason, holder["id"]))
    nested_cpus = 0.0 if holder is not None else None  # on the holder's cores, counted there

    est = _env_estimates()
    argv = [os.path.basename(sys.executable)] + list(sys.argv)
    script = next((a for a in sys.argv if a.endswith(".py")), None)
    name = os.environ.get("GPUQ_NAME") or (os.path.basename(script) if script else "python")
    jid = q.submit(
        name=name,
        cmd=" ".join(argv),
        source="guard",
        vram_mb=est["vram_mb"],
        util=est["util"],
        time_s=est["time_s"],
        exclusive=est["exclusive"],
        priority=est["priority"],
        note="auto-queued at %s" % reason,
        cpus=nested_cpus,
    )
    if est["exclusive"]:
        client.log(
            "%s in pid %d, not launched via `gpuq run`: queued as job %d with NO estimates "
            "-> treated as EXCLUSIVE (whole GPU)." % (reason, os.getpid(), jid)
        )
        if client.in_claude():
            client.log(
                "Claude: per the GPU policy in ~/.claude/CLAUDE.md, measure first with "
                "`gpuq profile -- <cmd>`, then submit with `gpuq run --vram .. --util .. --time .. -- <cmd>`."
            )
    else:
        client.log("%s: queued as job %d (vram %s, util %d%%, time %s)" % (
            reason, jid, fmt_mb(est["vram_mb"]), est["util"], fmt_dur(est["time_s"])))

    t0 = time.time()

    def on_wait(pos, nrun, waited):
        client.log("job %d waiting for the GPU: position %d, %d running, waited %s" % (jid, pos, nrun, fmt_dur(waited)))

    timeout = os.environ.get("GPUQ_WAIT_TIMEOUT")
    undo_break = _break_as_interrupt()  # Windows: Ctrl+Break cancels the wait, like Ctrl+C
    try:
        state = q.wait_admitted(jid, on_wait=on_wait, timeout=float(timeout) if timeout else None)
    except BaseException:
        q.cancel(jid, reason="interrupted while waiting")
        raise
    finally:
        if undo_break is not None:
            undo_break()
    if state != "running":
        raise _Refused("[gpuq] job %d was not admitted (%s); not starting CUDA" % (jid, state))
    if time.time() - t0 > 2:
        client.log("job %d admitted after %s" % (jid, fmt_dur(time.time() - t0)))
    os.environ["GPUQ_JOB_ID"] = str(jid)
    _safe(_flush_pending, jid)
    from .awake import hold

    awake, why_not = hold("%s (job %d) is running" % (name, jid), q.cfg)
    if why_not:
        client.log("can't keep the computer awake while job %d runs: %s" % (jid, why_not))
    _STATE.update(acquired=True, job=jid, owned=True, owner_pid=os.getpid(), awake=awake)
    atexit.register(_release)


def _release() -> None:
    # A forked child inherits atexit handlers; only the process that queued may release.
    if not (_STATE["owned"] and _STATE["job"]) or _STATE["owner_pid"] != os.getpid():
        return
    try:
        _torch_exit_stats()
    except Exception:
        pass
    try:
        from . import client

        q = client.Queue()
        try:
            # Record this job's VRAM while the process still holds it. Usage is sampled by
            # whichever gpuq clients run scheduling passes, so a guarded program that runs
            # alone and briefly would otherwise finish with no measurement at all.
            q.schedule_pass()
        except Exception:
            pass
        q.finish(_STATE["job"], exit_code=None, torch_peak_mb=_STATE["torch_peak_mb"])
    except Exception:
        pass
    if _STATE.get("awake") is not None:
        _STATE["awake"].release()
    _STATE["owned"] = False
