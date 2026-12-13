"""``gpuq run`` and ``gpuq profile``: launch a command inside a queue slot."""

from __future__ import annotations

import ctypes
import glob
import json
import math
import os
import shlex
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Set

from . import config, host, metrics, procs
from .client import SAMPLE_EVERY_S, Queue, QueueError, drop_spec, load_spec, log, save_spec
from .awake import hold as hold_awake
from .energy import fmt_energy_cost
from .nvml import Probe
from .units import ceil_to, flag_dur, flag_size, fmt_cpus, fmt_dur, fmt_mb, fmt_temp

IS_WIN = os.name == "nt"
if IS_WIN:
    from . import winapi


# ----------------------------------------------------------------- helpers


def _stop_signals() -> List[int]:
    """Signals that mean "stop" to the wrapper: SIGINT/SIGTERM/SIGHUP, or on Windows
    Ctrl+C and Ctrl+Break (SIGTERM is never delivered there)."""
    if IS_WIN:
        return [signal.SIGINT, signal.SIGBREAK]
    return [signal.SIGINT, signal.SIGTERM, signal.SIGHUP]


class _Child:
    """The job's command, started so that gpuq can stop its whole process tree.

    Linux: dies with the wrapper (PR_SET_PDEATHSIG); ``new_session`` gives it its own
    process group. Windows: started suspended in a new process group, placed in a Job
    Object that dies with the wrapper, then resumed; stopped with Ctrl+Break (which the
    guard turns into KeyboardInterrupt) and, if need be, by terminating the Job Object.
    Ctrl+Break needs a console shared with the command: if gpuq has none (started
    detached, or by pythonw), the command gets a hidden console of its own, which gpuq
    attaches to for the moment it sends Ctrl+Break.
    """

    def __init__(self, cmd: List[str], env: dict, out, new_session: bool = False):
        self.new_session, self.job = new_session, None
        kw = dict(env=env, stdout=out, stderr=subprocess.STDOUT if out else None)
        if IS_WIN:
            env["GPUQ_BREAK_INTERRUPT"] = "1"
            flags = winapi.CREATE_SUSPENDED | winapi.CREATE_NEW_PROCESS_GROUP
            self.shares_console = winapi.has_console()
            if not self.shares_console:
                flags |= winapi.CREATE_NO_WINDOW  # its own hidden console, not a new window
                if out is None:  # a new console would take its output: pass ours on explicitly
                    kw.update(stdout=_std_handle(sys.stdout), stderr=_std_handle(sys.stderr))
            self.job = winapi.Job()
            self.proc = subprocess.Popen(cmd, creationflags=flags, **kw)
            try:
                self.job.assign(self.proc.pid)
            except OSError as e:
                log("warning: no Job Object for the command (%s); processes it starts may outlive gpuq" % e)
            if winapi.resume(self.proc.pid) == 0:
                self.proc.kill()
                raise OSError("could not resume the suspended process")
        else:
            self.proc = subprocess.Popen(cmd, start_new_session=new_session, preexec_fn=_pdeathsig, **kw)
        self.pid = self.proc.pid

    def send(self, sig: int) -> None:
        """POSIX: a signal to the command (its whole group if it has its own session)."""
        try:
            if self.new_session:
                os.killpg(self.pid, sig)
            else:
                self.proc.send_signal(sig)
        except OSError:
            pass

    def interrupt(self) -> None:
        """The Ctrl+C equivalent: lets the program save and exit."""
        if not IS_WIN:
            self.send(signal.SIGINT)
        elif self.proc.poll() is None and not winapi.send_break(self.pid, attach=not self.shares_console):
            log("could not send Ctrl+Break to pid %d; terminating it" % self.pid)
            self.kill()

    def kill(self) -> None:
        if not IS_WIN:
            self.send(signal.SIGKILL)
        elif not (self.job and self.job.terminate(1)):
            self.proc.kill()

    def close(self) -> None:
        if self.job is not None:
            self.job.close()  # anything the command left running dies with the job
            self.job = None


def _std_handle(stream):
    """Our stdout/stderr for a child, or DEVNULL if we have none (pythonw)."""
    try:
        return stream.fileno() if stream is not None else subprocess.DEVNULL
    except (OSError, ValueError, AttributeError):
        return subprocess.DEVNULL


class _Escalation:
    """Stop a child step by step: [(seconds after start, action), ...]."""

    def __init__(self, steps):
        self.steps, self.t0 = list(steps), None

    @property
    def started(self) -> bool:
        return self.t0 is not None

    def start(self) -> None:
        if self.t0 is None:
            self.t0 = time.time()
            self.tick()

    def tick(self) -> None:
        while self.t0 is not None and self.steps and time.time() - self.t0 >= self.steps[0][0]:
            self.steps.pop(0)[1]()


def _pdeathsig() -> None:
    """In the child: die with SIGTERM if the gpuq wrapper dies (no orphaned GPU users)."""
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception:
        pass


def _tty_foreground() -> bool:
    try:
        return os.isatty(0) and os.tcgetpgrp(0) == os.getpgrp()
    except OSError:
        return False


def default_name(cmd: List[str]) -> str:
    for a in cmd:
        if a.endswith(".py") or a.endswith(".sh"):
            return os.path.basename(a)
    if len(cmd) >= 3 and cmd[1] == "-m":
        return cmd[2]
    return os.path.basename(cmd[0]) if cmd else "job"


@dataclass
class Estimate:
    vram_mb: Optional[int] = None
    util: Optional[int] = None
    time_s: Optional[float] = None
    exclusive: bool = False
    source: str = "flags"
    gpu: bool = True              # False: CPU-only (--no-gpu)
    cpus: Optional[float] = None  # cores (None: not said; counted as one)
    mem_mb: Optional[int] = None  # RAM

    def describe(self) -> str:
        host_part = ""
        if self.cpus is not None:
            host_part += ", %s core%s" % (fmt_cpus(self.cpus), "" if self.cpus == 1 else "s")
        if self.mem_mb is not None:
            host_part += ", RAM %s" % fmt_mb(self.mem_mb)
        if not self.gpu:
            return "CPU only%s, time %s" % (host_part, fmt_dur(self.time_s))
        if self.exclusive:
            return "EXCLUSIVE (whole GPU)%s, time %s" % (host_part, fmt_dur(self.time_s))
        return "vram %s, util %d%%%s, time %s" % (fmt_mb(self.vram_mb), self.util or 100, host_part,
                                                  fmt_dur(self.time_s))


class _Sampler(threading.Thread):
    """Samples NVML for a job's process tree: peak VRAM, device util, thermals."""

    def __init__(self, probe: Probe, roots: Callable[[], Set[int]], interval: float):
        super().__init__(daemon=True)
        self.probe, self.roots, self.interval = probe, roots, interval
        self._halt = threading.Event()
        self.peak_mb = 0
        self.util: List[int] = []
        self.first_gpu_ts: Optional[float] = None
        self.max_temp: Optional[int] = None
        self.max_power: Optional[float] = None
        self.power_limit: Optional[float] = None
        self.throttle: Set[str] = set()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                self.sample()
            except Exception:
                pass
            self._halt.wait(self.interval)

    def sample(self) -> None:
        snap = self.probe.snapshot()
        roots = self.roots()
        mb = sum(m for p, m in snap.procs.items() if procs.belongs_to(p, roots))
        if mb > 0:
            if self.first_gpu_ts is None:
                self.first_gpu_ts = snap.ts
            self.peak_mb = max(self.peak_mb, mb)
            if snap.util is not None:
                self.util.append(min(100, snap.util))
            if snap.temp_c is not None:
                self.max_temp = max(self.max_temp or 0, snap.temp_c)
            if snap.power_w is not None:
                self.max_power = max(self.max_power or 0.0, snap.power_w)
            self.power_limit = snap.power_limit_w
            self.throttle.update(snap.throttle)

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=5)

    def mean_util(self) -> Optional[float]:
        return sum(self.util) / len(self.util) if self.util else None


class _CpuSampler(threading.Thread):
    """Samples a job's process tree for the CPU side of a profile: the cores it keeps busy
    (each second), its private memory, its threads, and how long its threads waited for a
    CPU while ready to run (contention from other programs)."""

    def __init__(self, roots: Callable[[], Set[int]], interval: float = 0.5):
        super().__init__(daemon=True)
        self.roots, self.interval = roots, interval
        self._halt = threading.Event()
        self.cores: List[float] = []
        self.peak_mem_mb = 0
        self.max_threads = 0
        self.run_ns = self.wait_ns = 0
        self._last: Optional[tuple] = None  # (ts, tree CPU seconds, run ns, wait ns)

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                self.sample()
            except Exception:
                pass
            self._halt.wait(self.interval)

    def sample(self) -> None:
        table = host.process_table()
        pids = host.tree(self.roots(), table)
        if not pids:
            return
        now = time.time()
        cpu = host.tree_cpu_s(pids, table)
        run, wait = host.run_wait_ns(pids)
        self.peak_mem_mb = max(self.peak_mem_mb, host.tree_mem_mb(pids))
        self.max_threads = max(self.max_threads, host.tree_threads(pids))
        if self._last is None:
            self._last = (now, cpu, run, wait)
            return
        t0, c0, r0, w0 = self._last
        if now - t0 >= 0.95:
            self.cores.append(max(0.0, cpu - c0) / (now - t0))
            # Threads come and go: count only the growth of the ones that stayed.
            if run >= r0 and wait >= w0:
                self.run_ns += run - r0
                self.wait_ns += wait - w0
            self._last = (now, cpu, run, wait)

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=5)
        try:
            self.sample()  # the last stretch
        except Exception:
            pass

    def wait_share(self) -> Optional[float]:
        ready = self.run_ns + self.wait_ns
        return self.wait_ns / ready if ready > 0 else None


def _percentile(xs: List[int], q: float) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


class _Interrupted(Exception):
    def __init__(self, sig: int):
        super().__init__(sig)
        self.sig = sig


_HANGUP = 2 if IS_WIN else int(signal.SIGHUP)  # Windows: CTRL_CLOSE_EVENT, the console closed
_CANCEL_SIGNALS = (signal.SIGINT, signal.SIGBREAK) if IS_WIN else (signal.SIGINT,)


def _wait_for_slot(q: Queue, jid: int, timeout: Optional[float], background: bool = False) -> str:
    """Block until admitted. Returns the job's state, or what stopped the wait:

    - Ctrl+C (SIGINT, Windows Ctrl+Break) cancels the job: "signal:N";
    - a closed terminal (SIGHUP, Windows: the console closed) hands the job to a
      background gpuq that keeps its place, with output to a log: "handed:N";
    - SIGTERM (shutdown, logout, a kill; Windows: log-off, shutdown) parks it: it keeps
      its place and `gpuq resume` restarts it: "parked:N". A ``background`` holder parks
      on a closed terminal too.
    """

    def raise_interrupt(sig, _frame):
        raise _Interrupted(sig)

    old = {s: signal.signal(s, raise_interrupt) for s in _stop_signals()}
    undo_session = None
    if IS_WIN:
        # Runs on another thread, and Windows ends the process right after: act there.
        def session_end(event):
            _leave_queue(Queue(), jid, event, background, logoff=event != winapi.CTRL_CLOSE_EVENT)

        undo_session = winapi.on_session_end(session_end)
    t0 = time.time()
    try:
        def on_wait(pos, nrun, waited):
            paused = " (the queue is paused: `gpuq resume` starts it)" if q.queue_state()["paused"] else ""
            log("job %d waiting: position %d in queue, %d running, waited %s%s  (see `gpuq status`)"
                % (jid, pos, nrun, fmt_dur(waited), paused))

        state = q.wait_admitted(jid, on_wait=on_wait, timeout=timeout)
    except _Interrupted as e:
        if e.sig in _CANCEL_SIGNALS:  # Ctrl+C: the user means it
            q.cancel(jid, reason="interrupted while waiting")
            log("job %d cancelled while waiting" % jid)
            return "signal:%d" % e.sig
        return _leave_queue(q, jid, e.sig, background)
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        if undo_session is not None:
            undo_session()
    if state == "running" and time.time() - t0 > 2:
        log("job %d admitted after %s" % (jid, fmt_dur(time.time() - t0)))
    return state


def _leave_queue(q: Queue, jid: int, sig: int, background: bool, logoff: bool = False) -> str:
    """This process stops holding waiting job ``jid``: park it, and after a closed terminal
    start a background gpuq that takes it over. ``logoff``: Windows is logging off or
    shutting down; pause the queue so the job keeps its place (Windows' Fast Startup keeps
    the boot time, so the restart check after the next boot can't tell)."""
    if not q.park(jid, os.getpid()):
        return "signal:%d" % sig  # no longer waiting, or not ours
    if logoff:
        q.pause("restart")
    if sig == _HANGUP and not background:
        path = relaunch(q, jid)
        if path:
            log("job %d continues in the background: output goes to %s" % (jid, path))
            return "handed:%d" % sig
    log("job %d parked: it keeps its place in the queue, and `gpuq resume` (Start in the app) restarts it" % jid)
    return "parked:%d" % sig


def relaunch(q: Queue, jid: int) -> Optional[str]:
    """Start a background gpuq that takes over parked job ``jid``: it waits for its turn
    and then runs the saved command in its saved folder and environment, with output to
    the job's log. Returns the log's path, or None if nothing was saved for the job."""
    from .cli import background_popen_kwargs, gpuq_argv

    spec = load_spec(jid)
    if spec is None:
        return None
    path = spec.get("log_path") or os.path.join(config.home(), "logs", "job-%d.log" % jid)
    if spec.get("log_path") != path:
        spec["log_path"] = path
        save_spec(jid, spec)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with q.db.tx() as c:
        c.execute("UPDATE jobs SET log_path=? WHERE id=?", (path, jid))
    env = dict(spec.get("env") or os.environ)
    cwd = spec.get("cwd") if os.path.isdir(spec.get("cwd") or "") else None
    with open(path, "ab") as out:
        subprocess.Popen(gpuq_argv() + ["_hold", str(jid)], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                         stdout=out, stderr=subprocess.STDOUT, **background_popen_kwargs())
    return path


def resume_queue(q: Queue, at_login: bool = False) -> List[str]:
    """``gpuq resume``: restart the parked jobs (each keeps its place in the queue), then
    start the queue. ``at_login`` (the autostart entry): only if ``start_at_login`` is on,
    and never when you paused the queue yourself. Returns what happened, line by line."""
    q.schedule_pass()  # notices a restart: parks the jobs left without a process, pauses
    st = q.queue_state()
    if at_login:
        if not q.cfg.get("start_at_login"):
            return []
        if st["paused"] and st["reason"] == "user":
            return ["the queue was paused by you: it stays paused"]
    lines, started = [], []
    for jid in q.parked_ids():
        path = relaunch(q, jid)
        if path:
            started.append(jid)
            lines.append("job %d restarted: output goes to %s" % (jid, path))
        else:
            q.cancel(jid, reason="could not restart it: nothing was saved for it")
            lines.append("job %d cancelled: nothing was saved to restart it with" % jid)
    # Let the new gpuq processes take their jobs over first, so jobs behind them can't
    # overtake them the moment the queue starts.
    deadline = time.time() + 15
    while started and time.time() < deadline and set(q.parked_ids()) & set(started):
        time.sleep(0.2)
    lines.append("queue started" if q.unpause() else "the queue was already running")
    try:
        q.schedule_pass()
    except sqlite3.OperationalError:
        pass
    return lines


def hold_job(jid: int) -> int:
    """``gpuq _hold ID``: take over parked job ``jid``, wait for its turn, run it."""
    q = Queue()
    spec = load_spec(jid)
    if spec is None:
        log("job %d: nothing was saved to restart it with" % jid)
        return 2
    if not q.claim(jid, os.getpid()):
        log("job %d is not waiting to be restarted (another gpuq took it over, or it ended)" % jid)
        return 0
    row = q.db.job(jid)
    log("job %d (%s) restarted: waiting for its turn" % (jid, row["name"] or jid))
    try:
        os.chdir(spec.get("cwd") or ".")
    except OSError as e:
        q.cancel(jid, reason="could not restart it: its folder is gone (%s)" % e)
        log("job %d cancelled: %s" % (jid, e))
        return 1
    est = Estimate(vram_mb=row["vram_mb"], util=row["util"], time_s=row["time_s"], exclusive=bool(row["exclusive"]),
                   source="saved", gpu=bool(row["gpu"]), cpus=row["cpus"], mem_mb=row["mem_mb"])
    state = _wait_for_slot(q, jid, None, background=True)
    if state != "running":
        if not state.startswith(("parked", "handed")):
            log("job %d not started (%s)" % (jid, state))
        return _waited_exit(state)
    drop_spec(jid)
    # Our own output already is the job's log (relaunch): the command inherits it, so both
    # write through one handle. Two handles to the file would overwrite each other on
    # Windows, where appending isn't atomic.
    return _run_admitted(q, jid, list(spec["argv"]), dict(spec.get("env") or os.environ), est,
                         bool(spec.get("hard_limit")), None)


def _waited_exit(state: str) -> int:
    if ":" in state:
        return 128 + int(state.split(":")[1]) if not state.startswith("signal") else 130
    return 3


def _quiet_pass(q: Queue) -> None:
    try:
        q.schedule_pass()
    except sqlite3.OperationalError:
        pass


def _exit_status(rc: int) -> int:
    return rc if rc >= 0 else 128 - rc  # POSIX: killed by signal N -> 128+N, like a shell


# ---------------------------------------------------------------------- run


def resolve_estimate(q: Queue, vram, util, time_s, exclusive: bool, from_profile: Optional[int],
                     cpus: Optional[float] = None, mem_mb: Optional[int] = None, no_gpu: bool = False) -> Estimate:
    if no_gpu and (vram is not None or util is not None or exclusive):
        raise SystemExit("gpuq: --no-gpu is for jobs that don't use the GPU: leave out --vram, --util and --exclusive")
    est = Estimate(vram_mb=vram, util=util, time_s=time_s, exclusive=exclusive, cpus=cpus, mem_mb=mem_mb,
                   gpu=not no_gpu)
    if from_profile is not None:
        row = q.db.conn.execute("SELECT * FROM profiles WHERE id=?", (from_profile,)).fetchone()
        if row is None:
            raise SystemExit("gpuq: no profile #%d (see `gpuq profiles`)" % from_profile)
        if est.gpu and vram is None and not exclusive and row["rec_vram_mb"] is None and row["rec_cpus"] is not None:
            est.gpu = False  # the profiled run never used the GPU
        if est.gpu:
            est.vram_mb = est.vram_mb if est.vram_mb is not None else row["rec_vram_mb"]
            est.util = est.util if est.util is not None else row["rec_util"]
        est.time_s = est.time_s if est.time_s is not None else row["rec_time_s"]
        est.cpus = est.cpus if est.cpus is not None else row["rec_cpus"]
        est.mem_mb = est.mem_mb if est.mem_mb is not None else row["rec_mem_mb"]
        est.source = "profile #%d" % from_profile
    if not est.gpu:
        est.vram_mb, est.util, est.exclusive = 0, 0, False
        return est
    if est.vram_mb is None and not est.exclusive:
        est.exclusive = True
        est.source = "default (no --vram)"
    if est.util is None:
        est.util = 100
    return est


def _open_log(path: Optional[str]):
    if not path:
        return None
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return open(path, "ab", buffering=0)


def _note_tb_dirs(jid: int, tb_dirs: Optional[List[str]]) -> None:
    """``--tb DIR``: the job's TensorBoard logs are in these folders (gpuq/metrics.py). Noted
    when the job is queued, so the note outlives this process if the job is parked and restarted."""
    for d in tb_dirs or []:
        metrics.note_source(jid, "tbdir", os.path.abspath(os.path.expanduser(d)))


def run_job(cmd: List[str], *, name: Optional[str], est: Estimate, priority: int, hard_limit: bool,
            wait_timeout: Optional[float], note: Optional[str] = None, log_file: Optional[str] = None,
            now: bool = False, tb_dirs: Optional[List[str]] = None) -> int:
    """Queue ``cmd``, wait for a slot, run it. ``now``: start right away, even next to
    running jobs and whether or not it fits (``gpuq run --now``). ``tb_dirs``: folders the
    command writes TensorBoard logs to (``gpuq run --tb``)."""
    q = Queue()
    holder = q.holder_for(os.getpid())
    if holder is not None and (holder["gpu"] or not est.gpu):
        log("already inside job %d; running directly within its slot" % holder["id"])
        _note_tb_dirs(holder["id"], tb_dirs)
        return _exit_status(subprocess.call(cmd))
    if holder is not None:  # a GPU job inside a CPU-only one: it still needs its turn on the GPU
        log("inside CPU-only job %d: this GPU job is queued for the GPU, on that job's cores" % holder["id"])
        est.cpus, est.mem_mb = 0.0, None  # its processes are that job's: counted there

    name = name or default_name(cmd)
    jid = q.submit(
        name=name, cmd=shlex.join(cmd) if hasattr(shlex, "join") else " ".join(cmd), source="run",
        vram_mb=None if est.exclusive else est.vram_mb, util=100 if est.exclusive else est.util,
        time_s=est.time_s, exclusive=est.exclusive, priority=priority, note=note,
        log_path=os.path.abspath(os.path.expanduser(log_file)) if log_file else None,
        gpu=est.gpu, cpus=est.cpus, mem_mb=est.mem_mb,
    )
    _note_tb_dirs(jid, tb_dirs)
    log("job %d (%s) queued: %s" % (jid, name, est.describe()))
    try:  # what it takes to restart the job if this process ends before it runs
        save_spec(jid, {"argv": list(cmd), "cwd": os.getcwd(), "env": dict(os.environ),
                        "log_path": os.path.abspath(os.path.expanduser(log_file)) if log_file else None,
                        "hard_limit": bool(hard_limit)})
    except OSError as e:
        log("warning: could not save job %d for a restart (%s): it won't survive a shutdown" % (jid, e))
    if now:
        try:
            msg, warnings = q.start_now(jid, reason="started with --now")
        except QueueError as e:  # e.g. another client's pass admitted it in the meantime
            msg, warnings = str(e), []
        log("job %d %s" % (jid, msg))
        for w in warnings:
            log("warning: %s" % w)
    if est.exclusive and est.source.startswith("default"):
        log("no estimates given -> exclusive. Measure with `gpuq profile` and pass --vram/--util/--time "
            "so jobs can share the GPU (or --no-gpu if it doesn't use the GPU).")
    elif not est.gpu and est.cpus is None:
        log("no --cpus given: counted as 1 core. Measure with `gpuq profile --no-gpu` and pass --cpus/--mem.")
    elif est.time_s is None:
        log("no --time given: other jobs cannot backfill around this one and ETAs are unknown.")

    state = _wait_for_slot(q, jid, wait_timeout)
    if state != "running":
        if not state.startswith(("parked", "handed")):
            log("job %d not started (%s)" % (jid, state))
        return _waited_exit(state)
    drop_spec(jid)
    return _run_admitted(q, jid, cmd, dict(os.environ), est, hard_limit, log_file)


def _keep_awake(q: Queue, jid: int):
    """Keep the computer from sleeping while job ``jid`` runs (None: off, or not possible)."""
    row = q.db.job(jid)
    name = (row["name"] if row is not None else None) or "job %d" % jid
    awake, why_not = hold_awake("%s (job %d) is running" % (name, jid), q.cfg)
    if why_not:
        log("can't keep the computer awake while job %d runs: %s" % (jid, why_not))
    return awake


def _run_admitted(q: Queue, jid: int, cmd: List[str], env: dict, est: Estimate, hard_limit: bool,
                  log_file: Optional[str]) -> int:
    """Run admitted job ``jid``'s command and record how it went, keeping the computer awake."""
    awake = _keep_awake(q, jid)
    try:
        return _run_command(q, jid, cmd, env, est, hard_limit, log_file)
    finally:
        if awake is not None:
            awake.release()


def _run_command(q: Queue, jid: int, cmd: List[str], env: dict, est: Estimate, hard_limit: bool,
                 log_file: Optional[str]) -> int:
    env["GPUQ_JOB_ID"] = str(jid)
    if hard_limit and est.vram_mb and not est.exclusive:
        env["GPUQ_HARD_LIMIT_MB"] = str(est.vram_mb)
    if est.cpus:  # (0: inside a CPU-only job, whose thread settings it inherits)
        threads = host.thread_env(env, est.cpus)
        env.update(threads)
        if "OMP_NUM_THREADS" in threads:
            log("job %d: thread pools sized to %s (OMP_NUM_THREADS and the like, and GPUQ_CPUS; set them "
                "yourself to choose otherwise)" % (jid, threads["GPUQ_CPUS"]))
    t0 = time.time()
    out = _open_log(log_file)
    try:
        child = _Child(cmd, env, out)
    except OSError as e:
        log("could not start %r: %s" % (cmd[0], e))
        q.finish(jid, exit_code=127)
        return 127
    q.set_child(jid, child.pid)

    stopped = {"by": None}  # the session is ending under the job (shutdown, logout, closed terminal)
    undo_session = None
    if IS_WIN:
        # The command has its own process group, so Ctrl+C in the terminal reaches only
        # this wrapper: pass it on as Ctrl+Break.
        for s in _stop_signals():
            signal.signal(s, lambda _s, _f: child.interrupt())

        def session_end(event):
            stopped["by"] = event
            Queue().mark_interrupted(jid, "the console closed, or Windows logged off or shut down while it ran")
            child.interrupt()

        undo_session = winapi.on_session_end(session_end)
    else:
        def forward(sig, _frame):
            if sig in (signal.SIGTERM, signal.SIGHUP):
                stopped["by"] = sig
            child.send(sig)

        # Ctrl-C from a terminal already reaches the child (same process group).
        signal.signal(signal.SIGINT, (lambda s, f: None) if _tty_foreground() else forward)
        signal.signal(signal.SIGTERM, forward)
        signal.signal(signal.SIGHUP, forward)

    # Windows: `gpuq cancel` cannot signal this process, so it records a request we poll.
    def give_up():
        log("job %d did not stop within 15s of Ctrl+Break; terminating it" % jid)
        child.kill()

    stopping = _Escalation([(0, child.interrupt), (15, give_up)])
    while True:
        try:
            rc = child.proc.wait(timeout=SAMPLE_EVERY_S)
            break
        except subprocess.TimeoutExpired:
            _quiet_pass(q)  # records this job's usage sample; admits others promptly
            if IS_WIN and not stopping.started and q.cancel_requested(jid):
                log("job %d: cancel requested; stopping it (Ctrl+Break, then terminate after 15s)" % jid)
                stopping.start()
            stopping.tick()
    child.close()
    if undo_session is not None:
        undo_session()
    elapsed = time.time() - t0
    if out is not None:
        out.close()
    q.finish(jid, exit_code=rc, interrupted=stopped["by"] is not None)
    row = q.db.job(jid)
    peak = (row["peak_vram_mb"] or 0) if row is not None else 0

    msg = "job %d finished: exit %d after %s" % (jid, rc, fmt_dur(elapsed))
    if est.time_s:
        msg += " (est %s)" % fmt_dur(est.time_s)
    if peak:
        msg += ", peak VRAM %s" % fmt_mb(peak)
        if est.vram_mb and not est.exclusive:
            msg += " (est %s)" % fmt_mb(est.vram_mb)
    if row is not None and row["mean_util"] is not None and est.gpu:
        msg += ", mean GPU use %.0f%%" % row["mean_util"]
    cores = row["cpu_s"] / elapsed if row is not None and row["cpu_s"] is not None and elapsed > 0 else None
    if cores is not None:
        msg += ", mean %s core%s" % (fmt_cpus(cores), "" if fmt_cpus(cores) == "1" else "s")
        if est.cpus is not None:
            msg += " (est %s)" % fmt_cpus(est.cpus)
    peak_mem = (row["peak_mem_mb"] or 0) if row is not None else 0
    if peak_mem:
        msg += ", peak RAM %s" % fmt_mb(peak_mem)
        if est.mem_mb is not None:
            msg += " (est %s)" % fmt_mb(est.mem_mb)
    if row is not None and row["energy_j"]:
        msg += ", GPU energy %s" % fmt_energy_cost(row["energy_j"], q.cfg, " ")
    log(msg)
    if est.vram_mb and not est.exclusive and peak > est.vram_mb * 1.1 + 128:
        log("WARNING: job exceeded its VRAM estimate; re-profile and raise --vram next time.")
    if est.cpus is not None and cores is not None and cores > est.cpus * 1.25 + 0.5:
        log("WARNING: job kept %s cores busy, more than its --cpus %s; re-profile and raise --cpus next time."
            % (fmt_cpus(cores), fmt_cpus(est.cpus)))
    if est.mem_mb is not None and peak_mem > est.mem_mb * 1.1 + 128:
        log("WARNING: job exceeded its RAM estimate; re-profile and raise --mem next time.")
    if est.time_s and elapsed > est.time_s * 1.25 + 30:
        log("WARNING: job ran %.1fx longer than its --time estimate; update it next time." % (elapsed / est.time_s))
    return _exit_status(rc)


# ------------------------------------------------------------------ profile


@dataclass
class ProfileResult:
    profile_id: int = 0
    job_id: int = 0
    cmd: str = ""
    exit_code: Optional[int] = None
    truncated: bool = False
    interrupted: bool = False
    duration_s: float = 0.0
    startup_s: Optional[float] = None
    gpu_phase_s: Optional[float] = None
    peak_vram_mb: int = 0
    torch_reserved_mb: Optional[int] = None
    torch_alloc_mb: Optional[int] = None
    util_mean: Optional[float] = None
    util_p90: Optional[float] = None
    util_max: Optional[float] = None
    max_temp_c: Optional[int] = None
    max_power_w: Optional[float] = None
    power_limit_w: Optional[float] = None
    throttle: List[str] = field(default_factory=list)
    extrapolate: Optional[str] = None
    est_total_s: Optional[float] = None
    rec_vram_mb: Optional[int] = None
    rec_util: Optional[int] = None
    rec_time_s: Optional[float] = None
    gpu: bool = True                    # False: profiled as a CPU-only job (--no-gpu)
    cpus_mean: Optional[float] = None   # cores the process tree kept busy
    cpus_p90: Optional[float] = None
    peak_mem_mb: Optional[int] = None   # private resident memory of the tree
    threads: Optional[int] = None
    cpu_wait: Optional[float] = None    # share of its ready time spent waiting for a CPU
    rec_cpus: Optional[float] = None
    rec_mem_mb: Optional[int] = None
    warnings: List[str] = field(default_factory=list)


def _parse_extrapolate(spec: Optional[str]) -> Optional[float]:
    if not spec:
        return None
    try:
        run, total = spec.replace(":", "/").split("/")
        factor = float(total) / float(run)
    except (ValueError, ZeroDivisionError):
        raise SystemExit("gpuq: --extrapolate expects RUN/TOTAL, e.g. 20/5000 (steps profiled / steps in the real run)")
    if factor <= 0:
        raise SystemExit("gpuq: --extrapolate factor must be positive")
    return factor


CONTENDED = 0.15  # a profile whose threads waited for a CPU this share of the time was measured on a busy computer


def profile_job(cmd: List[str], *, name: Optional[str], max_time: Optional[float], interval: float,
                extrapolate: Optional[str], wait_timeout: Optional[float],
                log_file: Optional[str] = None, no_gpu: bool = False,
                cpus: Optional[float] = None) -> ProfileResult:
    """Measure ``cmd``. It runs alone: the whole GPU (unless ``no_gpu``) and every core the
    queue hands out, or ``cpus`` cores when given."""
    factor = _parse_extrapolate(extrapolate)
    q = Queue()
    holder = q.holder_for(os.getpid())
    if holder is not None:
        raise SystemExit("gpuq: cannot profile from inside job %d (the measurement would be polluted)" % holder["id"])

    res = ProfileResult(cmd=shlex.join(cmd) if hasattr(shlex, "join") else " ".join(cmd), extrapolate=extrapolate,
                        gpu=not no_gpu)
    jname = "profile:" + (name or default_name(cmd))
    reserve = cpus if cpus is not None else q.policy.cores(host.ncpu())
    jid = q.submit(
        name=jname, cmd=res.cmd, source="profile", vram_mb=None, util=100,
        time_s=(max_time + 45) if max_time else None, exclusive=True,
        note="profiling run" if no_gpu else "exclusive profiling run",
        log_path=os.path.abspath(os.path.expanduser(log_file)) if log_file else None,
        gpu=not no_gpu, cpus=reserve,
    )
    res.job_id = jid
    alone = "the whole GPU and " if not no_gpu else ""
    alone += ("%s cores" % fmt_cpus(reserve)) if cpus is not None else "every core the queue hands out"
    log("profile job %d queued (gets %s, for a clean measurement%s)"
        % (jid, alone, ", max %s" % fmt_dur(max_time) if max_time else ""))
    state = _wait_for_slot(q, jid, wait_timeout)
    if state != "running":
        raise SystemExit("gpuq: profile job %d not started (%s)" % (jid, state))

    outdir = tempfile.mkdtemp(prefix="gpuq-profile-")
    env = os.environ.copy()
    env.update(GPUQ_JOB_ID=str(jid), GPUQ_PROFILE_OUT=outdir)
    t0 = time.time()
    out = _open_log(log_file)
    awake = _keep_awake(q, jid)
    child = _Child(cmd, env, out, new_session=True)
    proc = child.proc
    q.set_child(jid, proc.pid)

    def forward(sig, _frame):
        res.interrupted = True
        if IS_WIN:
            child.interrupt()
        else:
            child.send(sig)

    for s in _stop_signals():
        signal.signal(s, forward)

    sampler = _Sampler(q.probe, lambda: {proc.pid}, interval=interval)
    if not no_gpu:
        sampler.start()
    cpu_sampler = _CpuSampler(lambda: {proc.pid})
    if host.LINUX:
        cpu_sampler.start()
    stop_ts: Optional[float] = None
    if IS_WIN:
        stopping = _Escalation([(0, child.interrupt), (15, child.interrupt), (30, child.kill)])
    else:
        stopping = _Escalation([(0, lambda: child.send(signal.SIGINT)), (15, lambda: child.send(signal.SIGTERM)),
                                (30, lambda: child.send(signal.SIGKILL))])
    last_pass = t0
    while proc.poll() is None:
        now = time.time()
        if now - last_pass >= SAMPLE_EVERY_S:
            _quiet_pass(q)
            last_pass = now
            if IS_WIN and stop_ts is None and q.cancel_requested(jid):
                stop_ts = now
                res.interrupted = True
                log("profile job %d: cancel requested; stopping the process" % jid)
                stopping.start()
        if max_time and now - t0 > max_time and stop_ts is None:
            stop_ts = now
            res.truncated = True
            log("profile reached --max-time %s; stopping the process" % fmt_dur(max_time))
            stopping.start()
        stopping.tick()
        time.sleep(0.1)
    end = stop_ts or time.time()
    child.close()
    if awake is not None:
        awake.release()
    if out is not None:
        out.close()
    if not no_gpu:
        sampler.stop()
    if host.LINUX:
        cpu_sampler.stop()
    for s in _stop_signals():
        signal.signal(s, signal.SIG_DFL)

    res.exit_code = proc.returncode
    res.duration_s = end - t0
    res.peak_vram_mb = sampler.peak_mb
    if sampler.first_gpu_ts is not None:
        res.startup_s = max(0.0, sampler.first_gpu_ts - t0)
        res.gpu_phase_s = max(0.0, end - sampler.first_gpu_ts)
    res.util_mean = sampler.mean_util()
    res.util_p90 = _percentile(sampler.util, 0.9)
    res.util_max = float(max(sampler.util)) if sampler.util else None
    res.max_temp_c, res.max_power_w, res.power_limit_w = sampler.max_temp, sampler.max_power, sampler.power_limit
    res.throttle = sorted(sampler.throttle)
    if cpu_sampler.cores:
        res.cpus_mean = sum(cpu_sampler.cores) / len(cpu_sampler.cores)
        res.cpus_p90 = _percentile(cpu_sampler.cores, 0.9)
    res.peak_mem_mb = cpu_sampler.peak_mem_mb or None
    res.threads = cpu_sampler.max_threads or None
    res.cpu_wait = cpu_sampler.wait_share()

    tstats = []
    for path in glob.glob(os.path.join(outdir, "torch-*.json")):
        try:
            with open(path) as f:
                tstats.append(json.load(f))
        except (OSError, ValueError):
            pass
        try:
            os.unlink(path)
        except OSError:
            pass
    try:
        os.rmdir(outdir)
    except OSError:
        pass
    if tstats:
        res.torch_reserved_mb = sum(int(t.get("max_reserved_mb", 0)) for t in tstats)
        res.torch_alloc_mb = sum(int(t.get("max_alloc_mb", 0)) for t in tstats)

    # ---- recommendations
    peak = res.peak_vram_mb
    if res.torch_reserved_mb:
        # torch's allocator peak is exact; NVML sampling can miss short spikes. The CUDA
        # context (~300-500M) is not counted by torch, so add it before comparing.
        if not peak:
            res.warnings.append("NVML per-process memory unavailable; VRAM derived from torch stats + 400M context")
        peak = max(peak, res.torch_reserved_mb + 400)
    if no_gpu:
        pass
    elif peak:
        res.rec_vram_mb = int(ceil_to(peak * 1.10 + 256, 128))
    else:
        res.warnings.append("the process never allocated GPU memory: CPU-only (then run it with --no-gpu, as"
                            " below), or it failed before CUDA init")
    if res.util_p90 is not None:
        res.rec_util = int(max(5, min(100, ceil_to(res.util_p90, 5))))
    if not no_gpu and peak and len(sampler.util) < 5:
        res.warnings.append("only %d utilization samples; profile a longer run for a reliable figure" % len(sampler.util))
    if res.cpus_p90 is not None:
        res.rec_cpus = float(max(0.5, ceil_to(res.cpus_p90, 0.5)))
    if res.peak_mem_mb:
        res.rec_mem_mb = int(ceil_to(res.peak_mem_mb * 1.15 + 256, 128))
    if host.LINUX and len(cpu_sampler.cores) < 3:
        res.warnings.append("only %d CPU samples (one a second); profile a longer run for a reliable core count"
                            % len(cpu_sampler.cores))
    if res.cpu_wait is not None and res.cpu_wait >= CONTENDED:
        res.warnings.append(
            "the computer was busy: its threads waited for a CPU %.0f%% of the time they could run, so the time"
            " is likely high and the cores low (see `gpuq status` for what else is running)" % (100 * res.cpu_wait))

    if res.truncated or res.interrupted:
        res.warnings.append(
            "run was stopped before finishing: VRAM/util reflect only the first %s, and the total time is unknown"
            " - profile a shortened workload (fewer steps) that completes, then use --extrapolate"
            % fmt_dur(res.duration_s)
        )
    elif res.exit_code not in (0, None):
        res.warnings.append("the command exited with status %s; figures may not represent a real run" % res.exit_code)
    else:
        if factor is not None and res.gpu_phase_s is not None:
            res.est_total_s = (res.startup_s or 0.0) + res.gpu_phase_s * factor
        elif factor is not None:
            res.est_total_s = res.duration_s * factor
        else:
            res.est_total_s = res.duration_s
        res.rec_time_s = float(ceil_to(res.est_total_s * 1.2 + 10, 30))

    if res.throttle:
        res.warnings.append("GPU clocks were limited during the run (%s)" % ", ".join(res.throttle))

    with q.db.tx() as c:
        cur = c.execute(
            """INSERT INTO profiles (job_id, cmd, cwd, ts, exit_code, truncated, duration_s, startup_s,
                   peak_vram_mb, torch_reserved_mb, torch_alloc_mb, util_mean, util_p90, util_max,
                   max_temp_c, max_power_w, throttle, extrapolate, rec_vram_mb, rec_util, rec_time_s,
                   gpu, cpus_mean, cpus_p90, peak_mem_mb, threads, cpu_wait, rec_cpus, rec_mem_mb)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (jid, res.cmd, os.getcwd(), time.time(), res.exit_code, int(res.truncated or res.interrupted),
             res.duration_s, res.startup_s, res.peak_vram_mb, res.torch_reserved_mb, res.torch_alloc_mb,
             res.util_mean, res.util_p90, res.util_max, res.max_temp_c, res.max_power_w,
             ",".join(res.throttle), extrapolate, res.rec_vram_mb, res.rec_util, res.rec_time_s,
             int(res.gpu), res.cpus_mean, res.cpus_p90, res.peak_mem_mb, res.threads, res.cpu_wait,
             res.rec_cpus, res.rec_mem_mb),
        )
        res.profile_id = int(cur.lastrowid)
    q.finish(jid, exit_code=res.exit_code if not res.truncated else 0,
             peak_vram_mb=res.peak_vram_mb or None, mean_util=res.util_mean, torch_peak_mb=res.torch_reserved_mb)
    return res


def format_profile(res: ProfileResult) -> str:
    L = []
    L.append("gpuq profile #%d (job %d): %s" % (res.profile_id, res.job_id, res.cmd))
    status = "exit %s" % res.exit_code
    if res.truncated:
        status = "STOPPED at --max-time"
    elif res.interrupted:
        status = "INTERRUPTED"
    phase = ""
    if res.startup_s is not None:
        phase = "  (startup %s, GPU phase %s)" % (fmt_dur(res.startup_s), fmt_dur(res.gpu_phase_s))
    L.append("  duration        %s%s   %s" % (fmt_dur(res.duration_s), phase, status))
    if res.gpu:
        L.append("  peak VRAM       %s  (NVML, whole process tree incl. CUDA context)" % fmt_mb(res.peak_vram_mb or None))
        if res.torch_reserved_mb is not None:
            L.append("                  torch max reserved %s / allocated %s"
                     % (fmt_mb(res.torch_reserved_mb), fmt_mb(res.torch_alloc_mb)))
        if res.util_mean is not None:
            L.append("  GPU saturation  mean %.0f%%, p90 %.0f%%, max %.0f%%  (device GPU-Util while active)"
                     % (res.util_mean, res.util_p90, res.util_max))
        else:
            L.append("  GPU saturation  -")
    if res.cpus_mean is not None:
        line = "  CPU             mean %s cores, p90 %s" % (fmt_cpus(res.cpus_mean), fmt_cpus(res.cpus_p90))
        if res.threads:
            line += ", %d threads at most" % res.threads
        if res.cpu_wait is not None:
            line += "; waited for a CPU %.0f%% of its ready time" % (100 * res.cpu_wait)
        L.append(line)
    if res.peak_mem_mb:
        L.append("  peak RAM        %s  (private memory of the whole process tree)" % fmt_mb(res.peak_mem_mb))
    therm = []
    if res.max_temp_c is not None:
        therm.append("max %s" % fmt_temp(res.max_temp_c, space=""))
    if res.max_power_w is not None:
        therm.append("max %.0f W / %.0f W" % (res.max_power_w, res.power_limit_w or 0))
    if therm:
        L.append("  thermals        %s%s" % (", ".join(therm), ("   throttle: " + ",".join(res.throttle)) if res.throttle else ""))
    if res.est_total_s is not None:
        how = "x%s (%s)" % (("%.4g" % (_parse_extrapolate(res.extrapolate) or 1)), res.extrapolate) if res.extrapolate else "as measured"
        L.append("  time estimate   %s  [%s]" % (fmt_dur(res.est_total_s), how))
    for w in res.warnings:
        L.append("  ! %s" % w)
    host_flags = ""
    if res.rec_cpus is not None:
        host_flags += " --cpus %s" % fmt_cpus(res.rec_cpus)
    if res.rec_mem_mb:
        host_flags += " --mem %s" % flag_size(res.rec_mem_mb)
    flags = None
    if res.rec_vram_mb and res.rec_util is not None:
        flags = "--vram %s --util %d%s" % (flag_size(res.rec_vram_mb), res.rec_util, host_flags)
    elif res.rec_cpus is not None and (not res.gpu or (res.exit_code == 0 and not res.peak_vram_mb)):
        flags = "--no-gpu" + host_flags
    if flags:
        flags += (" --time %s" % flag_dur(res.rec_time_s)) if res.rec_time_s else " --time <EXTRAPOLATE>"
        L.append("")
        L.append("recommended:  gpuq run %s -- <full command>" % flags)
        L.append("         or:  gpuq run --from-profile %d -- <full command>" % res.profile_id)
    return "\n".join(L)
