"""Training curves: finding each job's files (gpuq/metrics.py, the guard's TensorBoard
writer hook, ``gpuq run --tb``), ``gpuq.metrics.log()``, reading them (gpuq/curves.py),
the app's Training section and ``gpuq metrics``; at the end, all of them together.

Fake ``tensorboard`` / ``tensorboardX`` packages stand in for the real ones; the
programs run as real processes with the guard installed, against a scratch GPUQ_HOME.
The reader's event files are made by a small encoder below (valid for TensorBoard too),
or were written by the real libraries (tests/data/tb, see tests/data/make_tb_fixture.py).
A real torch is used only where there is one (``RealTorch``).
"""

import contextlib
import glob
import importlib.util
import inspect
import io
import json
import math
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_integration as ti  # noqa: E402  (scratch GPUQ_HOME, fake GPU and torch)

from gpuq import cli, curves, guard, metrics  # noqa: E402  (test_integration puts the checkout on sys.path)

WINDOWS = os.name == "nt"

# tensorboard 2.x: tensorboard/summary/writer/event_file_writer.py, as far as file naming goes.
FAKE_TB = textwrap.dedent(
    """
    import itertools, os, socket, time
    _uid = itertools.count()

    class EventFileWriter:
        def __init__(self, logdir, max_queue_size=10, flush_secs=120, filename_suffix=""):
            self._logdir = logdir
            os.makedirs(logdir, exist_ok=True)
            self._file_name = os.path.join(logdir, "events.out.tfevents.%010d.%s.%s.%s" % (
                time.time(), socket.gethostname(), os.getpid(), next(_uid))) + filename_suffix
            with open(self._file_name, "wb") as f:
                f.write(b"header")
    """
)

# A writer that doesn't say which file it opened: the guard looks for it by pid.
FAKE_TB_UNNAMED = textwrap.dedent(
    """
    import os, socket, time

    class EventFileWriter:
        def __init__(self, logdir, max_queue_size=10, flush_secs=120, filename_suffix=""):
            os.makedirs(logdir, exist_ok=True)
            name = os.path.join(logdir, "events.out.tfevents.%010d.%s.%s.0" % (
                time.time(), socket.gethostname(), os.getpid()))
            with open(name, "wb") as f:
                f.write(b"header")
            self.where = name
    """
)

FAKE_TB_FAILING = textwrap.dedent(
    """
    ERR = PermissionError(13, "no way")

    class EventFileWriter:
        def __init__(self, logdir, max_queue_size=10, flush_secs=120, filename_suffix=""):
            raise ERR
    """
)

# tensorboardX 2.x: the file is named by an EventsWriter that the EventFileWriter holds.
FAKE_TBX = textwrap.dedent(
    """
    import itertools, os, socket, time
    _ids = itertools.count()

    class EventsWriter:
        def __init__(self, file_prefix, filename_suffix=""):
            self._file_name = "%s.out.tfevents.%d.%s.%d.%d%s" % (
                file_prefix, int(time.time()), socket.gethostname(), os.getpid(), next(_ids), filename_suffix)
            with open(self._file_name, "wb") as f:
                f.write(b"header")

    class EventFileWriter:
        def __init__(self, logdir, max_queue_size=10, flush_secs=120, filename_suffix=""):
            self._logdir = logdir
            os.makedirs(logdir, exist_ok=True)
            self._ev_writer = EventsWriter(os.path.join(self._logdir, "events"), filename_suffix)

        def get_logdir(self):
            return self._logdir
    """
)

# Opens a writer in ./logs and reports what it opened.
OPEN_WRITER = textwrap.dedent(
    """
    import json, os
    from tensorboard.summary.writer.event_file_writer import EventFileWriter
    w = EventFileWriter("logs")
    print(json.dumps({"pid": os.getpid(), "file": os.path.abspath(w._file_name)}))
    """
)


def write_package(root, module, source):
    """Write ``source`` as module ``module`` (dotted) under ``root``, with its packages."""
    parts = module.split(".")
    d = root
    for p in parts[:-1]:
        d = os.path.join(d, p)
        os.makedirs(d, exist_ok=True)
        init = os.path.join(d, "__init__.py")
        if not os.path.exists(init):
            open(init, "w").close()
    with open(os.path.join(d, parts[-1] + ".py"), "w") as f:
        f.write(source)


class CurvesBase(ti.Base):
    def setUp(self):
        super().setUp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.work = os.path.join(self.tmp, "work")
        os.makedirs(self.work)
        self.use_fake("tb", "tensorboard.summary.writer.event_file_writer", FAKE_TB)
        # gpuq's output holds "·", "–" and sparklines: UTF-8 (on Windows too, whatever the code page).
        self.env["PYTHONIOENCODING"] = "utf-8"

    def use_fake(self, name, module, source):
        """Put a fake package first on the programs' path (after pyhook)."""
        root = os.path.join(self.tmp, "fake-" + name)
        write_package(root, module, source)
        parts = self.env["PYTHONPATH"].split(os.pathsep)
        self.env["PYTHONPATH"] = os.pathsep.join([parts[0], root] + parts[1:])

    def py(self, code, **env):
        return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=dict(self.env, **env),
                              cwd=self.work, capture_output=True, encoding="utf-8", timeout=60)

    def gpuq(self, *args, **kw):
        return subprocess.run(ti.GPUQ + list(args), env=self.env, capture_output=True, encoding="utf-8", timeout=60,
                              **kw)

    def program(self, code, name="prog.py"):
        """``code`` as a script in the work folder (a file, not ``-c``: `gpuq run` keeps the
        command line of a job it may restart, and Windows command lines are best kept simple)."""
        path = os.path.join(self.work, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(textwrap.dedent(code))
        return path

    def metrics_json(self, jid, *args):
        """`gpuq metrics JID ARGS --json`, parsed."""
        r = self.gpuq("metrics", str(jid), *args, "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    @staticmethod
    def points(got):
        """{tag: points} of `gpuq metrics --json` output with patterns."""
        return {tag: d["points"] for tag, d in got["tags"].items()}

    def sources(self, jid):
        """The lines of job ``jid``'s sources file, or None without one."""
        path = os.path.join(self.home, "metrics", "%d.sources" % jid)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def no_jobs(self):
        return not (os.path.exists(os.path.join(self.home, "queue.db")) and self.jobs())


class WriterHook(CurvesBase):
    """The guard notes each TensorBoard event file a job's processes open."""

    def test_a_writer_inside_a_job_is_noted(self):
        t0 = time.time()
        r = self.py(OPEN_WRITER, GPUQ_JOB_ID="7")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stderr, "")
        out = json.loads(r.stdout)
        lines = self.sources(7)
        self.assertEqual(len(lines), 1, lines)
        self.assertEqual(lines[0]["kind"], "tb")
        self.assertEqual(lines[0]["path"], out["file"])
        self.assertTrue(os.path.isabs(lines[0]["path"]) and os.path.exists(lines[0]["path"]))
        self.assertEqual(lines[0]["pid"], out["pid"])
        self.assertGreaterEqual(lines[0]["ts"], t0 - 1)
        self.assertTrue(self.no_jobs(), "a TensorBoard writer must not queue anything")
        if not WINDOWS:
            self.assertEqual(os.stat(os.path.join(self.home, "metrics")).st_mode & 0o777, 0o700)

    def test_outside_a_job_nothing_is_written(self):
        r = self.py(OPEN_WRITER + "import sys; print('gpuq.metrics' in sys.modules)")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.home, "metrics")))
        self.assertTrue(self.no_jobs())
        # A program that never opens a writer doesn't even load gpuq.metrics.
        r = self.py("import sys; print('gpuq.guard' in sys.modules, 'gpuq.metrics' in sys.modules)", GPUQ_JOB_ID="7")
        self.assertEqual(r.stdout.split(), ["True", "False"])

    def test_every_writer_of_a_process_is_noted(self):
        code = """
            import json, os
            from tensorboard.summary.writer.event_file_writer import EventFileWriter
            ws = [EventFileWriter("logs/train"), EventFileWriter(logdir="logs/eval")]
            print(json.dumps([os.path.abspath(w._file_name) for w in ws]))
        """
        r = self.py(code, GPUQ_JOB_ID="3")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual([s["path"] for s in self.sources(3)], json.loads(r.stdout))

    def test_a_writer_that_does_not_say_its_file_is_found_by_pid(self):
        self.use_fake("unnamed", "tensorboard.summary.writer.event_file_writer", FAKE_TB_UNNAMED)
        logs = os.path.join(self.work, "logs")
        os.makedirs(logs)
        # Files the writer didn't just open: another process's, and an old one with this pid
        # (the program's pid is not known before it starts, so it plants that one itself).
        open(os.path.join(logs, "events.out.tfevents.1700000000.host.1.0"), "w").close()
        code = """
            import json, os, time
            old = os.path.join("logs", "events.out.tfevents.1600000000.host.%d.9" % os.getpid())
            open(old, "w").close()
            os.utime(old, (time.time() - 3600, time.time() - 3600))
            from tensorboard.summary.writer.event_file_writer import EventFileWriter
            a = EventFileWriter("logs")
            b = EventFileWriter(logdir="logs/kw")  # the logdir as a keyword
            print(json.dumps([os.path.abspath(w.where) for w in (a, b)]))
        """
        r = self.py(code, GPUQ_JOB_ID="4")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual([s["path"] for s in self.sources(4)], json.loads(r.stdout))

    def test_errors_of_the_writer_reach_the_program_unchanged(self):
        self.use_fake("failing", "tensorboard.summary.writer.event_file_writer", FAKE_TB_FAILING)
        code = """
            from tensorboard.summary.writer import event_file_writer as m
            try:
                m.EventFileWriter("logs")
            except PermissionError as e:
                print(e is m.ERR, e.errno)
        """
        r = self.py(code, GPUQ_JOB_ID="5")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split(), ["True", "13"])
        self.assertIsNone(self.sources(5))

    @unittest.skipIf(WINDOWS or os.geteuid() == 0, "needs a folder the user can't write to")
    def test_an_unwritable_metrics_folder_does_not_stop_the_program(self):
        folder = os.path.join(self.home, "metrics")
        os.makedirs(folder, mode=0o500)
        os.chmod(folder, 0o500)
        self.addCleanup(os.chmod, folder, 0o700)
        r = self.py(OPEN_WRITER + "print('still here')", GPUQ_JOB_ID="7")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("still here", r.stdout)
        self.assertEqual(r.stderr, "", "quiet unless GPUQ_DEBUG is set")
        self.assertEqual(os.listdir(folder), [])
        r = self.py(OPEN_WRITER + "print('still here')", GPUQ_JOB_ID="7", GPUQ_DEBUG="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("could not note", r.stderr)

    def test_a_tensorboardx_writer_is_noted(self):
        self.use_fake("tbx", "tensorboardX.event_file_writer", FAKE_TBX)
        code = """
            import json, os
            from tensorboardX.event_file_writer import EventFileWriter
            w = EventFileWriter("runs/x")
            print(json.dumps({"pid": os.getpid(), "file": os.path.abspath(w._ev_writer._file_name)}))
        """
        r = self.py(code, GPUQ_JOB_ID="8")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        self.assertEqual([(s["kind"], s["path"], s["pid"]) for s in self.sources(8)], [("tb", out["file"], out["pid"])])

    def test_writers_opened_before_the_guard_queues_the_program_go_to_its_job(self):
        code = """
            import json, os
            from tensorboard.summary.writer.event_file_writer import EventFileWriter
            before = EventFileWriter("logs/a")
            import torch
            torch.cuda._lazy_init()  # the guard queues this program as a new job here
            after = EventFileWriter("logs/b")
            print(json.dumps({"job": os.environ.get("GPUQ_JOB_ID"), "pid": os.getpid(),
                              "files": [os.path.abspath(w._file_name) for w in (before, after)]}))
        """
        r = self.py(code)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        job = self.jobs()[0]
        self.assertEqual((job["source"], str(job["id"])), ("guard", out["job"]))
        lines = self.sources(job["id"])
        self.assertEqual([s["path"] for s in lines], out["files"])
        self.assertEqual({s["pid"] for s in lines}, {out["pid"]})

    def test_a_watched_module_is_never_gated(self):
        # Even when listed in gated_imports, a writer module never queues the program.
        with open(os.path.join(self.home, "config.json")) as f:
            cfg = json.load(f)
        cfg["gated_imports"] = ["tensorboard.summary.writer.event_file_writer"]
        with open(os.path.join(self.home, "config.json"), "w") as f:
            json.dump(cfg, f)
        r = self.py(OPEN_WRITER)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(self.no_jobs())

    def test_disabled_guard_patches_nothing(self):
        code = """
            from tensorboard.summary.writer.event_file_writer import EventFileWriter
            EventFileWriter("logs")
            print(getattr(EventFileWriter.__init__, "_gpuq", False))
        """
        r = self.py(code, GPUQ_JOB_ID="7", GPUQ_DISABLE="1")
        self.assertEqual(r.stdout.split(), ["False"], r.stderr)
        self.assertIsNone(self.sources(7))


class HookParts(unittest.TestCase):
    """The hook's pieces, called directly in this process."""

    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix="gpuq-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        env = mock.patch.dict(os.environ, {"GPUQ_HOME": self.tmp})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("GPUQ_JOB_ID", None)

    def test_a_class_is_patched_once(self):
        class W:
            def __init__(self, logdir):
                self._file_name = os.path.join(logdir, "events.out.tfevents.1.host.%d.0" % os.getpid())

        class Sub(W):
            pass

        orig = W.__init__
        guard._watch_writer(types.SimpleNamespace(EventFileWriter=W))
        patched = W.__init__
        self.assertIsNot(patched, orig)
        guard._watch_writer(types.SimpleNamespace(EventFileWriter=W))
        guard._watch_writer(types.SimpleNamespace(EventFileWriter=Sub))  # inherits the patched one
        self.assertIs(W.__init__, patched)
        self.assertIs(Sub.__init__, patched)
        self.assertIs(patched.__wrapped__, orig)
        guard._watch_writer(types.SimpleNamespace(EventFileWriter=None))  # no class: nothing to do
        os.environ["GPUQ_JOB_ID"] = "6"
        files = [W(self.tmp)._file_name, Sub(self.tmp)._file_name]
        with open(metrics.sources_path(6)) as f:
            self.assertEqual([json.loads(line)["path"] for line in f], files)  # each once

    def test_pending_files_of_a_forked_parent_are_not_claimed(self):
        self.addCleanup(guard._PENDING.clear)
        guard._PENDING[:] = [("/x/parent", os.getpid() + 1), ("/x/mine", os.getpid())]
        guard._flush_pending(5)
        with open(metrics.sources_path(5)) as f:
            self.assertEqual([json.loads(line)["path"] for line in f], [os.path.abspath("/x/mine")])
        self.assertEqual(guard._PENDING, [])

    def test_note_source(self):
        self.assertEqual(metrics.sources_path("12"), os.path.join(self.tmp, "metrics", "12.sources"))
        metrics.note_source("12", "tbdir", "rel/dir", pid=3)
        metrics.note_source("not a job", "tb", "/x")  # never raises
        with open(metrics.sources_path(12)) as f:
            (rec,) = [json.loads(line) for line in f]
        self.assertEqual((rec["kind"], rec["path"], rec["pid"]), ("tbdir", os.path.abspath("rel/dir"), 3))
        self.assertEqual(os.listdir(metrics.metrics_dir()), ["12.sources"])


class Log(CurvesBase):
    """``metrics.log()`` in a training script: one .jsonl file per process of the job."""

    def lines(self, job):
        """{pid: [raw lines]} of job ``job``'s .jsonl files."""
        out = {}
        for path in glob.glob(os.path.join(self.home, "metrics", "%d.*.jsonl" % job)):
            with open(path, encoding="utf-8", newline="") as f:
                out[int(os.path.basename(path).split(".")[1])] = f.read().splitlines(True)
        return out

    def records(self, job):
        """{pid: [(step, values)]} of job ``job``'s .jsonl files."""
        return {pid: [(r["step"], r["values"]) for r in map(json.loads, lines)]
                for pid, lines in self.lines(job).items()}

    def test_lines_inside_a_job(self):
        code = """
            import os
            from gpuq import metrics
            metrics.log(10, {"loss/entropy": 1.5, "kl": 0.25, "x y": 3}, kl=0.5, lr=0.001)
            metrics.log(20, lr=0.002)
            metrics.log(30, {"loss/entropy": -1})
            print(os.getpid())
        """
        t0 = time.time()
        r = self.py(code, GPUQ_JOB_ID="7")
        t1 = time.time()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stderr, "")
        pid = int(r.stdout)
        folder = os.path.join(self.home, "metrics")
        self.assertEqual(os.listdir(folder), ["7.%d.jsonl" % pid])  # and not in the sources file
        lines = self.lines(7)[pid]
        recs = [json.loads(line) for line in lines]
        self.assertEqual([(r["step"], r["values"]) for r in recs], [
            (10, {"loss/entropy": 1.5, "kl": 0.5, "x y": 3.0, "lr": 0.001}),  # the keyword wins
            (20, {"lr": 0.002}),
            (30, {"loss/entropy": -1.0}),
        ])
        self.assertEqual(list(recs[0]["values"]), ["loss/entropy", "kl", "x y", "lr"])
        for line, rec in zip(lines, recs):
            self.assertEqual(list(rec), ["step", "ts", "values"])
            self.assertTrue(t0 - 1 <= rec["ts"] <= t1 + 1)
            self.assertTrue(line.endswith("}\n"), line)
        self.assertEqual(lines[1], '{"step": 20, "ts": %s, "values": {"lr": 0.002}}\n' % json.dumps(recs[1]["ts"]))
        self.assertTrue(self.no_jobs(), "log() must not queue anything")
        if not WINDOWS:
            self.assertEqual(os.stat(folder).st_mode & 0o777, 0o700)
            self.assertEqual(os.stat(os.path.join(folder, "7.%d.jsonl" % pid)).st_mode & 0o777, 0o600)

    def test_outside_a_job_nothing_is_written(self):
        code = """
            from gpuq import metrics
            metrics.log(1, {"loss/x": 1.0}, kl=2.0)
            print("ok")
        """
        for env in ({}, {"GPUQ_JOB_ID": ""}, {"GPUQ_JOB_ID": "7", "GPUQ_DISABLE": "1"}):
            r = self.py(code, **env)
            self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "ok\n", ""), env)
            self.assertFalse(os.path.exists(os.path.join(self.home, "metrics")), env)
        self.assertTrue(self.no_jobs())

    def test_calls_after_the_guard_queues_the_program_are_recorded(self):
        code = """
            import json, os
            from gpuq import metrics
            metrics.log(1, x=1)  # not in a job yet: dropped
            import torch
            torch.cuda._lazy_init()  # the guard queues this program as a new job here
            metrics.log(2, x=2)
            print(json.dumps({"job": os.environ.get("GPUQ_JOB_ID"), "pid": os.getpid()}))
        """
        r = self.py(code)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        job = self.jobs()[0]
        self.assertEqual((job["source"], str(job["id"])), ("guard", out["job"]))
        self.assertEqual(self.records(job["id"]), {out["pid"]: [(2, {"x": 2.0})]})
        self.assertEqual(os.listdir(os.path.join(self.home, "metrics")), ["%d.%d.jsonl" % (job["id"], out["pid"])])

    def test_values_and_steps_of_other_types(self):
        code = """
            import math
            from gpuq import metrics

            class Tensor:  # a one-element torch tensor, as far as float() and int() go
                def __init__(self, v):
                    self.v = v
                def __float__(self):
                    return float(self.v)
                def __index__(self):
                    return int(self.v)

            class Int64:  # a numpy integer
                def __init__(self, v):
                    self.v = v
                def __index__(self):
                    return self.v

            class Batch:  # a tensor of several elements
                def __float__(self):
                    raise RuntimeError("a Tensor with 2 elements cannot be converted to Scalar")

            metrics.log(Int64(5), {"t": Tensor(2.5), "on": True, 3: 4, "word": "abc", "none": None,
                                   "batch": Batch(), "nan": math.nan}, inf=math.inf, ninf=-math.inf, k=7)
            metrics.log(Tensor(6), x=1)
            for step in ("six", None, math.nan, math.inf, object()):  # not a step: nothing
                metrics.log(step, x=1)
            metrics.log(7, word="abc", none=None)  # no value left: nothing
            metrics.log(8)
            metrics.log(9, {})
            print("ok")
        """
        r = self.py(code, GPUQ_JOB_ID="7")
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "ok\n", ""))
        (pid, lines), = self.lines(7).items()
        self.assertEqual(self.records(7)[pid], [
            (5, {"t": 2.5, "on": 1.0, "3": 4.0, "nan": None, "inf": None, "ninf": None, "k": 7.0}),
            (6, {"x": 1.0}),
        ])
        self.assertIn('"nan": null', lines[0])  # strict JSON: no NaN or Infinity
        for bad in ("NaN", "Infinity"):
            self.assertNotIn(bad, "".join(lines))
        r = self.py(code, GPUQ_JOB_ID="8", GPUQ_DEBUG="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        for what in ("'word' is not a number", "'batch' is not a number", "step 'six' is not a whole number"):
            self.assertIn(what, r.stderr)

    @unittest.skipIf(WINDOWS, "fork()")
    def test_a_forked_child_writes_its_own_file(self):
        code = """
            import json, os, signal, threading, warnings
            warnings.simplefilter("ignore", DeprecationWarning)  # fork() next to a thread (Python 3.12+)
            from gpuq import metrics
            metrics.log(1, who=0)  # the parent's file is open when it forks
            # Another thread holds the lock when the process forks: the child must not wait for it.
            held, done = threading.Event(), threading.Event()
            def hold():
                with metrics._LOCK:
                    held.set()
                    done.wait()
            threading.Thread(target=hold).start()
            held.wait()
            pid = os.fork()
            if pid == 0:
                signal.alarm(20)  # a stuck child dies instead of hanging the test
                metrics.log(2, who=1)
                os._exit(0)
            _, status = os.waitpid(pid, 0)
            done.set()
            metrics.log(3, who=0)
            print(json.dumps({"parent": os.getpid(), "child": pid, "status": status}))
        """
        r = self.py(code, GPUQ_JOB_ID="7")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        self.assertEqual(out["status"], 0, "the child got stuck on the parent's lock")
        self.assertEqual(self.records(7), {out["parent"]: [(1, {"who": 0.0}), (3, {"who": 0.0})],
                                           out["child"]: [(2, {"who": 1.0})]})

    def test_threads_logging_at_once(self):
        code = """
            import threading
            from gpuq import metrics
            def work(t):
                for i in range(500):
                    metrics.log(i, {"thread": t, "i": i, "pad/" + "x" * 200: 1.0})
            ts = [threading.Thread(target=work, args=(t,)) for t in range(8)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
        """
        r = self.py(code, GPUQ_JOB_ID="7")
        self.assertEqual(r.returncode, 0, r.stderr)
        (recs,) = self.records(7).values()
        self.assertEqual(len(recs), 8 * 500)
        self.assertEqual({(v["thread"], v["i"]) for _step, v in recs}, {(t, i) for t in range(8) for i in range(500)})

    @unittest.skipIf(WINDOWS or os.geteuid() == 0, "needs a folder the user can't write to")
    def test_an_unwritable_metrics_folder_does_not_stop_the_program(self):
        folder = os.path.join(self.home, "metrics")
        os.makedirs(folder, mode=0o500)
        os.chmod(folder, 0o500)
        self.addCleanup(os.chmod, folder, 0o700)
        code = """
            from gpuq import metrics
            for step in range(3):
                metrics.log(step, x=1.0)
            print("still here")
        """
        r = self.py(code, GPUQ_JOB_ID="7")
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "still here\n", ""))
        self.assertEqual(os.listdir(folder), [])
        r = self.py(code, GPUQ_JOB_ID="7", GPUQ_DEBUG="1")
        self.assertEqual((r.returncode, r.stdout), (0, "still here\n"), r.stderr)
        self.assertEqual(r.stderr.count("could not open"), 1, r.stderr)  # tried once, not at every call

    def test_import_stays_light(self):
        code = """
            import json, sys
            from gpuq import metrics
            metrics.log(1, x=1.0)
            print(json.dumps(sorted(m for m in sys.modules if m == "gpuq" or m.startswith("gpuq."))))
        """
        r = self.py(code, GPUQ_JOB_ID="7")  # with the guard
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout), ["gpuq", "gpuq.config", "gpuq.guard", "gpuq.metrics"])
        r = self.py(code, GPUQ_JOB_ID="7", PYTHONPATH=ti.ROOT)  # without it
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout), ["gpuq", "gpuq.config", "gpuq.metrics"])
        self.assertEqual(len(self.records(7)), 2)


class LogParts(unittest.TestCase):
    """``metrics.log()`` called directly in this process."""

    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix="gpuq-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        env = mock.patch.dict(os.environ, {"GPUQ_HOME": self.tmp, "GPUQ_JOB_ID": "7"})
        env.start()
        self.addCleanup(env.stop)
        for k in ("GPUQ_DISABLE", "GPUQ_DEBUG"):
            os.environ.pop(k, None)
        metrics._reset()
        self.addCleanup(metrics._reset)  # closes the file before the folder goes

    def read(self, job, pid=None):
        with open(metrics.jsonl_path(job, os.getpid() if pid is None else pid), encoding="utf-8") as f:
            return [(r["step"], r["values"]) for r in map(json.loads, f)]

    def test_the_size_cap(self):
        os.environ["GPUQ_DEBUG"] = "1"
        err = io.StringIO()
        with mock.patch.object(metrics, "MAX_FILE_BYTES", 1000), mock.patch("sys.stderr", err):
            for step in range(100):
                metrics.log(step, loss=0.5)
        path = metrics.jsonl_path(7, os.getpid())
        size = os.path.getsize(path)
        recs = self.read(7)
        self.assertLessEqual(size, 1000)
        self.assertGreater(size, 1000 - 2 * size // len(recs))  # stopped at the cap, not long before
        self.assertEqual(recs, [(step, {"loss": 0.5}) for step in range(len(recs))])  # whole lines
        self.assertEqual(err.getvalue().count("has reached"), 1, err.getvalue())  # said once
        metrics.log(1000, loss=0.5)  # stopped for good, even under a bigger cap
        self.assertEqual(os.path.getsize(path), size)

    def test_a_new_pid_gets_its_own_file(self):
        # A fork that skipped Python's at-fork hooks: the pid changes under log().
        metrics.log(1, x=1)
        fd = metrics._OUT["fd"]
        ino = os.fstat(fd).st_ino
        real = os.getpid()
        with mock.patch("os.getpid", return_value=real + 100000):
            metrics.log(2, x=2)
        child_fd = metrics._OUT["fd"]
        self.assertEqual(self.read(7, real + 100000), [(2, {"x": 2.0})])
        self.assertEqual(os.fstat(fd).st_ino, ino)  # the parent's file is not closed under it...
        os.close(fd)  # (in a real child, the child's own copy; here the test's to close)
        metrics.log(3, x=3)
        self.assertEqual(self.read(7), [(1, {"x": 1.0}), (3, {"x": 3.0})])  # ...nor written to
        os.close(child_fd)

    def test_another_job(self):
        metrics.log(1, x=1)
        os.environ["GPUQ_JOB_ID"] = "8"
        metrics.log(2, x=2)
        self.assertEqual((self.read(7), self.read(8)), ([(1, {"x": 1.0})], [(2, {"x": 2.0})]))

    def test_the_job_the_guard_found(self):
        # A job's descendant whose environment lost GPUQ_JOB_ID: the guard found its job.
        del os.environ["GPUQ_JOB_ID"]
        metrics.log(1, x=1)
        self.assertFalse(os.path.exists(metrics.metrics_dir()))
        with mock.patch.dict(guard._STATE, job=5):
            metrics.log(2, x=2)
        self.assertEqual(self.read(5), [(2, {"x": 2.0})])

    def test_never_raises(self):
        class Evil:
            def __float__(self):
                raise SystemError("boom")

            def __str__(self):
                raise SystemError("boom")

        os.environ["GPUQ_JOB_ID"] = "not a job"
        metrics.log(1, x=1)
        os.environ["GPUQ_JOB_ID"] = "7"
        metrics.log(1, {Evil(): 1, "y": Evil()}, x=1)
        metrics.log(2, 0.5)  # values not in a dict: nothing
        metrics.log(3, [("a", 1)])
        with mock.patch("os.write", side_effect=OSError(28, "No space left on device")):
            metrics.log(4, x=4)
        metrics.log(5, x=5)  # stopped after a failed write
        self.assertEqual(self.read(7), [(1, {"x": 1.0})])


class RunTb(CurvesBase):
    """``gpuq run --tb DIR`` records the folder a job writes its TensorBoard logs to."""

    def test_tb_folders_are_noted(self):
        other = os.path.join(self.tmp, "elsewhere")
        r = self.gpuq("run", "--vram", "1G", "--util", "10", "--tb", "runs/x", "--tb", other, "--",
                      sys.executable, "-c", "pass", cwd=self.work)
        self.assertEqual(r.returncode, 0, r.stderr)
        jid = self.jobs()[0]["id"]
        lines = self.sources(jid)
        self.assertEqual([s["kind"] for s in lines], ["tbdir", "tbdir"])
        self.assertEqual([os.path.realpath(s["path"]) for s in lines],
                         [os.path.realpath(os.path.join(self.work, "runs", "x")), os.path.realpath(other)])

    def test_the_folder_survives_a_parked_and_restarted_job(self):
        # Noted when the job was queued, it is still the job's when it restarts: `gpuq metrics`
        # then reads the restarted run's curves, its writer's and its --tb folder's.
        self.use_fake("valid", "tensorboard.summary.writer.event_file_writer", FAKE_TB_VALID)
        self.env["XDG_CONFIG_HOME"] = os.path.join(self.tmp, "xdg-config")
        self.addCleanup(self._cancel_leftovers)
        prog = self.program(
            """
            import glob, os, shutil, sys, time
            from tensorboard.summary.writer.event_file_writer import EventFileWriter
            w = EventFileWriter("logs")
            w.add_scalar("loss", 0.5, 1, 1001.0)
            w.close()
            # As Keras writes it: the epoch of now in the name (the --tb folder takes files of the job's run).
            (src,) = glob.glob(os.path.join(sys.argv[1], "events.out.tfevents.*"))
            os.makedirs(os.path.join("tb", "train"))
            shutil.copyfile(src, os.path.join("tb", "train", "events.out.tfevents.%d.host.1.0.v2" % time.time()))
            """
        )
        self.gpuq("pause")
        p = subprocess.Popen(ti.GPUQ + ["run", "--vram", "1G", "--util", "10", "--tb", "tb", "--",
                                        sys.executable, prog, os.path.join(FIXTURE, "keras", "train")],
                             env=self.env, cwd=self.work, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             encoding="utf-8")
        self.addCleanup(lambda: p.poll() is None and p.kill())
        spec = os.path.join(self.home, "jobs", "1.json")
        deadline = time.time() + 30
        while not os.path.exists(spec) and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual(self.jobs()[0]["state"], "waiting")
        tbdir = os.path.realpath(os.path.join(self.work, "tb"))
        self.assertEqual([(s["kind"], os.path.realpath(s["path"])) for s in self.sources(1)], [("tbdir", tbdir)])
        if WINDOWS:  # no SIGTERM: its gpuq ends outright, and the next pass parks the job
            p.kill()
            p.communicate(timeout=30)
            self.assertIn("1 waiting job lost its gpuq process", self.gpuq("status").stdout)
        else:
            p.send_signal(signal.SIGTERM)  # parks the waiting job
            _out, err = p.communicate(timeout=30)
            self.assertIn("parked", err)
        self.assertIsNotNone(self.jobs()[0]["parked_ts"])
        self.gpuq("resume")
        deadline = time.time() + 60
        while self.jobs()[0]["state"] != "done" and time.time() < deadline:
            time.sleep(0.1)
        self.assertEqual(self.jobs()[0]["state"], "done")
        lines = self.sources(1)
        self.assertEqual([s["kind"] for s in lines], ["tbdir", "tb"])  # the restarted run's writer too
        self.assertEqual(os.path.realpath(lines[0]["path"]), tbdir)
        self.assertEqual(os.path.dirname(os.path.realpath(lines[1]["path"])), os.path.realpath(os.path.join(self.work, "logs")))
        got = self.metrics_json(1, "*", "--max-points", "0")
        self.assertEqual([(s["label"], s["points"]) for s in got["sources"]], [("logs", 1), ("tb/train", 9)])
        train = {"tb/train/" + tag: [[s, v, w] for s, w, v in pts] for tag, pts in KERAS_TAGS["train"].items()}
        self.assertEqual(self.points(got), dict(train, **{"logs/loss": [[1, 0.5, 1001.0]]}))

    def _cancel_leftovers(self):
        for j in self.jobs():
            if j["state"] in ("waiting", "running"):
                self.gpuq("cancel", str(j["id"]))


# ------------------------------------------------------------------- the reader
# A small TensorBoard event file encoder: TFRecords with proper masked CRC32C, holding the
# protobuf messages written field by field.


def _crc32c_table():
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
        table.append(c)
    return table


CRC32C_TABLE = _crc32c_table()


def crc32c(data):
    c = 0xFFFFFFFF
    for b in data:
        c = CRC32C_TABLE[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def masked_crc(data):
    c = crc32c(data)
    return (((c >> 15) | (c << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def tfrecord(payload):
    head = struct.pack("<Q", len(payload))
    return head + struct.pack("<I", masked_crc(head)) + payload + struct.pack("<I", masked_crc(payload))


def pb_varint(n):
    if n < 0:
        n += 1 << 64  # int32/int64: ten bytes
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        if not n:
            out.append(b)
            return bytes(out)
        out.append(b | 0x80)


def pb_key(field, wire_type):
    return pb_varint(field << 3 | wire_type)


def pb_int(field, n):
    return pb_key(field, 0) + pb_varint(n)


def pb_bytes(field, data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    return pb_key(field, 2) + pb_varint(len(data)) + data


def pb_double(field, x):
    return pb_key(field, 1) + struct.pack("<d", x)


def pb_float(field, x):
    return pb_key(field, 5) + struct.pack("<f", x)


FILE_VERSION = pb_double(1, 1.0) + pb_bytes(3, "brain.Event:2")  # every event file starts with it


def event(step, wall, *values):
    """An Event (wall_time 1, step 2) with a Summary (5) of ``values`` (encoded Summary.Values)."""
    return pb_double(1, wall) + pb_int(2, step) + pb_bytes(5, b"".join(pb_bytes(1, v) for v in values))


def simple(tag, x):
    """A Summary.Value as torch and tensorboardX write scalars: tag (1), simple_value (2)."""
    return pb_bytes(1, tag) + pb_float(2, x)


def metadata(plugin):
    return pb_bytes(9, pb_bytes(1, pb_bytes(1, plugin)))  # metadata.plugin_data.plugin_name


def tensor(dtype, shape=(), content=None, vals=b""):
    """A TensorProto: dtype (1), tensor_shape (2) of dims (2) with a size (1), tensor_content (4)."""
    t = pb_int(1, dtype) + pb_bytes(2, b"".join(pb_bytes(2, pb_int(1, d)) for d in shape))
    if content is not None:
        t += pb_bytes(4, content)
    return t + vals


def tensor_value(tag, t, plugin="scalars"):
    """A Summary.Value as TF2 writes scalars: tag, metadata naming the plugin, tensor (8)."""
    return pb_bytes(1, tag) + (metadata(plugin) if plugin else b"") + pb_bytes(8, t)


def write_events(path, *events, mode="wb"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, mode) as f:
        for e in events:
            f.write(tfrecord(e))


def half_bits(x):
    return struct.unpack("<H", struct.pack("<e", x))[0]


def bf16_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0] >> 16


DT_FLOAT, DT_DOUBLE, DT_INT32, DT_STRING, DT_INT64, DT_BOOL, DT_BFLOAT16, DT_HALF = 1, 2, 3, 7, 9, 10, 14, 19


class ReaderBase(unittest.TestCase):
    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix="gpuq-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        env = mock.patch.dict(os.environ, {"GPUQ_HOME": os.path.join(self.tmp, "home")})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("GPUQ_JOB_ID", None)

    def path(self, *parts):
        return os.path.join(self.tmp, *parts)

    def read(self, path, offset=0):
        recs, off = curves.read_tb(path, offset)
        return [(tag, step, value) for tag, step, _wall, value in recs], off

    def jsonl(self, job, pid, *lines, mode="a"):
        path = metrics.jsonl_path(job, pid)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, mode, encoding="utf-8") as f:
            f.write("".join(lines))
        return path


class TbRead(ReaderBase):
    """``read_tb()``: the scalars of an event file."""

    def test_the_encoder(self):
        self.assertEqual(crc32c(b"123456789"), 0xE3069283)  # the CRC-32C check value

    def test_simple_values(self):
        p = self.path("events.out.tfevents.1.host")
        write_events(p, FILE_VERSION,
                     event(10, 1000.5, simple("loss/entropy", 1.5), simple("kl", 0.25)),  # several per event
                     event(-3, 1001.0, simple("loss/entropy", -2.0)),  # a negative step: ten bytes
                     event(2**40, 1002.0, pb_bytes(7, "old_tf1_name") + pb_float(2, 4.0)),  # TF1: node_name
                     # The summary before the step and wall time; an empty tag falls back to node_name.
                     pb_bytes(5, pb_bytes(1, pb_bytes(1, "") + pb_bytes(7, "n") + pb_float(2, 8.0)))
                     + pb_int(2, 7) + pb_double(1, 1003.0),
                     event(11, 1004.0),  # no values
                     pb_double(1, 1005.0) + pb_int(2, 12) + pb_bytes(6, "a log message"))
        recs, off = curves.read_tb(p)
        self.assertEqual(recs, [("loss/entropy", 10, 1000.5, 1.5), ("kl", 10, 1000.5, 0.25),
                                ("loss/entropy", -3, 1001.0, -2.0), ("old_tf1_name", 2**40, 1002.0, 4.0),
                                ("n", 7, 1003.0, 8.0)])
        self.assertEqual(off, os.path.getsize(p))
        self.assertIs(recs[0][0], recs[2][0], "the same tag is one string")
        self.assertEqual(curves.read_tb(p, off), ([], off))

    def test_tensor_scalars_of_every_dtype(self):
        f32, f64 = (lambda x: struct.pack("<f", x)), (lambda x: struct.pack("<d", x))
        cases = [
            # tensor_content: raw little-endian
            ("float", tensor(DT_FLOAT, content=f32(1.5)), 1.5),
            ("double", tensor(DT_DOUBLE, content=f64(0.1)), 0.1),
            ("int32", tensor(DT_INT32, content=struct.pack("<i", -7)), -7.0),
            ("int64", tensor(DT_INT64, content=struct.pack("<q", 2**40)), float(2**40)),
            ("bool", tensor(DT_BOOL, content=b"\x01"), 1.0),
            ("half", tensor(DT_HALF, content=struct.pack("<e", 0.5)), 0.5),
            ("bfloat16", tensor(DT_BFLOAT16, content=f32(1.5)[2:]), 1.5),
            # the typed *_val fields, packed (as proto3 writes them)
            ("float_val", tensor(DT_FLOAT, vals=pb_bytes(5, f32(2.5))), 2.5),
            ("double_val", tensor(DT_DOUBLE, vals=pb_bytes(6, f64(0.2))), 0.2),
            ("int_val", tensor(DT_INT32, vals=pb_bytes(7, pb_varint(-8))), -8.0),
            ("int64_val", tensor(DT_INT64, vals=pb_bytes(10, pb_varint(-(2**40)))), -float(2**40)),
            ("bool_val", tensor(DT_BOOL, vals=pb_bytes(11, pb_varint(0))), 0.0),
            ("half_val", tensor(DT_HALF, vals=pb_bytes(13, pb_varint(half_bits(1.25)))), 1.25),
            ("bf16_val", tensor(DT_BFLOAT16, vals=pb_bytes(13, pb_varint(bf16_bits(-2.0)))), -2.0),
            # ... and not packed
            ("float_val1", tensor(DT_FLOAT, vals=pb_float(5, 3.5)), 3.5),
            ("double_val1", tensor(DT_DOUBLE, vals=pb_double(6, 0.3)), 0.3),
            ("int_val1", tensor(DT_INT32, vals=pb_int(7, 9)), 9.0),
            ("int64_val1", tensor(DT_INT64, vals=pb_int(10, 5)), 5.0),
            ("bool_val1", tensor(DT_BOOL, vals=pb_int(11, 1)), 1.0),
            ("half_val1", tensor(DT_HALF, vals=pb_int(13, half_bits(-0.75))), -0.75),
            # one element in a shape of rank 1 and 2; no plugin named
            ("shape1", tensor(DT_FLOAT, shape=(1,), content=f32(6.0)), 6.0),
            ("shape11", tensor(DT_DOUBLE, shape=(1, 1), vals=pb_bytes(6, f64(7.0))), 7.0),
        ]
        values = [tensor_value(tag, t, plugin=None if tag.startswith("shape") else "scalars")
                  for tag, t, _x in cases]
        p = self.path("events.out.tfevents.2.host")
        write_events(p, FILE_VERSION, event(5, 2000.0, *values))
        recs, off = self.read(p)
        self.assertEqual(recs, [(tag, 5, x) for tag, _t, x in cases])
        self.assertEqual(off, os.path.getsize(p))

    def test_other_values_are_skipped(self):
        f32 = lambda x: struct.pack("<f", x)  # noqa: E731
        first = [
            FILE_VERSION,
            event(1, 3000.0,
                  tensor_value("two", tensor(DT_FLOAT, shape=(2,), content=f32(1) + f32(2))),
                  tensor_value("histo", tensor(DT_DOUBLE, shape=(1, 3), content=struct.pack("<3d", 0, 1, 5)),
                               "histograms"),
                  tensor_value("hist1", tensor(DT_FLOAT, content=f32(1)), "histograms"),  # one element
                  tensor_value("text", tensor(DT_STRING, vals=pb_bytes(8, "hello")), "text"),
                  tensor_value("words", tensor(DT_STRING, vals=pb_bytes(8, "hi"))),
                  tensor_value("empty", tensor(DT_FLOAT, shape=(0,))),
                  tensor_value("unknown", tensor(DT_FLOAT, shape=(-1,), content=f32(1))),
                  tensor_value("rank?", tensor(DT_FLOAT, content=f32(1)) + pb_bytes(2, pb_int(3, 1))),
                  tensor_value("novalue", tensor(DT_FLOAT)),
                  tensor_value("wrongtype", tensor(DT_FLOAT, vals=pb_bytes(6, struct.pack("<d", 1)))),
                  pb_bytes(1, "image") + pb_bytes(4, pb_int(1, 2) + pb_int(2, 2)),
                  pb_bytes(1, "old_histo") + pb_bytes(5, pb_double(1, 0.0)),
                  pb_bytes(1, "hparams") + metadata("hparams"),  # metadata alone
                  simple("ok", 1.0)),
        ]
        # TensorFlow 2 names the plugin with a tag's first value only.
        later = [
            event(2, 3001.0,
                  tensor_value("hist1", tensor(DT_FLOAT, content=f32(2)), plugin=None),
                  tensor_value("ok2", tensor(DT_FLOAT, content=f32(3)))),
            event(3, 3002.0, tensor_value("ok2", tensor(DT_FLOAT, content=f32(4)), plugin=None)),
        ]
        expected = [("ok", 1, 1.0), ("ok2", 2, 3.0), ("ok2", 3, 4.0)]
        p = self.path("events.out.tfevents.3.host")
        write_events(p, *first, *later)
        self.assertEqual(self.read(p)[0], expected)
        # The same across calls, with the same dict for the plugins.
        p = self.path("events.out.tfevents.4.host")
        write_events(p, *first)
        plugins = {}
        recs, off = curves.read_tb(p, 0, plugins)
        self.assertEqual(plugins, {"histo": "histograms", "hist1": "histograms", "text": "text", "hparams": "hparams",
                                   "two": "scalars", "words": "scalars", "empty": "scalars", "unknown": "scalars",
                                   "rank?": "scalars", "novalue": "scalars", "wrongtype": "scalars"})
        write_events(p, *later, mode="ab")
        recs += curves.read_tb(p, off, plugins)[0]
        self.assertEqual([(tag, step, x) for tag, step, _wall, x in recs], expected)
        self.assertIn(("hist1", 2, 2.0), self.read(p, off)[0], "without the dict, hist1 looks like a scalar")

    def test_a_record_still_being_written_is_read_later(self):
        recs = [tfrecord(FILE_VERSION)] + [tfrecord(event(i, 4000.0 + i, simple("x", i / 2))) for i in range(4)]
        whole = b"".join(recs)
        ends = [len(b"".join(recs[:i])) for i in range(len(recs) + 1)]
        # In a record's header, its data, its CRC; one record more and a bit.
        for cut in (ends[3] + 5, ends[3] + 12 + 3, ends[4] - 1, ends[4] - 4, ends[4] + 3):
            p = self.path("events.out.tfevents.5.host")
            with open(p, "wb") as f:
                f.write(whole[:cut])
            got, off = self.read(p)
            self.assertEqual(off, max(e for e in ends if e <= cut), cut)
            with open(p, "ab") as f:
                f.write(whole[cut:])
            more, off2 = self.read(p, off)
            self.assertEqual(off2, len(whole))
            self.assertEqual(got + more, [("x", i, i / 2) for i in range(4)], cut)

    def test_malformed_records_are_skipped(self):
        garbage = [
            b"not a protobuf at all, just text",
            b"\xff" * 20,  # a varint that never ends
            pb_double(1, 1.0) + pb_key(5, 2) + pb_varint(100) + b"x",  # a summary past the end
            pb_key(9, 7) + b"abc",  # wire type 7
            pb_key(1, 1) + b"\0\0",  # half a double
            b"",  # an empty record
            # A good value, then a bad one: nothing from the record.
            pb_double(1, 1.0) + pb_bytes(5, pb_bytes(1, simple("bad", 1.0)) + pb_bytes(1, b"\x0a\x05ab")),
            event(1, 1.0, tensor_value("t", pb_bytes(2, pb_bytes(2, b"\x08")))),  # a dim's size cut short
        ]
        p = self.path("events.out.tfevents.6.host")
        write_events(p, FILE_VERSION, event(1, 5000.0, simple("x", 1.0)), *garbage, event(2, 5001.0, simple("x", 2.0)))
        self.assertEqual(self.read(p), ([("x", 1, 1.0), ("x", 2, 2.0)], os.path.getsize(p)))

    def test_read_in_small_chunks(self):
        p = self.path("events.out.tfevents.7.host")
        write_events(p, FILE_VERSION, *[event(i, 6000.0 + i, simple("a", i), simple("b", -i)) for i in range(50)])
        whole = curves.read_tb(p)
        with mock.patch.object(curves, "_CHUNK", 7):  # a record never fits in one
            self.assertEqual(curves.read_tb(p), whole)
        self.assertEqual(len(whole[0]), 100)

    def test_a_file_that_cannot_be_read(self):
        with self.assertRaises(OSError):
            curves.read_tb(self.path("missing"))


class JsonlRead(ReaderBase):
    """``read_jsonl()``: the files of ``gpuq.metrics.log()``."""

    def test_lines(self):
        path = self.jsonl(7, 100, *[
            '{"step": 1, "ts": 100.0, "values": {"loss": 0.5, "kl": null, "acc/top1": 3}}\n',
            "not json\n",
            "[1, 2]\n",
            '{"step": "x", "values": {"a": 1}}\n',
            '{"step": 2.5, "values": {"a": 1}}\n',
            '{"step": 2.0, "ts": 101, "values": {"loss": 0.25, "s": "str", "b": true, "d": {}}}\n',
            '{"step": 3, "values": [1]}\n',
            '{"values": {"a": 1}}\n',
            '{"step": true, "values": {"a": 1}}\n',
            "\n",
            '{"step": 4, "values": {"loss": 0.125}}\n',  # no time
            '{"step": 8, "ts": NaN, "values": {"y": 1}}\n',
        ])
        with open(path, "ab") as f:
            f.write(b'{"step": 9, "values": {"\xff": 1}}\n')  # not UTF-8
        self.jsonl(7, 100, '{"step": 5, "ts": 103.0, "values": {"loss": 0.1')  # still being written
        recs, off = curves.read_jsonl(path)
        self.assertEqual(recs, [("loss", 1, 100.0, 0.5), ("acc/top1", 1, 100.0, 3.0), ("loss", 2, 101.0, 0.25),
                                ("loss", 4, 0.0, 0.125), ("y", 8, 0.0, 1.0)])
        with open(path, "rb") as f:
            data = f.read()
        self.assertEqual(off, data.index(b'{"step": 5'))
        self.jsonl(7, 100, '}}\n{"step": 6, "ts": 104.0, "values": {"loss": 0.0}}\n')
        recs, off2 = curves.read_jsonl(path, off)
        self.assertEqual(recs, [("loss", 5, 103.0, 0.1), ("loss", 6, 104.0, 0.0)])
        self.assertEqual(off2, os.path.getsize(path))

    def test_lines_of_log(self):
        with mock.patch.dict(os.environ, {"GPUQ_JOB_ID": "7"}):
            metrics._reset()
            self.addCleanup(metrics._reset)
            metrics.log(1, {"loss/entropy": 1.5, "nan": math.nan}, kl=0.25)
            metrics.log(2, kl=0.5)
        recs, _off = curves.read_jsonl(metrics.jsonl_path(7, os.getpid()))
        self.assertEqual([(t, s, v) for t, s, _w, v in recs], [("loss/entropy", 1, 1.5), ("kl", 1, 0.25), ("kl", 2, 0.5)])


class JobSources(ReaderBase):
    """``job_sources()``: the files of a job."""

    def note(self, job, kind, path):
        metrics.note_source(job, kind, path)

    def event_file(self, folder, epoch, name=None):
        path = os.path.join(folder, name or "events.out.tfevents.%d.host.1.0" % epoch)
        write_events(path, FILE_VERSION)
        return path

    def test_tb_lines_and_jsonl_files(self):
        a = self.event_file(self.path("logs", "run"), 1)
        b = self.path("logs", "run", "events.out.tfevents.2.host.1.0")  # not there yet
        for path in (a, b, a):
            self.note(7, "tb", path)
        with open(metrics.sources_path(7), "a") as f:
            f.write("not json\n[]\n" + "\n".join(json.dumps(r) for r in [
                {"kind": "tb"}, {"kind": "tb", "path": "relative/file"}, {"kind": "tb", "path": 5},
                {"kind": "tb", "path": self.path("nul\0")}, {"kind": "other", "path": self.path("x")}]) + "\n")
            f.write('{"kind": "tb", "path": "%s/half' % self.tmp)  # a line being written
        jsonl = [self.jsonl(7, pid, '{"step": 1, "values": {"x": 1}}\n') for pid in (100, 20)]
        for name in ("7.x.jsonl", "70.1.jsonl", "7.5.jsonl.bak", "7.sources.tmp"):
            open(os.path.join(metrics.metrics_dir(), name), "w").close()
        self.assertEqual(curves.job_sources(7), [
            curves.Source("tb", a, ""), curves.Source("tb", b, ""),
            curves.Source("jsonl", jsonl[1], ""), curves.Source("jsonl", jsonl[0], ""),  # by pid
        ])
        self.assertEqual(curves.job_sources(8), [])
        # Symlinked paths are made real: the same file once.
        if not WINDOWS:
            os.symlink(self.path("logs"), self.path("link"))
            self.note(7, "tb", self.path("link", "run", os.path.basename(a)))
            self.assertEqual([s.path for s in curves.job_sources(7)][:2], [a, b])

    def test_tb_folders(self):
        start = 1765300000.0
        tb = self.path("tb")
        old = self.event_file(tb, start - 3600)  # an earlier run's
        train = self.event_file(os.path.join(tb, "train"), start + 5)
        val = self.event_file(os.path.join(tb, "validation"), start + 6)
        self.event_file(os.path.join(tb, ".hidden"), start + 5)
        open(os.path.join(tb, "train", "notes.txt"), "w").close()
        odd = self.event_file(tb, None, "events.out.tfevents.odd-name")  # by mtime
        os.utime(odd, (start + 7, start + 7))
        odd_old = self.event_file(tb, None, "events.out.tfevents.v2")
        os.utime(odd_old, (start - 3600, start - 3600))
        early = self.event_file(os.path.join(tb, "train"), start - 30)  # within the minute before the start
        self.note(8, "tbdir", tb)
        self.note(8, "tbdir", tb)
        self.note(8, "tbdir", self.path("not-there"))

        self.assertEqual(curves.job_sources(8), [], "not started: none of a folder's files")
        got = curves.job_sources(8, start)
        self.assertEqual(sorted(got), sorted([
            curves.Source("tb", odd, ""),
            curves.Source("tb", early, "train"), curves.Source("tb", train, "train"),
            curves.Source("tb", val, "validation")]))
        self.assertNotIn(old, [s.path for s in got])
        # Files created after the job ended are another job's.
        self.assertEqual(curves.job_sources(8, start, start + 5.5),
                         [curves.Source("tb", early, ""), curves.Source("tb", train, "")])
        # Folders of tb lines and of --tb folders together: relative to their common parent.
        self.note(8, "tb", self.path("logs", "events.out.tfevents.9.host.1.0"))
        labels = {s.path: s.label for s in curves.job_sources(8, start)}
        self.assertEqual(labels[train], "tb/train")
        self.assertEqual(labels[odd], "tb")
        self.assertEqual(labels[self.path("logs", "events.out.tfevents.9.host.1.0")], "logs")

    def test_a_huge_folder_is_not_walked_whole(self):
        tb = self.path("tb")
        for i in range(5):
            self.event_file(os.path.join(tb, "d%d" % i), 1000 + i)
        self.note(9, "tbdir", tb)
        with mock.patch.object(curves, "MAX_TBDIR_FOLDERS", 3):
            self.assertEqual(len(curves.job_sources(9, 1000)), 2)  # tb itself, then d0 and d1
        self.assertEqual(len(curves.job_sources(9, 1000)), 5)


class CurvesRead(ReaderBase):
    """``Curves``: a job's curves, read as its files appear and grow."""

    def setUp(self):
        super().setUp()
        self.ev = self.path("logs", "events.out.tfevents.1.host.1.0")

    def test_files_that_appear_and_grow(self):
        metrics.note_source(7, "tb", self.ev)
        c = curves.Curves(7)
        self.assertEqual((c.tags(), c.last_step, c.last_wall, c.generation, c.sources()), ([], None, None, 0, ()))
        self.assertTrue(c.refresh())  # the source, not there yet
        self.assertEqual(c.sources(), (curves.SourceState("tb", self.ev, "", False, 0),))
        self.assertFalse(c.refresh())
        self.assertEqual(c.generation, 1)

        write_events(self.ev, FILE_VERSION, event(1, 100.0, simple("loss", 4.0), simple("kl", 0.1)),
                     event(2, 101.0, simple("loss", 3.0)))
        self.assertTrue(c.refresh())
        self.assertEqual(c.tags(), ["kl", "loss"])
        self.assertEqual(c.series("loss"), ((1, 4.0, 100.0), (2, 3.0, 101.0)))
        self.assertEqual(c.series("nothing"), ())
        self.assertIsNone(c.summary("nothing"))
        self.assertFalse(c.refresh())

        tail = tfrecord(event(4, 103.0, simple("loss", 5.0)))
        with open(self.ev, "ab") as f:
            f.write(tfrecord(event(3, 102.0, simple("loss", math.nan))) + tail[:10])
        self.assertTrue(c.refresh())
        self.assertEqual([p[0] for p in c.series("loss")], [1, 2, 3])
        with open(self.ev, "ab") as f:
            f.write(tail[10:])
        log = self.jsonl(7, 55, '{"step": 3, "ts": 102.5, "values": {"loss": 2.5, "lr": 0.01}}\n')
        self.assertTrue(c.refresh())
        pts = c.series("loss")
        self.assertEqual([(s, w) for s, _v, w in pts], [(1, 100.0), (2, 101.0), (3, 102.0), (3, 102.5), (4, 103.0)])
        self.assertTrue(math.isnan(pts[2][1]))
        self.assertEqual(c.summary("loss"), curves.Summary(5, 1, 4, 5.0, 2.5, 5.0))  # min/max: finite values
        self.assertEqual(c.summary("lr"), curves.Summary(1, 3, 3, 0.01, 0.01, 0.01))
        self.assertEqual((c.last_step, c.last_wall), (4, 103.0))
        self.assertEqual(c.sources(), (curves.SourceState("tb", self.ev, "", True, 5),
                                       curves.SourceState("jsonl", log, "", True, 2)))
        self.assertEqual(c.generation, 4)
        self.assertFalse(c.refresh())

    def test_files_of_a_restarted_writer_make_one_series(self):
        second = self.path("logs", "events.out.tfevents.2.host.1.0")
        write_events(self.ev, FILE_VERSION, *[event(s, 100.0 + s, simple("loss", s)) for s in (1, 2, 3)])
        write_events(second, FILE_VERSION, *[event(s, 200.0 + s, simple("loss", -s)) for s in (2, 3, 4)])
        metrics.note_source(7, "tb", second)  # (in no particular order)
        metrics.note_source(7, "tb", self.ev)
        c = curves.Curves(7)
        c.refresh()
        self.assertEqual(c.series("loss"), ((1, 1.0, 101.0), (2, 2.0, 102.0), (2, -2.0, 202.0),
                                            (3, 3.0, 103.0), (3, -3.0, 203.0), (4, -4.0, 204.0)))
        self.assertEqual(c.summary("loss"), curves.Summary(6, 1, 4, -4.0, -4.0, 3.0))
        # Earlier steps arriving later are sorted in.
        with open(self.ev, "ab") as f:
            f.write(tfrecord(event(0, 99.0, simple("loss", 9.0))))
        self.assertTrue(c.refresh())
        self.assertEqual([p[0] for p in c.series("loss")], [0, 1, 2, 2, 3, 3, 4])
        self.assertEqual(c.summary("loss"), curves.Summary(7, 0, 4, -4.0, -4.0, 9.0))

    def test_a_file_that_shrank_is_read_again(self):
        metrics.note_source(7, "tb", self.ev)
        write_events(self.ev, FILE_VERSION, *[event(s, 100.0 + s, simple("loss", s)) for s in (1, 2, 3)])
        c = curves.Curves(7)
        c.refresh()
        self.assertEqual(len(c.series("loss")), 3)
        write_events(self.ev, FILE_VERSION, event(1, 300.0, simple("acc", 0.5)))  # rewritten, shorter
        self.assertTrue(c.refresh())
        self.assertEqual((c.tags(), c.series("acc")), (["acc"], ((1, 0.5, 300.0),)))
        self.assertEqual(c.sources()[0].points, 1)
        os.remove(self.ev)
        self.assertTrue(c.refresh())
        self.assertEqual((c.tags(), c.last_step, c.last_wall), ([], None, None))
        self.assertEqual(c.sources(), (curves.SourceState("tb", self.ev, "", False, 0),))

    def test_a_second_folder_adds_labels(self):
        tb = self.path("tb")
        train = os.path.join(tb, "train", "events.out.tfevents.1000.host.1.0")
        val = os.path.join(tb, "validation", "events.out.tfevents.1001.host.1.0")
        write_events(train, FILE_VERSION, event(1, 1000.0, simple("epoch_loss", 0.5)))
        metrics.note_source(9, "tbdir", tb)
        c = curves.Curves(9)
        self.assertFalse(c.refresh())  # not started: nothing
        c.start_ts = 1000.0
        self.assertTrue(c.refresh())
        self.assertEqual(c.tags(), ["epoch_loss"])
        write_events(val, FILE_VERSION, event(1, 1001.0, simple("epoch_loss", 0.75)))
        self.assertTrue(c.refresh())
        self.assertEqual(c.tags(), ["train/epoch_loss", "validation/epoch_loss"])
        self.assertEqual(c.series("validation/epoch_loss"), ((1, 0.75, 1001.0),))
        self.assertEqual([(s.label, s.points) for s in c.sources()], [("train", 1), ("validation", 1)])
        c.end_ts = 1000.5  # the job ended before the second file: another job's
        self.assertTrue(c.refresh())
        self.assertEqual(c.tags(), ["epoch_loss"])

    def test_bad_files_do_not_stop_it(self):
        os.makedirs(self.ev)  # a folder where the file should be
        metrics.note_source(7, "tb", self.ev)
        good = self.path("logs2", "events.out.tfevents.1.host.1.0")
        write_events(good, FILE_VERSION, event(1, 1.0, simple("x", 1.0)))
        metrics.note_source(7, "tb", good)
        c = curves.Curves(7)
        self.assertTrue(c.refresh())
        self.assertEqual(c.tags(), ["logs2/x"])

    def test_reading_while_another_thread_refreshes(self):
        metrics.note_source(7, "tb", self.ev)
        write_events(self.ev, FILE_VERSION)
        c = curves.Curves(7)
        stop = threading.Event()

        def refresher():
            while not stop.is_set():
                c.refresh()

        t = threading.Thread(target=refresher)
        t.start()
        try:
            for step in range(300):
                with open(self.ev, "ab") as f:
                    f.write(tfrecord(event(step, 100.0 + step, simple("a", step), simple("b", -step))))
                snap = c.snapshot()
                for tag in snap.tags():
                    pts, summ = snap.series(tag), snap.summary(tag)
                    self.assertEqual((summ.count, summ.last_step), (len(pts), pts[-1][0]))
                    self.assertEqual([p[0] for p in pts], list(range(len(pts))))
        finally:
            stop.set()
            t.join()
        c.refresh()
        self.assertEqual([len(c.series(t)) for t in c.tags()], [300, 300])


class Helpers(unittest.TestCase):
    def test_downsample(self):
        pts = [(i, float(i), 0.0) for i in range(10)]
        self.assertEqual([p[0] for p in curves.downsample(pts, 4)], [0, 3, 6, 9])
        self.assertEqual([p[0] for p in curves.downsample(pts, 3)], [0, 5, 9])
        self.assertEqual(curves.downsample(pts, 10), pts)
        self.assertEqual(curves.downsample(tuple(pts), 50), pts)
        self.assertEqual(curves.downsample(pts, 1), [pts[-1]])
        self.assertEqual(curves.downsample(pts, 0), [])
        self.assertEqual(curves.downsample([], 5), [])
        for n in range(2, 60):
            for m in range(2, n + 2):
                got = curves.downsample(list(range(n)), m)
                self.assertEqual(len(got), min(n, m))
                self.assertEqual((got[0], got[-1]), (0, n - 1))
                self.assertEqual(got, sorted(set(got)))
                if m < n:  # evenly spread: gaps differ by one at most
                    gaps = {b - a for a, b in zip(got, got[1:])}
                    self.assertLessEqual(max(gaps) - min(gaps), 1, (n, m))

    def test_smooth(self):
        # By hand, as TensorBoard: last = last*w + (1-w)*v; shown: last / (1 - w**n).
        self.assertEqual(curves.smooth([1.0, 2.0, 3.0], 0.5), [1.0, 1.25 / 0.75, 2.125 / 0.875])
        got = curves.smooth([1.0, math.nan, 2.0, math.inf, 3.0, -math.inf], 0.5)  # not fed into the average
        self.assertEqual(got[0::2], [1.0, 1.25 / 0.75, 2.125 / 0.875])
        self.assertTrue(math.isnan(got[1]))
        self.assertEqual(got[3::2], [math.inf, -math.inf])
        vals = [0.3, -1.0, 2.5, 0.0, 7.0]
        w = 0.6
        for n, s in enumerate(curves.smooth(vals, w), 1):
            ema = sum((1 - w) * w ** (n - k) * v for k, v in enumerate(vals[:n], 1))
            self.assertAlmostEqual(s, ema / (1 - w ** n))
        self.assertEqual(curves.smooth(vals, 0), vals)
        self.assertEqual(curves.smooth(vals, -1), vals)
        self.assertEqual(curves.smooth([0.1] * 5, 0.9), [0.1] * 5)  # constant: as it is
        self.assertEqual(curves.smooth([], 0.9), [])
        big = curves.smooth([1.0, 2.0], 5)  # TensorBoard's highest weight
        self.assertAlmostEqual(big[1], (0.999 * 0.001 + 0.001 * 2) / (1 - 0.999 ** 2))


class TrainingHelpers(unittest.TestCase):
    """The app's helpers for Job details → Training that need no GTK (gpuq/gui/timeseries.py)."""

    def setUp(self):
        from gpuq.gui import timeseries

        self.ts = timeseries

    def test_tags_grouped_as_tensorboard_does(self):
        group = self.ts.group_tags
        tags = ["Loss/b", "actions/build", "fps", "loss", "loss/a", "loss/b/c", "steps", "x/", "/y"]
        self.assertEqual(group(tags), [
            ("actions", ["actions/build"]),
            ("Loss", ["Loss/b"]),  # by name, case aside
            ("loss", ["loss", "loss/a", "loss/b/c"]),  # by the part before the first "/"; "loss" joins its group
            ("x", ["x/"]),
            ("", ["fps", "steps", "/y"]),  # the tags without a group of their own: one group, last
        ])
        self.assertEqual(group(["kl", "lr"]), [("", ["kl", "lr"])])
        self.assertEqual(group([]), [])
        self.assertEqual([self.ts.group_title(g, 2) for g in ("loss", "")], ["loss", "Other"])
        self.assertEqual(self.ts.group_title("", 1), "All")

    def test_tick_labels(self):
        tick = self.ts.fmt_tick
        # steps: compact from 10,000 up, the same style for a whole axis
        self.assertEqual([tick(v, 50e6, 200e6) for v in (0, 50e6, 100e6, 150e6, 200e6)], ["0", "50M", "100M", "150M", "200M"])
        self.assertEqual([tick(v, 250e3, 1.25e6) for v in (250e3, 1e6, 1.25e6)], ["250k", "1M", "1.25M"])
        self.assertEqual([tick(v, 500, 10000) for v in (1500, 10000)], ["1.5k", "10k"])
        self.assertEqual([tick(v, 2.5e9, 1e10) for v in (2.5e9, 1e10)], ["2.5B", "10B"])
        self.assertEqual([tick(v, 2000, 8000) for v in (2000, 8000)], ["2,000", "8,000"])  # in full below 10,000
        self.assertEqual(tick(10000.5, 0.5, 10001), "10,000.5")  # compact would show 10k for every tick
        # values
        self.assertEqual([tick(v, 0.25, 1) for v in (0.25, 0.5, 1)], ["0.25", "0.5", "1"])
        self.assertEqual(tick(0.30000000000000004, 0.1, 0.5), "0.3")
        self.assertEqual([tick(v, 5e-5, 1.5e-4) for v in (5e-5, 1e-4, 1.5e-4)], ["5e-5", "1e-4", "1.5e-4"])
        self.assertEqual(tick(-0.5, 0.5, 1), "−0.5")
        self.assertEqual(tick(-20000, 10000, 20000), "−20k")

    def test_values_in_readouts(self):
        v = self.ts.fmt_value
        self.assertEqual([v(x) for x in (763.0, 200015872.0, 1.3712, 0.0047, 12345.6, 3.2e-5, -0.25, 0.0)],
                         ["763", "200,015,872", "1.371", "0.0047", "12,346", "3.2e-5", "−0.25", "0"])
        self.assertEqual([v(x) for x in (math.nan, math.inf, -math.inf)], ["nan", "inf", "−inf"])
        self.assertEqual(self.ts.fmt_count(120000000), "120,000,000")

    def test_summary_line(self):
        S = curves.SourceState
        now = time.mktime((2026, 12, 9, 15, 0, 0, 0, 0, -1))
        tb = S("tb", "/a/events.out.tfevents.1", "", True, 10)
        self.assertEqual(self.ts.training_summary([tb], 200015872, now - 180, now),
                         "1 TensorBoard file · step 200,015,872 · updated 3 min ago")
        gone = S("tb", "/b/events.out.tfevents.2", "", False, 0)
        js = S("jsonl", "/h/metrics/3.9.jsonl", "", True, 5)
        self.assertEqual(self.ts.training_summary([tb, gone, js], 12, now - 1, now),
                         "2 TensorBoard files (1 not found) · 1 gpuq.metrics file · step 12 · updated just now")
        self.assertEqual(self.ts.training_summary([gone], None, None, now), "1 TensorBoard file (not found) · nothing recorded yet")

    def test_smoothing_carries_on_as_points_come(self):
        import random

        rng = random.Random(5)
        for trial in range(200):
            n = rng.randint(0, 40)
            flat = trial % 4 == 0  # a stretch of one value: smooth() leaves it as it is
            vals = [2.0 if flat and i < n // 2 else (math.nan if rng.random() < 0.05 else rng.gauss(0, 1))
                    for i in range(n)]
            pts = tuple((i * 10, v, 0.0) for i, v in enumerate(vals))
            w = rng.choice([0.0, 0.6, 0.95, curves.MAX_SMOOTHING])
            c = self.ts.SmoothedCurve()
            for cut in sorted(rng.sample(range(n + 1), min(n + 1, 5))) + [n]:
                c.update(pts[:cut], w)  # (a longer series that starts with the shorter one, as Curves makes it)
            want = curves.smooth(vals, w)
            self.assertEqual((c.steps, len(c.raw), len(c.smoothed)), ([p[0] for p in pts], n, n))
            for got, exp in zip(c.smoothed, want):
                if math.isnan(exp):
                    self.assertTrue(math.isnan(got))
                else:
                    self.assertAlmostEqual(got, exp, delta=1e-9 * max(1.0, abs(exp)))
        c = self.ts.SmoothedCurve()
        pts = ((1, 1.0, 0.0), (2, 3.0, 0.0))
        self.assertTrue(c.update(pts, 0.6))
        self.assertFalse(c.update(pts, 0.6))  # nothing new
        self.assertFalse(c.update(tuple(pts), 0.6))
        self.assertTrue(c.update(pts, 0.9))  # another weight: smoothed again
        self.assertEqual(c.smoothed, curves.smooth([1.0, 3.0], 0.9))
        self.assertTrue(c.update(((0, 5.0, 0.0),) + pts, 0.9))  # a point before the others: all again
        self.assertEqual(c.smoothed, curves.smooth([5.0, 1.0, 3.0], 0.9))


class TrainingGui(ReaderBase):
    """Job details → Training in the app: the step chart, the section, the New Job command.
    Skipped where PyGObject/GTK 4 is missing."""

    @classmethod
    def setUpClass(cls):
        try:
            from gpuq.gui import charts, dialogs, training, widgets
        except (ImportError, ValueError) as e:
            raise unittest.SkipTest("GTK 4 / libadwaita not available: %s" % e)
        cls.charts, cls.dialogs, cls.training, cls.widgets = charts, dialogs, training, widgets

    def draw(self, chart, w=400, h=170):
        import cairo

        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        chart._draw(chart, cairo.Context(surf), w, h)
        surf.flush()
        data, stride = surf.get_data(), surf.get_stride()

        def px(x, y):  # (r, g, b, a), premultiplied
            o = int(y) * stride + int(x) * 4
            b, g, r, a = data[o:o + 4]
            return r, g, b, a

        return px

    def test_a_step_chart_draws_steps_faint_raw_values_and_the_smoothed_line(self):
        c = self.charts
        chart = c.StepChart("loss by step")
        steps = [262144 * (i + 1) for i in range(763)]
        raw = [1.5 + 0.3 * math.sin(i / 7) for i in range(763)]
        smoothed = curves.smooth(raw, 0.9)
        chart.set_curve(steps, raw, smoothed)
        self.assertEqual([s.faint for s in chart.series], [True, False])
        self.assertLessEqual(chart._n(), chart.MAX_POINTS)
        self.assertEqual((chart.series[0].points[-1][0], chart.series[1].points[0][0]), (steps[-1], steps[0]))
        px = self.draw(chart)
        x0, y0, pw, ph = chart._plot
        self.assertEqual([t for _x, t in chart._x_labels(pw)], ["50M", "100M", "150M", "200M"])
        self.assertEqual(chart._tick_label(1.6, 0.2, 1.2, 1.8), "1.6")
        # where the raw values peak, away from the smoothed line: the raw line see-through, the
        # smoothed one opaque, both in the series' hue (blue); no wash under them
        lo, hi, _step = chart._y_bounds(chart._stacked_values())
        y_of = lambda v: y0 + ph * (1 - (v - lo) / (hi - lo))  # noqa: E731
        mid = chart._n() // 2
        j = max(range(mid - 20, mid + 20), key=lambda k: chart.series[0].points[k][1])
        x, r = chart.series[0].points[j]
        sm = chart.series[1].points[j][1]
        self.assertGreater(y_of(sm) - y_of(r), 10)
        near = lambda y: [px(chart._x(x), yy) for yy in range(int(y) - 2, int(y) + 3)]  # noqa: E731
        faint = max(near(y_of(r)), key=lambda p: p[3])
        self.assertTrue(30 < faint[3] < 140 and faint[2] > faint[0] + 20, faint)
        line = max(near(y_of(sm)), key=lambda p: p[3])
        self.assertTrue(line[3] > 240 and line[2] > line[0] + 60, line)
        self.assertEqual(px(chart._x(x), y0 + ph - 2)[3], 0)  # below the lines: nothing (no area wash here)
        # the readout: step, smoothed value, raw value
        seen = []
        chart.on_cursor = seen.append
        chart._set_cursor(chart._n() - 1)
        self.assertEqual(seen[-1], "step %s · %s (raw %s)" % ("{:,}".format(steps[-1]),
                                                                self.widgets_value(smoothed[-1]), self.widgets_value(raw[-1])))
        # more points: the crosshair stays at its step
        at = chart.series[0].points[chart._n() // 2][0]
        chart._set_cursor(chart._n() // 2)
        chart.set_curve(steps + [steps[-1] + 262144], raw + [1.0], curves.smooth(raw + [1.0], 0.9))
        self.assertLessEqual(abs(chart.series[0].points[chart.cursor][0] - at), 2 * 262144)
        # no smoothing: one line, no faint copy
        chart.set_curve(steps, raw, None)
        self.assertEqual([s.faint for s in chart.series], [False])

    def widgets_value(self, v):
        from gpuq.gui.timeseries import fmt_value

        return fmt_value(v)

    def test_a_step_axis_has_no_time_gaps(self):
        chart = self.charts.StepChart("gaps")
        steps = [0, 1, 2, 3, 1000000, 1000001]  # far apart, as steps are: one line all the same
        chart.set_curve(steps, [1.0, 1.0, 1.0, 1.0, 2.0, 2.0])
        px = self.draw(chart)
        x0, y0, pw, ph = chart._plot
        lo, hi, _step = chart._y_bounds([[1.0, 2.0]])
        mid = chart._x(500000)
        y_mid = y0 + ph * (1 - (1.5 - lo) / (hi - lo))
        self.assertTrue(any(px(mid, y)[3] > 200 for y in range(int(y_mid) - 3, int(y_mid) + 4)))
        one = self.charts.StepChart("one point")
        one.set_curve([5000], [0.0])
        self.draw(one)
        self.assertEqual(one._x_labels(300), [(5000, "5,000")])
        self.assertEqual(one._y_bounds([[0.0]])[:2], (0.0, 1.0))

    def test_time_charts_draw_as_before(self):
        # The step chart's hooks must leave the time charts as they were: time labels, wash, gaps.
        c = self.charts
        now = time.time()
        chart = c.TimeChart("util", lambda v: "%d%%" % round(v), y_range=(0, 100))
        chart.set_window(300)
        pts = [(now - 300 + i, 40.0) for i in range(300)]
        pts = pts[:100] + pts[160:]  # 60 s without samples
        chart.set_data([c.Series("GPU", 0, pts)])
        self.assertFalse(chart.series[0].faint)
        self.assertTrue(chart.area)
        px = self.draw(chart, 400, 150)
        x0, y0, pw, ph = chart._plot
        self.assertEqual([t for _x, t in chart._x_labels(pw)], ["now", "−1 min", "−2 min", "−3 min",
                                                                 "−4 min", "−5 min"])
        self.assertEqual(chart._tick_label(25, 25, 0, 100), "25%")
        y_line = y0 + ph * 0.6  # (40%: off the grid lines)
        under = px(chart._x(now - 50), y_line + 20)
        self.assertTrue(0 < under[3] < 60, under)  # the ~12% wash under the line
        self.assertEqual(px(chart._x(now - 170), y_line)[3], 0)  # the gap: no line
        self.assertGreater(px(chart._x(now - 50), y_line)[3], 200)
        el = c.TimeChart("vram", str, axis_mode="elapsed", gap_s=12)
        el.set_data([c.Series("V", 0, [(now - 600, 1.0), (now, 1.0)])], t_range=(now - 600, now))
        self.assertEqual([t for _x, t in el._x_labels(300)], ["start", "2 min", "4 min", "6 min", "8 min", "10 min"])

    def test_the_section_builds_charts_when_their_group_opens(self):
        tags = ["actions/build", "actions/craft", "loss/entropy", "loss/kl", "fps"]
        self.jsonl(4, 100, *[json.dumps({"step": i, "ts": 1765300000.0 + i, "values": {t: float(i) for t in tags}}) + "\n"
                             for i in range(50)])
        prefs = dict(self.dialogs.PREFS_DEFAULTS)
        window = types.SimpleNamespace(prefs=prefs, open_path=lambda p: None)
        sec = self.training.TrainingSection(window, {"id": 4, "state": "done", "start_ts": 1.0, "end_ts": 2.0})
        self.assertFalse(sec.controls.get_visible())  # (until the files are read)
        found = []
        sec.on_found = lambda: found.append(1)  # (the dialog moves the section above its usage charts)
        sec.curves.refresh()
        sec._show(sec.curves.snapshot())
        sec._show(sec.curves.snapshot())
        self.assertEqual(found, [1])
        self.assertTrue(sec.controls.get_visible())
        self.assertFalse(sec.empty.get_visible())
        self.assertEqual(sec.order, ["actions", "loss", ""])
        built = lambda: {n: sorted(sec.groups[n].curves) for n in sec.order}  # noqa: E731
        # nothing remembered: the first group is open, and only its charts were made
        self.assertEqual(built(), {"actions": ["actions/build", "actions/craft"], "loss": [], "": []})
        c = sec.groups["actions"].curves["actions/build"]
        self.assertEqual(c.chart._n(), 50)
        self.assertEqual(c.card.readout.get_label(), "step 49 · %s (raw 49)" % self.widgets_value(c.data.smoothed[-1]))
        # filtering: the groups with a match open, the others hide
        sec.filter.set_text("KL")
        sec._on_filter(sec.filter)
        self.assertEqual([(n, g.expander.get_visible(), g.expander.get_expanded(), g.shown) for n, g in sec.groups.items()],
                         [("actions", False, False, []), ("loss", True, True, ["loss/kl"]), ("", False, False, [])])
        self.assertEqual(built()["loss"], ["loss/kl"])
        self.assertEqual(prefs["curve_groups"], {})  # what the filter opens is not remembered
        sec.filter.set_text("")
        sec._on_filter(sec.filter)
        self.assertEqual([g.expander.get_expanded() for g in sec.groups.values()], [True, False, False])
        # a group the user opens is remembered, with the others' state
        sec.groups[""].expander.set_expanded(True)
        self.assertEqual(prefs["curve_groups"], {"actions": True, "loss": False, "": True})
        self.assertEqual(built()[""], ["fps"])
        with open(self.dialogs.prefs_path()) as f:
            self.assertEqual(json.load(f)["curve_groups"], {"actions": True, "loss": False, "": True})
        # smoothing: every chart made so far follows, once the slider rests
        from gi.repository import GLib

        sec.scale.set_value(0.0)
        end = time.time() + 5
        while sec._smooth_timer and time.time() < end:
            GLib.MainContext.default().iteration(False)
        self.assertEqual(prefs["curve_smoothing"], 0.0)
        self.assertEqual([s.faint for s in c.chart.series], [False])
        # another job's section opens the groups as remembered
        sec2 = self.training.TrainingSection(window, {"id": 4, "state": "done", "start_ts": 1.0, "end_ts": 2.0})
        sec2.curves.refresh()
        sec2._show(sec2.curves.snapshot())
        self.assertEqual([g.expander.get_expanded() for g in sec2.groups.values()], [True, False, True])
        sec2.stop()
        sec.stop()

    def test_a_job_without_curves_says_how_to_add_some(self):
        window = types.SimpleNamespace(prefs=dict(self.dialogs.PREFS_DEFAULTS), open_path=lambda p: None)
        sec = self.training.TrainingSection(window, {"id": 5, "state": "done", "start_ts": T0 + 30.0,
                                                     "end_ts": T0 + 90.0})
        sec.curves.refresh()
        sec._show(sec.curves.snapshot())
        self.assertTrue(sec.get_visible())
        self.assertEqual(sec.sub.get_label(), "No training curves recorded for this job.")
        self.assertEqual([w.get_visible() for w in (sec.empty, sec.add_button, sec.files, sec.controls, sec.box)],
                         [True, True, False, False, False])

        def add(path):
            sec.add_folder(path)
            end = time.time() + 10
            while sec.added.get_label().startswith("Looking") and time.time() < end:
                GLib.MainContext.default().iteration(False)
            while sec._busy and time.time() < end:
                GLib.MainContext.default().iteration(False)
            return sec.added.get_label()

        from gi.repository import GLib

        # a folder of another run's logs: nothing added, and why
        other = os.path.join(self.tmp, "other")
        shutil.copytree(os.path.join(FIXTURE, "keras", "train"), other)
        os.rename(os.path.join(other, os.listdir(other)[0]), os.path.join(other, "events.out.tfevents.1700000000.h.1.0"))
        self.assertEqual(add(other), "Nothing added: the TensorBoard file in “other” wasn't written while this job ran.")
        self.assertTrue(sec.added.has_css_class("warning"))
        self.assertEqual(add(os.path.join(self.tmp, "nowhere")),
                         "Couldn't add “nowhere”: no such folder: %s." % os.path.join(os.path.realpath(self.tmp), "nowhere"))
        self.assertEqual(metrics.sources_path(5) and os.path.exists(metrics.sources_path(5)), False)
        # this job's logs: added, and their curves shown
        self.assertEqual(add(os.path.join(FIXTURE, "keras")),
                         "Added “keras”: 2 TensorBoard files from this job's run.")
        self.assertFalse(sec.added.has_css_class("warning"))
        self.assertEqual([w.get_visible() for w in (sec.empty, sec.files, sec.controls, sec.box)],
                         [False, True, True, True])
        self.assertEqual(sec.order, ["train", "validation"])
        sec.stop()

    def test_no_section_for_a_job_that_never_started(self):
        window = types.SimpleNamespace(prefs=dict(self.dialogs.PREFS_DEFAULTS))
        sec = self.training.TrainingSection(window, {"id": 5, "state": "waiting", "start_ts": None, "end_ts": None})
        self.assertTrue(sec.get_visible())  # (a folder can be added before it starts)
        sec.set_job({"id": 5, "state": "cancelled", "start_ts": None, "end_ts": 5.0})
        self.assertFalse(sec.get_visible())
        sec.stop()

    def test_the_new_job_command(self):
        args = self.dialogs.job_args
        self.assertEqual(args(["python", "train.py"], "t", "/l.log", vram_mb=3584, util=60, time_s=1500,
                              tb_dir="/runs/x/tb"),
                         ["run", "--name", "t", "--priority", "0", "--vram", "3584M", "--util", "60", "--time", "1500s",
                          "--tb", "/runs/x/tb", "--log", "/l.log", "--", "python", "train.py"])
        self.assertNotIn("--tb", args(["a"], "t", "/l.log", now=True, from_profile=3))
        self.assertEqual(args(["a"], "t", "/l.log", profile=True, extrapolate="20/5000", tb_dir="/x"),
                         ["profile", "--name", "t", "--max-time", "5m", "--extrapolate", "20/5000", "--log", "/l.log",
                          "--", "a"])  # (gpuq profile has no --tb)

    def test_the_section_of_a_keras_job(self):
        # Keras's logs (tests/data/tb) in a job's --tb folder: a group for each of its folders.
        metrics.note_source(6, "tbdir", os.path.join(FIXTURE, "keras"))
        window = types.SimpleNamespace(prefs=dict(self.dialogs.PREFS_DEFAULTS), open_path=lambda p: None)
        sec = self.training.TrainingSection(window, {"id": 6, "state": "done", "start_ts": T0 + 30.0,
                                                     "end_ts": T0 + 90.0})
        sec.curves.refresh()
        sec._show(sec.curves.snapshot())
        self.assertTrue(sec.get_visible())
        summary = sec.sub.get_label()
        self.assertTrue(summary.startswith("2 TensorBoard files · step 300 · updated "), summary)
        self.assertEqual(sec.order, ["train", "validation"])
        self.assertEqual({n: sorted(g.curves) for n, g in sec.groups.items()},
                         {"train": sorted("train/" + t for t in KERAS_TAGS["train"]), "validation": []})
        loss = sec.groups["train"].curves["train/epoch_loss"]
        self.assertEqual(loss.card.title.get_label(), "epoch_loss")  # (under the group's name)
        self.assertEqual((loss.data.steps, loss.data.raw),
                         ([0, 1, 2], [v for _s, _w, v in KERAS_TAGS["train"]["epoch_loss"]]))
        self.assertEqual(loss.chart._n(), 3)
        # the Files list: each file, with the folder its tags go under
        rows = []
        row = sec.files_list.get_first_child()
        while row is not None:
            rows.append(row.get_first_child().get_next_sibling().get_last_child().get_label())
            row = row.get_next_sibling()
        self.assertEqual(rows, ["TensorBoard event file · tags shown under %s/ · 9 values" % run
                                for run in ("train", "validation")])
        sec.stop()

    def test_the_smoothing_setting(self):
        pref, fmt = self.training.smoothing_pref, self.training.fmt_weight
        weights = (0.9, 0, -1, 2, "0.3", "x", None, math.nan)  # (the prefs file is the user's to edit)
        self.assertEqual([pref({})] + [pref({"curve_smoothing": w}) for w in weights],
                         [0.6, 0.9, 0.0, 0.0, curves.MAX_SMOOTHING, 0.3, 0.6, 0.6, 0.6])
        self.assertEqual([fmt(w) for w in (0.6, 0.0, 0.95, 0.995, 0.999)], ["0.60", "0.00", "0.95", "0.995", "0.999"])


REAL_EVENT_FILE = "/home/skytl/Documents/claude_factorio/runs/sim_od_s1/tb/events.out.tfevents.1796766804.TARDIS.932675.0"


@unittest.skipUnless(os.path.exists(REAL_EVENT_FILE), "the real event file is not on this machine")
class RealFile(ReaderBase):
    """A 2.3 MB event file written by torch's SummaryWriter during a real training run."""

    def test_read(self):
        t0 = time.perf_counter()
        metrics.note_source(1, "tb", REAL_EVENT_FILE)
        c = curves.Curves(1)
        c.refresh()
        took = time.perf_counter() - t0
        for tag in ("loss/entropy", "loss/approx_kl"):
            s = c.summary(tag)
            self.assertEqual((s.count, s.first_step, s.last_step), (763, 262144, 200015872), tag)
        self.assertAlmostEqual(c.summary("episode/return_mean").last_value, 130.8, places=1)
        self.assertEqual(c.last_step, 200015872)
        self.assertLess(took, 2.0)  # about 0.1 s here; generous for a busy machine

    def test_cli(self):
        from gpuq import client, db

        q = client.Queue(db.DB())
        jid = q.submit(name="sim", cmd="python train.py", source="run", vram_mb=3000, util=60, time_s=3600,
                       exclusive=False)
        q.db.close()
        metrics.note_source(jid, "tb", REAL_EVENT_FILE)

        def run(*args):
            out = io.StringIO()
            with mock.patch.dict(os.environ, COLUMNS="100"), contextlib.redirect_stdout(out):
                rc = cli.main(["metrics", str(jid)] + list(args))
            return rc, out.getvalue().splitlines()

        rc, lines = run()
        self.assertEqual(rc, 0)
        self.assertEqual(lines[0], "job %d sim (waiting) · 1 TensorBoard file · step 200,015,872 · %s"
                         % (jid, lines[0].rsplit(" · ", 1)[1]))
        rows = {r[0]: r[1:] for r in (re.split(r"\s{2,}", line) for line in lines[3:])}
        self.assertEqual(len(rows), 69)
        self.assertEqual(rows["loss/approx_kl"][:2], ["763", "262k–200M"])
        self.assertEqual(rows["episode/return_mean"][:3], ["720", "11.5M–200M", "130.8"])
        rc, lines = run("loss/entropy", "--smooth", "0.6")
        self.assertEqual(rc, 0)
        self.assertEqual(len(lines[-1]), 99)  # the sparkline fills the line
        spark = lines[-1].split()[-1]
        self.assertTrue(set(spark) <= set(cli.SPARKS))
        self.assertEqual(spark[-1], "▁")  # the entropy ends at its lowest


# ------------------------------------------------------------------- gpuq metrics


class MetricsCli(ti.Base):
    """``gpuq metrics JOB [TAG-PATTERN ...]``, run as a program against jobs staged in a
    scratch GPUQ_HOME through the client API."""

    def setUp(self):
        super().setUp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # gpuq reports event files by their real path. (On a Windows runner the temp folder
        # is C:\Users\RUNNER~1\...: realpath() gives its long name.)
        self.tmp = os.path.realpath(self.tmp)
        self.env.update(PYTHONIOENCODING="utf-8", COLUMNS="100")
        env = mock.patch.dict(os.environ, {"GPUQ_HOME": self.home})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("GPUQ_JOB_ID", None)

    def job(self, name="train", state="done"):
        from gpuq import client, db

        q = client.Queue(db.DB(os.path.join(self.home, "queue.db")))
        try:
            jid = q.submit(name=name, cmd="python train.py", source="run", vram_mb=1024, util=50, time_s=60,
                           exclusive=False)
            with q.db.tx() as c:
                c.execute("UPDATE jobs SET state=?, start_ts=?, end_ts=? WHERE id=?", (state, 1000.0, 2000.0, jid))
        finally:
            q.db.close()
        return jid

    def log_lines(self, jid, pid, *recs):
        path = metrics.jsonl_path(jid, pid)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in recs))
        return path

    def stage(self):
        """A job with an event file and a .jsonl file. Its tags, in the app's order (the
        loss/ group, then the others): loss/entropy (3 down to 0.5, steps 1 to 6), loss/kl
        (nan at step 3), Accuracy, bad (inf and nan only), lr (from the .jsonl file)."""
        jid = self.job()
        self.ev = os.path.join(self.tmp, "logs", "events.out.tfevents.1.host.1.0")
        kls = (0.01, 0.02, math.nan, 0.04, 0.05)
        write_events(self.ev, FILE_VERSION,
                     *[event(s, 1000.0 + s, simple("loss/entropy", 3.5 - 0.5 * s), simple("loss/kl", kls[s - 1]))
                       for s in range(1, 6)],
                     event(2, 1002.5, simple("Accuracy", 0.5)), event(4, 1004.5, simple("Accuracy", 0.75)),
                     event(3, 1003.0, simple("bad", math.inf)), event(4, 1004.0, simple("bad", math.nan)))
        metrics.note_source(jid, "tb", self.ev)
        self.log = self.log_lines(jid, 77, {"step": 6, "ts": 1006.0, "values": {"loss/entropy": 0.5, "lr": 0.001}},
                                  {"step": 7, "ts": 1007.0, "values": {"lr": 0.0005}})
        return jid

    def metrics(self, *args):
        return subprocess.run(ti.GPUQ + ["metrics"] + [str(a) for a in args], env=self.env, capture_output=True,
                              encoding="utf-8", timeout=60)

    def json(self, *args, rc=0):
        r = self.metrics(*(args + ("--json",)))
        self.assertEqual(r.returncode, rc, r.stderr)

        def no_constants(name):
            raise AssertionError("%s in the JSON" % name)

        return json.loads(r.stdout, parse_constant=no_constants)

    @staticmethod
    def rows(out):
        """The table under the header line: {tag: [the other columns]}, in order."""
        lines = out.splitlines()
        return [re.split(r"\s{2,}", line) for line in lines[lines.index("") + 1:]]

    def test_adding_logs_gpuq_did_not_see(self):
        # A job that ran from 1000 to 2000: runs/a/tb has its file, runs/b/tb another run's.
        jid = self.job()
        runs = os.path.join(self.tmp, "runs")
        mine = os.path.join(runs, "a", "tb", "events.out.tfevents.1001.host.1.0")
        other = os.path.join(runs, "b", "tb", "events.out.tfevents.5000.host.2.0")
        write_events(mine, FILE_VERSION, event(1, 1001.0, simple("loss", 2.0)), event(2, 1002.0, simple("loss", 1.0)))
        write_events(other, FILE_VERSION, event(1, 5001.0, simple("loss", 9.0)))
        # another run's folder: not added, and why
        r = self.metrics(jid, "--tb", os.path.dirname(other))
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertEqual(r.stdout, "")
        self.assertIn("%s, not added: its event file wasn't created while job %d ran (" % (os.path.dirname(other), jid),
                      r.stderr)
        self.assertFalse(os.path.exists(metrics.sources_path(jid)))
        r = self.metrics(jid, "--tb", os.path.join(self.tmp, "nowhere"))
        self.assertEqual((r.returncode, r.stderr.strip()),
                         (1, "gpuq metrics: no such folder: %s" % os.path.join(self.tmp, "nowhere")))
        # the folder of both: only the job's run counts, labelled by run (not by the "tb" both end in)
        r = self.metrics(jid, "--tb", runs)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stderr, "job %d: added %s: 1 of its 2 event files is from the job's run\n" % (jid, runs))
        self.assertIn("\nloss  ", r.stdout)
        data = self.json(jid, "loss")
        self.assertEqual([s["path"] for s in data["sources"]], [mine])
        self.assertEqual(data["tags"]["loss"]["points"], [[1, 2.0, 1001.0], [2, 1.0, 1002.0]])
        # one event file, added as it is; with its neighbour's folder, both runs have labels
        r = self.metrics(jid, "--tb", other)
        self.assertEqual((r.returncode, r.stderr), (0, "job %d: added %s\n" % (jid, other)))
        self.assertEqual(sorted(self.json(jid)["tags"]), ["a/loss", "b/loss"])
        r = self.metrics(jid, "--tb", os.path.join(self.tmp, "x.txt"))
        self.assertEqual(r.returncode, 1)
        with open(os.path.join(self.tmp, "x.txt"), "w") as f:
            f.write("x")
        r = self.metrics(jid, "--tb", os.path.join(self.tmp, "x.txt"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("not a TensorBoard event file", r.stderr)

    def test_adding_a_folder_to_a_job_that_has_not_started(self):
        jid = self.job(state="waiting")
        from gpuq import db

        d = db.DB(os.path.join(self.home, "queue.db"))
        with d.tx() as c:
            c.execute("UPDATE jobs SET start_ts=NULL, end_ts=NULL WHERE id=?", (jid,))
        d.close()
        logs = os.path.join(self.tmp, "logs")
        os.makedirs(logs)
        r = self.metrics(jid, "--tb", logs)
        self.assertEqual((r.returncode, r.stderr), (0, "job %d: added %s: its event files will count from when the "
                                                       "job starts\n" % (jid, logs)))
        with open(metrics.sources_path(jid)) as f:
            self.assertEqual([json.loads(line)["kind"] for line in f], ["tbdir"])

    def test_the_table_lists_every_tag(self):
        jid = self.stage()
        r = self.metrics(jid)
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        head = r.stdout.splitlines()[0]
        self.assertTrue(head.startswith("job %d train (done) · 1 TensorBoard file · 1 gpuq.metrics file · step 7 · "
                                        "updated " % jid), head)
        self.assertEqual(self.rows(r.stdout), [
            ["TAG", "POINTS", "STEPS", "LAST", "MIN", "MAX"],
            ["loss/entropy", "6", "1–6", "0.5", "0.5", "3"],
            ["loss/kl", "5", "1–5", "0.05", "0.01", "0.05"],
            ["Accuracy", "2", "2–4", "0.75", "0.5", "0.75"],
            ["bad", "2", "3–4", "nan", "-", "-"],
            ["lr", "2", "6–7", "0.0005", "0.0005", "0.001"],
        ])
        lines = r.stdout.splitlines()  # aligned: each column starts at the same place in every row
        for col in ("POINTS", "STEPS", "LAST", "MIN", "MAX"):
            at = lines[2].index(col)
            self.assertTrue(all(line[at - 2:at] == "  " and line[at] != " " for line in lines[3:]), col)

    def test_patterns_glob_or_contain(self):
        jid = self.stage()

        def tags(*patterns):
            r = self.metrics(jid, *patterns)
            self.assertEqual((r.returncode, r.stderr), (0, ""))
            rows = self.rows(r.stdout)
            self.assertEqual(rows[0], ["TAG", "STEPS", "LAST", "MIN", "MAX", "CURVE"])
            return [row[0] for row in rows[1:]]

        self.assertEqual(tags("loss/*"), ["loss/entropy", "loss/kl"])
        self.assertEqual(tags("?r"), ["lr"])  # a glob is over the whole tag
        self.assertEqual(tags("[AB]*"), ["Accuracy"])  # ... upper and lower case apart
        self.assertEqual(tags("ENTROPY"), ["loss/entropy"])  # without * ? [: contains it, in any case
        self.assertEqual(tags("acc", "kl", "loss/k*"), ["loss/kl", "Accuracy"])  # each once, in the app's order
        r = self.metrics(jid, "LOSS/*", "entropy")  # one of them matches nothing
        self.assertEqual(r.returncode, 0)
        self.assertEqual([row[0] for row in self.rows(r.stdout)[1:]], ["loss/entropy"])
        self.assertEqual(r.stderr, "gpuq metrics: no tag matches 'LOSS/*'\n")

    def test_each_tag_gets_a_sparkline(self):
        jid = self.stage()
        r = self.metrics(jid, "loss", "bad")
        lines = r.stdout.splitlines()
        self.assertEqual(lines[3].split()[-1], "█▇▅▄▂▁")  # one character a point: 3 down to 0.5
        self.assertTrue(lines[4].endswith("  ▁▃ ▆█"), lines[4])  # the nan: a space
        self.assertTrue(lines[5].endswith("  -"), lines[5])  # nothing finite: no line
        # Smoothed (the numbers stay the raw ones).
        r = self.metrics(jid, "loss/kl", "--smooth", "0.9")
        head, row = r.stdout.splitlines()[2:]
        self.assertTrue(head.endswith("  CURVE (smoothed 0.9)"), head)
        self.assertEqual(re.split(r"\s{2,}", row)[:5], ["loss/kl", "1–5", "0.05", "0.01", "0.05"])
        kl = [f32(v) for v in (0.01, 0.02, math.nan, 0.04, 0.05)]  # (as stored in the event file)
        self.assertEqual(row.split("  ")[-1], cli.sparkline(curves.smooth(kl, 0.9), 10))

    def test_a_sparkline_fits_the_terminal(self):
        jid = self.job()
        self.log_lines(jid, 1, *[{"step": s, "ts": 1000.0 + s, "values": {"long": math.sin(s / 50)}}
                                 for s in range(1000)])
        for columns, width in (("100", 100), ("60", 60), ("250", 250)):
            self.env["COLUMNS"] = columns
            line = self.metrics(jid, "long").stdout.splitlines()[-1]
            self.assertEqual(len(line), width - 1, line)
        self.env["COLUMNS"] = "30"  # too narrow: 10 characters still
        self.assertEqual(len(self.metrics(jid, "long").stdout.splitlines()[-1].split()[-1]), 10)
        del self.env["COLUMNS"]  # not a terminal (a pipe here): 100 columns
        self.assertEqual(len(self.metrics(jid, "long").stdout.splitlines()[-1]), 99)

    def test_no_match(self):
        jid = self.stage()
        r = self.metrics(jid, "entropie")
        self.assertEqual((r.returncode, r.stdout), (1, ""))
        self.assertEqual(r.stderr, "gpuq metrics: no tag of job %d train (done) matches 'entropie'. "
                                   "Close: loss/entropy\n" % jid)
        r = self.metrics(jid, "zzz*", "qqq")
        self.assertEqual((r.returncode, r.stdout), (1, ""))
        self.assertIn("matches 'zzz*' or 'qqq'. Its tags: loss/entropy, loss/kl, Accuracy, bad, lr\n", r.stderr)
        self.assertEqual(self.json(jid, "zzz*", rc=1)["tags"], {})  # --json: the JSON still

    def test_json_without_patterns(self):
        jid = self.stage()
        got = self.json(jid)
        self.assertEqual(list(got), ["job", "sources", "last_step", "last_update", "tags"])
        self.assertEqual(got["job"], {"id": jid, "name": "train", "state": "done", "start_ts": 1000.0,
                                      "end_ts": 2000.0})
        self.assertEqual(got["sources"], [
            {"kind": "tb", "path": self.ev, "label": "", "exists": True, "points": 14},
            {"kind": "jsonl", "path": self.log, "label": "", "exists": True, "points": 3},
        ])
        self.assertEqual((got["last_step"], got["last_update"]), (7, 1007.0))
        self.assertEqual(list(got["tags"]), ["loss/entropy", "loss/kl", "Accuracy", "bad", "lr"])
        self.assertEqual(got["tags"]["loss/entropy"], {"count": 6, "first_step": 1, "last_step": 6, "last": 0.5,
                                                       "min": 0.5, "max": 3.0})
        self.assertEqual(got["tags"]["bad"], {"count": 2, "first_step": 3, "last_step": 4, "last": None,
                                              "min": None, "max": None})  # inf and nan: null
        kl = got["tags"]["loss/kl"]
        self.assertAlmostEqual(kl["min"], 0.01)  # (float32)
        self.assertNotIn("points", kl)

    def test_json_with_patterns(self):
        jid = self.stage()
        got = self.json(jid, "loss/*", "lr")
        self.assertEqual(list(got), ["job", "sources", "last_step", "last_update", "patterns", "smoothing",
                                     "max_points", "point_fields", "tags"])
        self.assertEqual((got["patterns"], got["smoothing"], got["max_points"], got["point_fields"]),
                         (["loss/*", "lr"], 0.0, 500, ["step", "value", "wall_time"]))
        self.assertEqual(list(got["tags"]), ["loss/entropy", "loss/kl", "lr"])
        self.assertEqual(got["tags"]["lr"], {"count": 2, "first_step": 6, "last_step": 7, "last": 0.0005, "min": 0.0005,
                                             "max": 0.001, "points": [[6, 0.001, 1006.0], [7, 0.0005, 1007.0]]})
        kl = got["tags"]["loss/kl"]["points"]
        self.assertEqual([p[0] for p in kl], [1, 2, 3, 4, 5])
        self.assertEqual(kl[2], [3, None, 1003.0])  # nan: null
        self.assertEqual(got["tags"]["loss/entropy"]["points"][-1], [6, 0.5, 1006.0])
        # One point a line, for people and Claude sessions reading it.
        out = self.metrics(jid, "lr", "--json").stdout
        self.assertIn('\n        [6, 0.001, 1006.0],\n        [7, 0.0005, 1007.0]\n', out)

    def test_json_points_are_downsampled_with_the_first_and_last(self):
        jid = self.job()
        self.log_lines(jid, 1, *[{"step": 10 * s, "ts": 1000.0 + s, "values": {"long": s * 0.5}} for s in range(1000)])
        every = [10 * s for s in range(1000)]

        def steps(*args):
            return [p[0] for p in self.json(jid, "long", *args)["tags"]["long"]["points"]]

        got = steps()  # 500 by default
        self.assertEqual(len(got), 500)
        self.assertEqual((got[0], got[-1]), (0, 9990))
        self.assertEqual(steps("--max-points", "10"), curves.downsample(every, 10))
        self.assertEqual(steps("--max-points", "2"), [0, 9990])
        self.assertEqual(steps("--max-points", "0"), every)  # all
        self.assertEqual(steps("--max-points", "5000"), every)
        r = self.metrics(jid, "long", "--max-points", "-1")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--max-points", r.stderr)

    def test_json_smoothed_values(self):
        jid = self.stage()
        got = self.json(jid, "loss/kl", "--smooth", "0.6")
        self.assertEqual((got["smoothing"], got["point_fields"]), (0.6, ["step", "value", "smoothed", "wall_time"]))
        pts = got["tags"]["loss/kl"]["points"]
        self.assertEqual([len(p) for p in pts], [4] * 5)
        raw = [math.nan if p[1] is None else p[1] for p in pts]
        want = [None if math.isnan(v) else v for v in curves.smooth(raw, 0.6)]
        self.assertEqual([p[2] for p in pts], want)
        self.assertIsNone(pts[2][2])
        # Smoothed over all the points, then downsampled.
        long = self.job()
        vals = [math.sin(s / 9) + (s % 7) * 0.1 for s in range(300)]
        self.log_lines(long, 1, *[{"step": s, "ts": 1000.0 + s, "values": {"long": v}} for s, v in enumerate(vals)])
        pts = self.json(long, "long", "--smooth", "0.9", "--max-points", "7")["tags"]["long"]["points"]
        smoothed = curves.smooth(vals, 0.9)
        self.assertEqual([p[2] for p in pts], [smoothed[p[0]] for p in pts])
        self.assertEqual([p[0] for p in pts], curves.downsample(list(range(300)), 7))
        for bad in ("1", "-0.1", "nan", "x"):
            r = self.metrics(long, "long", "--smooth", bad)
            self.assertEqual(r.returncode, 2, bad)
            self.assertIn("--smooth: a weight from 0 to 0.999", r.stderr)

    def test_a_missing_file_is_flagged(self):
        jid = self.stage()
        gone = os.path.join(self.tmp, "logs", "events.out.tfevents.2.host.1.0")
        metrics.note_source(jid, "tb", gone)
        r = self.metrics(jid)
        self.assertEqual(r.returncode, 0)
        lines = r.stdout.splitlines()
        self.assertIn(" · 2 TensorBoard files (1 not found) · 1 gpuq.metrics file · step 7 · ", lines[0])
        self.assertEqual(lines[1], "  not found: %s" % gone)
        self.assertEqual(len(self.rows(r.stdout)), 6)  # the others' tags are there
        self.assertEqual(self.json(jid)["sources"][1], {"kind": "tb", "path": gone, "label": "", "exists": False,
                                                        "points": 0})

    def test_nothing_recorded_yet(self):
        jid = self.job(state="running")
        gone = os.path.join(self.tmp, "logs", "events.out.tfevents.1.host.1.0")
        metrics.note_source(jid, "tb", gone)
        r = self.metrics(jid)
        self.assertEqual((r.returncode, r.stdout), (0, "job %d train (running) · 1 TensorBoard file (not found) · "
                                                       "nothing recorded yet\n  not found: %s\n" % (jid, gone)))
        r = self.metrics(jid, "loss")
        self.assertEqual((r.returncode, r.stdout), (1, ""))
        self.assertEqual(r.stderr, "gpuq metrics: job %d train (running) has recorded nothing yet\n" % jid)

    def test_a_job_without_curves(self):
        jid = self.job(name="plain")
        for args in ((), ("loss",)):
            r = self.metrics(jid, *args)
            self.assertEqual((r.returncode, r.stderr), (0, ""))
            self.assertTrue(r.stdout.startswith("job %d plain (done) has no training curves.\n" % jid), r.stdout)
            for how in ("SummaryWriter", "found on their own", "gpuq run --tb DIR", "gpuq.metrics.log("):
                self.assertIn(how, r.stdout)
        got = self.json(jid)
        self.assertEqual((got["sources"], got["tags"], got["last_step"]), ([], {}, None))
        self.assertEqual(self.json(jid, "loss")["tags"], {})
        running = self.job(name="early", state="running")  # its files may just not be there yet
        self.assertTrue(self.metrics(running).stdout.startswith(
            "job %d early (running) has no training curves yet.\n" % running))

    def test_an_unknown_job(self):
        self.job()
        for args in ((), ("--json",), ("loss",)):
            r = self.metrics(99, *args)
            self.assertEqual((r.returncode, r.stdout), (2, ""))
            self.assertIn("no job 99", r.stderr)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


class MetricsHelpers(unittest.TestCase):
    """gpuq metrics' helpers: in-process, and without GTK (as on a computer without it)."""

    def test_no_gtk_needed(self):
        code = ("import sys; sys.modules['gi'] = None; from gpuq import cli; "
                "print(cli.fmt_steps(262144, 200015872), cli.sparkline([1.0, 2.0], 9))")
        r = subprocess.run([sys.executable, "-c", code], cwd=ti.ROOT, capture_output=True, encoding="utf-8",
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"), timeout=60)
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "262k–200M ▁█\n", ""))

    def test_steps(self):
        from gpuq.cli import fmt_step, fmt_steps

        for n, s in ((0, "0"), (7, "7"), (1500, "1,500"), (9999, "9,999"), (10000, "10k"), (12345, "12.3k"),
                     (99999, "100k"), (262144, "262k"), (1234567, "1.23M"), (200015872, "200M"),
                     (3 * 10**12, "3T"), (-262144, "−262k")):
            self.assertEqual(fmt_step(n), s, n)
        self.assertEqual(fmt_steps(1, 6), "1–6")
        self.assertEqual(fmt_steps(5, 5), "5")
        self.assertEqual(fmt_steps(262144, 200015872), "262k–200M")
        self.assertEqual(fmt_steps(262144, 262200), "262,144–262,200")  # too close for the short form

    def test_sparkline(self):
        from gpuq.cli import sparkline

        self.assertEqual(sparkline([0, 1, 2, 3, 4, 5, 6, 7], 8), "▁▂▃▄▅▆▇█")
        self.assertEqual(sparkline([0, 1, 2, 3, 4, 5, 6, 7], 20), "▁▂▃▄▅▆▇█")  # never stretched
        self.assertEqual(sparkline([0, 1, 2, 3, 4, 5, 6, 7], 4), "▁▃▆█")  # means of 0,1 / 2,3 / ...
        self.assertEqual(sparkline([0, 1, 2, 3, 4, 5, 6], 3), "▁▄█")  # shares of 2, 2 and 3 values
        self.assertEqual(sparkline([2.0, 2.0, 2.0], 9), "▄▄▄")  # flat: in the middle
        self.assertEqual(sparkline([1.0, math.nan, 3.0, math.inf, 2.0], 9), "▁ █ ▅")  # not finite: a space
        self.assertEqual(sparkline([math.nan, 4.0, math.nan, 6.0], 2), "▁█")  # left out of the means
        self.assertEqual(sparkline([math.nan, -math.inf], 9), "  ")
        self.assertEqual(sparkline([-1e308, 1e308, 1e308, -1e308], 4), "▁██▁")  # no overflow
        self.assertEqual(sparkline([], 9), "")
        self.assertEqual(sparkline([1.0, 2.0], 0), "")

    def test_match_tags(self):
        from gpuq.cli import _match_tags

        tags = ["loss/entropy", "loss/kl", "Accuracy", "lr", "eval[0]/acc"]
        self.assertEqual(_match_tags(tags, ["loss/*"]), (["loss/entropy", "loss/kl"], []))
        self.assertEqual(_match_tags(tags, ["Loss/*", "ACC"]), (["Accuracy", "eval[0]/acc"], ["Loss/*"]))
        self.assertEqual(_match_tags(tags, ["eval[[]0]*"]), (["eval[0]/acc"], []))  # [ itself, in a glob
        self.assertEqual(_match_tags(tags, ["*"]), (tags, []))
        self.assertEqual(_match_tags(tags, ["y", "lr"]), (["loss/entropy", "Accuracy", "lr"], []))

    def test_json_points_one_a_line(self):
        from gpuq.cli import _json_rows

        data = {"points": [[1, 2.5, None, -3e-05], [2, None, True, 0]], "strings": ["a[\n1, 2\n]", "[ 1 ]"],
                "empty": [], "nested": {"x": [1]}}
        text = _json_rows(json.dumps(data, indent=2, ensure_ascii=False))
        self.assertEqual(json.loads(text), data)
        self.assertIn('"points": [\n    [1, 2.5, null, -3e-05],\n    [2, null, true, 0]\n  ],', text)
        self.assertIn('"x": [1]', text)


# ------------------------------------------------------------------- all together
# tests/data/tb: event files written by the real torch SummaryWriter and tensorboard
# (tests/data/make_tb_fixture.py, which says how). What they hold, as the generator writes it:

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tb")
T0 = 1765300000  # the epoch in the files' names, and the wall time of their first record

# tb/torch/ and the folders its SummaryWriter adds: {folder: {tag: [(step, wall_time, value)]}}.
# simple_value and new_style tensors hold float32, double_precision ones float64.
TORCH_TAGS = {
    "": {"loss/old": [(1, T0 + 1, f32(2.5)), (2, T0 + 2, f32(1.25)), (262144, T0 + 262144, f32(0.1))],
         "loss/new": [(1, T0 + 1, f32(0.75)), (2, T0 + 2, f32(0.3))],
         "lr": [(1, T0 + 1, 0.1), (2, T0 + 2, 3e-4)]},
    "acc_train": {"acc": [(1, T0 + 1, f32(0.5)), (2, T0 + 2, f32(0.75))]},  # add_scalars("acc", {"train": ...})
    "acc_val": {"acc": [(1, T0 + 1, f32(0.4)), (2, T0 + 2, f32(0.6))]},
    "hp": {"score": [(2, T0, f32(0.875))]},  # the metric of add_hparams()
}
# The plugins they name: the histogram (old style: no plugin), text and hparams are not scalars.
TORCH_PLUGINS = {
    "": {"loss/new": "scalars", "lr": "scalars", "note/text_summary": "text"},
    "acc_train": {},
    "acc_val": {},
    "hp": {"_hparams_/experiment": "hparams", "_hparams_/session_start_info": "hparams",
           "_hparams_/session_end_info": "hparams"},
}
# tb/keras/train/ and validation/, as Keras writes them: one-element float32 tensors.
KERAS_TAGS = {
    "train": {"epoch_loss": [(0, T0 + 1, f32(0.9)), (1, T0 + 11, f32(0.6)), (2, T0 + 21, f32(0.45))],
              "epoch_accuracy": [(0, T0 + 1, f32(0.5)), (1, T0 + 11, f32(0.7)), (2, T0 + 21, f32(0.8))],
              "epoch_learning_rate": [(0, T0 + 1, f32(0.001)), (1, T0 + 11, f32(0.001)), (2, T0 + 21, f32(0.0005))]},
    "validation": {"epoch_loss": [(0, T0 + 1, f32(1.0)), (1, T0 + 11, f32(0.7)), (2, T0 + 21, f32(0.55))],
                   "epoch_accuracy": [(0, T0 + 1, f32(0.45)), (1, T0 + 11, f32(0.65)), (2, T0 + 21, f32(0.75))],
                   "evaluation_loss_vs_iterations": [(100, T0 + 1, f32(1.0)), (200, T0 + 11, f32(0.7)),
                                                     (300, T0 + 21, f32(0.55))]},
}
KERAS_PLUGINS = {  # the model and the histogram are not scalars; later values name no plugin
    "train": {"keras": "graph_keras_model", "epoch_loss": "scalars", "dense/kernel/histogram": "histograms",
              "epoch_accuracy": "scalars", "epoch_learning_rate": "scalars"},
    "validation": {"epoch_loss": "scalars", "epoch_accuracy": "scalars", "evaluation_loss_vs_iterations": "scalars"},
}


def fixture_file(kind, folder):
    """The event file of fixture folder tb/``kind``/``folder``."""
    name = "events.out.tfevents.%d.fixture.1.0%s" % (T0, ".v2" if kind == "keras" else "")
    return os.path.join(FIXTURE, kind, folder, name) if folder else os.path.join(FIXTURE, kind, name)


def labelled(tags):
    """{folder: {tag: [(step, wall, value)]}} -> {"folder/tag": [(step, value, wall)]}, as Curves.series()."""
    return {(folder + "/" if folder else "") + tag: [(s, v, w) for s, w, v in pts]
            for folder, by_tag in tags.items() for tag, pts in by_tag.items()}


class TbFixture(ReaderBase):
    """The reader on event files that the real torch and tensorboard wrote."""

    def read(self, path):
        """({tag: [(step, wall_time, value)]}, {tag: plugin}) of event file ``path``."""
        plugins = {}
        recs, off = curves.read_tb(path, 0, plugins)
        self.assertEqual(off, os.path.getsize(path))
        tags = {}
        for tag, step, wall, value in recs:
            tags.setdefault(tag, []).append((step, wall, value))
        return tags, plugins

    def test_summary_writer_files(self):
        for folder, want in TORCH_TAGS.items():
            self.assertEqual(self.read(fixture_file("torch", folder)), (want, TORCH_PLUGINS[folder]), folder)

    def test_keras_files(self):
        for run, want in KERAS_TAGS.items():
            self.assertEqual(self.read(fixture_file("keras", run)), (want, KERAS_PLUGINS[run]), run)

    def test_a_job_with_a_summary_writer_s_files(self):
        # As the guard notes them: the files of the SummaryWriter, add_scalars() and add_hparams().
        for folder in TORCH_TAGS:
            metrics.note_source(3, "tb", fixture_file("torch", folder))
        c = curves.Curves(3)
        self.assertTrue(c.refresh())
        want = labelled(TORCH_TAGS)
        self.assertEqual(c.tags(), sorted(want))
        self.assertEqual({tag: list(c.series(tag)) for tag in c.tags()}, want)
        self.assertEqual(c.sources(), tuple(
            curves.SourceState("tb", os.path.realpath(fixture_file("torch", f)), f, True, n)
            for f, n in (("", 7), ("acc_train", 2), ("acc_val", 2), ("hp", 1))))
        self.assertEqual(c.summary("loss/old"), curves.Summary(3, 1, 262144, f32(0.1), f32(0.1), 2.5))
        self.assertEqual((c.last_step, c.last_wall), (262144, T0 + 262144))
        self.assertFalse(c.refresh())

    def test_a_job_with_a_keras_tb_folder(self):
        metrics.note_source(4, "tbdir", os.path.join(FIXTURE, "keras"))
        c = curves.Curves(4, T0 + 30.0)  # the files were made within the minute before it started
        self.assertTrue(c.refresh())
        want = labelled(KERAS_TAGS)
        self.assertEqual(c.tags(), sorted(want))
        self.assertEqual({tag: list(c.series(tag)) for tag in c.tags()}, want)
        self.assertEqual(c.sources(), tuple(
            curves.SourceState("tb", os.path.realpath(fixture_file("keras", run)), run, True, 9)
            for run in ("train", "validation")))
        self.assertEqual(c.summary("validation/epoch_loss"), curves.Summary(3, 0, 2, f32(0.55), f32(0.55), 1.0))
        # Another job's files: made long before it started, or after it ended.
        self.assertEqual(curves.job_sources(4, T0 + 61), [])
        self.assertEqual(curves.job_sources(4, T0 - 600, T0 - 1), [])


# A tensorboard EventFileWriter that writes real records (the encoder above), with an
# add_scalar() that does what SummaryWriter's does.
FAKE_TB_VALID = "import itertools, os, socket, struct, time\n\n\n" + "\n\n".join(
    inspect.getsource(f) for f in (_crc32c_table, crc32c, masked_crc, tfrecord, pb_varint, pb_key, pb_int, pb_bytes,
                                   pb_double, pb_float, event, simple)
) + textwrap.dedent(
    """

    CRC32C_TABLE = _crc32c_table()
    FILE_VERSION = pb_double(1, 1.0) + pb_bytes(3, "brain.Event:2")
    _uid = itertools.count()


    class EventFileWriter:
        def __init__(self, logdir, max_queue_size=10, flush_secs=120, filename_suffix=""):
            self._logdir = logdir
            os.makedirs(logdir, exist_ok=True)
            self._file_name = os.path.join(logdir, "events.out.tfevents.%010d.%s.%s.%s" % (
                time.time(), socket.gethostname(), os.getpid(), next(_uid))) + filename_suffix
            self._f = open(self._file_name, "wb")
            self._f.write(tfrecord(FILE_VERSION))
            self._f.flush()

        def add_scalar(self, tag, value, step, wall):
            self._f.write(tfrecord(event(step, wall, simple(tag, value))))
            self._f.flush()

        def close(self):
            self._f.close()
    """
)


class EndToEnd(CurvesBase):
    """A job's curves from its program to `gpuq metrics`: the guard notes the files its
    writers open, ``log()`` writes its own, ``--tb`` names a folder, and gpuq reads them all.
    Real `gpuq run` jobs (and one the guard queues) in a scratch queue."""

    def setUp(self):
        super().setUp()
        self.use_fake("valid", "tensorboard.summary.writer.event_file_writer", FAKE_TB_VALID)

    def run_job(self, name, *args):
        r = self.gpuq("run", "--name", name, "--vram", "1G", "--util", "10", "--time", "1m", *args, cwd=self.work)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r, self.jobs()[-1]

    def test_a_writer_and_log_in_a_gpuq_run_job(self):
        prog = self.program(
            """
            import os
            from tensorboard.summary.writer.event_file_writer import EventFileWriter
            from gpuq import metrics
            w = EventFileWriter("logs/run")
            for step in (1, 2, 3):
                w.add_scalar("loss/entropy", 2.0 - 0.5 * step, step, 1000.0 + step)
                metrics.log(step, {"loss/kl": step / 100}, lr=0.001 * step)
            w.close()
            print(os.getpid())
            """
        )
        t0 = time.time()
        r, job = self.run_job("e2e", "--", sys.executable, prog)
        t1 = time.time()
        pid = int(r.stdout)
        (line,) = self.sources(job["id"])
        self.assertEqual((line["kind"], line["pid"]), ("tb", pid))

        got = self.metrics_json(job["id"], "*", "--max-points", "0")
        self.assertEqual(got["job"], {k: job[k] for k in ("id", "name", "state", "start_ts", "end_ts")})
        self.assertEqual((got["job"]["state"], got["last_step"]), ("done", 3))
        jsonl = os.path.join(self.home, "metrics", "%d.%d.jsonl" % (job["id"], pid))
        self.assertEqual([(s["kind"], os.path.realpath(s["path"]), s["label"], s["exists"], s["points"])
                          for s in got["sources"]],
                         [("tb", os.path.realpath(line["path"]), "", True, 3),
                          ("jsonl", os.path.realpath(jsonl), "", True, 6)])
        pts = self.points(got)
        self.assertEqual(list(pts), ["loss/entropy", "loss/kl", "lr"])  # the app's order: loss/, then the others
        self.assertEqual(pts["loss/entropy"], [[1, 1.5, 1001.0], [2, 1.0, 1002.0], [3, 0.5, 1003.0]])
        for tag, value in (("loss/kl", lambda s: s / 100), ("lr", lambda s: 0.001 * s)):
            self.assertEqual([p[:2] for p in pts[tag]], [[s, value(s)] for s in (1, 2, 3)], tag)
            self.assertTrue(all(t0 - 1 <= p[2] <= t1 + 1 for p in pts[tag]), pts[tag])  # when log() was called
        self.assertEqual(got["tags"]["loss/entropy"], {"count": 3, "first_step": 1, "last_step": 3, "last": 0.5,
                                                       "min": 0.5, "max": 1.5, "points": pts["loss/entropy"]})
        # The table, as people see it.
        r = self.gpuq("metrics", str(job["id"]))
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        self.assertTrue(r.stdout.startswith("job %d e2e (done) · 1 TensorBoard file · 1 gpuq.metrics file · step 3 · "
                                            "updated " % job["id"]), r.stdout)
        self.assertEqual(MetricsCli.rows(r.stdout), [
            ["TAG", "POINTS", "STEPS", "LAST", "MIN", "MAX"],
            ["loss/entropy", "3", "1–3", "0.5", "0.5", "1.5"],
            ["loss/kl", "3", "1–3", "0.03", "0.01", "0.03"],
            ["lr", "3", "1–3", "0.003", "0.001", "0.003"],
        ])

    def test_keras_logs_in_a_tb_folder(self):
        prog = self.program(
            """
            import glob, os, shutil, sys, time
            src, dst = sys.argv[1:]
            for run in ("train", "validation"):  # as Keras writes them: a folder each, the epoch of now in the name
                (f,) = glob.glob(os.path.join(src, run, "events.out.tfevents.*"))
                os.makedirs(os.path.join(dst, run))
                name = "events.out.tfevents.%d.host.%d.0.v2" % (time.time(), os.getpid())
                shutil.copyfile(f, os.path.join(dst, run, name))
            """
        )
        _r, job = self.run_job("keras", "--tb", "tb", "--", sys.executable, prog, os.path.join(FIXTURE, "keras"), "tb")
        tb = os.path.realpath(os.path.join(self.work, "tb"))
        self.assertEqual([(s["kind"], os.path.realpath(s["path"])) for s in self.sources(job["id"])], [("tbdir", tb)])

        got = self.metrics_json(job["id"], "*", "--max-points", "0")
        self.assertEqual([(s["kind"], os.path.dirname(s["path"]), s["label"], s["points"]) for s in got["sources"]],
                         [("tb", os.path.join(tb, run), run, 9) for run in ("train", "validation")])
        want = {tag: [list(p) for p in pts] for tag, pts in labelled(KERAS_TAGS).items()}
        self.assertEqual(list(self.points(got)), sorted(want))  # a group for each folder
        self.assertEqual(self.points(got), want)
        r = self.gpuq("metrics", str(job["id"]), "epoch_loss")
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        self.assertEqual([row[:5] for row in MetricsCli.rows(r.stdout)], [
            ["TAG", "STEPS", "LAST", "MIN", "MAX"],
            ["train/epoch_loss", "0–2", "0.45", "0.45", "0.9"],
            ["validation/epoch_loss", "0–2", "0.55", "0.55", "1"],
        ])

    def test_a_writer_and_log_before_the_guard_queues_the_program(self):
        code = """
            import json, os
            from tensorboard.summary.writer.event_file_writer import EventFileWriter
            from gpuq import metrics
            w = EventFileWriter("logs")
            w.add_scalar("x", 1.0, 1, 1001.0)
            metrics.log(1, y=1.0)  # not in a job yet: dropped
            import torch
            torch.cuda._lazy_init()  # the guard queues this program as a new job here
            w.add_scalar("x", 2.0, 2, 1002.0)
            metrics.log(2, y=2.0)
            w.close()
            print(json.dumps({"job": os.environ.get("GPUQ_JOB_ID"), "pid": os.getpid(),
                              "file": os.path.abspath(w._file_name)}))
        """
        r = self.py(code)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        (job,) = self.jobs()
        self.assertEqual((job["source"], str(job["id"]), job["state"]), ("guard", out["job"], "done"))
        self.assertEqual([(s["path"], s["pid"]) for s in self.sources(job["id"])], [(out["file"], out["pid"])])
        got = self.metrics_json(job["id"], "*", "--max-points", "0")
        self.assertEqual([(s["kind"], s["points"]) for s in got["sources"]], [("tb", 2), ("jsonl", 1)])
        pts = self.points(got)
        self.assertEqual(pts["x"], [[1, 1.0, 1001.0], [2, 2.0, 1002.0]])  # the file's, from before the job too
        self.assertEqual([p[:2] for p in pts["y"]], [[2, 2.0]])


def _torch_python():
    """A Python that has torch and tensorboard: this one, else $GPUQ_TEST_TORCH_PYTHON."""
    if importlib.util.find_spec("torch") is not None and importlib.util.find_spec("tensorboard") is not None:
        return sys.executable
    path = os.environ.get("GPUQ_TEST_TORCH_PYTHON")
    return path if path and os.path.isfile(path) else None


TORCH_PYTHON = _torch_python()


@unittest.skipUnless(TORCH_PYTHON, "no torch and tensorboard (GPUQ_TEST_TORCH_PYTHON can name a Python that has them)")
class RealTorch(CurvesBase):
    """A `gpuq run` job that logs with the real ``torch.utils.tensorboard.SummaryWriter``, its
    curves read back with `gpuq metrics`. It needs torch and tensorboard: in the Python that
    runs the tests, or in the one the environment variable GPUQ_TEST_TORCH_PYTHON names::

        GPUQ_TEST_TORCH_PYTHON=~/venv/bin/python python3 -m unittest tests.test_curves.RealTorch

    Skipped without them (in CI). CPU only: the program runs with CUDA hidden."""

    def test_summary_writer(self):
        self.env.update(PYTHONPATH=ti.PYHOOK, CUDA_VISIBLE_DEVICES="")  # the guard, the real torch and tensorboard
        prog = self.program(
            """
            import torch
            from torch.utils.tensorboard import SummaryWriter
            w = SummaryWriter("runs/real")
            for step, (old, new, lr) in enumerate([(2.5, 0.75, 0.1), (1.25, 0.3, 3e-4)], 1):
                wall = 1000.0 + step
                w.add_scalar("loss/old", old, step, walltime=wall)
                w.add_scalar("loss/new", new, step, walltime=wall, new_style=True)
                w.add_scalar("lr", lr, step, walltime=wall, new_style=True, double_precision=True)
                w.add_scalars("acc", {"train": 0.5 * step, "val": 0.4 * step}, step, walltime=wall)
            w.add_histogram("weights", torch.arange(4.0), 2)
            w.add_text("note", "hello", 2)
            w.close()
            """
        )
        r = self.gpuq("run", "--name", "torch", "--vram", "1G", "--util", "10", "--time", "5m", "--",
                      TORCH_PYTHON, prog, cwd=self.work)
        self.assertEqual(r.returncode, 0, r.stderr)
        jid = self.jobs()[0]["id"]
        runs = os.path.realpath(os.path.join(self.work, "runs", "real"))
        folders = [runs, os.path.join(runs, "acc_train"), os.path.join(runs, "acc_val")]
        self.assertEqual([os.path.dirname(os.path.realpath(s["path"])) for s in self.sources(jid)], folders)
        got = self.metrics_json(jid, "*", "--max-points", "0")
        self.assertEqual([(s["label"], s["points"]) for s in got["sources"]],
                         [("", 6), ("acc_train", 2), ("acc_val", 2)])
        self.assertEqual(self.points(got), {
            "acc_train/acc": [[1, 0.5, 1001.0], [2, 1.0, 1002.0]],
            "acc_val/acc": [[1, f32(0.4), 1001.0], [2, f32(0.8), 1002.0]],
            "loss/new": [[1, 0.75, 1001.0], [2, f32(0.3), 1002.0]],
            "loss/old": [[1, 2.5, 1001.0], [2, 1.25, 1002.0]],
            "lr": [[1, 0.1, 1001.0], [2, 3e-4, 1002.0]],  # double_precision: as it was
        })
        self.assertEqual(list(got["tags"]), ["acc_train/acc", "acc_val/acc", "loss/new", "loss/old", "lr"])


if __name__ == "__main__":
    unittest.main()


class NewJobStartsClean(CurvesBase):
    """Job ids are never reused within one queue.db; a queue whose queue.db was deleted starts
    them over, and its old metrics files must not join the new jobs."""

    def test_a_new_job_does_not_inherit_old_files_of_its_id(self):
        from gpuq import client, db

        folder = os.path.join(self.home, "metrics")
        os.makedirs(folder)
        stale = ["1.sources", "1.4242.jsonl"]
        kept = ["10.sources", "11.4242.jsonl", "1.notes", "1.x.jsonl"]
        for name in stale + kept:
            with open(os.path.join(folder, name), "w") as f:
                f.write('{"kind": "tb", "path": "/old/events.out.tfevents.1.h.1.0"}\n')
        with mock.patch.dict(os.environ, {"GPUQ_HOME": self.home}):
            q = client.Queue(db.DB(os.path.join(self.home, "queue.db")))
            try:
                jid = q.submit(name="new", cmd="python train.py", source="run", vram_mb=1024, util=50,
                               time_s=60, exclusive=False)
            finally:
                q.db.close()
        self.assertEqual(jid, 1)
        self.assertEqual(sorted(os.listdir(folder)), sorted(kept))

    def test_forget_without_a_metrics_folder(self):
        with mock.patch.dict(os.environ, {"GPUQ_HOME": os.path.join(self.tmp, "nowhere")}):
            metrics.forget(5)  # nothing to delete, nothing raised
