"""Training curves: finding each job's files (gpuq/metrics.py, the guard's TensorBoard
writer hook, ``gpuq run --tb``) and ``gpuq.metrics.log()``.

Fake ``tensorboard`` / ``tensorboardX`` packages stand in for the real ones; the
programs run as real processes with the guard installed, against a scratch GPUQ_HOME.
"""

import glob
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_integration as ti  # noqa: E402  (scratch GPUQ_HOME, fake GPU and torch)

from gpuq import guard, metrics  # noqa: E402  (test_integration puts the checkout on sys.path)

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

    def use_fake(self, name, module, source):
        """Put a fake package first on the programs' path (after pyhook)."""
        root = os.path.join(self.tmp, "fake-" + name)
        write_package(root, module, source)
        parts = self.env["PYTHONPATH"].split(os.pathsep)
        self.env["PYTHONPATH"] = os.pathsep.join([parts[0], root] + parts[1:])

    def py(self, code, **env):
        return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=dict(self.env, **env),
                              cwd=self.work, capture_output=True, text=True, timeout=60)

    def gpuq(self, *args, **kw):
        return subprocess.run(ti.GPUQ + list(args), env=self.env, capture_output=True, text=True, timeout=60, **kw)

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

    @unittest.skipIf(WINDOWS, "POSIX signals")
    def test_the_folder_survives_a_parked_and_restarted_job(self):
        self.env["XDG_CONFIG_HOME"] = os.path.join(self.tmp, "xdg-config")
        self.addCleanup(self._cancel_leftovers)
        self.gpuq("pause")
        p = subprocess.Popen(ti.GPUQ + ["run", "--vram", "1G", "--util", "10", "--tb", "tb", "--",
                                        sys.executable, "-c", OPEN_WRITER], env=self.env, cwd=self.work,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: p.poll() is None and p.kill())
        spec = os.path.join(self.home, "jobs", "1.json")
        deadline = time.time() + 30
        while not os.path.exists(spec) and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual(self.jobs()[0]["state"], "waiting")
        tbdir = os.path.realpath(os.path.join(self.work, "tb"))
        self.assertEqual([(s["kind"], os.path.realpath(s["path"])) for s in self.sources(1)], [("tbdir", tbdir)])
        p.send_signal(signal.SIGTERM)  # parks the waiting job
        _out, err = p.communicate(timeout=30)
        self.assertIn("parked", err)
        self.gpuq("resume")
        deadline = time.time() + 60
        while self.jobs()[0]["state"] != "done" and time.time() < deadline:
            time.sleep(0.1)
        self.assertEqual(self.jobs()[0]["state"], "done")
        lines = self.sources(1)
        self.assertEqual([s["kind"] for s in lines], ["tbdir", "tb"])  # the restarted run's writer too
        self.assertEqual(os.path.realpath(lines[0]["path"]), tbdir)
        self.assertEqual(os.path.dirname(os.path.realpath(lines[1]["path"])), os.path.realpath(os.path.join(self.work, "logs")))

    def _cancel_leftovers(self):
        for j in self.jobs():
            if j["state"] in ("waiting", "running"):
                self.gpuq("cancel", str(j["id"]))


if __name__ == "__main__":
    unittest.main()
