"""Training curves: finding each job's files (gpuq/metrics.py, the guard's TensorBoard
writer hook, ``gpuq run --tb``).

Fake ``tensorboard`` / ``tensorboardX`` packages stand in for the real ones; the
programs run as real processes with the guard installed, against a scratch GPUQ_HOME.
"""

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
