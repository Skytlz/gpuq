"""End-to-end tests with real processes, a fake GPU and a fake ``torch``.

They exercise the CLI wrapper, the CUDA-init guard (via pyhook/sitecustomize),
reaping of dead owners and cancellation - without needing a GPU.
"""

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPUQ = [sys.executable, os.path.join(ROOT, "bin", "gpuq")]
PYHOOK = os.path.join(ROOT, "pyhook")
WINDOWS = os.name == "nt"
sys.path.insert(0, ROOT)
from gpuq.db import SCHEMA_VERSION  # noqa: E402

# Windows: Ctrl+Break needs a console shared with its target. A helper in its own hidden
# console starts the command in a new process group, breaks it after WAIT seconds and
# reports. (`gpuq run` from the app gets a hidden console the same way.)
BREAK_HELPER = textwrap.dedent(
    """
    import json, os, signal, subprocess, sys, time
    p = subprocess.Popen(sys.argv[1:], creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(float(os.environ["BREAK_AFTER"]))
    os.kill(p.pid, signal.CTRL_BREAK_EVENT)
    out, err = p.communicate(timeout=60)
    print(json.dumps({"rc": p.returncode, "out": out, "err": err}))
    """
)


def process_alive(pid):
    if WINDOWS:
        from gpuq import procs

        return procs.is_alive(pid)
    return os.path.exists("/proc/%d" % pid) and open("/proc/%d/stat" % pid).read().split()[2] != "Z"


FAKE_TORCH_INIT = "from . import cuda\n"
FAKE_TORCH_CUDA = textwrap.dedent(
    """
    _initialized = False
    def is_initialized():
        return _initialized
    def _lazy_init():
        global _initialized
        _initialized = True
    def max_memory_reserved(device=None):
        return 123 * 2**20
    def max_memory_allocated(device=None):
        return 100 * 2**20
    """
)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="gpuq-test-")
        self.home = os.path.join(self.tmp, "home")
        os.makedirs(self.home)
        with open(os.path.join(self.home, "config.json"), "w") as f:
            # hold_sleep off: no real logind locks while testing (KeepAwake turns it on, with a stand-in)
            json.dump({"poll_interval_s": 0.1, "headroom_mb": 512, "hold_sleep": False}, f)
        fake = os.path.join(self.tmp, "site")
        os.makedirs(os.path.join(fake, "torch", "cuda"))
        with open(os.path.join(fake, "torch", "__init__.py"), "w") as f:
            f.write(FAKE_TORCH_INIT)
        with open(os.path.join(fake, "torch", "cuda", "__init__.py"), "w") as f:
            f.write(FAKE_TORCH_CUDA)
        self.env = dict(os.environ)
        self.env.update(
            GPUQ_HOME=self.home,
            GPUQ_FAKE_GPU=json.dumps({"total_mb": 12288, "used_mb": 1536}),
            # The computer as idle (CPU jobs' own processes are still measured for real).
            GPUQ_FAKE_HOST=json.dumps({"ncpu": 16, "busy": 0, "mem_total_mb": 65536, "mem_avail_mb": 61440}),
            PYTHONPATH=os.pathsep.join([PYHOOK, fake]),
        )
        for k in ("GPUQ_DISABLE", "GPUQ_JOB_ID", "GPUQ_VRAM", "GPUQ_UTIL", "GPUQ_TIME", "CUDA_VISIBLE_DEVICES"):
            self.env.pop(k, None)

    def spawn(self, args, **kw):
        return subprocess.Popen(args, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)

    def jobs(self):
        conn = sqlite3.connect(os.path.join(self.home, "queue.db"))
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute("SELECT * FROM jobs ORDER BY id")]
        except sqlite3.OperationalError:  # created but not initialized yet
            return []
        finally:
            conn.close()

    def wait_all(self, procs, timeout=60):
        out = []
        for p in procs:
            o, e = p.communicate(timeout=timeout)
            out.append((p.returncode, o, e))
        return out

    @staticmethod
    def overlap(a, b):
        return a["start_ts"] < b["end_ts"] and b["start_ts"] < a["end_ts"]


class RunWrapper(Base):
    def test_high_util_jobs_are_serialized(self):
        ps = []
        for _ in range(3):
            ps.append(self.spawn(GPUQ + ["run", "--vram", "2G", "--util", "60", "--time", "10s", "--",
                                         sys.executable, "-c", "import time; time.sleep(0.8)"]))
            time.sleep(0.15)
        res = self.wait_all(ps)
        self.assertTrue(all(rc == 0 for rc, _, _ in res), res)
        js = self.jobs()
        self.assertEqual([j["state"] for j in js], ["done"] * 3)
        for i in range(3):
            for k in range(i + 1, 3):
                self.assertFalse(self.overlap(js[i], js[k]), "60%% jobs %d and %d overlapped" % (i, k))
        self.assertLessEqual(js[0]["start_ts"], js[1]["start_ts"])  # FIFO
        self.assertLessEqual(js[1]["start_ts"], js[2]["start_ts"])

    def test_light_jobs_share_the_gpu(self):
        ps = [self.spawn(GPUQ + ["run", "--vram", "2G", "--util", "40", "--time", "10s", "--",
                                 sys.executable, "-c", "import time; time.sleep(1.5)"]) for _ in range(2)]
        self.wait_all(ps)
        a, b = self.jobs()
        self.assertTrue(self.overlap(a, b), "two 40% jobs should run concurrently")

    def test_vram_budget(self):
        # usable = 12288 - 1536 - 512 = 10240; two 6G jobs cannot co-run even at low util
        ps = [self.spawn(GPUQ + ["run", "--vram", "6G", "--util", "10", "--", sys.executable, "-c",
                                 "import time; time.sleep(0.8)"]) for _ in range(2)]
        self.wait_all(ps)
        a, b = self.jobs()
        self.assertFalse(self.overlap(a, b))

    def test_exit_code_propagates(self):
        p = self.spawn(GPUQ + ["run", "--vram", "1G", "--util", "10", "--", sys.executable, "-c", "raise SystemExit(7)"])
        rc, _, _ = self.wait_all([p])[0]
        self.assertEqual(rc, 7)
        self.assertEqual(self.jobs()[0]["state"], "failed")

    def test_cancelled_running_job_is_recorded_as_cancelled(self):
        # Not as "failed": it stopped because it was asked to (SIGTERM / Ctrl+Break).
        kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {}
        p = self.spawn(GPUQ + ["run", "--vram", "1G", "--util", "10", "--", sys.executable, "-c",
                               "import time; time.sleep(60)"], **kw)
        js = []
        for _ in range(100):
            js = self.jobs()
            if js and js[0]["child_pid"]:
                break
            time.sleep(0.1)
        time.sleep(0.5)
        subprocess.run(GPUQ + ["cancel", str(js[0]["id"])], env=self.env, capture_output=True, check=True)
        rc, _, err = self.wait_all([p], timeout=60)[0]
        self.assertNotEqual(rc, 0)
        self.assertEqual(self.jobs()[0]["state"], "cancelled", err)

    def test_cancel_waiting_job(self):
        first = self.spawn(GPUQ + ["run", "--exclusive", "--", sys.executable, "-c", "import time; time.sleep(3)"])
        time.sleep(0.6)
        second = self.spawn(GPUQ + ["run", "--exclusive", "--", sys.executable, "-c", "print('should not run')"])
        time.sleep(0.6)
        waiting = [j for j in self.jobs() if j["state"] == "waiting"]
        self.assertEqual(len(waiting), 1)
        subprocess.run(GPUQ + ["cancel", str(waiting[0]["id"])], env=self.env, check=True, capture_output=True)
        rc, out, _ = self.wait_all([second])[0]
        self.assertEqual(rc, 3)
        self.assertNotIn("should not run", out)
        first.kill()
        first.communicate()

    def test_killed_wrapper_is_reaped_and_child_dies(self):
        p = self.spawn(GPUQ + ["run", "--vram", "1G", "--util", "10", "--", sys.executable, "-c", "import time; time.sleep(60)"])
        for _ in range(50):
            js = self.jobs() if os.path.exists(os.path.join(self.home, "queue.db")) else []
            if js and js[0]["child_pid"]:
                break
            time.sleep(0.1)
        child = js[0]["child_pid"]
        p.kill()  # SIGKILL / TerminateProcess
        p.communicate()
        time.sleep(0.5)
        self.assertFalse(process_alive(child), "child should die with its wrapper (PR_SET_PDEATHSIG / Job Object)")
        subprocess.run(GPUQ + ["status"], env=self.env, check=True, capture_output=True)  # runs a reaping pass
        self.assertEqual(self.jobs()[0]["state"], "lost")


class KeepAwake(Base):
    """A running job keeps the computer from going to sleep (gpuq/awake.py)."""

    def setUp(self):
        super().setUp()
        with open(os.path.join(self.home, "config.json"), "w") as f:
            json.dump({"poll_interval_s": 0.1, "headroom_mb": 512, "hold_sleep": True}, f)
        self.calls = os.path.join(self.tmp, "inhibit.log")

    def fake_inhibit(self, refuse=False):
        """systemd-inhibit on PATH that records its pid and arguments, then holds the lock the
        way the real one does (until its stdin closes); or refuses, as without logind."""
        bindir = os.path.join(self.tmp, "bin")
        os.makedirs(bindir, exist_ok=True)
        path = os.path.join(bindir, "systemd-inhibit")
        with open(path, "w") as f:
            if refuse:
                f.write('#!/bin/sh\necho "Failed to inhibit: Access denied" >&2\nexit 1\n')
            else:
                f.write('#!/bin/sh\necho "$$ $*" >> "%s"\nexec cat\n' % self.calls)
        os.chmod(path, 0o755)
        self.env["PATH"] = bindir + os.pathsep + self.env["PATH"]

    # The job checks that the lock is held while it runs.
    CHECK = ("import os; pid, args = open(%r).read().split(' ', 1); os.kill(int(pid), 0); "
             "print('held: ' + args.strip())")

    def lock_pid(self):
        with open(self.calls) as f:
            return int(f.read().split()[0])

    def assert_released(self, pid):
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
            except OSError:
                return
            time.sleep(0.05)
        self.fail("the sleep lock outlived its job")

    @unittest.skipIf(WINDOWS, "systemd-inhibit")
    def test_a_running_job_holds_off_sleep_until_it_ends(self):
        self.fake_inhibit()
        r = subprocess.run(GPUQ + ["run", "--name", "awake", "--vram", "1G", "--util", "10", "--time", "10s", "--",
                                   sys.executable, "-c", self.CHECK % self.calls],
                           env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--what=sleep", r.stdout)
        self.assertIn("--mode=block", r.stdout)
        self.assertIn("--why=awake (job 1) is running", r.stdout)
        self.assert_released(self.lock_pid())

    @unittest.skipIf(WINDOWS, "systemd-inhibit")
    def test_a_guarded_program_holds_off_sleep_until_it_exits(self):
        self.fake_inhibit()
        code = "import torch; torch.cuda._lazy_init(); " + self.CHECK % self.calls
        r = subprocess.run([sys.executable, "-c", code], env=self.env, capture_output=True, text=True, timeout=60)
        self.assertIn("held: --what=sleep", r.stdout, r.stderr)
        self.assert_released(self.lock_pid())

    @unittest.skipIf(WINDOWS, "systemd-inhibit")
    def test_a_job_runs_anyway_when_sleep_cant_be_held(self):
        self.fake_inhibit(refuse=True)
        r = subprocess.run(GPUQ + ["run", "--name", "x", "--vram", "1G", "--util", "10", "--time", "10s", "--",
                                   sys.executable, "-c", "print('ran')"], env=self.env, capture_output=True, text=True,
                           timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ran", r.stdout)
        self.assertIn("can't keep the computer awake while job 1 runs: Failed to inhibit: Access denied", r.stderr)

    @unittest.skipIf(WINDOWS, "systemd-inhibit")
    def test_switched_off_it_holds_nothing(self):
        self.fake_inhibit()
        subprocess.run(GPUQ + ["config", "hold_sleep=false"], env=self.env, capture_output=True, timeout=60)
        r = subprocess.run(GPUQ + ["run", "--name", "x", "--vram", "1G", "--util", "10", "--time", "10s", "--",
                                   sys.executable, "-c", "print('ran')"], env=self.env, capture_output=True, text=True,
                           timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(self.calls))

    @unittest.skipUnless(WINDOWS, "SetThreadExecutionState")
    def test_windows_keeps_itself_awake_and_lets_go(self):
        from gpuq import awake

        h, why_not = awake.hold("test", {"hold_sleep": True})
        self.assertIsNone(why_not)
        h.release()
        r = subprocess.run(GPUQ + ["run", "--name", "x", "--vram", "1G", "--util", "10", "--time", "10s", "--",
                                   sys.executable, "-c", "print('ran')"], env=self.env, capture_output=True, text=True,
                           timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("can't keep the computer awake", r.stderr)


class Guard(Base):
    SCRIPT = "import torch, time; torch.cuda._lazy_init(); time.sleep(%s); print('cuda-ok')"

    def test_cpu_only_torch_is_not_queued(self):
        r = subprocess.run([sys.executable, "-c", "import torch; print('cpu-ok')"], env=self.env, capture_output=True, text=True)
        self.assertIn("cpu-ok", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(self.home, "queue.db")) and self.jobs())

    def test_unsubmitted_cuda_processes_are_queued_exclusively(self):
        ps = [self.spawn([sys.executable, "-c", self.SCRIPT % 0.8]) for _ in range(2)]
        res = self.wait_all(ps)
        self.assertTrue(all("cuda-ok" in o for _, o, _ in res), res)
        self.assertIn("treated as EXCLUSIVE", res[0][2] + res[1][2])
        a, b = self.jobs()
        self.assertEqual((a["source"], b["source"]), ("guard", "guard"))
        self.assertTrue(a["exclusive"] and b["exclusive"])
        self.assertEqual((a["state"], b["state"]), ("done", "done"))
        self.assertFalse(self.overlap(a, b))
        self.assertEqual(a["torch_peak_mb"], 123)  # torch stats recorded at exit

    def test_env_estimates_allow_sharing(self):
        self.env.update(GPUQ_VRAM="1G", GPUQ_UTIL="30", GPUQ_TIME="30s")
        ps = [self.spawn([sys.executable, "-c", self.SCRIPT % 1.5]) for _ in range(2)]
        self.wait_all(ps)
        a, b = self.jobs()
        self.assertFalse(a["exclusive"])
        self.assertEqual(a["vram_mb"], 1024)
        self.assertTrue(self.overlap(a, b))

    def test_process_inside_gpuq_run_reuses_the_slot(self):
        p = self.spawn(GPUQ + ["run", "--vram", "1G", "--util", "20", "--", sys.executable, "-c", self.SCRIPT % 0.2])
        rc, out, err = self.wait_all([p])[0]
        self.assertEqual(rc, 0, err)
        self.assertIn("cuda-ok", out)
        self.assertEqual(len(self.jobs()), 1, "the guarded child must not create a second job")

    def test_disable_escape_hatch(self):
        self.env["GPUQ_DISABLE"] = "1"
        r = subprocess.run([sys.executable, "-c", self.SCRIPT % 0], env=self.env, capture_output=True, text=True)
        self.assertIn("cuda-ok", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(self.home, "queue.db")) and self.jobs())

    def test_waiting_guard_process_can_be_interrupted(self):
        holder = self.spawn(GPUQ + ["run", "--exclusive", "--", sys.executable, "-c", "import time; time.sleep(5)"])
        time.sleep(0.6)
        if WINDOWS:  # Ctrl+Break while waiting
            r = subprocess.run([sys.executable, "-c", BREAK_HELPER, sys.executable, "-c", self.SCRIPT % 0],
                               env=dict(self.env, BREAK_AFTER="1.5"), capture_output=True, text=True, timeout=90,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            res = json.loads(r.stdout.strip().splitlines()[-1])
            rc, out = res["rc"], res["out"]
        else:
            p = self.spawn([sys.executable, "-c", self.SCRIPT % 0])
            time.sleep(1.0)
            p.send_signal(signal.SIGINT)
            rc, out, _ = self.wait_all([p])[0]
        self.assertNotEqual(rc, 0)
        self.assertNotIn("cuda-ok", out)
        guard_jobs = [j for j in self.jobs() if j["source"] == "guard"]
        self.assertEqual(guard_jobs[0]["state"], "cancelled")
        holder.kill()
        holder.communicate()


class Usage(Base):
    def test_samples_are_attributed_to_the_job(self):
        fake = os.path.join(self.tmp, "gpu.json")
        with open(fake, "w") as f:
            json.dump({"total_mb": 12288, "used_mb": 1536}, f)
        self.env["GPUQ_FAKE_GPU"] = "@" + fake
        p = self.spawn(GPUQ + ["run", "--vram", "1G", "--util", "20", "--", sys.executable, "-c",
                               "import time; time.sleep(5)"])
        child = None
        for _ in range(50):
            js = self.jobs() if os.path.exists(os.path.join(self.home, "queue.db")) else []
            if js and js[0]["child_pid"]:
                child = js[0]["child_pid"]
                break
            time.sleep(0.1)
        me = os.getpid()  # stands in for a non-queued program such as gnome-shell
        with open(fake, "w") as f:
            json.dump({"total_mb": 12288, "used_mb": 2836, "util": 55,
                       "procs": {str(child): 700, str(me): 600},
                       "proc_kind": {str(child): "compute", str(me): "graphics"},
                       "proc_util": {str(child): 40}}, f)
        time.sleep(2.5)
        st = json.loads(subprocess.run(GPUQ + ["status", "--json"], env=self.env, capture_output=True,
                                       text=True, check=True).stdout)
        by_pid = {pr["pid"]: pr for pr in st["processes"]}
        self.assertEqual(by_pid[child]["job_id"], 1)
        self.assertEqual(by_pid[child]["sm_util"], 40)
        self.assertIsNone(by_pid[me]["job_id"])
        self.assertEqual(by_pid[me]["kind"], "graphics")
        self.assertEqual(st["gpu"]["external_mb"], 2836 - 700)
        rc, _, err = self.wait_all([p])[0]
        self.assertEqual(rc, 0, err)
        job = self.jobs()[0]
        self.assertEqual(job["peak_vram_mb"], 700)
        self.assertAlmostEqual(job["mean_util"], 40, delta=0.01)
        conn = sqlite3.connect(os.path.join(self.home, "queue.db"))
        samples = conn.execute("SELECT ts, vram_mb, sm_util, gpu_util FROM job_samples WHERE job_id=1 ORDER BY ts").fetchall()
        conn.close()
        self.assertGreaterEqual(len(samples), 1)
        self.assertTrue(all(b[0] - a[0] >= 1.7 for a, b in zip(samples, samples[1:])), samples)  # rate-limited
        self.assertEqual(samples[-1][1:], (700, 40, 55))

    def test_v1_database_is_migrated(self):
        path = os.path.join(self.home, "queue.db")
        conn = sqlite3.connect(path)
        conn.executescript("CREATE TABLE jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, cmd TEXT, cwd TEXT,"
                           " source TEXT, state TEXT NOT NULL, priority INTEGER NOT NULL DEFAULT 0,"
                           " exclusive INTEGER NOT NULL DEFAULT 0, vram_mb INTEGER, util INTEGER NOT NULL DEFAULT 100,"
                           " time_s REAL, submit_ts REAL NOT NULL, start_ts REAL, end_ts REAL, pid INTEGER,"
                           " pid_start INTEGER, child_pid INTEGER, child_start INTEGER, exit_code INTEGER,"
                           " cur_vram_mb INTEGER, peak_vram_mb INTEGER, mean_util REAL, torch_peak_mb INTEGER,"
                           " claude INTEGER NOT NULL DEFAULT 0, note TEXT);"
                           "INSERT INTO jobs (name, state, submit_ts) VALUES ('old', 'done', 1);"
                           "PRAGMA user_version=1;")
        conn.close()
        r = subprocess.run(GPUQ + ["history", "--json"], env=self.env, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(r.stdout)[0]["log_path"], None)
        conn = sqlite3.connect(path)
        self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], SCHEMA_VERSION)
        conn.execute("SELECT * FROM job_samples").fetchall()
        conn.execute("SELECT queue_pos, gpu, cpus, mem_mb, cpu_s, peak_mem_mb FROM jobs").fetchall()
        self.assertEqual(conn.execute("SELECT gpu FROM jobs").fetchall(), [(1,)])  # old jobs: GPU jobs
        conn.close()

    def test_log_option_captures_output(self):
        log = os.path.join(self.tmp, "logs", "job.log")
        p = self.spawn(GPUQ + ["run", "--log", log, "--vram", "1G", "--util", "10", "--", sys.executable, "-c",
                               "import sys; print('to-stdout'); print('to-stderr', file=sys.stderr)"])
        rc, out, _ = self.wait_all([p])[0]
        self.assertEqual(rc, 0)
        self.assertNotIn("to-stdout", out)
        with open(log) as f:
            text = f.read()
        self.assertIn("to-stdout", text)
        self.assertIn("to-stderr", text)
        self.assertEqual(self.jobs()[0]["log_path"], log)


class QueueControls(Base):
    """gpuq move / gpuq start / gpuq run --now, against a GPU held by an exclusive job."""

    HOLD = "import time; time.sleep(60)"

    def setUp(self):
        super().setUp()
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
        for p in self.procs:
            try:
                p.communicate(timeout=10)
            except Exception:
                pass
        super().tearDown()

    def gpuq(self, *args):
        return subprocess.run(GPUQ + list(args), env=self.env, capture_output=True, text=True, timeout=60)

    def bg(self, args):
        p = self.spawn(args)
        self.procs.append(p)
        return p

    def rows(self):
        try:
            return self.jobs()
        except sqlite3.OperationalError:  # not created yet
            return []

    def wait_until(self, pred, what, timeout=20):
        t_end = time.time() + timeout
        while time.time() < t_end:
            if pred(self.rows()):
                return
            time.sleep(0.1)
        self.fail("timed out waiting for " + what)

    def hold_gpu(self):
        p = self.bg(GPUQ + ["run", "--exclusive", "--name", "hold", "--", sys.executable, "-c", self.HOLD])
        self.wait_until(lambda js: any(j["name"] == "hold" and j["state"] == "running" for j in js), "hold to run")
        return p

    def queue(self, name, *flags):
        n = len(self.rows())
        p = self.bg(GPUQ + ["run", "--name", name, *(flags or ("--vram", "1G", "--util", "10")), "--",
                            sys.executable, "-c", "print('%s ran')" % name])
        self.wait_until(lambda js: len(js) > n and js[-1]["name"] == name, "%s to be queued" % name)
        return p, self.rows()[-1]["id"]

    def waiting(self):
        st = json.loads(self.gpuq("status", "--json").stdout)
        self.assertEqual([w["position"] for w in st["waiting"]], list(range(1, len(st["waiting"]) + 1)))
        return [w["name"] for w in st["waiting"]]

    def test_move_changes_the_order_and_the_scheduler_follows_it(self):
        hold = self.hold_gpu()
        # 6G each: only one of them fits at a time once the GPU is free.
        ids = {n: self.queue(n, "--vram", "6G", "--util", "10", "--time", "1m")[1] for n in "abc"}
        self.assertEqual(self.waiting(), ["a", "b", "c"])
        for args, expect in ((("c", "top"), "cab"), (("b", "up"), "cba"), (("a", "1"), "acb"),
                             (("b", "--before", str(ids["c"])), "abc"), (("c", "--after", str(ids["a"])), "acb"),
                             (("b", "bottom"), "acb"), (("a", "down"), "cab")):
            r = self.gpuq("move", str(ids[args[0]]), *args[1:])
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(self.waiting(), list(expect), args)
        self.assertIn("already at position 3 of 3", self.gpuq("move", str(ids["b"]), "down").stdout)
        self.assertIn("#   ID", self.gpuq("status").stdout)
        for args, err in (((999, "top"), "no such job"), ((ids["a"], "9"), "out of range"),
                          ((1, "top"), "already running"), ((ids["a"], "sideways"), "unknown position"),
                          ((ids["a"], "--before", str(ids["a"])), "itself")):
            r = self.gpuq("move", *map(str, args))
            self.assertEqual(r.returncode, 1)
            self.assertIn(err, r.stderr)
        hold.kill()  # free the GPU: the jobs now start one at a time, in queue order (c, a, b)
        for p in self.procs[1:]:
            p.communicate(timeout=60)
        js = {j["name"]: j for j in self.jobs()}
        self.assertEqual(sorted("abc", key=lambda n: js[n]["start_ts"]), list("cab"))

    def test_start_runs_a_waiting_job_next_to_a_running_one(self):
        self.hold_gpu()
        p, jid = self.queue("x")
        r = self.gpuq("start", str(jid))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("started ahead of the queue, next to 1 running job", r.stdout)
        out, err = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 0, err)
        self.assertIn("x ran", out)
        js = {j["name"]: j for j in self.jobs()}
        self.assertEqual(js["hold"]["state"], "running")
        self.assertEqual(js["x"]["state"], "done")
        self.assertIn("started via gpuq start", js["x"]["note"])
        r = self.gpuq("start", str(jid), "999")
        self.assertEqual(r.returncode, 1)
        self.assertIn("job %d: already done" % jid, r.stderr)
        self.assertIn("job 999: no such job", r.stderr)

    def test_start_warns_when_it_may_not_fit(self):
        self.hold_gpu()
        _, big = self.queue("big", "--vram", "20G", "--util", "10")  # the fake GPU has 10.5G free
        _, excl = self.queue("excl", "--exclusive")
        r = self.gpuq("start", str(big), str(excl))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("may run out of memory", r.stdout)
        self.assertIn("whole GPU", r.stdout)

    def test_run_now_starts_next_to_a_running_job(self):
        self.hold_gpu()
        r = subprocess.run(GPUQ + ["run", "--now", "--vram", "1G", "--util", "10", "--", sys.executable, "-c",
                                   "print('now ran')"], env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("now ran", r.stdout)
        self.assertIn("started ahead of the queue, next to 1 running job", r.stderr)
        self.assertEqual({j["name"]: j["state"] for j in self.jobs()}["hold"], "running")

    def test_priority_places_new_jobs_and_old_clients_rows_are_normalized(self):
        self.hold_gpu()
        self.queue("a")
        self.queue("hi", "--vram", "1G", "--util", "10", "--priority", "5")
        self.assertEqual(self.waiting(), ["hi", "a"])
        # Rows as an older gpuq writes them: no queue_pos.
        conn = sqlite3.connect(os.path.join(self.home, "queue.db"))
        now = time.time()
        for name, prio, ts in (("old-low", 0, now - 10), ("old-high", 5, now - 5)):
            conn.execute("INSERT INTO jobs (name, source, state, priority, util, submit_ts, pid) "
                         "VALUES (?, 'run', 'waiting', ?, 10, ?, ?)", (name, prio, ts, os.getpid()))
        conn.commit()
        conn.close()
        self.assertEqual(self.waiting(), ["hi", "a", "old-high", "old-low"])  # last, by priority
        self.assertTrue(all(j["queue_pos"] is not None for j in self.jobs() if j["state"] == "waiting"))
        old = [j["id"] for j in self.jobs() if j["name"] == "old-low"][0]
        self.assertEqual(self.gpuq("move", str(old), "top").returncode, 0)
        self.assertEqual(self.waiting(), ["old-low", "hi", "a", "old-high"])

    def _migrate(self, version, extra_column):
        path = os.path.join(self.home, "queue.db")
        conn = sqlite3.connect(path)
        conn.executescript("CREATE TABLE jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, cmd TEXT, cwd TEXT,"
                           " source TEXT, state TEXT NOT NULL, priority INTEGER NOT NULL DEFAULT 0,"
                           " exclusive INTEGER NOT NULL DEFAULT 0, vram_mb INTEGER, util INTEGER NOT NULL DEFAULT 100,"
                           " time_s REAL, submit_ts REAL NOT NULL, start_ts REAL, end_ts REAL, pid INTEGER,"
                           " pid_start INTEGER, child_pid INTEGER, child_start INTEGER, exit_code INTEGER,"
                           " cur_vram_mb INTEGER, peak_vram_mb INTEGER, mean_util REAL, torch_peak_mb INTEGER,"
                           " claude INTEGER NOT NULL DEFAULT 0, note TEXT, log_path TEXT, %s REAL);"
                           "INSERT INTO jobs (name, state, submit_ts) VALUES ('old', 'done', 1);"
                           "PRAGMA user_version=%d;" % (extra_column, version))
        conn.close()
        r = self.gpuq("status", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        conn = sqlite3.connect(path)
        self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], SCHEMA_VERSION)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
        self.assertEqual(conn.execute("SELECT name FROM jobs").fetchall(), [("old",)])
        conn.close()
        self.assertTrue({"queue_pos", "cancel_ts", "log_path", "parked_ts", "energy_j"} <= cols, cols)

    def test_v12_database_drops_the_gpus_utilization_from_cpu_only_jobs(self):
        from gpuq import client, db

        q = client.Queue(db.DB(os.path.join(self.home, "queue.db")))
        rows = [("cpu", 0, 95, [(None, 95)] * 3),           # the whole GPU's, as its own
                ("cpu-on-gpu", 0, 40, [(2, 40), (4, 40)]),  # its own processes used the GPU a little
                ("gpu", 1, 95, [(None, 95)] * 3)]
        ids = {}
        with q.db.tx() as c:
            for name, gpu, mean, samples in rows:
                ids[name] = c.execute("INSERT INTO jobs (name, state, submit_ts, gpu, mean_util) VALUES (?, 'done', 1, ?, ?)",
                                      (name, gpu, mean)).lastrowid
                c.executemany("INSERT INTO job_samples (job_id, ts, vram_mb, sm_util, gpu_util) VALUES (?, ?, 0, ?, ?)",
                              [(ids[name], 1 + i, sm, gu) for i, (sm, gu) in enumerate(samples)])
            c.execute("PRAGMA user_version=12")
        q.db.close()
        r = self.gpuq("status", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        conn = sqlite3.connect(os.path.join(self.home, "queue.db"))
        self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], SCHEMA_VERSION)
        mean = dict(conn.execute("SELECT name, mean_util FROM jobs"))
        self.assertEqual(mean, {"cpu": None, "cpu-on-gpu": 3, "gpu": 95})
        util = dict(conn.execute("SELECT job_id, COUNT(gpu_util) FROM job_samples GROUP BY job_id"))
        conn.close()
        self.assertEqual((util[ids["cpu"]], util[ids["cpu-on-gpu"]], util[ids["gpu"]]), (0, 0, 3))

    def test_v4_database_from_the_windows_port_branch_is_migrated(self):
        self._migrate(4, "cancel_ts")

    def test_v5_database_with_queue_order_is_migrated(self):
        self._migrate(5, "queue_pos")


class PauseAndRestart(Base):
    """gpuq pause / resume, and jobs that outlive their gpuq process (shutdown, logout,
    closed terminal, kill) or a restart."""

    def setUp(self):
        super().setUp()
        self.procs = []
        self.env["XDG_CONFIG_HOME"] = os.path.join(self.tmp, "xdg-config")  # the login entry goes here
        if WINDOWS:
            self.env["GPUQ_RUN_KEY"] = r"Software\gpuq-test-run-%d" % os.getpid()

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
        for p in self.procs:
            try:
                p.communicate(timeout=10)
            except Exception:
                pass
        self.gpuq("pause")  # stops restarted holders from starting anything while we clean up
        for j in self.rows():
            if j["state"] in ("waiting", "running"):
                self.gpuq("cancel", str(j["id"]))
        if WINDOWS:
            import winreg

            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, self.env["GPUQ_RUN_KEY"])
            except OSError:
                pass
        super().tearDown()

    def gpuq(self, *args, **kw):
        return subprocess.run(GPUQ + list(args), env=kw.pop("env", self.env), capture_output=True, text=True,
                              timeout=60, **kw)

    def bg(self, args, env=None, **kw):
        p = subprocess.Popen(args, env=env or self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
        self.procs.append(p)
        return p

    def rows(self):
        return self.jobs()

    def job(self, jid):
        return next(j for j in self.rows() if j["id"] == jid)

    def wait_until(self, pred, what, timeout=30):
        t_end = time.time() + timeout
        while time.time() < t_end:
            if pred(self.rows()):
                return
            time.sleep(0.1)
        self.fail("timed out waiting for %s: %s" % (what, [(j["id"], j["name"], j["state"]) for j in self.rows()]))

    def queue(self, name, code=None, **kw):
        n = len(self.rows())
        p = self.bg(GPUQ + ["run", "--name", name, "--vram", "1G", "--util", "10", "--time", "30s", "--",
                            sys.executable, "-c", code or "print('%s ran')" % name], **kw)
        self.wait_until(lambda js: len(js) > n and js[-1]["name"] == name, name + " to be queued")
        return p, self.rows()[-1]["id"]

    def state(self, jid):
        return self.job(jid)["state"]

    def test_paused_queue_starts_nothing_until_resumed(self):
        r = self.gpuq("pause")
        self.assertIn("queue paused", r.stdout)
        p, jid = self.queue("a")
        time.sleep(1.5)
        self.assertEqual(self.state(jid), "waiting")
        st = self.gpuq("status")
        self.assertIn("QUEUE PAUSED", st.stdout)
        self.assertIn("paused", st.stdout.split("WAITING")[1])
        self.assertTrue(json.loads(self.gpuq("status", "--json").stdout)["queue"]["paused"])
        r = self.gpuq("resume")
        self.assertIn("queue started", r.stdout)
        out, _ = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 0)
        self.assertIn("a ran", out)
        self.assertEqual(self.state(jid), "done")

    def test_running_job_finishes_while_paused_and_the_next_waits(self):
        first, j1 = self.queue("first", "import time; time.sleep(2); print('first ran')")
        self.wait_until(lambda js: js[0]["state"] == "running", "first to start")
        self.gpuq("pause")
        second, j2 = self.queue("second")
        first.communicate(timeout=30)
        self.assertEqual(self.state(j1), "done")
        time.sleep(1.5)
        self.assertEqual(self.state(j2), "waiting")
        self.gpuq("resume")
        second.communicate(timeout=30)
        self.assertEqual(self.state(j2), "done")

    def test_start_now_still_works_while_paused(self):
        self.gpuq("pause")
        p, jid = self.queue("urgent")
        r = self.gpuq("start", str(jid))
        self.assertEqual(r.returncode, 0, r.stderr)
        p.communicate(timeout=30)
        self.assertEqual(self.state(jid), "done")
        self.assertTrue(json.loads(self.gpuq("status", "--json").stdout)["queue"]["paused"])

    def _restartable(self, name):
        """A job queued (paused) from its own folder and environment, which it prints."""
        folder = os.path.join(self.tmp, "work dir")
        os.makedirs(folder, exist_ok=True)
        env = dict(self.env, GPUQ_TEST_MARKER="marker-42")
        code = "import os; print('cwd=' + os.getcwd()); print('env=' + os.environ.get('GPUQ_TEST_MARKER', ''))"
        self.gpuq("pause")
        p, jid = self.queue(name, code, cwd=folder, env=env)
        spec = os.path.join(self.home, "jobs", "%d.json" % jid)  # saved just after the job row
        deadline = time.time() + 10
        while not os.path.exists(spec) and time.time() < deadline:
            time.sleep(0.05)
        return p, jid, folder

    def _check_restarted_run(self, jid, folder):
        self.wait_until(lambda js: any(j["id"] == jid and j["state"] == "done" for j in js), "the restarted job")
        log = self.job(jid)["log_path"]
        self.assertTrue(log and os.path.exists(log), log)
        with open(log, encoding="utf-8", errors="replace") as f:
            text = f.read()
        self.assertIn("cwd=" + os.path.realpath(folder), text.replace(folder, os.path.realpath(folder)))
        self.assertIn("env=marker-42", text)
        self.assertFalse(os.path.exists(os.path.join(self.home, "jobs", "%d.json" % jid)), "saved spec kept")

    def test_older_gpuq_code_cannot_start_jobs_in_a_paused_queue_or_lose_parked_ones(self):
        # gpuq processes started before pausing existed run the old scheduler until they exit;
        # this is how it admits a job and how its reaper ends one whose process is gone.
        r = self.gpuq("pause")
        self.assertIn("queue paused", r.stdout)
        p, jid = self.queue("held")
        conn = sqlite3.connect(os.path.join(self.home, "queue.db"))
        try:
            cur = conn.execute("UPDATE jobs SET state='running', start_ts=? WHERE id=? AND state='waiting'",
                               (time.time(), jid))
            conn.commit()
            self.assertEqual(cur.rowcount, 0)
            self.assertEqual(self.state(jid), "waiting")
            r = self.gpuq("start", str(jid))  # by hand, it still starts
            self.assertIn("started ahead of the queue", r.stdout, r.stderr)
            p.communicate(timeout=60)
            self.assertEqual(self.state(jid), "done")
            p2, jid2, _folder = self._restartable("parked")
            p2.kill()
            p2.communicate(timeout=10)
            self.gpuq("status")  # parks it
            self.assertIsNotNone(self.job(jid2)["parked_ts"])
            conn.execute("UPDATE jobs SET state='lost', end_ts=? WHERE id=?", (time.time(), jid2))
            conn.commit()
            self.assertEqual(self.state(jid2), "waiting")
            self.gpuq("resume")
            self.wait_until(lambda js: any(j["id"] == jid2 and j["state"] == "done" for j in js), "the parked job")
            conn.execute("UPDATE jobs SET state='lost', end_ts=? WHERE id=?", (time.time(), jid))  # not parked
            conn.commit()
            self.assertEqual(self.state(jid), "lost")
        finally:
            conn.close()

    def test_killed_waiting_job_is_parked_and_resume_restarts_it(self):
        # A hard kill (or power loss) gives gpuq no chance to react: the next pass parks it.
        p, jid, folder = self._restartable("killed")
        p.kill()
        p.communicate(timeout=10)
        st = self.gpuq("status")
        self.assertIn("1 waiting job lost its gpuq process", st.stdout)
        row = self.job(jid)
        self.assertEqual(row["state"], "waiting")
        self.assertIsNotNone(row["parked_ts"])
        r = self.gpuq("resume", cwd=self.tmp)  # from elsewhere, without the job's environment
        self.assertIn("job %d restarted" % jid, r.stdout)
        self._check_restarted_run(jid, folder)

    @unittest.skipIf(WINDOWS, "POSIX signals")
    def test_sigterm_parks_a_waiting_job(self):
        p, jid, folder = self._restartable("termed")
        p.send_signal(signal.SIGTERM)
        _out, err = p.communicate(timeout=10)
        self.assertEqual(p.returncode, 128 + signal.SIGTERM, err)
        self.assertIn("parked", err)
        self.assertIsNotNone(self.job(jid)["parked_ts"])
        self.gpuq("resume")
        self._check_restarted_run(jid, folder)

    @unittest.skipIf(WINDOWS, "POSIX signals")
    def test_closed_terminal_hands_the_job_to_a_background_gpuq(self):
        p, jid, folder = self._restartable("hungup")
        p.send_signal(signal.SIGHUP)
        _out, err = p.communicate(timeout=10)
        self.assertIn("continues in the background", err)
        self.wait_until(lambda js: any(j["id"] == jid and j["pid"] and not j["parked_ts"] for j in js),
                        "a background gpuq to take the job over")
        self.assertEqual(self.state(jid), "waiting")  # still paused
        self.gpuq("resume")
        self._check_restarted_run(jid, folder)

    @unittest.skipIf(WINDOWS, "POSIX signals")
    def test_ctrl_c_still_cancels_a_waiting_job(self):
        self.gpuq("pause")
        p, jid = self.queue("interrupted")
        p.send_signal(signal.SIGINT)
        p.communicate(timeout=10)
        self.assertEqual(self.state(jid), "cancelled")
        self.assertFalse(os.path.exists(os.path.join(self.home, "jobs", "%d.json" % jid)))

    def _autostart_present(self):
        if WINDOWS:
            import winreg

            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, self.env["GPUQ_RUN_KEY"]) as k:
                    return "resume --login" in winreg.QueryValueEx(k, "gpuq")[0]
            except OSError:
                return False
        path = os.path.join(self.env["XDG_CONFIG_HOME"], "autostart", "io.gpuq.Resume.desktop")
        if not os.path.exists(path):
            return False
        with open(path) as f:
            return "resume --login" in f.read()

    def test_restart_interrupts_running_jobs_and_holds_waiting_ones_for_start(self):
        boot = time.time() - 3600
        self.env["GPUQ_FAKE_BOOT_TIME"] = repr(boot)
        run, j_run = self.queue("was-running", "import time; time.sleep(60)")
        self.wait_until(lambda js: js[0]["state"] == "running", "the first job to start")
        self.gpuq("config", "max_running=1")
        wait, j_wait = self.queue("was-waiting")
        self.gpuq("status")  # the queue records this boot
        for p in (wait, run):  # the power goes out (in this order: the waiting job would take a free slot)
            p.kill()
            p.communicate(timeout=10)
        self.gpuq("config", "max_running=4")
        self.env["GPUQ_FAKE_BOOT_TIME"] = repr(time.time() + 120)  # ... and the machine starts again
        st = self.gpuq("status")
        self.assertIn("QUEUE PAUSED after the computer restarted", st.stdout)
        self.assertEqual(self.state(j_run), "interrupted")
        self.assertEqual(self.state(j_wait), "waiting")
        self.assertIsNotNone(self.job(j_wait)["parked_ts"])
        # At login, with start_at_login off (the default), it stays paused.
        r = self.gpuq("resume", "--login")
        self.assertEqual(r.stdout.strip(), "")
        self.assertTrue(json.loads(self.gpuq("status", "--json").stdout)["queue"]["paused"])
        # Turning the setting on adds the login entry, which then starts the queue.
        r = self.gpuq("config", "start_at_login=true")
        self.assertTrue(self._autostart_present(), r.stdout)
        r = self.gpuq("resume", "--login")
        self.assertIn("job %d restarted" % j_wait, r.stdout)
        self.wait_until(lambda js: any(j["id"] == j_wait and j["state"] == "done" for j in js), "the waiting job")
        self.assertEqual(self.state(j_run), "interrupted")  # not run again
        self.gpuq("config", "start_at_login=false")
        self.assertFalse(self._autostart_present())

    def test_login_entry_leaves_a_queue_you_paused_alone(self):
        self.gpuq("config", "start_at_login=true")
        self.gpuq("pause")
        r = self.gpuq("resume", "--login")
        self.assertIn("paused by you", r.stdout)
        self.assertTrue(json.loads(self.gpuq("status", "--json").stdout)["queue"]["paused"])
        self.gpuq("config", "start_at_login=false")


class Paths(Base):
    def test_degree_sign_survives_a_pipe(self):
        """`gpuq status` into a pipe: "°C" decodes with the encoding the reading shell uses
        (Windows: the console's output code page; it used to arrive as "40\ufffdC")."""
        env = {k: v for k, v in self.env.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
        out = subprocess.run(GPUQ + ["status"], env=env, capture_output=True, timeout=60).stdout
        enc = "utf-8"
        if WINDOWS:
            from gpuq import cli

            saved = {k: os.environ.pop(k) for k in ("PYTHONIOENCODING", "PYTHONUTF8") if k in os.environ}
            try:
                enc = cli.pipe_encoding()
            finally:
                os.environ.update(saved)
        self.assertIn("40\u00b0C (104\u00b0F)", out.decode(enc), out)

    def test_repo_path_resolves_through_pyhook_symlink(self):
        # With pyhook on PYTHONPATH, sitecustomize imports gpuq via the pyhook/gpuq symlink
        # before bin/gpuq runs; install/doctor must still use the real repo path.
        r = subprocess.run([sys.executable, "-c", "import gpuq, gpuq.cli as c; print(gpuq.__file__); print(c.PYHOOK)"],
                           env=self.env, capture_output=True, text=True, check=True)
        imported_from, pyhook = r.stdout.split()
        if os.path.isdir(os.path.join(PYHOOK, "gpuq")):
            self.assertIn(os.path.join("pyhook", "gpuq"), imported_from)  # the scenario under test
        else:  # a checkout without symlinks (Windows): sitecustomize loads ../gpuq itself
            self.assertEqual(os.path.dirname(imported_from), os.path.join(ROOT, "gpuq"))
        self.assertEqual(pyhook, PYHOOK)

    def test_guard_loads_without_the_pyhook_symlink(self):
        # Windows checkouts usually have no symlinks: pyhook/gpuq is missing or a plain file.
        tree = os.path.join(self.tmp, "tree")
        os.makedirs(os.path.join(tree, "pyhook"))
        shutil.copy(os.path.join(PYHOOK, "sitecustomize.py"), os.path.join(tree, "pyhook"))
        with open(os.path.join(tree, "pyhook", "gpuq"), "w") as f:
            f.write("../gpuq")  # what git writes for a symlink when symlinks are off
        shutil.copytree(os.path.join(ROOT, "gpuq"), os.path.join(tree, "gpuq"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        env = dict(self.env, PYTHONPATH=os.path.join(tree, "pyhook"))
        r = subprocess.run([sys.executable, "-c", "import gpuq, gpuq.guard as g; print(g._INSTALLED, gpuq.__file__)"],
                           env=env, capture_output=True, text=True, check=True)
        installed, path = r.stdout.split()
        self.assertEqual(installed, "True")
        self.assertEqual(os.path.dirname(path), os.path.join(tree, "gpuq"))


class Profile(Base):
    def test_profile_reports_and_stores(self):
        p = self.spawn(GPUQ + ["profile", "--json", "--interval", "0.1", "--extrapolate", "1/10", "--",
                               sys.executable, "-c", "import time; time.sleep(0.5)"])
        rc, out, err = self.wait_all([p])[0]
        self.assertEqual(rc, 0, err)
        res = json.loads(out)
        self.assertGreater(res["duration_s"], 0.4)
        self.assertTrue(res["profile_id"] >= 1)
        # Fake GPU reports no per-process memory -> VRAM unknown, flagged as a warning.
        self.assertTrue(any("never allocated GPU memory" in w for w in res["warnings"]))
        self.assertAlmostEqual(res["est_total_s"], res["duration_s"] * 10, delta=0.5)

    def test_profile_max_time_truncates(self):
        p = self.spawn(GPUQ + ["profile", "--json", "--max-time", "1", "--", sys.executable, "-c",
                               "import time; time.sleep(30)"])
        rc, out, err = self.wait_all([p], timeout=40)[0]
        res = json.loads(out)
        self.assertTrue(res["truncated"])
        self.assertIsNone(res["rec_time_s"])
        self.assertLess(res["duration_s"], 5)



# Burns CPU-seconds (not wall time, so a busy computer can't make it burn less), in
# processes that the script waits for.
BURN = textwrap.dedent(
    """
    import subprocess, sys, time
    n, cpu_s, mem_mb, hold = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    code = "import time\\nwhile time.process_time() < %s: pass" % cpu_s
    ps = [subprocess.Popen([sys.executable, "-c", code]) for _ in range(n)]
    for p in ps:
        p.wait()
    x = b"\\1" * (mem_mb * 2**20)
    time.sleep(hold)
    """
)


class CpuJobs(Base):
    """CPU-only jobs (`--no-gpu`) wait for cores and RAM; every job's processes are measured."""

    def setUp(self):
        super().setUp()
        self.burn = os.path.join(self.tmp, "burn.py")
        with open(self.burn, "w") as f:
            f.write(BURN)

    def run_cpu(self, *flags, cmd=None):
        cmd = cmd or [sys.executable, "-c", "import time; time.sleep(1.2)"]
        return self.spawn(GPUQ + ["run", "--no-gpu"] + list(flags) + ["--"] + cmd)

    def test_cpu_jobs_wait_for_cores(self):
        # 16 logical CPUs: the queue fills 14. Two 10-core jobs take turns; two 6-core jobs share.
        big = [self.run_cpu("--cpus", "10", "--time", "10s") for _ in range(2)]
        self.wait_all(big)
        a, b = self.jobs()
        self.assertFalse(self.overlap(a, b), "10 + 10 cores > 14")
        small = [self.run_cpu("--cpus", "6", "--time", "10s") for _ in range(2)]
        self.wait_all(small)
        c, d = self.jobs()[2:]
        self.assertTrue(self.overlap(c, d), "6 + 6 cores fit in 14")
        self.assertEqual({j["gpu"] for j in self.jobs()}, {0})
        self.assertEqual({j["vram_mb"] for j in self.jobs()}, {0})

    def test_cores_busy_outside_the_queue_hold_jobs_back(self):
        self.env["GPUQ_FAKE_HOST"] = json.dumps({"ncpu": 16, "busy": 11, "mem_total_mb": 65536})
        ps = [self.run_cpu("--cpus", "2", "--time", "10s") for _ in range(2)]
        self.wait_all(ps)
        a, b = self.jobs()
        self.assertFalse(self.overlap(a, b), "2 + 2 cores > 14 - 11 busy elsewhere")

    def test_a_gpu_job_doesnt_wait_for_cores(self):
        # Every core busy outside the queue: CPU jobs take turns, and a GPU job starts beside
        # them, ahead of the CPU job that waits.
        self.env["GPUQ_FAKE_HOST"] = json.dumps({"ncpu": 16, "busy": 16, "mem_total_mb": 65536})
        first = self.run_cpu("--cpus", "2", "--time", "10s", cmd=[sys.executable, "-c", "import time; time.sleep(4)"])
        time.sleep(0.5)
        second = self.run_cpu("--cpus", "2", "--time", "10s")
        time.sleep(0.4)
        gpu = self.spawn(GPUQ + ["run", "--vram", "1G", "--util", "10", "--time", "10s", "--",
                                 sys.executable, "-c", "import time; time.sleep(1)"])
        self.wait_all([first, second, gpu])
        a, b, c = self.jobs()
        self.assertEqual((a["gpu"], b["gpu"], c["gpu"]), (0, 0, 1))
        self.assertFalse(self.overlap(a, b), "the cores are full: the second CPU job waits")
        self.assertTrue(self.overlap(a, c), "the GPU job doesn't wait for cores")
        self.assertLess(c["start_ts"], b["start_ts"])

    def test_cpu_jobs_run_beside_a_job_that_has_the_whole_gpu(self):
        gpu = self.spawn(GPUQ + ["run", "--exclusive", "--", sys.executable, "-c", "import time; time.sleep(1.5)"])
        time.sleep(0.4)
        cpu = self.run_cpu("--cpus", "4", "--time", "10s")
        self.wait_all([gpu, cpu])
        a, b = self.jobs()
        self.assertTrue(self.overlap(a, b))

    def test_cpu_jobs_dont_take_the_gpus_utilization_for_their_own(self):
        # Without per-process readings a GPU job gets the whole GPU's GPU-Util; a CPU-only job, none.
        self.env["GPUQ_FAKE_GPU"] = json.dumps({"total_mb": 12288, "used_mb": 1536, "util": 95})
        sleep = [sys.executable, "-c", "import time; time.sleep(2.5)"]
        procs = [self.run_cpu("--cpus", "1", "--time", "10s", cmd=sleep),
                 self.spawn(GPUQ + ["run", "--vram", "1G", "--util", "10", "--time", "10s", "--"] + sleep)]
        self.wait_all(procs)
        cpu, gpu = sorted(self.jobs(), key=lambda j: j["gpu"])
        self.assertEqual((cpu["gpu"], gpu["gpu"]), (0, 1))
        self.assertIsNone(cpu["mean_util"])
        self.assertEqual(gpu["mean_util"], 95)
        conn = sqlite3.connect(os.path.join(self.home, "queue.db"))
        samples = dict((jid, (n, with_util)) for jid, n, with_util in conn.execute(
            "SELECT job_id, COUNT(*), COUNT(gpu_util) FROM job_samples GROUP BY job_id"))
        conn.close()
        self.assertGreater(samples[cpu["id"]][0], 0)
        self.assertEqual(samples[cpu["id"]][1], 0)
        self.assertGreater(samples[gpu["id"]][1], 0)

    def test_thread_pools_get_the_cores(self):
        show = [sys.executable, "-c", "import os; print(os.environ.get('OMP_NUM_THREADS'), "
                                      "os.environ.get('MKL_NUM_THREADS'), os.environ['GPUQ_CPUS'])"]
        rc, out, err = self.wait_all([self.run_cpu("--cpus", "2.5", cmd=show)])[0]
        self.assertEqual((rc, out.split()), (0, ["3", "3", "3"]), err)
        self.env["OMP_NUM_THREADS"] = "7"  # the job's own choice stays
        rc, out, err = self.wait_all([self.run_cpu("--cpus", "2", cmd=show)])[0]
        self.assertEqual(out.split(), ["7", "2", "2"], err)

    @unittest.skipIf(WINDOWS, "processes are read from /proc")
    def test_programs_a_claude_session_sent_to_the_background_are_marked(self):
        from gpuq import host
        env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
        code = [sys.executable, "-c", "import time; print(flush=True); time.sleep(30)"]
        plain = subprocess.Popen(code, env=env, start_new_session=True, stdout=subprocess.PIPE)
        claude = subprocess.Popen(code, env=dict(env, CLAUDECODE="1"), start_new_session=True,
                                  stdout=subprocess.PIPE)
        try:
            for p in (plain, claude):
                p.stdout.readline()  # it runs: until then its environment can read as empty
            detached = {}  # no parent process leads to a `claude` process
            self.assertFalse(host._in_claude(plain.pid, detached))
            self.assertTrue(host._in_claude(claude.pid, detached))
            self.assertFalse(host._in_claude(2 ** 22 + 1, detached))  # (no such process)
        finally:
            for p in (plain, claude):
                p.kill()
                p.wait()
                p.stdout.close()

    @unittest.skipIf(WINDOWS, "processes are measured from /proc")
    def test_a_jobs_processes_are_measured(self):
        # Two children burn 0.8 CPU-seconds each, then the script holds 200 MB for 3 s.
        p = self.run_cpu("--cpus", "2", "--mem", "512M", "--time", "1m",
                         cmd=[sys.executable, self.burn, "2", "0.8", "200", "3"])
        rc, _, err = self.wait_all([p], timeout=120)[0]
        self.assertEqual(rc, 0, err)
        j = self.jobs()[0]
        self.assertGreaterEqual(j["cpu_s"], 1.5, j)
        self.assertLess(j["cpu_s"], 3.5, j)
        self.assertGreaterEqual(j["peak_mem_mb"], 190, j)
        self.assertIn("peak RAM", err)
        samples = sqlite3.connect(os.path.join(self.home, "queue.db")).execute(
            "SELECT COUNT(*) FROM job_samples WHERE job_id=? AND cpus IS NOT NULL", (j["id"],)).fetchone()[0]
        self.assertGreaterEqual(samples, 1)

    @unittest.skipIf(WINDOWS, "processes are measured from /proc")
    def test_profile_measures_cores_and_ram_and_recommends_a_cpu_job(self):
        p = self.spawn(GPUQ + ["profile", "--no-gpu", "--json", "--", sys.executable, self.burn, "2", "2", "150", "1.5"])
        rc, out, err = self.wait_all([p], timeout=120)[0]
        self.assertEqual(rc, 0, err)
        res = json.loads(out)
        self.assertFalse(res["gpu"])
        self.assertGreater(res["cpus_p90"], 0.8)
        self.assertGreaterEqual(res["rec_cpus"], 1.0)
        self.assertGreaterEqual(res["peak_mem_mb"], 140)
        self.assertFalse(any("GPU memory" in w for w in res["warnings"]), res["warnings"])
        prof = self.jobs()[0]
        self.assertEqual((prof["gpu"], prof["exclusive"]), (0, 0))
        text = subprocess.run(GPUQ + ["profiles"], env=self.env, capture_output=True, text=True).stdout
        self.assertIn("--no-gpu --cpus", text)
        # --from-profile: a CPU-only job, with the profile's cores and RAM
        r = subprocess.run(GPUQ + ["run", "--from-profile", str(res["profile_id"]), "--", sys.executable, "-c", "pass"],
                           env=self.env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        job = self.jobs()[-1]
        self.assertEqual((job["gpu"], job["cpus"], job["mem_mb"]), (0, res["rec_cpus"], res["rec_mem_mb"]))

    def test_cuda_inside_a_cpu_job_still_queues_for_the_gpu(self):
        # --no-gpu is no way around the GPU queue: the guard queues the CUDA use on its own.
        code = "import torch; torch.cuda._lazy_init(); print('cuda ok')"
        rc, out, err = self.wait_all([self.run_cpu("--cpus", "2", cmd=[sys.executable, "-c", code])])[0]
        self.assertEqual(rc, 0, err)
        self.assertIn("cuda ok", out)
        outer, inner = self.jobs()
        self.assertEqual((outer["gpu"], inner["gpu"], inner["source"]), (0, 1, "guard"))
        self.assertEqual(inner["cpus"], 0)  # on the outer job's cores
        self.assertIn("queued for the GPU", err)

    def test_no_gpu_refuses_gpu_estimates(self):
        r = subprocess.run(GPUQ + ["run", "--no-gpu", "--vram", "2G", "--", sys.executable, "-c", "pass"],
                           env=self.env, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--no-gpu", r.stderr)

    def test_status_shows_the_cpu_and_ram(self):
        r = subprocess.run(GPUQ + ["status", "--json"], env=self.env, capture_output=True, text=True)
        h = json.loads(r.stdout)["host"]
        self.assertEqual((h["ncpu"], h["cpu_cap"], h["mem_total_mb"]), (16, 14, 65536))
        self.assertEqual(h["mem_used_mb"], 65536 - 61440)
        text = subprocess.run(GPUQ + ["status"], env=self.env, capture_output=True, text=True).stdout
        self.assertIn("CPU 16 threads", text)
        self.assertIn("RAM ", text)


@unittest.skipIf(WINDOWS, "Linux desktop entry")
class Desktop(Base):
    def test_install_and_uninstall_desktop_entry(self):
        # Everything under a throwaway HOME: never the real ~/.local or ~/.bashrc.
        fake_home = os.path.join(self.tmp, "user")
        os.makedirs(fake_home)
        env = dict(self.env, HOME=fake_home, XDG_DATA_HOME=os.path.join(fake_home, "share"),
                   XDG_CONFIG_HOME=os.path.join(fake_home, "config"))
        r = subprocess.run(GPUQ + ["install", "--no-shell", "--no-session"], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        entry = os.path.join(fake_home, "share", "applications", "io.gpuq.Monitor.desktop")
        icon = os.path.join(fake_home, "share", "icons", "hicolor", "scalable", "apps", "io.gpuq.Monitor.svg")
        with open(entry) as f:
            text = f.read()
        self.assertIn("Icon=io.gpuq.Monitor", text)
        self.assertIn('"%s" gui' % os.path.join(ROOT, "bin", "gpuq"), text)
        self.assertTrue(os.path.getsize(icon) > 0)
        if shutil.which("desktop-file-validate"):
            v = subprocess.run(["desktop-file-validate", entry], capture_output=True, text=True)
            self.assertEqual(v.returncode, 0, v.stdout + v.stderr)
        self.assertFalse(os.path.exists(os.path.join(fake_home, ".bashrc")))  # --no-shell respected
        r = subprocess.run(GPUQ + ["uninstall"], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(entry))
        self.assertFalse(os.path.exists(icon))


@unittest.skipUnless(WINDOWS, "Windows")
class WindowsInstall(Base):
    def test_install_sets_and_uninstall_removes_user_pythonpath(self):
        import uuid
        import winreg

        key = "Software\\gpuq-test-%s\\Environment" % uuid.uuid4().hex[:8]  # never the real environment
        env = dict(self.env, GPUQ_ENV_KEY=key)
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key) as k:
            winreg.SetValueEx(k, "PYTHONPATH", 0, winreg.REG_SZ, r"C:\existing")
        try:
            r = subprocess.run(GPUQ + ["install"], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
                self.assertEqual(winreg.QueryValueEx(k, "PYTHONPATH")[0], PYHOOK + os.pathsep + r"C:\existing")
            subprocess.run(GPUQ + ["install"], env=env, capture_output=True, check=True)  # idempotent
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
                self.assertEqual(winreg.QueryValueEx(k, "PYTHONPATH")[0], PYHOOK + os.pathsep + r"C:\existing")
            r = subprocess.run(GPUQ + ["uninstall"], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
                self.assertEqual(winreg.QueryValueEx(k, "PYTHONPATH")[0], r"C:\existing")
        finally:
            parent = key.rsplit("\\", 1)[0]
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key)
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, parent)


@unittest.skipUnless(WINDOWS, "Windows")
class WindowsCounters(unittest.TestCase):
    def test_instance_names_parse(self):
        from gpuq import winapi

        self.assertEqual(winapi.parse_instance("pid_1234_luid_0x00000000_0x00009C62_phys_0"),
                         (1234, "00000000_00009c62"))
        self.assertEqual(winapi.parse_instance("_Total"), (None, None))

    def test_a_changed_adapter_luid_is_found_again(self):
        # The LUID changes when Windows re-enumerates the adapter (reboot, driver reset).
        from gpuq import winapi

        c = object.__new__(winapi.GpuMemoryCounters)
        c.luid, c._resolved_at = "00000000_00009c62", 0.0
        c.resolve = lambda: "00000000_000096c1"
        rows = [(4, "00000000_000096c1", 3), (42, "00000000_000096c1", 1105), (7, "00000000_0000aaaa", 50)]
        self.assertEqual(c._select(rows), {4: 3, 42: 1105})
        self.assertEqual(c.luid, "00000000_000096c1")
        c.resolve = lambda: self.fail("must not look again while the LUID is present")
        self.assertEqual(c._select(rows), {4: 3, 42: 1105})


@unittest.skipUnless(WINDOWS, "Windows")
class WindowsStop(Base):
    CHILD = ("import sys, time\n"
             "try:\n"
             "    time.sleep(60)\n"
             "except KeyboardInterrupt:\n"
             "    print('saved', flush=True)\n"
             "    sys.exit(5)\n")

    def _running_job(self):
        for _ in range(100):
            js = self.jobs() if os.path.exists(os.path.join(self.home, "queue.db")) else []
            if js and js[0]["child_pid"]:
                return js[0]
            time.sleep(0.1)
        self.fail("job never started")

    def test_cancel_stops_a_run_job_gracefully(self):
        log = os.path.join(self.tmp, "job.log")
        # A hidden console, as the app gives it: Ctrl+Break needs one.
        p = self.spawn(GPUQ + ["run", "--log", log, "--vram", "1G", "--util", "10", "--", sys.executable, "-c",
                               self.CHILD], creationflags=subprocess.CREATE_NO_WINDOW)
        job = self._running_job()
        time.sleep(1.0)  # let the child install its handler
        r = subprocess.run(GPUQ + ["cancel", str(job["id"])], env=self.env, capture_output=True, text=True)
        self.assertIn("stop", r.stdout + r.stderr)
        rc, _, err = self.wait_all([p], timeout=60)[0]
        with open(log) as f:
            text = f.read()
        self.assertEqual(rc, 5, err + "\nlog: " + text)  # KeyboardInterrupt reached the program: it saved and exited
        self.assertIn("saved", text)
        self.assertFalse(process_alive(job["child_pid"]))

    def test_cancel_works_without_a_console(self):
        # Started detached, as an app might: gpuq gives the command a hidden console of its
        # own, attaches to it to send Ctrl+Break, and still passes the command's output on.
        p = self.spawn(GPUQ + ["run", "--vram", "1G", "--util", "10", "--", sys.executable, "-c", self.CHILD],
                       creationflags=subprocess.DETACHED_PROCESS)
        job = self._running_job()
        time.sleep(1.0)
        subprocess.run(GPUQ + ["cancel", str(job["id"])], env=self.env, capture_output=True, text=True)
        rc, out, err = self.wait_all([p], timeout=60)[0]
        self.assertEqual(rc, 5, err)
        self.assertIn("saved", out)

    def test_ctrl_break_to_gpuq_run_is_passed_on(self):
        r = subprocess.run([sys.executable, "-c", BREAK_HELPER] + GPUQ + ["run", "--vram", "1G", "--util", "10", "--",
                                                                        sys.executable, "-c", self.CHILD],
                           env=dict(self.env, BREAK_AFTER="3"), capture_output=True, text=True, timeout=90,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        res = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual(res["rc"], 5, res)
        self.assertIn("saved", res["out"])

    def test_job_object_kills_grandchildren_when_gpuq_dies(self):
        code = ("import subprocess, sys, time\n"
                "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                "print(g.pid, flush=True)\n"
                "time.sleep(60)\n")
        p = self.spawn(GPUQ + ["run", "--vram", "1G", "--util", "10", "--", sys.executable, "-c", code])
        grandchild = int(p.stdout.readline())
        self.assertTrue(process_alive(grandchild))
        p.kill()
        p.communicate()
        time.sleep(1.0)
        self.assertFalse(process_alive(grandchild))


class Telemetry(Base):
    """GPU-wide samples for the app's long chart ranges."""

    def test_passes_record_at_most_one_sample_per_interval_and_drop_old_ones(self):
        from unittest import mock

        with mock.patch.dict(os.environ, GPUQ_HOME=self.home, GPUQ_FAKE_GPU=self.env["GPUQ_FAKE_GPU"]):
            from gpuq import client, db

            q = client.Queue(db.DB(os.path.join(self.home, "queue.db")))
            with q.db.tx() as c:  # one sample from 26 h ago, older than what is kept
                c.execute("INSERT INTO gpu_samples (ts, util) VALUES (?, 1)", (time.time() - 26 * 3600,))
            for _ in range(3):
                q.schedule_pass()
            rows = q.gpu_history(0)
            q.db.close()
        self.assertEqual(len(rows), 1, rows)  # three passes within 5 s: one sample; the old one dropped
        ts, _util, used, queued, _temp, _power = rows[0]
        self.assertEqual((used, queued), (1536, 0))
        self.assertAlmostEqual(ts, time.time(), delta=5)


class Energy(Base):
    """GPU energy per day and per job, and what it costs."""

    def setUp(self):
        super().setUp()
        self.fake = os.path.join(self.tmp, "gpu.json")
        self.sleepers = []

    def tearDown(self):
        for p in self.sleepers:
            p.kill()
            p.wait()
        super().tearDown()

    def gpu(self, **kw):
        with open(self.fake, "w") as f:
            json.dump(dict({"total_mb": 12288, "used_mb": 1536}, **kw), f)

    def queue(self):
        from gpuq import client, db

        return client.Queue(db.DB(os.path.join(self.home, "queue.db")))

    def running_job(self, q, name):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.sleepers.append(p)
        jid = q.submit(name=name, cmd="x", source="run", vram_mb=1024, util=50, time_s=60, exclusive=False,
                       pid=p.pid)
        with q.db.tx() as c:
            c.execute("UPDATE jobs SET state='running', start_ts=? WHERE id=?", (time.time() - 600, jid))
        return jid, p.pid

    @staticmethod
    def next_tick():
        time.sleep(0.05)  # a reading at the same instant as the last one counted waits for the next pass

    def energy(self, q, jid):
        return q.db.job(jid)["energy_j"] or 0.0

    def test_counter_energy_goes_to_the_day_and_to_running_jobs_by_their_gpu_use(self):
        from unittest import mock

        with mock.patch.dict(os.environ, GPUQ_HOME=self.home, GPUQ_FAKE_GPU="@" + self.fake):
            self.gpu(energy_mj=5_000_000)
            q = self.queue()
            q.schedule_pass()  # the first reading: nothing to count yet
            a, pa = self.running_job(q, "a")
            b, pb = self.running_job(q, "b")
            procs, util = {str(pa): 1000, str(pb): 1000}, {str(pa): 75, str(pb): 25}
            self.gpu(energy_mj=5_000_000 + 3_600_000, procs=procs, proc_util=util)  # 3600 J = 1 Wh
            self.next_tick()
            q.schedule_pass()
            self.assertAlmostEqual(self.energy(q, a), 2700, delta=1)
            self.assertAlmostEqual(self.energy(q, b), 900, delta=1)
            self.gpu(energy_mj=1_000_000, procs=procs, proc_util=util)  # the driver restarted: so did the counter
            self.next_tick()
            q.schedule_pass()
            self.assertAlmostEqual(self.energy(q, a), 2700 + 750, delta=1)
            with q.db.tx() as c:  # both end; the GPU keeps drawing power
                c.execute("UPDATE jobs SET state='done', end_ts=? WHERE id IN (?, ?)", (time.time(), a, b))
            self.gpu(energy_mj=1_000_000 + 7_200_000)
            self.next_tick()
            q.schedule_pass()
            en = q.energy_summary()
            q.db.close()
        for key in ("today", "month", "total"):
            self.assertAlmostEqual(en[key]["gpu_j"], 3600 + 1000 + 7200, delta=1)
            self.assertAlmostEqual(en[key]["jobs_j"], 3600 + 1000, delta=1)

    def test_a_reading_older_than_the_last_one_counted_is_ignored(self):
        from unittest import mock

        from gpuq import client

        with mock.patch.dict(os.environ, GPUQ_HOME=self.home, GPUQ_FAKE_GPU="@" + self.fake):
            self.gpu(energy_mj=9_000_000)
            q = self.queue()
            old = q.probe.snapshot()  # one client reads the GPU...
            old.energy_mj = 8_000_000
            q.schedule_pass()  # ...another reads it later and counts first
            self.gpu(energy_mj=9_000_000 + 360_000)
            self.next_tick()
            q.schedule_pass()
            with q.db.tx() as c:  # the first one's older reading then arrives: not a counter reset
                client._account_energy(c, old, [], {})
            self.gpu(energy_mj=9_000_000 + 720_000)
            self.next_tick()
            q.schedule_pass()
            self.assertAlmostEqual(q.energy_summary()["total"]["gpu_j"], 720, delta=1)
            q.db.close()

    def test_a_reading_stamped_later_but_read_earlier_is_not_a_counter_restart(self):
        # Two clients read the GPU at almost the same moment, outside the lock: the one whose
        # counter is a little lower can carry the later time and be counted second. That is
        # no driver restart: counting it as one added the whole counter (megajoules) each time.
        from unittest import mock

        from gpuq import client

        with mock.patch.dict(os.environ, GPUQ_HOME=self.home, GPUQ_FAKE_GPU="@" + self.fake):
            self.gpu(energy_mj=9_000_000_000, power_limit_w=220)  # 9 MJ since the driver loaded
            q = self.queue()
            q.schedule_pass()
            self.gpu(energy_mj=9_000_360_000, power_limit_w=220)
            self.next_tick()
            q.schedule_pass()  # 360 J
            late = q.probe.snapshot()
            late.energy_mj, late.ts = 9_000_359_990, time.time() + 0.01
            with q.db.tx() as c:
                client._account_energy(c, late, [], {})
            self.assertAlmostEqual(q.energy_summary()["total"]["gpu_j"], 360, delta=1)
            self.gpu(energy_mj=9_000_720_000, power_limit_w=220)
            self.next_tick()
            q.schedule_pass()  # counted from the last reading counted, not from the stale one
            self.assertAlmostEqual(q.energy_summary()["total"]["gpu_j"], 720, delta=1)
            self.gpu(energy_mj=10_000_000, power_limit_w=220)  # a real restart (far below): counted from 0
            self.next_tick()
            q.schedule_pass()
            self.assertAlmostEqual(q.energy_summary()["total"]["gpu_j"], 720 + 10_000, delta=1)
            q.db.close()

    def test_no_pass_counts_more_than_the_gpu_can_draw(self):
        from unittest import mock

        with mock.patch.dict(os.environ, GPUQ_HOME=self.home, GPUQ_FAKE_GPU="@" + self.fake):
            self.gpu(energy_mj=1_000_000, power_limit_w=200)
            q = self.queue()
            q.schedule_pass()
            self.gpu(energy_mj=1_000_000 + 50_000_000_000, power_limit_w=200)  # 50 MJ in a moment: impossible
            self.next_tick()
            q.schedule_pass()
            self.assertAlmostEqual(q.energy_summary()["total"]["gpu_j"], 1.5 * 200 * 60, delta=1)
            q.db.close()

    def stage_bad_hours(self, q):
        """Two hours a gpuq up to rc3 filled with whole counters, and a job that ran in both:
        hour ``h`` (two hours ago) has the GPU's power samples (10 W idle, 210 W busy, half
        the time each: 396 kJ); hour ``old`` (three days ago) has only the job's GPU-Util
        samples (50 %: 10 + 2 W/% * 50 = 110 W by the model fitted on the power samples)."""
        from gpuq.energy import day_of, hour_start

        now = time.time()
        h, old = hour_start(now) - 7200, hour_start(now - 3 * 86400)
        jid = q.submit(name="t", cmd="x", source="run", vram_mb=1024, util=50, time_s=60, exclusive=False)
        with q.db.tx() as c:
            c.executemany("INSERT INTO gpu_samples (ts, util, used_mb, queued_mb, temp_c, power_w) VALUES (?,?,0,0,40,?)",
                          [(h + t, 100 if (t // 5) % 2 else 0, 210.0 if (t // 5) % 2 else 10.0) for t in range(0, 3600, 5)])
            c.execute("UPDATE jobs SET state='done', start_ts=?, end_ts=?, energy_j=? WHERE id=?",
                      (old, h + 3600, 90e6, jid))
            for start in (old, h):
                c.executemany("INSERT INTO job_samples (job_id, ts, vram_mb, sm_util, gpu_util) VALUES (?,?,1024,50,50)",
                              [(jid, start + t) for t in range(0, 3600, 2)])
                c.execute("INSERT INTO energy_hours (hour, gpu_j, jobs_j) VALUES (?, 45e6, 44e6)", (start,))
                c.execute("INSERT INTO energy_days (day, gpu_j, jobs_j) VALUES (?, 45.5e6, 44e6)"
                          " ON CONFLICT(day) DO UPDATE SET gpu_j = gpu_j + 45.5e6, jobs_j = jobs_j + 44e6", (day_of(start),))
        return jid, h, old

    def test_hours_holding_more_than_the_gpu_can_draw_are_rebuilt_from_the_samples(self):
        from unittest import mock

        from gpuq import energy_repair
        from gpuq.energy import day_of

        with mock.patch.dict(os.environ, GPUQ_HOME=self.home, GPUQ_FAKE_GPU="@" + self.fake):
            self.gpu(power_limit_w=220)
            q = self.queue()
            jid, h, old = self.stage_bad_hours(q)
            env = dict(self.env, GPUQ_FAKE_GPU="@" + self.fake)
            r = subprocess.run(GPUQ + ["energy", "--repair", "--dry-run"], env=env, capture_output=True, text=True,
                               timeout=60)
            self.assertIn("2 hours held more than the GPU can draw at 220 W; they would be rebuilt", r.stdout)
            self.assertIn("%s  12.6 kWh -> 249 Wh" % day_of(h), r.stdout)  # (the day's other 0.5 MJ stays)
            self.assertEqual(q.db.conn.execute("SELECT gpu_j FROM energy_hours WHERE hour=?", (h,)).fetchone()[0], 45e6)
            with q.db.tx() as c:
                out = energy_repair.repair(c, 220.0)
            hours = dict(q.db.conn.execute("SELECT hour, gpu_j FROM energy_hours").fetchall())
            self.assertAlmostEqual(hours[h], 396e3, delta=2e3)  # the power samples
            self.assertAlmostEqual(hours[old], 396e3, delta=2e3)  # the model, from the job's GPU-Util
            self.assertAlmostEqual(out["scale"], 1.0)  # (no hour counted right to scale it to)
            days = dict(q.db.conn.execute("SELECT day, gpu_j FROM energy_days").fetchall())
            self.assertAlmostEqual(days[day_of(h)], 0.5e6 + 396e3, delta=2e3)  # what else the day held stays
            # the job: the whole of both hours (it was alone), not the counters
            self.assertAlmostEqual(self.energy(q, jid), 2 * 396e3, delta=5e3)
            r = subprocess.run(GPUQ + ["energy", "--repair"], env=env, capture_output=True, text=True, timeout=60)
            self.assertIn("nothing to repair", r.stdout)
            q.db.close()

    def test_a_repair_gives_cpu_only_jobs_no_gpu_energy(self):
        from unittest import mock

        from gpuq import energy_repair

        with mock.patch.dict(os.environ, GPUQ_HOME=self.home, GPUQ_FAKE_GPU="@" + self.fake):
            self.gpu(power_limit_w=220)
            q = self.queue()
            jid, h, old = self.stage_bad_hours(q)
            # A CPU-only job beside it, sampled as an older gpuq did (the whole GPU's GPU-Util), and
            # no per-process readings: the GPU's energy would be split between the two.
            cpu = q.submit(name="c", cmd="x", source="run", vram_mb=None, util=0, time_s=60, exclusive=False, gpu=False)
            with q.db.tx() as c:
                c.execute("UPDATE jobs SET state='done', start_ts=?, end_ts=? WHERE id=?", (old, h + 3600, cpu))
                c.execute("UPDATE job_samples SET sm_util=NULL WHERE job_id=?", (jid,))
                for start in (old, h):
                    c.executemany("INSERT INTO job_samples (job_id, ts, vram_mb, sm_util, gpu_util) VALUES (?,?,0,NULL,50)",
                                  [(cpu, start + t) for t in range(0, 3600, 2)])
            with q.db.tx() as c:
                energy_repair.repair(c, 220.0)
            self.assertEqual(self.energy(q, cpu), 0.0)
            self.assertAlmostEqual(self.energy(q, jid), 2 * 396e3, delta=5e3)
            q.db.close()

    def test_a_whole_counter_added_by_an_older_gpuq_is_taken_back_as_energy_is_counted(self):
        from unittest import mock

        from gpuq.energy import day_of, hour_start

        with mock.patch.dict(os.environ, GPUQ_HOME=self.home, GPUQ_FAKE_GPU="@" + self.fake):
            self.gpu(energy_mj=9_000_000_000, power_limit_w=220, power_w=30)
            q = self.queue()
            q.schedule_pass()
            now = time.time()
            with q.db.tx() as c:  # what a gpuq up to rc3, still running, adds: the whole counter
                c.execute("INSERT INTO energy_hours (hour, gpu_j, jobs_j) VALUES (?, 9e6, 0) ON CONFLICT(hour)"
                          " DO UPDATE SET gpu_j = gpu_j + 9e6", (hour_start(now),))
                c.execute("INSERT INTO energy_days (day, gpu_j, jobs_j) VALUES (?, 9e6, 0) ON CONFLICT(day)"
                          " DO UPDATE SET gpu_j = gpu_j + 9e6", (day_of(now),))
            self.gpu(energy_mj=9_000_036_000, power_limit_w=220, power_w=30)
            self.next_tick()
            q.schedule_pass()
            hour = q.db.conn.execute("SELECT gpu_j FROM energy_hours WHERE hour=?", (hour_start(now),)).fetchone()[0]
            day = q.db.conn.execute("SELECT gpu_j FROM energy_days WHERE day=?", (day_of(now),)).fetchone()[0]
            self.assertLess(hour, 220 * 3600)
            self.assertAlmostEqual(day, hour, delta=1)
            q.db.close()

    def test_energy_is_kept_per_hour_too_and_hours_add_up_to_the_day(self):
        from unittest import mock

        from gpuq.energy import day_of, hour_start

        with mock.patch.dict(os.environ, GPUQ_HOME=self.home, GPUQ_FAKE_GPU="@" + self.fake):
            self.gpu(energy_mj=1_000_000)
            q = self.queue()
            with q.db.tx() as c:  # counted before there were hours (or by a gpuq that keeps days only)
                c.execute("INSERT INTO energy_days (day, gpu_j, jobs_j) VALUES (?, 5000, 1200)", (day_of(time.time()),))
            q.schedule_pass()
            self.gpu(energy_mj=1_000_000 + 1_800_000)
            self.next_tick()
            q.schedule_pass()
            hours = q.energy_hours(time.time() - 86400)
            day = q.energy_days(1)[0]
            q.db.close()
        self.assertAlmostEqual(sum(h[1] for h in hours), day["gpu_j"], delta=0.01)
        self.assertAlmostEqual(day["gpu_j"], 5000 + 1800, delta=1)
        self.assertAlmostEqual(sum(h[2] for h in hours), 1200, delta=0.01)
        self.assertEqual(hours[-1][0], hour_start(time.time()))

    def test_without_a_counter_power_is_integrated_over_short_gaps_only(self):
        from unittest import mock

        with mock.patch.dict(os.environ, GPUQ_HOME=self.home, GPUQ_FAKE_GPU="@" + self.fake):
            self.gpu(power_w=200)
            q = self.queue()
            self.next_tick()
            q.schedule_pass()
            t0 = time.time()
            time.sleep(0.5)
            self.next_tick()
            q.schedule_pass()
            got = q.energy_summary()["today"]["gpu_j"]
            self.assertGreater(got, 200 * 0.4)
            self.assertLess(got, 200 * (time.time() - t0 + 0.2))
            with q.db.tx() as c:  # nothing measured for two minutes: that span is unknown, not guessed
                c.execute("UPDATE queue_state SET value=? WHERE key='energy_ts'", (repr(time.time() - 120),))
            self.next_tick()
            q.schedule_pass()
            self.assertAlmostEqual(q.energy_summary()["today"]["gpu_j"], got, delta=0.01)
            q.db.close()

    def test_cli_shows_energy_and_cost(self):
        self.env["GPUQ_FAKE_GPU"] = json.dumps({"total_mb": 12288, "used_mb": 1536, "power_w": 200})
        env = dict(self.env, PYTHONIOENCODING="utf-8")
        run = lambda *a: subprocess.run(GPUQ + list(a), env=env, capture_output=True, encoding="utf-8",  # noqa: E731
                                        timeout=60)
        r = run("config", "energy_price=0.25", "currency=€")
        self.assertIn('"€"', r.stdout)
        r = run("run", "--name", "short", "--vram", "1G", "--util", "10", "--time", "10s", "--",
                sys.executable, "-c", "import time; time.sleep(1.5)")
        self.assertEqual(r.returncode, 0, r.stderr)
        job = json.loads(run("history", "--json").stdout)[0]
        self.assertGreater(job["energy_j"], 100)  # about 200 W for 1.5 s
        self.assertLess(job["energy_j"], 200 * 10)
        self.assertIn("Wh", run("history").stdout)
        self.assertIn("energy (GPU board): today", run("status").stdout)
        out = run("energy").stdout
        self.assertIn("COST", out)
        self.assertIn("€", out)


class ChartHelpers(unittest.TestCase):
    """The Monitor page's pure helpers (no GTK needed)."""

    def test_buckets_sit_on_multiples_of_their_width_and_leave_gaps(self):
        from gpuq.gui.timeseries import bucket_means

        rows = [(100, 10, None), (110, 20, 4), (125, 30, 6), (300, 40, None), (305, 50, 1)]
        out = bucket_means(rows, 60)
        # 60-120 -> middle 90 (mean of 10 and 20); 120-180 -> 150; 300-360 is the newest: it
        # ends at its latest sample (305). Nothing from 180 to 300: no point there.
        self.assertEqual(out, [(90, 15.0, 4.0), (150, 30.0, 6.0), (305, 45.0, 1.0)])
        self.assertEqual(bucket_means([], 60), [])

    def test_overlapping_jobs_get_separate_lanes(self):
        from gpuq.gui.timeseries import assign_lanes

        spans = [(0, 10), (5, 15), (12, 20), (16, 30), (6, 7)]
        self.assertEqual(assign_lanes(spans, 1, 4), [0, 1, 0, 1, 2])
        self.assertEqual(assign_lanes(spans, 1, 2), [0, 1, 0, 1, 0])  # past the last lane: shares one
        self.assertEqual(assign_lanes([(0, 10), (10.5, 20)], 1, 4), [0, 1])  # too close to share a lane

    def test_energy_and_money_formats(self):
        from gpuq import energy as e

        self.assertEqual(e.fmt_energy(3600 * 4.2), "4.2 Wh")
        self.assertEqual(e.fmt_energy(3600 * 420), "420 Wh")
        self.assertEqual(e.fmt_energy(3.6e6 * 1.236), "1.24 kWh")
        self.assertEqual(e.fmt_energy(3.6e6 * 18.64), "18.6 kWh")
        self.assertEqual(e.fmt_money(3.6, "$"), "$3.60")
        self.assertEqual(e.fmt_money(12.4, "kr"), "12.40 kr")
        self.assertEqual(e.fmt_money(0.004, "€"), "< €0.01")
        self.assertEqual(e.fmt_energy_cost(3.6e6, {"energy_price": 0.15, "currency": "$"}), "1.00 kWh · $0.15")
        self.assertEqual(e.fmt_energy_cost(3.6e6, {"energy_price": 0, "currency": "$"}), "1.00 kWh")

    def test_spans_split_by_the_hour_and_chart_slots(self):
        from gpuq import energy as e

        h = e.hour_start(time.mktime((2026, 12, 8, 14, 0, 0, 0, 0, -1)))
        self.assertEqual(e.hour_start(h + 1799.5), h)
        self.assertEqual(e.split_hours(h - 900, h + 2700), [(h - 3600, 0.25), (h, 0.75)])
        now = h + 600
        hours = e.hour_slots([(h, 7200, 3600), (h - 7200, 1800, 0)], 24, now)
        self.assertEqual(len(hours), 24)
        self.assertEqual((hours[-1].start, hours[-1].jobs_j, hours[-1].other_j, hours[-1].current), (h, 3600, 3600, True))
        self.assertEqual((hours[-3].jobs_j, hours[-3].other_j), (0, 1800))
        self.assertIsNone(hours[-2].jobs_j)  # nothing recorded
        self.assertEqual(hours[-1].when, "14:00–15:00")
        self.assertEqual(hours[0].when, "yesterday 15:00–16:00")
        self.assertEqual([s.axis for s in hours if s.axis], ["18:00", "00:00", "06:00", "12:00"])
        days = e.day_slots([("2026-12-08", 3.6e6, 1.8e6), ("2026-12-01", 100, 0)], 30, now)
        self.assertEqual((len(days), days[-1].axis, days[-1].other_j, days[-1].current), (30, "Today", 1.8e6, True))
        self.assertEqual(days[-8].when, "Tue Dec 1")
        self.assertEqual(days[-8].axis, "Dec 1")
        self.assertEqual(e.day_of(days[0].start), "2026-11-09")
        week = e.day_slots([], 7, now)
        self.assertEqual([s.axis for s in week], ["Wed", "Thu", "Fri", "Sat", "Sun", "Mon", "Today"])
        self.assertEqual((e.step_decimals(0.25), e.step_decimals(0.002), e.step_decimals(50)), (2, 3, 0))
        self.assertEqual(e.fmt_money_fine(0.0123, "$"), "$0.012")
        self.assertEqual(e.fmt_money_fine(0.42, "€"), "€0.42")

    def test_spans_split_at_local_midnight(self):
        from gpuq.energy import split_days

        midnight = time.mktime((2026, 12, 9, 0, 0, 0, 0, 0, -1))
        self.assertEqual(split_days(midnight - 900, midnight + 300), [("2026-12-08", 0.75), ("2026-12-09", 0.25)])
        self.assertEqual(split_days(midnight + 10, midnight + 20), [("2026-12-09", 1.0)])
        new_year = time.mktime((2027, 1, 1, 0, 0, 0, 0, 0, -1))  # the day after the 31st rolls the month and year
        self.assertEqual(split_days(new_year - 1800, new_year + 1800), [("2026-12-31", 0.5), ("2027-01-01", 0.5)])

    def test_when_text(self):
        from gpuq.gui.timeseries import when_text

        now = time.mktime((2026, 12, 8, 15, 30, 0, 0, 0, -1))
        self.assertEqual(when_text(now - 1, now), "now")
        self.assertEqual(when_text(now - 45, now), "45 s ago")
        self.assertEqual(when_text(now - 600, now), "10 min ago")
        self.assertEqual(when_text(now - 3 * 3600, now), "at 12:30")
        self.assertEqual(when_text(now - 20 * 3600, now), "yesterday 19:30")


class GuiHelpers(unittest.TestCase):
    """Pure helpers of the GTK app; skipped where PyGObject/GTK 4 is missing."""

    @classmethod
    def setUpClass(cls):
        try:
            from gpuq.gui import charts, widgets
        except (ImportError, ValueError) as e:
            raise unittest.SkipTest("GTK 4 / libadwaita not available: %s" % e)
        cls.charts, cls.widgets = charts, widgets

    def test_fixed_ranges_get_dividing_steps(self):
        self.assertEqual(self.charts.fit_step(12), (4, True))     # 12 GB card: 0/4/8/12
        self.assertEqual(self.charts.fit_step(100), (25, True))   # percent
        self.assertEqual(self.charts.fit_step(242)[1], False)     # no exact divisor: nice step, top unlabeled

    def test_time_axis_steps_and_labels(self):
        self.assertEqual(self.charts.time_step(300), 60)
        self.assertEqual(self.charts.time_step(900), 300)
        self.assertEqual(self.charts._fmt_span(120), "2 min")
        self.assertEqual(self.charts._fmt_span(45), "45 s")

    def test_bar_chart_draws_stacks_and_gaps(self):
        import cairo

        chart = self.charts.BarChart("test", lambda v, step: "%g" % v)
        chart.set_bars([self.charts.Bar((None, None), "a", "none", "none"),
                        self.charts.Bar((2.0, 1.0), None, "two and one", "tip"),
                        self.charts.Bar((0.0, 0.004), "c", "a sliver", "tip")])
        seen = []
        chart.on_cursor = seen.append
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 300, 170)
        chart._draw(chart, cairo.Context(surf), 300, 170)
        px, py, pw, ph = chart._plot
        self.assertEqual(chart._slot_at(px + pw / 2), 1)
        self.assertIsNone(chart._slot_at(px - 1))
        chart._set_cursor(1)
        self.assertEqual(seen[-1], "two and one")
        chart.set_bars([])
        chart._draw(chart, cairo.Context(surf), 300, 170)  # the empty state

    def test_a_crosshair_readout_does_not_resize_its_card(self):
        # The Monitor page flows its cards by their natural width: a card that widened
        # with a long readout went to one column, out from under the pointer, and back.
        from gi.repository import Gtk

        card = self.widgets.ChartCard("VRAM", self.charts.TimeChart("test", str))
        card.set_default_readout("now 3.4 GB of 12.0 GB")
        idle = card.measure(Gtk.Orientation.HORIZONTAL, -1)[1]
        card._on_cursor("2.5 GB queued jobs · 0.9 GB not queued · 2 min ago · running a-long-job-name")
        self.assertEqual(card.measure(Gtk.Orientation.HORIZONTAL, -1)[1], idle)

    def test_formatters(self):
        w = self.widgets
        self.assertEqual(w.gb(2048), "2.0 GB")
        self.assertEqual(w.gb(512), "512 MB")
        self.assertEqual(w.dur(72), "1 min 12 s")
        self.assertEqual(w.dur(1680), "28 min")
        self.assertEqual(w.gb(None), "—")


class Launcher(unittest.TestCase):
    def test_bin_gpuq_runs_its_own_checkout(self):
        # The guard on PYTHONPATH imports gpuq as Python starts, from the installed checkout:
        # bin/gpuq of another one (a worktree) must still run its own.
        tmp = tempfile.mkdtemp(prefix="gpuq-test-")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        other = os.path.join(tmp, "other")
        os.makedirs(os.path.join(other, "gpuq"))
        with open(os.path.join(other, "gpuq", "__init__.py"), "w") as f:
            f.write("")
        with open(os.path.join(other, "gpuq", "cli.py"), "w") as f:
            f.write("def main():\n    print('the other checkout')\n    return 0\n")
        with open(os.path.join(other, "sitecustomize.py"), "w") as f:
            f.write("import gpuq.cli\n")
        env = dict(os.environ, PYTHONPATH=other)
        r = subprocess.run(GPUQ + ["--version"], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.startswith("gpuq "), r.stdout)
        # its own checkout's gpuq, loaded by its own guard, is kept (not imported again)
        code = ("import sys, runpy, gpuq\nfirst = gpuq\nsys.argv = ['gpuq', '--version']\n"
                "try:\n    runpy.run_path(%r, run_name='__main__')\nexcept SystemExit:\n    pass\n"
                "print(sys.modules['gpuq'] is first)\n" % GPUQ[1])
        r = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "pyhook")),
                           cwd=tmp, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.stdout.splitlines()[-1:], ["True"], r.stdout + r.stderr)
        # (and the other checkout's launcher runs that one, as before)
        r = subprocess.run([sys.executable, "-c", "import gpuq.cli, sys; sys.exit(gpuq.cli.main())"], env=env,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.stdout, "the other checkout\n")


if __name__ == "__main__":
    unittest.main()
