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
            json.dump({"poll_interval_s": 0.1, "headroom_mb": 512}, f)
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
        p.send_signal(signal.SIGKILL)
        p.communicate()
        time.sleep(0.5)
        self.assertFalse(os.path.exists("/proc/%d" % child) and open("/proc/%d/stat" % child).read().split()[2] != "Z",
                         "child should die with its wrapper (PR_SET_PDEATHSIG)")
        subprocess.run(GPUQ + ["status"], env=self.env, check=True, capture_output=True)  # runs a reaping pass
        self.assertEqual(self.jobs()[0]["state"], "lost")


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
        self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 5)
        conn.execute("SELECT * FROM job_samples").fetchall()
        conn.execute("SELECT queue_pos FROM jobs").fetchall()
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

    def test_v4_database_from_the_windows_port_is_migrated(self):
        path = os.path.join(self.home, "queue.db")
        conn = sqlite3.connect(path)
        conn.executescript("CREATE TABLE jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, cmd TEXT, cwd TEXT,"
                           " source TEXT, state TEXT NOT NULL, priority INTEGER NOT NULL DEFAULT 0,"
                           " exclusive INTEGER NOT NULL DEFAULT 0, vram_mb INTEGER, util INTEGER NOT NULL DEFAULT 100,"
                           " time_s REAL, submit_ts REAL NOT NULL, start_ts REAL, end_ts REAL, pid INTEGER,"
                           " pid_start INTEGER, child_pid INTEGER, child_start INTEGER, exit_code INTEGER,"
                           " cur_vram_mb INTEGER, peak_vram_mb INTEGER, mean_util REAL, torch_peak_mb INTEGER,"
                           " claude INTEGER NOT NULL DEFAULT 0, note TEXT, log_path TEXT, cancel_ts REAL);"
                           "INSERT INTO jobs (name, state, submit_ts) VALUES ('old', 'done', 1);"
                           "PRAGMA user_version=4;")
        conn.close()
        r = self.gpuq("status", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        conn = sqlite3.connect(path)
        self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 5)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
        conn.close()
        self.assertTrue({"queue_pos", "cancel_ts", "log_path"} <= cols, cols)


class Paths(Base):
    def test_repo_path_resolves_through_pyhook_symlink(self):
        # With pyhook on PYTHONPATH, sitecustomize imports gpuq via the pyhook/gpuq symlink
        # before bin/gpuq runs; install/doctor must still use the real repo path.
        r = subprocess.run([sys.executable, "-c", "import gpuq, gpuq.cli as c; print(gpuq.__file__); print(c.PYHOOK)"],
                           env=self.env, capture_output=True, text=True, check=True)
        imported_from, pyhook = r.stdout.split()
        self.assertIn(os.path.join("pyhook", "gpuq"), imported_from)  # the scenario under test
        self.assertEqual(pyhook, PYHOOK)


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


if __name__ == "__main__":
    unittest.main()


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

    def test_formatters(self):
        w = self.widgets
        self.assertEqual(w.gb(2048), "2.0 GB")
        self.assertEqual(w.gb(512), "512 MB")
        self.assertEqual(w.dur(72), "1 min 12 s")
        self.assertEqual(w.dur(1680), "28 min")
        self.assertEqual(w.gb(None), "—")
