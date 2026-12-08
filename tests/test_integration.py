"""End-to-end tests with real processes, a fake GPU and a fake ``torch``.

They exercise the CLI wrapper, the CUDA-init guard (via pyhook/sitecustomize),
reaping of dead owners and cancellation - without needing a GPU.
"""

import json
import os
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
