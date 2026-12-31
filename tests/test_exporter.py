"""``gpuq exporter``: the Prometheus page, its server and the command."""

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpuq import exporter  # noqa: E402
from gpuq.client import Queue  # noqa: E402

GPUQ = [sys.executable, os.path.join(ROOT, "bin", "gpuq")]
MB = 2 ** 20
SAMPLE = re.compile(r'^([a-z_]+)(\{(?:[a-z_]+="(?:[^"\\\n]|\\["\\n])*",?)+\})? (-?[0-9.e+-]+)$')


def parse(text):
    """{'name{labels}': value}; fails on a line that is not the exposition format."""
    out, typed = {}, set()
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            name = line.split()[2]
            assert name not in typed, "%s is there twice" % name
            typed.add(name)
        elif not line.startswith("# HELP "):
            m = SAMPLE.match(line)
            assert m, "not a sample: %r" % line
            assert m.group(1) in typed, "no TYPE before %r" % line
            key = m.group(1) + (m.group(2) or "")
            assert key not in out, "%s is there twice" % key
            out[key] = float(m.group(3))
    return out


class Exporter(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="gpuq-test-", ignore_cleanup_errors=True) \
            if sys.version_info >= (3, 10) else tempfile.TemporaryDirectory(prefix="gpuq-test-")
        self.addCleanup(tmp.cleanup)
        self.home = tmp.name
        with open(os.path.join(self.home, "config.json"), "w") as f:
            json.dump({"poll_interval_s": 0.1, "headroom_mb": 512, "hold_sleep": False}, f)
        env = mock.patch.dict(os.environ, GPUQ_HOME=self.home, GPUQ_FAKE_GPU=json.dumps(
            {"total_mb": 12288, "used_mb": 1536, "util": 40}))
        env.start()
        self.addCleanup(env.stop)

    def add(self, q, **cols):
        cols.setdefault("submit_ts", time.time())
        with q.db.tx() as c:
            return c.execute("INSERT INTO jobs (%s) VALUES (%s)" % (
                ", ".join(cols), ", ".join("?" * len(cols))), list(cols.values())).lastrowid

    def queue(self):
        q = Queue()
        self.addCleanup(q.db.close)
        return q

    def serve(self):
        """An exporter on a free port, its Queue made on the serving thread as in the command."""
        server = exporter.Server(("127.0.0.1", 0))
        t = threading.Thread(target=lambda: server.serve_forever(0.05), daemon=True)
        t.start()

        def stop():
            server.shutdown()
            t.join(10)
            server.server_close()

        self.addCleanup(stop)
        return server, "http://127.0.0.1:%d" % server.server_address[1]

    def test_gpu_and_empty_queue(self):
        m = parse(exporter.render(self.queue()))
        self.assertEqual(m["gpuq_gpu_memory_total_bytes"], 12288 * MB)
        self.assertEqual(m["gpuq_gpu_memory_used_bytes"], 1536 * MB)
        self.assertAlmostEqual(m["gpuq_gpu_utilization_ratio"], 0.4)
        self.assertEqual(m["gpuq_queue_paused"], 0)
        self.assertEqual(m['gpuq_jobs{state="running"}'], 0)
        self.assertEqual(m['gpuq_jobs_finished_total{state="failed"}'], 0)
        self.assertEqual(m["gpuq_policy_headroom_bytes"], 512 * MB)

    def test_jobs(self):
        q = self.queue()
        q.pause()
        now = time.time()
        me = {"pid": os.getpid()}
        run = self.add(q, name="train", state="running", source="run", vram_mb=3000, util=60, start_ts=now, **me)
        wait = self.add(q, name='a "b"\\c\nd', cmd="tool --token hunter2", state="waiting", source="run",
                        vram_mb=1000, util=30, time_s=90, priority=5, **me)
        self.add(q, name="old", state="done", start_ts=now - 60, end_ts=now - 50, exit_code=0, peak_vram_mb=2000)
        bad = self.add(q, name="bad", state="failed", start_ts=now - 40, end_ts=now - 30, exit_code=3)
        text = exporter.render(q, history=1)
        m = parse(text)
        r = '{id="%d",name="train"}' % run
        w = '{id="%d",name="a \\"b\\"\\\\c\\nd"}' % wait
        self.assertEqual(m["gpuq_job_declared_memory_bytes" + r], 3000 * MB)
        self.assertAlmostEqual(m["gpuq_job_started_timestamp_seconds" + r], now, places=2)
        self.assertEqual(m["gpuq_job_position" + w], 1)
        self.assertEqual(m["gpuq_job_priority" + w], 5)
        self.assertEqual(m["gpuq_job_declared_duration_seconds" + w], 90)
        self.assertEqual(m["gpuq_queue_paused"], 1)
        self.assertEqual(m['gpuq_jobs_finished_total{state="done"}'], 1)
        self.assertEqual(m['gpuq_finished_job_exit_code{id="%d",name="bad"}' % bad], 3)
        self.assertNotIn('name="old"', text)  # beyond --history
        self.assertNotIn("hunter2", text)

    def test_server(self):
        server, url = self.serve()
        with urllib.request.urlopen(url + "/metrics", timeout=20) as r:
            self.assertEqual(r.headers["Content-Type"], exporter.CONTENT_TYPE)
            self.assertIn("gpuq_queue_paused", parse(r.read().decode("utf-8")))
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(url + "/nope", timeout=20)
        self.assertEqual(e.exception.code, 404)
        e.exception.close()
        with self.assertRaises(OSError):  # the port is taken, on Windows too
            exporter.Server(server.server_address[:2])

    def test_a_failed_scrape_says_so_and_the_next_one_works(self):
        _, url = self.serve()
        with mock.patch.object(exporter, "render", side_effect=RuntimeError("no luck")), \
                mock.patch.object(sys, "stderr"):
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(url + "/metrics", timeout=20)
        self.assertEqual(e.exception.code, 500)
        self.assertIn(b"no luck", e.exception.read())
        e.exception.close()
        with urllib.request.urlopen(url + "/metrics", timeout=20) as r:
            self.assertEqual(r.status, 200)

    def test_listen(self):
        self.assertEqual(exporter.parse_listen("0.0.0.0:80"), ("0.0.0.0", 80))
        self.assertEqual(exporter.parse_listen("9000"), ("127.0.0.1", 9000))
        self.assertEqual(exporter.parse_listen("[::1]:9000"), ("::1", 9000))
        for bad in ("localhost", "host:", "host:x", "host:70000"):
            with self.assertRaises(ValueError):
                exporter.parse_listen(bad)

    def test_command(self):
        def run(*args):
            return subprocess.run(GPUQ + ["exporter"] + list(args), capture_output=True, text=True, timeout=60)

        once = run("--once")
        self.assertEqual(once.returncode, 0, once.stderr)
        self.assertIn("gpuq_gpu_memory_total_bytes", parse(once.stdout))
        bad = run("--listen", "nowhere")
        self.assertEqual(bad.returncode, 2)
        self.assertIn("nowhere", bad.stderr)


if __name__ == "__main__":
    unittest.main()
