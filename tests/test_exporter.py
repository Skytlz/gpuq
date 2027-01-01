"""``gpuq exporter``: the Prometheus page, its server and the command."""

import json
import os
import re
import socket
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

from gpuq import exporter, nvml  # noqa: E402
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
            {"total_mb": 12288, "used_mb": 1536, "util": 40}), GPUQ_FAKE_HOST=json.dumps(
            {"ncpu": 16, "busy": 4, "mem_total_mb": 65536, "mem_avail_mb": 61440}))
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
        self.assertEqual(m["gpuq_gpu_vram_total_bytes"], 12288 * MB)
        self.assertEqual(m["gpuq_gpu_vram_used_bytes"], 1536 * MB)
        self.assertAlmostEqual(m["gpuq_gpu_utilization_ratio"], 0.4)
        self.assertEqual(m["gpuq_queue_paused"], 0)
        self.assertEqual(m['gpuq_jobs{state="running"}'], 0)
        self.assertEqual(m['gpuq_jobs_finished{state="failed"}'], 0)
        self.assertEqual(m["gpuq_policy_vram_headroom_bytes"], 512 * MB)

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
        self.assertEqual(m["gpuq_job_declared_vram_bytes" + r], 3000 * MB)
        self.assertAlmostEqual(m["gpuq_job_started_timestamp_seconds" + r], now, places=2)
        self.assertEqual(m["gpuq_job_position" + w], 1)
        self.assertEqual(m["gpuq_job_priority" + w], 5)
        self.assertEqual(m["gpuq_job_declared_duration_seconds" + w], 90)
        self.assertEqual(m["gpuq_queue_paused"], 1)
        self.assertAlmostEqual(m["gpuq_queue_paused_since_timestamp_seconds"], now, delta=10)
        self.assertEqual(m['gpuq_jobs_finished{state="done"}'], 1)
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
                mock.patch.object(sys, "stderr") as err:
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(url + "/metrics", timeout=20)
        self.assertEqual(e.exception.code, 500)
        self.assertNotIn(b"no luck", e.exception.read())  # it can hold paths: not for the client
        self.assertIn("no luck", str(err.mock_calls))
        e.exception.close()
        with urllib.request.urlopen(url + "/metrics", timeout=20) as r:
            self.assertEqual(r.status, 200)

    def test_a_gpu_that_cannot_be_read_has_no_values(self):
        q = self.queue()
        with mock.patch.dict(os.environ, GPUQ_FAKE_GPU="not json"):
            m = parse(exporter.render(q))
        self.assertEqual(m["gpuq_gpu_probe_ok"], 0)
        for name in ("vram_total_bytes", "vram_used_bytes", "vram_external_bytes", "energy_joules"):
            self.assertNotIn("gpuq_gpu_" + name, m)
        self.assertNotIn("gpuq_jobs_energy_joules", m)
        m = parse(exporter.render(q))  # the same probe, readable again
        self.assertEqual(m["gpuq_gpu_probe_ok"], 1)
        self.assertEqual(m["gpuq_gpu_vram_used_bytes"], 1536 * MB)

    def test_a_running_job_has_no_memory_value_while_the_gpu_cannot_be_read(self):
        q = self.queue()
        run = self.add(q, name="train", state="running", start_ts=time.time(), pid=os.getpid(),
                       vram_mb=3000, cur_vram_mb=3000, peak_vram_mb=3000)
        tags = '{id="%d",name="train"}' % run
        with mock.patch.dict(os.environ, GPUQ_FAKE_GPU="not json"):
            m = parse(exporter.render(q))
        self.assertNotIn("gpuq_job_vram_bytes" + tags, m)
        self.assertEqual(m["gpuq_job_vram_peak_bytes" + tags], 3000 * MB)
        self.assertIn("gpuq_job_vram_bytes" + tags, parse(exporter.render(q)))  # readable again

    def test_an_exporter_started_before_the_driver_recovers(self):
        good = mock.Mock()
        good.snapshot.side_effect = lambda: nvml.GpuSnapshot(source="nvml", total_mb=12288, used_mb=500)
        clock = mock.Mock(wraps=time, monotonic=mock.Mock(return_value=1000.0))
        os.environ.pop("GPUQ_FAKE_GPU")  # (setUp's patch puts it back)
        for smi, before in ((None, "none"), ("nvidia-smi", "smi")):
            probe = nvml.Probe(0)
            with mock.patch.object(nvml, "time", clock), mock.patch.object(nvml.shutil, "which", return_value=smi), \
                    mock.patch.object(nvml, "_smi_snapshot", return_value=nvml.GpuSnapshot(source="smi")), \
                    mock.patch.object(nvml, "_Nvml", side_effect=nvml.NvmlError("no driver")) as init:
                self.assertEqual(probe.snapshot().source, before)
                self.assertIn("no driver", probe.error)
                init.side_effect, init.return_value = None, good
                self.assertEqual(probe.snapshot().source, before)  # not at every reading
                self.assertEqual(init.call_count, 1)
                clock.monotonic.return_value += nvml.NVML_RETRY_S
                self.assertEqual(probe.snapshot().source, "nvml")
                self.assertIsNone(probe.error)
                clock.monotonic.return_value += nvml.NVML_RETRY_S
                probe.snapshot()
                self.assertEqual(init.call_count, 2)  # and not again once it works

    def test_cpu_only_jobs_have_cores_and_ram_and_nothing_of_the_gpu(self):
        q = self.queue()
        now = time.time()
        cols = dict(cur_vram_mb=0, peak_vram_mb=0, mean_util=0, energy_j=0, peak_mem_mb=900)
        ids = {}
        for gpu, run, old in ((0, "run0", "old0"), (1, "run1", "old1")):
            ids[run] = self.add(q, name=run, state="running", gpu=gpu, vram_mb=0, util=0, cpus=2.5, mem_mb=1024,
                                cur_cpus=1.5, cur_mem_mb=800, start_ts=now - 60, pid=os.getpid(), **cols)
            ids[old] = self.add(q, name=old, state="done", gpu=gpu, start_ts=now - 90, end_ts=now - 70, **cols)
        ids["wait"] = self.add(q, name="wait", state="waiting", gpu=0, vram_mb=0, util=0, pid=os.getpid())
        q.pause()
        with q.db.tx() as c:
            for run in ("run0", "run1"):
                c.execute("INSERT INTO job_samples (job_id, ts, gpu_util) VALUES (?, ?, 50)", (ids[run], now - 30))
        m = parse(exporter.render(q))

        def tags(name):
            return '{id="%d",name="%s"}' % (ids[name], name)

        for gpu in (0, 1):
            run, old = tags("run%d" % gpu), tags("old%d" % gpu)
            self.assertEqual(m["gpuq_job_info" + run[:-1] + ',state="running",source="",gpu="%d"}' % gpu], 1)
            self.assertEqual(m["gpuq_finished_job_info" + old[:-1] + ',state="done",source="",gpu="%d"}' % gpu], 1)
            there = self.assertIn if gpu else self.assertNotIn
            for name in ("declared_vram_bytes", "declared_utilization_ratio", "vram_bytes", "vram_peak_bytes",
                         "utilization_ratio", "energy_joules"):
                there("gpuq_job_" + name + run, m)
            for name in ("vram_peak_bytes", "utilization_ratio", "energy_joules"):
                there("gpuq_finished_job_" + name + old, m)
            self.assertEqual(m["gpuq_job_declared_cpus" + run], 2.5)
            self.assertEqual(m["gpuq_job_declared_ram_bytes" + run], 1024 * MB)
            for name in ("gpuq_job_cpus", "gpuq_job_ram_bytes", "gpuq_job_ram_peak_bytes"):
                self.assertIn(name + run, m)
            self.assertEqual(m["gpuq_finished_job_ram_peak_bytes" + old], 900 * MB)
        self.assertEqual(m["gpuq_job_declared_cpus" + tags("wait")], 1)  # what the scheduler counts with
        self.assertNotIn("gpuq_job_declared_ram_bytes" + tags("wait"), m)

    def test_the_computer(self):
        q = self.queue()
        m = parse(exporter.render(q))
        self.assertEqual(m["gpuq_host_cpus"], 16)
        self.assertEqual(m["gpuq_host_cpus_cap"], 14)
        self.assertEqual(m["gpuq_host_ram_total_bytes"], 65536 * MB)
        self.assertEqual(m["gpuq_host_ram_used_bytes"], 4096 * MB)
        self.assertEqual(m["gpuq_policy_cpu_cap"], 0)
        self.assertEqual(m["gpuq_policy_ram_headroom_bytes"], 4096 * MB)
        with mock.patch.object(Queue, "_host_status", return_value=None):  # can't be read here
            self.assertFalse([k for k in parse(exporter.render(q)) if k.startswith("gpuq_host_")])

    def test_finished_jobs_are_a_gauge(self):
        q = self.queue()
        job = self.add(q, state="lost", end_ts=time.time())
        text = exporter.render(q)
        self.assertIn("# TYPE gpuq_jobs_finished gauge", text)
        self.assertEqual(parse(text)['gpuq_jobs_finished{state="lost"}'], 1)
        q.finish(job, exit_code=0)  # it was not lost after all
        m = parse(exporter.render(q))
        self.assertEqual((m['gpuq_jobs_finished{state="lost"}'], m['gpuq_jobs_finished{state="done"}']), (0, 1))

    def test_energy_is_a_gauge(self):
        q = self.queue()
        with q.db.tx() as c:
            c.execute("INSERT INTO energy_days (day, gpu_j, jobs_j) VALUES ('2026-01-01', 500, 200)")
        text = exporter.render(q)  # a repair can lower it, which a counter must not do
        self.assertIn("# TYPE gpuq_gpu_energy_joules gauge\ngpuq_gpu_energy_joules 500.0\n", text)
        self.assertIn("# TYPE gpuq_jobs_energy_joules gauge\ngpuq_jobs_energy_joules 200.0\n", text)

    def test_utilization_of_a_running_job(self):
        q = self.queue()
        now = time.time()
        run = self.add(q, name="train", state="running", start_ts=now - 60, pid=os.getpid())
        with q.db.tx() as c:
            for ago, sm, gpu in ((30, 80, 90), (20, None, 60)):
                c.execute("INSERT INTO job_samples (job_id, ts, vram_mb, sm_util, gpu_util) VALUES (?, ?, 1, ?, ?)",
                          (run, now - ago, sm, gpu))
        m = parse(exporter.render(q))  # (the scrape adds a sample of its own: 40)
        self.assertAlmostEqual(m['gpuq_job_utilization_ratio{id="%d",name="train"}' % run], 0.6)

    def test_parked_jobs_count_once(self):
        q = self.queue()
        self.add(q, state="waiting", pid=os.getpid())
        self.add(q, state="waiting", parked_ts=time.time())
        q.pause()
        m = parse(exporter.render(q))
        self.assertEqual(sum(v for k, v in m.items() if k.startswith("gpuq_jobs{")), 2)
        self.assertEqual(m["gpuq_jobs_parked"], 1)

    def test_a_home_that_cannot_be_used_is_reported(self):
        _, url = self.serve()
        blocked = os.path.join(self.home, "file")
        open(blocked, "w").close()
        with mock.patch.dict(os.environ, GPUQ_HOME=os.path.join(blocked, "home")), \
                mock.patch.object(sys, "stderr") as err:
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(url + "/metrics", timeout=20)
        self.assertEqual(e.exception.code, 500)
        e.exception.close()
        self.assertIn("scrape failed", str(err.mock_calls))

    def test_device_index_applies_without_a_restart(self):
        server, url = self.serve()
        for index in (0, 1):
            with open(os.path.join(self.home, "config.json"), "w") as f:
                json.dump({"device_index": index}, f)
            urllib.request.urlopen(url + "/metrics", timeout=20).close()
            self.assertEqual(server.queue.probe.index, index)

    def test_a_slow_client_does_not_block_the_others(self):
        server, url = self.serve()
        with socket.create_connection(server.server_address[:2], timeout=20) as slow:
            slow.sendall(b"GET /metrics HTTP/1.1\r\nX: ")  # and never the rest
            time.sleep(0.2)
            with urllib.request.urlopen(url + "/metrics", timeout=5) as r:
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
        self.assertIn("gpuq_gpu_vram_total_bytes", parse(once.stdout))
        q = self.queue()
        self.add(q, name="t\u00e4glich", state="done", end_ts=time.time())
        raw = subprocess.run(GPUQ + ["exporter", "--once"], stdout=subprocess.PIPE, timeout=60,
                             env=dict(os.environ, PYTHONIOENCODING="latin-1")).stdout
        self.assertIn("t\u00e4glich", raw.decode("utf-8"))  # whatever the console's encoding
        self.assertNotIn(b"\r", raw)
        bad = run("--listen", "nowhere")
        self.assertEqual(bad.returncode, 2)
        self.assertIn("nowhere", bad.stderr)


if __name__ == "__main__":
    unittest.main()
