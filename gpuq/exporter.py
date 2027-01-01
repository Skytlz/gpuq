"""``gpuq exporter``: the queue and the GPU as Prometheus metrics.

Everything `gpuq status` knows, in the text exposition format, on ``/metrics``.
A scrape does what `gpuq status` does (one scheduling pass), so it also keeps the
queue moving and the history filled while nothing else looks. Run it as the user whose
jobs are queued: a process it may not look at counts as ended.

Command lines are left out on purpose, they can hold secrets.
"""

from __future__ import annotations

import os
import socket
import socketserver
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler
from typing import Dict, Iterable, List, Optional, Tuple

from . import __version__
from .client import Queue
from .scheduler import DEFAULT_CPUS
from .nvml import get_probe

DEFAULT_LISTEN = "127.0.0.1:9853"
CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
MB = 2 ** 20
FINISHED = ("done", "failed", "cancelled", "lost", "interrupted")

Labels = Dict[str, object]


def _escape(v: object) -> str:
    return str(v).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _times(v: Optional[float], factor: float) -> Optional[float]:
    return None if v is None else v * factor


class _Page:
    """Collects metric families; a sample without a value (not measured) is left out."""

    def __init__(self) -> None:
        self.lines: List[str] = []

    def add(self, name: str, kind: str, text: str, samples: Iterable[Tuple[Labels, Optional[float]]]) -> None:
        rows = []
        for labels, value in samples:
            if value is None:
                continue
            tags = ",".join('%s="%s"' % (k, _escape(v)) for k, v in labels.items())
            number = repr(value) if isinstance(value, float) else str(int(value))
            rows.append("%s%s %s" % (name, "{%s}" % tags if tags else "", number))
        if rows:
            self.lines += ["# HELP %s %s" % (name, text), "# TYPE %s %s" % (name, kind)] + rows

    def one(self, name: str, text: str, value: Optional[float], kind: str = "gauge") -> None:
        self.add(name, kind, text, [({}, value)])

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def render(q: Queue, history: int = 20) -> str:
    """The metrics page. ``history``: how many of the last finished jobs to list."""
    st = q.status()
    conn = q.db.conn
    page = _Page()
    page.add("gpuq_build_info", "gauge", "Version of gpuq.", [({"version": __version__}, 1)])

    gpu = st["gpu"]
    read = gpu["source"] != "none"  # else the memory values are defaults, not readings
    page.add("gpuq_gpu_info", "gauge", "The GPU and where its readings come from.",
             [({"name": gpu["name"], "source": gpu["source"]}, 1)])
    page.one("gpuq_gpu_probe_ok", "1 if the last reading of the GPU succeeded.", int(read))
    page.one("gpuq_gpu_vram_total_bytes", "Memory of the GPU.", _times(gpu["total_mb"], MB) if read else None)
    page.one("gpuq_gpu_vram_used_bytes", "Memory in use, by anything.", _times(gpu["used_mb"], MB) if read else None)
    page.one("gpuq_gpu_vram_external_bytes", "Memory in use outside the queue's jobs.",
             _times(gpu["external_mb"], MB) if read else None)
    page.one("gpuq_gpu_utilization_ratio", "GPU-Util, 0 to 1.", _times(gpu["util"], 0.01))
    page.one("gpuq_gpu_temperature_celsius", "Temperature of the GPU.", gpu["temp_c"])
    page.one("gpuq_gpu_power_watts", "Power draw of the board.", gpu["power_w"])
    page.one("gpuq_gpu_power_limit_watts", "Power limit of the board.", gpu["power_limit_w"])
    page.add("gpuq_gpu_throttled", "gauge", "1 for each reason the clocks are held down now.",
             [({"reason": r}, 1) for r in gpu["throttle"] or ()])
    energy = st["energy"]["total"] if st["energy"]["since"] else {"gpu_j": None, "jobs_j": None}
    # Gauges: a repair lowers them, which a counter must not do.
    page.one("gpuq_gpu_energy_joules", "Energy of the board since gpuq started measuring (a repair can lower it).",
             energy["gpu_j"])
    page.one("gpuq_jobs_energy_joules", "The part of gpuq_gpu_energy_joules jobs used.", energy["jobs_j"])

    host = st["host"]
    if host is not None:  # None: this computer's cores and RAM can't be read
        page.one("gpuq_host_cpus", "Logical CPUs of the computer.", host["ncpu"])
        page.one("gpuq_host_cpus_busy", "Cores busy, by anything.", host["busy_cpus"])
        page.one("gpuq_host_cpus_external", "Cores busy outside the queue's jobs.", host["outside_cpus"])
        page.one("gpuq_host_cpus_cap", "Cores the queue may fill, those busy outside it included.", host["cpu_cap"])
        page.one("gpuq_host_ram_total_bytes", "RAM of the computer.", _times(host["mem_total_mb"], MB))
        page.one("gpuq_host_ram_used_bytes", "RAM in use, by anything.", _times(host["mem_used_mb"], MB))
        page.one("gpuq_host_ram_external_bytes", "RAM in use outside the queue's jobs.",
                 _times(host["outside_mem_mb"], MB))

    queue, policy = st["queue"], st["policy"]
    page.one("gpuq_queue_paused", "1 while the queue is paused.", int(queue["paused"]))
    page.one("gpuq_queue_paused_since_timestamp_seconds", "When the queue was paused, Unix time.", queue["since"])
    page.add("gpuq_jobs", "gauge", "Jobs in the queue now (parked ones are among the waiting).",
             [({"state": "running"}, len(st["running"])), ({"state": "waiting"}, len(st["waiting"]))])
    page.one("gpuq_jobs_parked", "Waiting jobs whose gpuq process ended.", queue["parked"])
    ended = dict(conn.execute("SELECT state, COUNT(*) FROM jobs GROUP BY state").fetchall())
    # A gauge: a job taken for lost can still end as done or failed, which lowers the lost ones.
    page.add("gpuq_jobs_finished", "gauge", "Finished jobs in the history, by how they ended.",
             [({"state": s}, ended.get(s, 0)) for s in FINISHED])
    page.one("gpuq_policy_vram_headroom_bytes", "GPU memory the queue keeps free.", _times(policy["headroom_mb"], MB))
    page.one("gpuq_policy_utilization_cap_ratio", "Most declared utilization of jobs side by side.",
             _times(policy["util_cap"], 0.01))
    page.one("gpuq_policy_max_running", "Most GPU jobs side by side.", policy["max_running"])
    page.one("gpuq_policy_max_temperature_celsius", "No GPU job joins a running one from this temperature.",
             policy["max_temp_c"])
    page.one("gpuq_policy_cpu_cap", "The cpu_cap setting, in cores (0: all but two, see gpuq_host_cpus_cap).",
             policy["cpu_cap"])
    page.one("gpuq_policy_ram_headroom_bytes", "RAM the queue keeps free.", _times(policy["mem_headroom_mb"], MB))

    def tag(j) -> Labels:
        return {"id": j["id"], "name": j["name"] or ""}

    def info(j) -> Labels:
        return dict(tag(j), state=j["state"], source=j["source"] or "", gpu=int(bool(j["gpu"])))

    def on_gpu(jobs) -> list:
        """A CPU-only job has no GPU memory, utilization or energy, not even 0."""
        return [j for j in jobs if j["gpu"]]

    running, waiting = st["running"], st["waiting"]
    active = running + waiting
    page.add("gpuq_job_info", "gauge", "Jobs running and waiting; gpu is 0 for CPU-only ones.",
             [(info(j), 1) for j in active])
    page.add("gpuq_job_priority", "gauge", "Priority, higher first.", [(tag(j), j["priority"]) for j in active])
    page.add("gpuq_job_exclusive", "gauge", "1 if the job wants the whole GPU.",
             [(tag(j), j["exclusive"]) for j in active])
    page.add("gpuq_job_declared_vram_bytes", "gauge", "GPU memory the job asked for.",
             [(tag(j), _times(j["vram_mb"], MB)) for j in on_gpu(active)])
    page.add("gpuq_job_declared_utilization_ratio", "gauge", "GPU utilization the job asked for.",
             [(tag(j), _times(j["util"], 0.01)) for j in on_gpu(active)])
    page.add("gpuq_job_declared_cpus", "gauge", "Cores the job asked for, 1 if it did not say.",
             [(tag(j), DEFAULT_CPUS if j["cpus"] is None else j["cpus"]) for j in active])
    page.add("gpuq_job_declared_ram_bytes", "gauge", "RAM the job asked for.",
             [(tag(j), _times(j["mem_mb"], MB)) for j in active])
    page.add("gpuq_job_declared_duration_seconds", "gauge", "Runtime the job expects.",
             [(tag(j), j["time_s"]) for j in active])
    page.add("gpuq_job_submitted_timestamp_seconds", "gauge", "When the job was queued, Unix time.",
             [(tag(j), j["submit_ts"]) for j in active])
    page.add("gpuq_job_started_timestamp_seconds", "gauge", "When the running job started, Unix time.",
             [(tag(j), j["start_ts"]) for j in running])
    page.add("gpuq_job_vram_bytes", "gauge", "GPU memory the running job holds.",
             [(tag(j), _times(j["cur_vram_mb"], MB)) for j in on_gpu(running) if read])
    page.add("gpuq_job_vram_peak_bytes", "gauge", "Most GPU memory the running job held.",
             [(tag(j), _times(j["peak_vram_mb"], MB)) for j in on_gpu(running)])
    # jobs.mean_util is written when a job ends; until then the mean is that of its samples.
    mean_util = {j["id"]: conn.execute("SELECT AVG(COALESCE(sm_util, gpu_util)) FROM job_samples WHERE job_id=?",
                                       (j["id"],)).fetchone()[0] for j in running}
    page.add("gpuq_job_utilization_ratio", "gauge", "Mean GPU-Util while the job runs.",
             [(tag(j), _times(mean_util[j["id"]], 0.01)) for j in on_gpu(running)])
    page.add("gpuq_job_energy_joules", "gauge", "GPU energy of the running job so far.",
             [(tag(j), j["energy_j"]) for j in on_gpu(running)])
    page.add("gpuq_job_cpus", "gauge", "Cores the running job keeps busy.",
             [(tag(j), j["cur_cpus"]) for j in running])
    page.add("gpuq_job_ram_bytes", "gauge", "RAM the running job holds.",
             [(tag(j), _times(j["cur_mem_mb"], MB)) for j in running])
    page.add("gpuq_job_ram_peak_bytes", "gauge", "Most RAM the running job held.",
             [(tag(j), _times(j["peak_mem_mb"], MB)) for j in running])
    page.add("gpuq_job_position", "gauge", "Place of the waiting job, 1 is next.",
             [(tag(j), j["position"]) for j in waiting])
    page.add("gpuq_job_parked", "gauge", "1 if the waiting job's gpuq process ended.",
             [(tag(j), int(bool(j["parked_ts"]))) for j in waiting])
    page.add("gpuq_job_estimated_start_timestamp_seconds", "gauge", "When the waiting job should start, Unix time.",
             [(tag(j), j["est_start"]) for j in waiting])

    last = conn.execute("SELECT * FROM jobs WHERE state NOT IN ('waiting','running') "
                        "ORDER BY end_ts DESC, id DESC LIMIT ?", (history,)).fetchall()
    page.add("gpuq_finished_job_info", "gauge", "The last finished jobs; gpu is 0 for CPU-only ones.",
             [(info(j), 1) for j in last])
    page.add("gpuq_finished_job_submitted_timestamp_seconds", "gauge", "When the job was queued, Unix time.",
             [(tag(j), j["submit_ts"]) for j in last])
    page.add("gpuq_finished_job_started_timestamp_seconds", "gauge", "When the job started, Unix time.",
             [(tag(j), j["start_ts"]) for j in last])
    page.add("gpuq_finished_job_ended_timestamp_seconds", "gauge", "When the job ended, Unix time.",
             [(tag(j), j["end_ts"]) for j in last])
    page.add("gpuq_finished_job_exit_code", "gauge", "Exit code of the job.",
             [(tag(j), j["exit_code"]) for j in last])
    page.add("gpuq_finished_job_vram_peak_bytes", "gauge", "Most GPU memory the job held.",
             [(tag(j), _times(j["peak_vram_mb"], MB)) for j in on_gpu(last)])
    page.add("gpuq_finished_job_ram_peak_bytes", "gauge", "Most RAM the job held.",
             [(tag(j), _times(j["peak_mem_mb"], MB)) for j in last])
    page.add("gpuq_finished_job_utilization_ratio", "gauge", "Mean GPU-Util while the job ran.",
             [(tag(j), _times(j["mean_util"], 0.01)) for j in on_gpu(last)])
    page.add("gpuq_finished_job_energy_joules", "gauge", "GPU energy of the job.",
             [(tag(j), j["energy_j"]) for j in on_gpu(last)])

    page.add("gpuq_process_vram_bytes", "gauge", "GPU memory of each process; job is empty outside the queue.",
             [({"pid": p["pid"], "name": p["name"], "kind": p["kind"], "job": p["job_id"] or ""},
               _times(p["vram_mb"], MB)) for p in st["processes"]])
    page.one("gpuq_scrape_timestamp_seconds", "When these numbers were read, Unix time.", st["now"])
    return page.text()


def encode(text: str) -> bytes:
    return text.encode("utf-8", "replace")


def parse_listen(text: str) -> Tuple[str, int]:
    """``HOST:PORT``, ``[IPV6]:PORT`` or a bare port (on localhost)."""
    host, _, port = text.rpartition(":")
    if not port.isdigit() or int(port) > 65535:
        raise ValueError("not HOST:PORT: %r" % text)
    return host.strip("[]") or "127.0.0.1", int(port)


class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    """A thread for each client, so a slow one doesn't hold up the others. The pages are made
    one at a time on a thread of their own, which owns the SQLite connection."""

    daemon_threads = True

    # Windows would let a second exporter take over the port of the first.
    allow_reuse_address = os.name != "nt"

    def __init__(self, listen: Tuple[str, int], history: int = 20):
        if ":" in listen[0]:
            self.address_family = socket.AF_INET6
        self.history = history
        self.queue: Optional[Queue] = None
        self._pages = ThreadPoolExecutor(max_workers=1)
        super().__init__(listen, _Handler)

    def page(self) -> str:
        return self._pages.submit(self._page).result()

    def _page(self) -> str:
        try:
            if self.queue is None:
                self.queue = Queue()
            self.queue.reload_config()  # `gpuq config` applies without a restart
            self.queue.probe = get_probe(int(self.queue.cfg.get("device_index", 0)))
            return render(self.queue, self.history)
        except Exception:
            self._close_queue()  # a fresh connection next time
            raise

    def _close_queue(self) -> None:
        q, self.queue = self.queue, None
        if q is not None:
            q.db.close()

    def server_close(self) -> None:
        super().server_close()
        self._pages.submit(self._close_queue)
        self._pages.shutdown()

    def handle_error(self, request, client_address) -> None:
        if not isinstance(sys.exc_info()[1], OSError):  # (that is a client that hung up)
            super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    server_version = "gpuq/" + __version__
    timeout = 10  # a silent client is dropped
    server: Server

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/metrics":
            try:
                page = self.server.page()
            except Exception as e:
                self._error("%s: %s" % (type(e).__name__, e))
            else:
                self._send(200, CONTENT_TYPE, page)
        elif path == "/":
            self._send(200, "text/html; charset=utf-8", '<title>gpuq</title><a href="/metrics">Metrics</a>\n')
        else:
            self._send(404, "text/plain; charset=utf-8", "not found, see /metrics\n")

    def _error(self, what: str) -> None:
        print("%s scrape failed: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), what), file=sys.stderr, flush=True)
        # The client may be another computer: what went wrong can hold paths, so it stays here.
        self._send(500, "text/plain; charset=utf-8", "scrape failed, see the output of gpuq exporter\n")

    def _send(self, code: int, kind: str, text: str) -> None:
        body = encode(text)
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass  # a scrape every few seconds is not news
