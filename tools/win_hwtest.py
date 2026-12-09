"""Hardware test of the gpuq Windows port on a real NVIDIA GPU.

Runs this checkout's gpuq against the real GPU, end to end: telemetry, `gpuq run`,
`gpuq profile`, `gpuq cancel`, the CUDA-init guard, `gpuq status` and `gpuq doctor`.
Everything happens in a throwaway state directory: nothing is installed, no registry
value or environment variable is changed. The CUDA work uses the driver API in
nvcuda.dll (part of the NVIDIA driver), so PyTorch is not needed and Smart App Control
does not get in the way. The guard is tested with a stand-in `torch` package whose
`torch.cuda._lazy_init` creates a real CUDA context.

    python tools\\win_hwtest.py [--out hwtest.json]

It takes 2 to 3 minutes and loads the GPU in short bursts (a few hundred MB to 1 GiB
of VRAM, memset loops). The report contains no user or computer names.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
import traceback

HWTEST_VERSION = 2
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GPUQ = [sys.executable, os.path.join(ROOT, "bin", "gpuq")]
PYHOOK = os.path.join(ROOT, "pyhook")
MIB = 1024 * 1024
IS_WIN = os.name == "nt"


# ------------------------------------------------------------------ CUDA (driver API)


def _cuda():
    cu = ctypes.WinDLL("nvcuda.dll")
    P, ull, sz, i32 = ctypes.POINTER, ctypes.c_ulonglong, ctypes.c_size_t, ctypes.c_int
    for name, args in (("cuInit", [ctypes.c_uint]), ("cuDeviceGet", [P(i32), i32]),
                       ("cuDevicePrimaryCtxRetain", [P(ctypes.c_void_p), i32]), ("cuCtxSetCurrent", [ctypes.c_void_p]),
                       ("cuMemGetInfo_v2", [P(sz), P(sz)]), ("cuMemAlloc_v2", [P(ull), sz]),
                       ("cuMemsetD32_v2", [ull, ctypes.c_uint, sz]), ("cuCtxSynchronize", [])):
        fn = getattr(cu, name)
        fn.restype, fn.argtypes = ctypes.c_int, args
    return cu


def cuda_context(cu):
    def ck(rc, what):
        if rc:
            raise RuntimeError("%s failed: CUresult %d" % (what, rc))

    ck(cu.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    ck(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    ctx = ctypes.c_void_p()
    ck(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
    ck(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")


def cuda_used_mb(cu):
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    cu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total))
    return (total.value - free.value) // MIB


def cuda_alloc(cu, mb):
    ptr = ctypes.c_ulonglong()
    rc = cu.cuMemAlloc_v2(ctypes.byref(ptr), mb * MIB)
    if rc:
        raise RuntimeError("cuMemAlloc of %d MiB failed: CUresult %d" % (mb, rc))
    cu.cuMemsetD32_v2(ptr.value, 0, mb * MIB // 4)  # touch it: make it resident
    cu.cuCtxSynchronize()
    return ptr.value


def workload(alloc_mb: int, seconds: float) -> int:
    """The test job: allocate, then keep the GPU busy; save and exit 5 on Ctrl+C/Ctrl+Break."""
    cu = _cuda()
    cuda_context(cu)
    ctx_mb = cuda_used_mb(cu)
    ptr = cuda_alloc(cu, alloc_mb)
    print(json.dumps({"event": "allocated", "pid": os.getpid(), "alloc_mb": alloc_mb,
                      "cuda_used_before_mb": ctx_mb, "cuda_used_mb": cuda_used_mb(cu)}), flush=True)
    t_end, n = time.time() + seconds, 0
    try:
        while time.time() < t_end:
            cu.cuMemsetD32_v2(ptr, n & 0xFFFFFFFF, alloc_mb * MIB // 4)
            cu.cuCtxSynchronize()
            n += 1
    except KeyboardInterrupt:
        print("saved after %d passes" % n, flush=True)
        return 5
    print(json.dumps({"event": "done", "passes": n}), flush=True)
    return 0


# Stand-in torch for the guard test: _lazy_init creates a real CUDA context and allocation.
FAKE_TORCH_CUDA = textwrap.dedent(
    """
    import os, sys
    _initialized = False
    _MB = int(os.environ.get("HWTEST_GUARD_MB", "256"))
    def is_initialized():
        return _initialized
    def _lazy_init():
        global _initialized
        if _initialized:
            return
        sys.path.insert(0, os.environ["HWTEST_DIR"])
        import win_hwtest as h
        cu = h._cuda()
        h.cuda_context(cu)
        h.cuda_alloc(cu, _MB)
        _initialized = True
    def max_memory_reserved(device=None):
        return _MB * 2**20
    def max_memory_allocated(device=None):
        return _MB * 2**20
    def set_per_process_memory_fraction(fraction, device=None):
        pass
    """
)
GUARD_SCRIPT = ("import json, os, sys, time, torch\n"
                "torch.cuda._lazy_init()\n"
                "print(json.dumps({'event': 'cuda', 'pid': os.getpid(), 't': time.time()}), flush=True)\n"
                "time.sleep(float(sys.argv[1]))\n")


# ------------------------------------------------------------------ helpers


class Env:
    def __init__(self, tmp):
        self.tmp = tmp
        self.home = os.path.join(tmp, "home")
        os.makedirs(self.home)
        site = os.path.join(tmp, "site")
        os.makedirs(os.path.join(site, "torch", "cuda"))
        with open(os.path.join(site, "torch", "__init__.py"), "w") as f:
            f.write("from . import cuda\n")
        with open(os.path.join(site, "torch", "cuda", "__init__.py"), "w") as f:
            f.write(FAKE_TORCH_CUDA)
        self.env = dict(os.environ, GPUQ_HOME=self.home, PYTHONPATH=PYHOOK, HWTEST_DIR=HERE,
                        PYTHONIOENCODING="utf-8")
        for k in ("GPUQ_DISABLE", "GPUQ_JOB_ID", "GPUQ_FAKE_GPU", "GPUQ_VRAM", "GPUQ_UTIL", "GPUQ_TIME"):
            self.env.pop(k, None)
        self.guard_env = dict(self.env, PYTHONPATH=os.pathsep.join([PYHOOK, site]), GPUQ_WAIT_TIMEOUT="120")

    def gpuq(self, *args, timeout=60):
        r = subprocess.run(GPUQ + list(args), env=self.env, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        return r.returncode, r.stdout, r.stderr

    def spawn(self, cmd, env=None):
        # A hidden console of its own, as the app will give it: Ctrl+Break needs a console.
        return subprocess.Popen(cmd, env=env or self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)

    def rows(self, sql, args=()):
        path = os.path.join(self.home, "queue.db")
        if not os.path.exists(path):
            return []
        c = sqlite3.connect(path)
        c.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in c.execute(sql, args)]
        except sqlite3.OperationalError:
            return []
        finally:
            c.close()

    def job(self, jid):
        r = self.rows("SELECT * FROM jobs WHERE id=?", (jid,))
        return r[0] if r else None

    def wait_job(self, pred, timeout=60):
        t_end = time.time() + timeout
        while time.time() < t_end:
            for j in self.rows("SELECT * FROM jobs ORDER BY id"):
                if pred(j):
                    return j
            time.sleep(0.2)
        return None


def finish(p, timeout):
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        out, err = p.communicate()
        return "timeout", out, err
    return p.returncode, out, err


def events(text):
    out = []
    for line in (text or "").splitlines():
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def tail(text, n=8):
    return (text or "").strip().splitlines()[-n:]


# ------------------------------------------------------------------ sections


def telemetry(E, report):
    sys.path.insert(0, ROOT)
    from gpuq import procs
    from gpuq.nvml import get_probe

    probe = get_probe(0)
    snap = probe.snapshot()
    nv = probe._nvml
    t = []
    for _ in range(20):
        t0 = time.perf_counter()
        probe.snapshot()
        t.append((time.perf_counter() - t0) * 1000)
    pdh = []
    if nv is not None and nv.win_mem is not None:
        for _ in range(20):
            t0 = time.perf_counter()
            nv.win_mem.sample()
            pdh.append((time.perf_counter() - t0) * 1000)
    names = {}
    for pid in snap.procs:
        try:
            names[pid] = procs.comm(pid)
        except Exception:
            names[pid] = None
    report["telemetry"] = {
        "source": snap.source, "name": snap.name, "total_mb": snap.total_mb, "used_mb": snap.used_mb,
        "util": snap.util, "temp_c": snap.temp_c, "power_w": snap.power_w, "error": probe.error,
        "luid": nv.win_mem.luid if nv is not None and nv.win_mem is not None else None,
        "win_mem_error": getattr(nv, "win_mem_error", None),
        "procs": [{"pid": p, "name": names.get(p), "mb": mb, "kind": snap.proc_kind.get(p),
                   "sm": snap.proc_util.get(p)} for p, mb in sorted(snap.procs.items(), key=lambda kv: -kv[1])],
        "sum_proc_mb": sum(snap.procs.values()),
        "snapshot_ms": {"median": round(statistics.median(t), 1), "max": round(max(t), 1)},
        "counters_ms": {"median": round(statistics.median(pdh), 1), "max": round(max(pdh), 1)} if pdh else None,
    }
    return probe


def direct(E, report, probe, alloc_mb):
    """Control: the workload outside the queue. Does gpuq's probe attribute its VRAM and SM use?"""
    p = E.spawn([sys.executable, __file__, "--workload", str(alloc_mb), "8"])
    first = p.stdout.readline()
    ev = events(first)
    res = {"workload": ev[0] if ev else first.strip()}
    if ev:
        pid = ev[0]["pid"]
        mem, sm, dev = [], [], []
        for _ in range(10):
            time.sleep(0.5)
            s = probe.snapshot()
            mem.append(s.procs.get(pid))
            sm.append(s.proc_util.get(pid))
            dev.append(s.util)
        res.update(probe_mb=mem, probe_sm=sm, device_util=dev)
    rc, out, err = finish(p, 30)
    res.update(rc=rc, err=tail(err, 4))
    report["direct"] = res


def run_job(E, report, alloc_mb):
    log = os.path.join(E.tmp, "run.log")
    p = E.spawn(GPUQ + ["run", "--name", "hw-run", "--log", log, "--vram", "%dM" % (alloc_mb + 512), "--util", "90",
                        "--time", "1m", "--", sys.executable, __file__, "--workload", str(alloc_mb), "12"])
    j = E.wait_job(lambda j: j["name"] == "hw-run" and j["state"] == "running", 60)
    status = None
    if j:
        time.sleep(5)
        status = E.gpuq("status")[1]
    rc, out, err = finish(p, 90)
    j = E.rows("SELECT * FROM jobs WHERE name='hw-run'")
    j = j[0] if j else {}
    samples = E.rows("SELECT vram_mb, sm_util, gpu_util FROM job_samples WHERE job_id=? ORDER BY ts", (j.get("id"),))
    with open(log, encoding="utf-8", errors="replace") if os.path.exists(log) else open(os.devnull) as f:
        child = f.read()
    report["run"] = {
        "rc": rc, "state": j.get("state"), "exit_code": j.get("exit_code"), "peak_vram_mb": j.get("peak_vram_mb"),
        "mean_util": j.get("mean_util"), "samples": len(samples), "sample_vram": [s["vram_mb"] for s in samples],
        "sample_sm": [s["sm_util"] for s in samples], "sample_gpu": [s["gpu_util"] for s in samples],
        "workload": events(child), "wrapper_err": tail(err), "status_while_running": (status or "").splitlines(),
    }


def profile_job(E, report, alloc_mb):
    p = E.spawn(GPUQ + ["profile", "--max-time", "40s", "--extrapolate", "10/60", "--",
                        sys.executable, __file__, "--workload", str(alloc_mb), "10"])
    rc, out, err = finish(p, 120)
    prof = E.rows("SELECT * FROM profiles ORDER BY id DESC LIMIT 1")
    prof = prof[0] if prof else {}
    report["profile"] = {"rc": rc, "output": (out + err).strip().splitlines()[-25:],
                         **{k: prof.get(k) for k in ("exit_code", "truncated", "duration_s", "startup_s", "peak_vram_mb",
                                                     "util_mean", "util_p90", "util_max", "max_temp_c", "max_power_w",
                                                     "throttle", "rec_vram_mb", "rec_util", "rec_time_s")}}


def cancel_job(E, report, probe, alloc_mb):
    log = os.path.join(E.tmp, "cancel.log")
    p = E.spawn(GPUQ + ["run", "--name", "hw-cancel", "--log", log, "--vram", "%dM" % (alloc_mb + 512), "--util",
                        "90", "--time", "5m", "--", sys.executable, __file__, "--workload", str(alloc_mb), "120"])
    res = {}
    j = E.wait_job(lambda j: j["name"] == "hw-cancel" and j["state"] == "running" and j["child_pid"], 60)
    if not j:
        p.kill()
        res["error"] = "job never started"
        report["cancel"] = res
        return
    for _ in range(100):  # wait until the workload has its memory
        if os.path.exists(log) and "allocated" in open(log, encoding="utf-8", errors="replace").read():
            break
        time.sleep(0.2)
    time.sleep(2)
    child = j["child_pid"]
    res["child_mb_before"] = probe.snapshot().procs.get(child)
    t0 = time.time()
    res["cancel_out"] = E.gpuq("cancel", str(j["id"]))[1].strip()
    rc, out, err = finish(p, 60)
    res["stop_s"] = round(time.time() - t0, 1)
    time.sleep(1)
    res["child_mb_after"] = probe.snapshot().procs.get(child)
    with open(log, encoding="utf-8", errors="replace") as f:
        res["workload"] = f.read().strip().splitlines()[-3:]
    j = E.job(j["id"])
    res.update(rc=rc, state=j["state"], exit_code=j["exit_code"], wrapper_err=tail(err))
    report["cancel"] = res


def guard(E, report, guard_mb):
    """Two guarded CUDA programs started a second apart: the second must wait for the first."""
    env = dict(E.guard_env, HWTEST_GUARD_MB=str(guard_mb))
    a = E.spawn([sys.executable, "-c", GUARD_SCRIPT, "8"], env=env)
    time.sleep(1.0)
    b = E.spawn([sys.executable, "-c", GUARD_SCRIPT, "2"], env=env)
    time.sleep(3.0)
    status = E.gpuq("status")[1]
    ra, oa, ea = finish(a, 150)
    rb, ob, eb = finish(b, 150)
    jobs = E.rows("SELECT id, source, state, exclusive, pid, start_ts, end_ts, peak_vram_mb, exit_code "
                  "FROM jobs WHERE source='guard' ORDER BY id")
    ev_a, ev_b = events(oa), events(ob)
    res = {"rc": [ra, rb], "jobs": jobs, "status_while_waiting": status.splitlines(),
           "err_a": tail(ea, 4), "err_b": tail(eb, 4)}
    if ev_a and ev_b and len(jobs) == 2 and jobs[0]["end_ts"]:
        res["b_cuda_after_a_end_s"] = round(ev_b[0]["t"] - jobs[0]["end_ts"], 2)
    report["guard"] = res


def doctor(E, report):
    rc, out, err = E.gpuq("doctor", timeout=120)
    report["doctor"] = {"rc": rc, "output": (out + err).strip().splitlines()}


# ------------------------------------------------------------------ verdicts


def _r(x, nd=1):
    return round(x, nd) if isinstance(x, float) else x


def verdicts(report, alloc_mb):
    v = []

    def check(name, ok, detail):
        v.append({"check": name, "ok": bool(ok), "detail": detail})

    t = report.get("telemetry", {})
    check("telemetry", t.get("source") == "nvml" and t.get("luid") and not t.get("win_mem_error"),
          "%s via %s; counters on %s; snapshot %s ms median" % (t.get("name"), t.get("source"), t.get("luid"),
                                                               (t.get("snapshot_ms") or {}).get("median")))
    d = report.get("direct", {})
    mem = [m for m in d.get("probe_mb") or [] if m]
    check("per-process VRAM", mem and min(mem) >= alloc_mb, "workload allocated %d MiB; gpuq saw %s MiB" %
          (alloc_mb, sorted(set(mem)) if mem else "nothing"))
    sm = [s for s in d.get("probe_sm") or [] if s is not None]
    check("per-process SM use", sm and max(sm) > 0, "samples %s" % (d.get("probe_sm"),))
    r = report.get("run", {})
    pk = r.get("peak_vram_mb") or 0
    check("gpuq run", r.get("rc") == 0 and r.get("state") == "done" and alloc_mb <= pk <= alloc_mb + 1024
          and r.get("samples", 0) > 0, "rc %s, %s, peak %s MiB, %s samples, mean util %s" %
          (r.get("rc"), r.get("state"), pk, r.get("samples"), _r(r.get("mean_util"))))
    p = report.get("profile", {})
    pk = p.get("peak_vram_mb") or 0
    check("gpuq profile", p.get("rc") == 0 and alloc_mb <= pk <= alloc_mb + 1024 and (p.get("util_mean") or 0) > 0,
          "rc %s, peak %s MiB, util mean %s / p90 %s, %s s" % (p.get("rc"), pk, _r(p.get("util_mean")),
                                                              _r(p.get("util_p90")), _r(p.get("duration_s"))))
    c = report.get("cancel", {})
    check("gpuq cancel", c.get("rc") == 5 and any("saved" in x for x in c.get("workload") or [])
          and not c.get("child_mb_after"), "rc %s after %s s, VRAM %s -> %s MiB" %
          (c.get("rc"), c.get("stop_s"), c.get("child_mb_before"), c.get("child_mb_after")))
    g = report.get("guard", {})
    gap = g.get("b_cuda_after_a_end_s")
    check("guard", g.get("rc") == [0, 0] and gap is not None and gap >= -0.5,
          "exit codes %s; second program got CUDA %s s after the first ended" % (g.get("rc"), gap))
    gm = [j.get("peak_vram_mb") for j in g.get("jobs") or []]
    check("guard VRAM", len(gm) == 2 and all(m and m >= 256 for m in gm),
          "peak VRAM recorded for the two guarded programs: %s MiB (each held at least 256)" % gm)
    report["verdicts"] = v
    return v


# ------------------------------------------------------------------ main


class _Abort(Exception):
    pass


def main(argv=None):
    ap = argparse.ArgumentParser(description="Hardware test of the gpuq Windows port (changes nothing).")
    ap.add_argument("--out", default="hwtest.json", help="where to write the JSON report (default hwtest.json)")
    ap.add_argument("--workload", nargs=2, metavar=("MB", "SECONDS"), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.workload:
        return workload(int(a.workload[0]), float(a.workload[1]))
    if not IS_WIN:
        print("This test is for Windows with an NVIDIA GPU.")
        return 2
    sys.path.insert(0, HERE)
    from win_probe import redactor

    report = {"hwtest_version": HWTEST_VERSION, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "python": sys.version.split()[0], "errors": {}}
    tmp = tempfile.mkdtemp(prefix="gpuq-hwtest-")
    v = []
    try:
        E = Env(tmp)
        try:
            probe = telemetry(E, report)
        except Exception:
            report["errors"]["telemetry"] = traceback.format_exc()
            raise _Abort()
        t = report["telemetry"]
        if t["source"] != "nvml" or not t["total_mb"]:
            raise _Abort()
        free = max(0, t["total_mb"] - t["used_mb"])
        alloc = int(max(256, min(1024, free // 4)) // 64 * 64)
        report["alloc_mb"] = alloc
        print("GPU: %s, %d MiB total, %d MiB used; test allocations: %d MiB" % (t["name"], t["total_mb"],
                                                                              t["used_mb"], alloc), flush=True)
        for name, fn, args in (("direct", direct, (E, report, probe, alloc)), ("run", run_job, (E, report, alloc)),
                               ("profile", profile_job, (E, report, alloc)),
                               ("cancel", cancel_job, (E, report, probe, alloc)),
                               ("guard", guard, (E, report, min(256, alloc))), ("doctor", doctor, (E, report))):
            print("... %s" % name, flush=True)
            try:
                fn(*args)
            except Exception:
                report["errors"][name] = traceback.format_exc()
        report["final_status"] = E.gpuq("status")[1].splitlines()
        v = verdicts(report, alloc)
    except _Abort:
        print("No usable GPU telemetry; stopping early (see the report).")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    red = redactor()
    report = red(report)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=str)
    print()
    for x in v:
        print("%s  %-18s %s" % ("PASS" if x["ok"] else "FAIL", x["check"], red(x["detail"])))
    for name in report["errors"]:
        print("ERROR in %s (see the report)" % name)
    print("\nreport: %s" % os.path.abspath(a.out))
    return 0 if all(x["ok"] for x in v) and not report["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
