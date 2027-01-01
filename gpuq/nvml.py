"""GPU telemetry via NVML (ctypes, no pip deps), with fallbacks.

Order of preference:
  1. ``GPUQ_FAKE_GPU`` env (JSON) - deterministic values for tests.
  2. NVML via ctypes (libnvidia-ml.so.1; nvml.dll on Windows, where per-process VRAM
     comes from the GPU performance counters because WDDM hides it from NVML).
  3. ``nvidia-smi`` CSV queries.
  4. "none": an empty snapshot (the scheduler then serializes all jobs).
"""

from __future__ import annotations

import ctypes
import glob
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

MIB = 1024 * 1024
_NOT_AVAILABLE = 0xFFFFFFFFFFFFFFFF  # NVML_VALUE_NOT_AVAILABLE for unsigned long long

# nvmlClocksEventReasons bits (a.k.a. clocks throttle reasons)
_THROTTLE_BITS = [
    (0x4, "sw-power-cap"),
    (0x8, "hw-slowdown"),
    (0x20, "sw-thermal"),
    (0x40, "hw-thermal"),
    (0x80, "hw-power-brake"),
]
_BUSY_UTIL = 20  # % GPU-Util below which the power-cap reason is just power management of an idle GPU


@dataclass
class GpuSnapshot:
    source: str = "none"
    index: int = 0
    name: str = "unknown GPU"
    total_mb: int = 0
    used_mb: int = 0
    util: Optional[int] = None          # device "GPU-Util" %
    mem_util: Optional[int] = None
    temp_c: Optional[int] = None
    power_w: Optional[float] = None
    power_limit_w: Optional[float] = None
    energy_mj: Optional[int] = None     # the GPU's energy counter (mJ since the driver loaded; Volta and newer)
    throttle: List[str] = field(default_factory=list)
    procs: Dict[int, int] = field(default_factory=dict)      # pid -> used MiB
    proc_kind: Dict[int, str] = field(default_factory=dict)  # pid -> compute | graphics | compute+graphics
    proc_util: Dict[int, int] = field(default_factory=dict)  # pid -> SM % (latest NVML sample, if supported)
    ts: float = field(default_factory=time.time)

    def mem_of(self, pids) -> int:
        return sum(self.procs.get(p, 0) for p in pids)


# --------------------------------------------------------------------------- NVML


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _ProcInfo(ctypes.Structure):  # nvmlProcessInfo_t (v2/v3 API)
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class _ProcInfoV1(ctypes.Structure):  # legacy nvmlProcessInfo_v1_t
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong)]


class _ProcUtilSample(ctypes.Structure):  # nvmlProcessUtilizationSample_t
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("timeStamp", ctypes.c_ulonglong),
        ("smUtil", ctypes.c_uint),
        ("memUtil", ctypes.c_uint),
        ("encUtil", ctypes.c_uint),
        ("decUtil", ctypes.c_uint),
    ]


class _PciInfo(ctypes.Structure):  # nvmlPciInfo_t (v3 API)
    _fields_ = [
        ("busIdLegacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("pciDeviceId", ctypes.c_uint),  # device id << 16 | vendor id
        ("pciSubSystemId", ctypes.c_uint),
        ("busId", ctypes.c_char * 32),
    ]


class NvmlError(RuntimeError):
    pass


def _load_library():
    if os.name != "nt":
        return ctypes.CDLL("libnvidia-ml.so.1")
    root = os.environ.get("SystemRoot", r"C:\Windows")
    candidates = ["nvml.dll", os.path.join(root, "System32", "nvml.dll"),
                  os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation", "NVSMI",
                               "nvml.dll")]
    candidates += sorted(glob.glob(os.path.join(root, "System32", "DriverStore", "FileRepository", "nv*", "nvml.dll")))
    error: Optional[OSError] = None
    for path in candidates:
        try:
            return ctypes.CDLL(path)
        except OSError as e:
            error = error or e
    raise error or OSError("nvml.dll not found")


class _Nvml:
    def __init__(self, index: int):
        self.lib = _load_library()
        self._check(self.lib.nvmlInit_v2(), "nvmlInit_v2")
        self.handle = ctypes.c_void_p()
        self._check(
            self.lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(self.handle)),
            "nvmlDeviceGetHandleByIndex_v2",
        )
        self.index = index
        buf = ctypes.create_string_buffer(96)
        self.name = "GPU %d" % index
        if self.lib.nvmlDeviceGetName(self.handle, buf, ctypes.c_uint(96)) == 0:
            self.name = buf.value.decode("utf-8", "replace")
        self._proc_fns = self._resolve_proc_fns()
        self.win_mem = None  # Windows: per-process VRAM from the performance counters
        self.win_mem_error: Optional[str] = None
        if os.name == "nt":
            try:
                from . import winapi

                pci = _PciInfo()
                fn = getattr(self.lib, "nvmlDeviceGetPciInfo_v3", None)
                dev_id = pci.pciDeviceId >> 16 if fn is not None and fn(self.handle, ctypes.byref(pci)) == 0 else None
                luid = winapi.nvidia_luid(dev_id, index)
                if luid is None:
                    self.win_mem_error = "no NVIDIA display adapter found"
                else:
                    self.win_mem = winapi.GpuMemoryCounters(luid, lambda: winapi.nvidia_luid(dev_id, index))
            except OSError as e:
                self.win_mem_error = str(e)

    @staticmethod
    def _check(rc: int, what: str) -> None:
        if rc != 0:
            raise NvmlError("%s failed (nvmlReturn=%d)" % (what, rc))

    def _resolve_proc_fns(self):
        fns = []
        for kind in ("Compute", "Graphics"):
            for suffix, struct in (("_v3", _ProcInfo), ("_v2", _ProcInfo), ("", _ProcInfoV1)):
                fn = getattr(self.lib, "nvmlDeviceGet%sRunningProcesses%s" % (kind, suffix), None)
                if fn is not None:
                    fns.append((kind.lower(), fn, struct))
                    break
        return fns

    def _processes(self, kinds: Dict[int, str]) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for kind, fn, struct in self._proc_fns:
            n = 64
            for _ in range(4):
                arr = (struct * n)()
                count = ctypes.c_uint(n)
                rc = fn(self.handle, ctypes.byref(count), arr)
                if rc == 7:  # NVML_ERROR_INSUFFICIENT_SIZE
                    n = max(count.value, n * 2) + 8
                    continue
                if rc != 0:
                    break
                for i in range(count.value):
                    used = arr[i].usedGpuMemory
                    mb = 0 if used == _NOT_AVAILABLE else int(used // MIB)
                    pid = int(arr[i].pid)
                    out[pid] = max(out.get(pid, 0), mb)
                    kinds[pid] = kind if pid not in kinds or kinds[pid] == kind else "compute+graphics"
                break
        return out

    def _process_utilization(self) -> Dict[int, int]:
        """Latest SM % per process over the last ~2.5 s (empty if unsupported)."""
        fn = getattr(self.lib, "nvmlDeviceGetProcessUtilization", None)
        if fn is None:
            return {}
        since = ctypes.c_ulonglong(int((time.time() - 2.5) * 1e6))
        count = ctypes.c_uint(0)
        rc = fn(self.handle, None, ctypes.byref(count), since)
        if rc not in (0, 7) or count.value == 0:
            return {}
        arr = (_ProcUtilSample * (count.value + 8))()
        count = ctypes.c_uint(count.value + 8)
        if fn(self.handle, arr, ctypes.byref(count), since) != 0:
            return {}
        latest: Dict[int, tuple] = {}
        for i in range(count.value):
            s = arr[i]
            if s.pid not in latest or s.timeStamp > latest[s.pid][0]:
                latest[int(s.pid)] = (s.timeStamp, min(100, int(s.smUtil)))
        return {pid: v for pid, (_, v) in latest.items()}

    def snapshot(self) -> GpuSnapshot:
        lib, h = self.lib, self.handle
        snap = GpuSnapshot(source="nvml", index=self.index, name=self.name)
        mem = _Memory()
        self._check(lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem)), "nvmlDeviceGetMemoryInfo")
        snap.total_mb = int(mem.total // MIB)
        snap.used_mb = int(mem.used // MIB)
        u = _Utilization()
        if lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(u)) == 0:
            snap.util, snap.mem_util = int(u.gpu), int(u.memory)
        t = ctypes.c_uint()
        if lib.nvmlDeviceGetTemperature(h, ctypes.c_int(0), ctypes.byref(t)) == 0:
            snap.temp_c = int(t.value)
        p = ctypes.c_uint()
        if lib.nvmlDeviceGetPowerUsage(h, ctypes.byref(p)) == 0:
            snap.power_w = p.value / 1000.0
        if lib.nvmlDeviceGetEnforcedPowerLimit(h, ctypes.byref(p)) == 0:
            snap.power_limit_w = p.value / 1000.0
        energy = ctypes.c_ulonglong()
        fn = getattr(lib, "nvmlDeviceGetTotalEnergyConsumption", None)
        if fn is not None:
            now = time.time()
            if fn(h, ctypes.byref(energy)) == 0:
                snap.energy_mj, snap.ts = int(energy.value), now  # (stamped with the counter's reading)
        reasons = ctypes.c_ulonglong()
        fn = getattr(lib, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
            lib, "nvmlDeviceGetCurrentClocksThrottleReasons", None
        )
        if fn is not None and fn(h, ctypes.byref(reasons)) == 0:
            names = [name for bit, name in _THROTTLE_BITS if reasons.value & bit]
            if snap.util is not None and snap.util < _BUSY_UTIL:
                # An idle GPU is kept at low clocks to save power, and laptop GPUs report that
                # as the software power cap. It slows nothing down, so it isn't a warning.
                names = [n for n in names if n != "sw-power-cap"]
            snap.throttle = names
        snap.procs = self._processes(snap.proc_kind)
        if self.win_mem is not None:
            snap.procs = self._windows_memory(snap.procs, snap.proc_kind)
        snap.proc_util = self._process_utilization()
        return snap

    def _windows_memory(self, nvml_procs: Dict[int, int], kinds: Dict[int, str]) -> Dict[int, int]:
        """Processes on the GPU with their dedicated VRAM, from the counters. NVML's lists
        add compute processes that have no memory yet and tell compute from graphics."""
        try:
            mem = self.win_mem.sample()
        except OSError as e:
            self.win_mem_error = str(e)
            return nvml_procs
        self.win_mem_error = None
        out = {pid: mb for pid, mb in mem.items() if mb > 0}
        for pid in nvml_procs:
            if "compute" in kinds.get(pid, "") and pid not in out:
                out[pid] = mem.get(pid, 0)
        for pid in out:
            kinds.setdefault(pid, "graphics")
        for pid in [p for p in kinds if p not in out]:
            del kinds[pid]
        return out


# ---------------------------------------------------------------------- fallbacks


def _smi_snapshot(index: int) -> GpuSnapshot:
    q = "name,memory.total,memory.used,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit"
    out = subprocess.run(
        ["nvidia-smi", "-i", str(index), "--query-gpu=" + q, "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15, check=True,
    ).stdout.strip().splitlines()[0]
    vals = [v.strip() for v in out.split(",")]

    def num(v, cast=float):
        try:
            return cast(float(v))
        except ValueError:
            return None

    snap = GpuSnapshot(source="nvidia-smi", index=index, name=vals[0])
    snap.total_mb, snap.used_mb = num(vals[1], int) or 0, num(vals[2], int) or 0
    snap.util, snap.mem_util, snap.temp_c = num(vals[3], int), num(vals[4], int), num(vals[5], int)
    snap.power_w, snap.power_limit_w = num(vals[6]), num(vals[7])
    apps = subprocess.run(
        ["nvidia-smi", "-i", str(index), "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15,
    ).stdout
    for line in apps.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            snap.procs[int(parts[0])] = num(parts[1], int) or 0
            snap.proc_kind[int(parts[0])] = "compute"
    return snap


def _fake_snapshot(spec: str, index: int) -> GpuSnapshot:
    data = {"name": "Fake GPU", "total_mb": 12288, "used_mb": 512, "util": 0, "temp_c": 40}
    if spec.startswith("@"):  # test hook: re-read the fake state from a file on every snapshot
        try:
            with open(spec[1:]) as f:
                spec = f.read()
        except OSError:
            spec = ""
    if spec.strip() not in ("", "1"):
        data.update(json.loads(spec))
    snap = GpuSnapshot(source="fake", index=index)
    for k, v in data.items():
        if k == "procs":
            v = {int(p): int(mb) for p, mb in v.items()}
        elif k in ("proc_kind", "proc_util"):
            v = {int(p): x for p, x in v.items()}
        if hasattr(snap, k):
            setattr(snap, k, v)
    return snap


NVML_RETRY_S = 30.0  # how often to try NVML again while it is unavailable


class Probe:
    """Process-wide GPU probe. Never raises from ``snapshot``.

    While NVML is unavailable (a program started before the driver was ready), it is tried
    again every NVML_RETRY_S, so long-running clients recover without a restart."""

    def __init__(self, index: int = 0):
        self.index = index
        self._nvml: Optional[_Nvml] = None
        self._mode: Optional[str] = None
        self._retry_at = 0.0  # time.monotonic() from which NVML may be tried again
        self.error: Optional[str] = None

    def _init(self) -> None:
        if self._mode in ("nvml", "fake") or (self._mode is not None and time.monotonic() < self._retry_at):
            return
        if os.environ.get("GPUQ_FAKE_GPU") is not None:
            self._mode = "fake"
            return
        try:
            self._nvml = _Nvml(self.index)
            self._mode = "nvml"
            self.error = None
            return
        except (OSError, AttributeError, NvmlError) as e:
            self.error = "NVML unavailable: %s" % e
        self._retry_at = time.monotonic() + NVML_RETRY_S
        self._mode = "smi" if shutil.which("nvidia-smi") else "none"

    def snapshot(self) -> GpuSnapshot:
        self._init()
        try:
            if self._mode == "fake":
                return _fake_snapshot(os.environ.get("GPUQ_FAKE_GPU", ""), self.index)
            if self._mode == "nvml" and self._nvml is not None:
                return self._nvml.snapshot()
            if self._mode == "smi":
                return _smi_snapshot(self.index)
        except Exception as e:  # telemetry must never take the queue down
            self.error = "GPU probe failed: %s" % e
        return GpuSnapshot(source="none", index=self.index)


_PROBES: Dict[int, Probe] = {}


def get_probe(index: int = 0) -> Probe:
    if index not in _PROBES:
        _PROBES[index] = Probe(index)
    return _PROBES[index]
