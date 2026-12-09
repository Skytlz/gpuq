#!/usr/bin/env python3
"""gpuq hardware probe for Windows: phase 0 of the Windows port.

Run it on a Windows PC with an NVIDIA GPU, from any folder:

    py win_probe.py
    py win_probe.py --python C:\\path\\to\\env\\python.exe     (also test another Python)

Standard library only (Python 3.9+). It installs and changes nothing. It takes about a
minute and puts a light load on the GPU: up to ~2 GB of VRAM and a few seconds of memory
writes (plus, if PyTorch is found, a short PyTorch run). Close games and other GPU-heavy
programs first for clean numbers.

What it checks:
  1. NVML (NVIDIA's management library): the driver model, and whether it reports VRAM
     per process (nvml.h says it never does under WDDM).
  2. Windows' GPU performance counters (the numbers Task Manager shows): per-process VRAM
     and GPU-engine use for a CUDA process with known allocations, and which display
     adapter is the NVIDIA one.
  3. Process control: Job Objects, Ctrl+Break to a process group (also through a venv's
     python.exe and the py launcher), another process's command line, start time, parent.
  4. The guard's hook: whether each Python found on this PC loads a sitecustomize from
     PYTHONPATH.

It prints a summary to paste back and saves everything as gpuq-probe-<time>.json in the
current folder. Your user-profile path, user name and computer name are redacted.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import platform
import queue
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import traceback

PROBE_VERSION = 2
MIB = 1024 * 1024
HERE = os.path.abspath(__file__)
IS_WIN = os.name == "nt"

CREATE_SUSPENDED = 0x00000004
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000
NVIDIA_VENDOR = 0x10DE
INVALID_HANDLE = ctypes.c_void_p(-1).value


def emit(**kw):
    """Child processes report to their parent as JSON lines on stdout."""
    print(json.dumps(kw), flush=True)


# --------------------------------------------------------------------------- Win32


class Win32:
    """The Win32 calls a Windows gpuq would use for process tracking and control."""

    QUERY_LIMITED = 0x1000
    SYNCHRONIZE = 0x00100000

    def __init__(self):
        from ctypes import wintypes as wt

        self.wt = wt
        k = self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        nt = self.nt = ctypes.WinDLL("ntdll")
        H, D, B, P = wt.HANDLE, wt.DWORD, wt.BOOL, ctypes.POINTER

        class PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [("dwSize", D), ("cntUsage", D), ("th32ProcessID", D),
                        ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", D), ("cntThreads", D),
                        ("th32ParentProcessID", D), ("pcPriClassBase", ctypes.c_long), ("dwFlags", D),
                        ("szExeFile", ctypes.c_wchar * 260)]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", D), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", D),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", D), ("SchedulingClass", D)]

        class IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("Basic", BASIC), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        class UNICODE_STRING(ctypes.Structure):
            _fields_ = [("Length", ctypes.c_ushort), ("MaximumLength", ctypes.c_ushort),
                        ("Buffer", ctypes.c_void_p)]

        self.PE, self.EXTENDED, self.US = PROCESSENTRY32W, EXTENDED, UNICODE_STRING
        sigs = {
            "OpenProcess": (H, [D, B, D]),
            "CloseHandle": (B, [H]),
            "GetProcessTimes": (B, [H] + [P(wt.FILETIME)] * 4),
            "WaitForSingleObject": (D, [H, D]),
            "TerminateProcess": (B, [H, ctypes.c_uint]),
            "CreateToolhelp32Snapshot": (H, [D, D]),
            "Process32FirstW": (B, [H, P(PROCESSENTRY32W)]),
            "Process32NextW": (B, [H, P(PROCESSENTRY32W)]),
            "QueryFullProcessImageNameW": (B, [H, D, wt.LPWSTR, P(D)]),
            "CreateJobObjectW": (H, [ctypes.c_void_p, wt.LPCWSTR]),
            "SetInformationJobObject": (B, [H, ctypes.c_int, ctypes.c_void_p, D]),
            "AssignProcessToJobObject": (B, [H, H]),
            "TerminateJobObject": (B, [H, ctypes.c_uint]),
            "IsProcessInJob": (B, [H, H, P(B)]),
            "GetCurrentProcess": (H, []),
        }
        for name, (res, args) in sigs.items():
            fn = getattr(k, name)
            fn.restype, fn.argtypes = res, args
        nt.NtQueryInformationProcess.restype = ctypes.c_long
        nt.NtQueryInformationProcess.argtypes = [H, ctypes.c_int, ctypes.c_void_p, wt.ULONG, P(wt.ULONG)]
        nt.NtResumeProcess.restype = ctypes.c_long
        nt.NtResumeProcess.argtypes = [H]

    def close(self, h):
        if h:
            self.k32.CloseHandle(h)

    def processes(self):
        snap = self.k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
        if not snap or snap == INVALID_HANDLE:
            raise OSError("CreateToolhelp32Snapshot failed: %d" % ctypes.get_last_error())
        try:
            e = self.PE()
            e.dwSize = ctypes.sizeof(e)
            out = []
            ok = self.k32.Process32FirstW(snap, ctypes.byref(e))
            while ok:
                out.append({"pid": e.th32ProcessID, "ppid": e.th32ParentProcessID, "exe": e.szExeFile})
                ok = self.k32.Process32NextW(snap, ctypes.byref(e))
            return out
        finally:
            self.close(snap)

    def open(self, pid, access=None):
        return self.k32.OpenProcess(access or (self.QUERY_LIMITED | self.SYNCHRONIZE), False, pid) or None

    def start_time(self, pid):
        h = self.open(pid, self.QUERY_LIMITED)
        if not h:
            return None
        try:
            t = [self.wt.FILETIME() for _ in range(4)]
            if not self.k32.GetProcessTimes(h, *[ctypes.byref(x) for x in t]):
                return None
            return (t[0].dwHighDateTime << 32) | t[0].dwLowDateTime
        finally:
            self.close(h)

    def alive(self, pid, start=None):
        h = self.open(pid)
        if not h:
            return ctypes.get_last_error() == 5  # access denied: it exists
        try:
            if self.k32.WaitForSingleObject(h, 0) != 0x102:  # WAIT_TIMEOUT means still running
                return False
        finally:
            self.close(h)
        return start is None or self.start_time(pid) == start

    def image(self, pid):
        h = self.open(pid, self.QUERY_LIMITED)
        if not h:
            return None
        try:
            buf = ctypes.create_unicode_buffer(1024)
            n = self.wt.DWORD(1024)
            return buf.value if self.k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)) else None
        finally:
            self.close(h)

    def cmdline(self, pid):
        """Another process's command line (ProcessCommandLineInformation, Windows 8.1+)."""
        h = self.open(pid, self.QUERY_LIMITED)
        if not h:
            return None
        try:
            size, need = 4096, self.wt.ULONG(0)
            for _ in range(4):
                buf = ctypes.create_string_buffer(size)
                st = self.nt.NtQueryInformationProcess(h, 60, buf, size, ctypes.byref(need)) & 0xFFFFFFFF
                if st in (0xC0000004, 0x80000005, 0xC0000023):  # length mismatch / overflow / too small
                    size = max(need.value, size * 2)
                    continue
                if st != 0:
                    return None
                us = self.US.from_buffer(buf)
                return ctypes.wstring_at(us.Buffer, us.Length // 2) if us.Buffer else ""
            return None
        finally:
            self.close(h)

    def new_job(self):
        job = self.k32.CreateJobObjectW(None, None)
        if not job:
            raise OSError("CreateJobObjectW failed: %d" % ctypes.get_last_error())
        info = self.EXTENDED()
        info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            err = ctypes.get_last_error()
            self.close(job)
            raise OSError("SetInformationJobObject failed: %d" % err)
        return job

    def in_job(self, proc_handle, job=None):
        r = self.wt.BOOL()
        if not self.k32.IsProcessInJob(proc_handle, job, ctypes.byref(r)):
            return None
        return bool(r.value)

    def spawn_in_job(self, job, args, **kw):
        """Start suspended, put it in the job, then resume: no window for it to escape."""
        p = subprocess.Popen(args, creationflags=CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP, **kw)
        ok = bool(self.k32.AssignProcessToJobObject(job, int(p._handle)))
        err = ctypes.get_last_error()
        st = self.nt.NtResumeProcess(int(p._handle)) & 0xFFFFFFFF
        return p, ok, err, st


# --------------------------------------------------------------------------- NVML


class Nvml:
    NA = 0xFFFFFFFFFFFFFFFF
    MODELS = {0: "WDDM", 1: "TCC", 2: "MCDM"}

    def __init__(self):
        root = os.environ.get("SystemRoot", r"C:\Windows")
        cands = ["nvml.dll", os.path.join(root, "System32", "nvml.dll"),
                 os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation", "NVSMI",
                              "nvml.dll")]
        cands += sorted(glob.glob(os.path.join(root, "System32", "DriverStore", "FileRepository", "nv*", "nvml.dll")))
        errors, self.lib = [], None
        for c in cands:
            try:
                self.lib, self.path = ctypes.CDLL(c), c
                break
            except OSError as e:
                errors.append("%s: %s" % (c, e))
        if self.lib is None:
            raise OSError("nvml.dll not found (%s)" % "; ".join(errors[:3]))
        rc = self.lib.nvmlInit_v2()
        if rc:
            raise OSError("nvmlInit_v2 returned %d" % rc)

    def fn(self, *names):
        for n in names:
            f = getattr(self.lib, n, None)
            if f is not None:
                return f
        return None

    def driver_version(self):
        buf = ctypes.create_string_buffer(96)
        return buf.value.decode() if self.lib.nvmlSystemGetDriverVersion(buf, 96) == 0 else None

    def count(self):
        c = ctypes.c_uint()
        return c.value if self.fn("nvmlDeviceGetCount_v2", "nvmlDeviceGetCount")(ctypes.byref(c)) == 0 else 0

    def handle(self, i):
        h = ctypes.c_void_p()
        return h if self.lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(i), ctypes.byref(h)) == 0 else None

    def info(self, h):
        out = {}
        buf = ctypes.create_string_buffer(96)
        if self.lib.nvmlDeviceGetName(h, buf, ctypes.c_uint(96)) == 0:
            out["name"] = buf.value.decode("utf-8", "replace")

        class Pci(ctypes.Structure):
            _fields_ = [("busIdLegacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                        ("device", ctypes.c_uint), ("pciDeviceId", ctypes.c_uint),
                        ("pciSubSystemId", ctypes.c_uint), ("busId", ctypes.c_char * 32)]

        pci = Pci()
        f = self.fn("nvmlDeviceGetPciInfo_v3", "nvmlDeviceGetPciInfo_v2")
        if f is not None and f(h, ctypes.byref(pci)) == 0:
            out["pci_bus_id"] = pci.busId.decode()
            out["pci_device_id"] = pci.pciDeviceId >> 16
            out["pci_vendor_id"] = pci.pciDeviceId & 0xFFFF
        cur, pend = ctypes.c_int(-1), ctypes.c_int(-1)
        f = self.fn("nvmlDeviceGetDriverModel_v2", "nvmlDeviceGetDriverModel")
        rc = f(h, ctypes.byref(cur), ctypes.byref(pend)) if f is not None else -1
        out["driver_model"] = self.MODELS.get(cur.value, "unknown (%d)" % cur.value) if rc == 0 else "rc %d" % rc

        class Mem2(ctypes.Structure):
            _fields_ = [("version", ctypes.c_uint), ("total", ctypes.c_ulonglong), ("reserved", ctypes.c_ulonglong),
                        ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

        m2 = Mem2()
        m2.version = ctypes.sizeof(Mem2) | (2 << 24)
        f = self.fn("nvmlDeviceGetMemoryInfo_v2")
        if f is not None and f(h, ctypes.byref(m2)) == 0:
            out["mem_v2"] = {k: getattr(m2, k) // MIB for k in ("total", "reserved", "free", "used")}
        return out

    def snapshot(self, h):
        lib, s = self.lib, {}

        class Mem(ctypes.Structure):
            _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

        class Util(ctypes.Structure):
            _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

        m = Mem()
        if lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m)) == 0:
            s.update(total_mb=m.total // MIB, used_mb=m.used // MIB, free_mb=m.free // MIB)
        u = Util()
        if lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(u)) == 0:
            s["util"] = u.gpu
        v = ctypes.c_uint()
        if lib.nvmlDeviceGetTemperature(h, ctypes.c_int(0), ctypes.byref(v)) == 0:
            s["temp_c"] = v.value
        if lib.nvmlDeviceGetPowerUsage(h, ctypes.byref(v)) == 0:
            s["power_w"] = round(v.value / 1000.0, 1)
        f = self.fn("nvmlDeviceGetPerformanceState", "nvmlDeviceGetPowerState")
        if f is not None and f(h, ctypes.byref(v)) == 0:
            s["pstate"] = "P%d" % v.value
        s["procs"], s["proc_rc"] = self._procs(h)
        s["proc_util"], s["proc_util_rc"] = self._proc_util(h)
        return s

    def _procs(self, h):
        class Info(ctypes.Structure):
            _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong),
                        ("gpuInstanceId", ctypes.c_uint), ("computeInstanceId", ctypes.c_uint)]

        procs, rcs = {}, {}
        for kind in ("Compute", "Graphics"):
            f = self.fn("nvmlDeviceGet%sRunningProcesses_v3" % kind, "nvmlDeviceGet%sRunningProcesses_v2" % kind)
            if f is None:
                rcs[kind] = "missing"
                continue
            n = 64
            for _ in range(4):
                arr, cnt = (Info * n)(), ctypes.c_uint(n)
                rc = f(h, ctypes.byref(cnt), arr)
                if rc == 7:  # NVML_ERROR_INSUFFICIENT_SIZE
                    n = max(cnt.value, n * 2) + 8
                    continue
                rcs[kind] = rc
                if rc == 0:
                    for i in range(cnt.value):
                        mem = arr[i].usedGpuMemory
                        d = procs.setdefault(str(arr[i].pid), {"kinds": []})
                        d["kinds"].append(kind.lower())
                        d["mem_mb"] = "n/a" if mem == self.NA else mem // MIB
                break
        return procs, rcs

    def _proc_util(self, h):
        class Sample(ctypes.Structure):
            _fields_ = [("pid", ctypes.c_uint), ("timeStamp", ctypes.c_ulonglong), ("smUtil", ctypes.c_uint),
                        ("memUtil", ctypes.c_uint), ("encUtil", ctypes.c_uint), ("decUtil", ctypes.c_uint)]

        f = self.fn("nvmlDeviceGetProcessUtilization")
        if f is None:
            return {}, "missing"
        since = ctypes.c_ulonglong(int((time.time() - 2.5) * 1e6))
        cnt = ctypes.c_uint(0)
        rc = f(h, None, ctypes.byref(cnt), since)
        if rc not in (0, 7) or cnt.value == 0:
            return {}, rc
        arr = (Sample * (cnt.value + 8))()
        cnt = ctypes.c_uint(cnt.value + 8)
        rc = f(h, arr, ctypes.byref(cnt), since)
        if rc != 0:
            return {}, rc
        latest = {}
        for i in range(cnt.value):
            smp = arr[i]
            if smp.pid not in latest or smp.timeStamp > latest[smp.pid][0]:
                latest[smp.pid] = (smp.timeStamp, int(smp.smUtil))
        return {str(pid): v for pid, (_, v) in latest.items()}, 0


# --------------------------------------------------------------------------- PDH (performance counters)

PDH_COUNTERS = {
    "proc_dedicated": r"\GPU Process Memory(*)\Dedicated Usage",
    "proc_shared": r"\GPU Process Memory(*)\Shared Usage",
    "proc_committed": r"\GPU Process Memory(*)\Total Committed",
    "engine_util": r"\GPU Engine(*)\Utilization Percentage",
    "adapter_dedicated": r"\GPU Adapter Memory(*)\Dedicated Usage",
    "adapter_shared": r"\GPU Adapter Memory(*)\Shared Usage",
    "adapter_local": r"\GPU Local Adapter Memory(*)\Local Usage",
}
_PROC_RE = re.compile(r"^pid_(\d+)_luid_0x([0-9a-f]+)_0x([0-9a-f]+)_phys_(\d+)(?:_eng_(\d+)_engtype_(.*))?$", re.I)
_ADAPTER_RE = re.compile(r"^luid_0x([0-9a-f]+)_0x([0-9a-f]+)_phys_(\d+)", re.I)


def luid_key(hi, lo):
    return "%08x_%08x" % (hi & 0xFFFFFFFF, lo & 0xFFFFFFFF)


class Pdh:
    def __init__(self):
        from ctypes import wintypes as wt

        lib = self.lib = ctypes.WinDLL("pdh")
        H, P, R = ctypes.c_void_p, ctypes.POINTER, ctypes.c_uint32
        for name, args in (("PdhOpenQueryW", [wt.LPCWSTR, ctypes.c_size_t, P(H)]),
                           ("PdhAddEnglishCounterW", [H, wt.LPCWSTR, ctypes.c_size_t, P(H)]),
                           ("PdhCollectQueryData", [H]),
                           ("PdhGetFormattedCounterArrayW", [H, wt.DWORD, P(wt.DWORD), P(wt.DWORD), ctypes.c_void_p]),
                           ("PdhCloseQuery", [H])):
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = R, args

        class Value(ctypes.Structure):
            class U(ctypes.Union):
                _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double),
                            ("largeValue", ctypes.c_longlong), ("str", ctypes.c_void_p)]

            _fields_ = [("CStatus", wt.DWORD), ("u", U)]

        class Item(ctypes.Structure):
            _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", Value)]

        self.Item, self.wt = Item, wt

    def raw(self, interval=1.0):
        """({counter: {instance: value}}, {counter: error}) from two collections `interval` apart."""
        lib, q = self.lib, ctypes.c_void_p()
        rc = lib.PdhOpenQueryW(None, 0, ctypes.byref(q))
        if rc:
            raise OSError("PdhOpenQueryW: 0x%08x" % rc)
        vals, errs, handles = {}, {}, {}
        try:
            for key, path in PDH_COUNTERS.items():
                h = ctypes.c_void_p()
                rc = lib.PdhAddEnglishCounterW(q, path, 0, ctypes.byref(h))
                if rc:
                    errs[key] = "0x%08x" % rc
                else:
                    handles[key] = h
            lib.PdhCollectQueryData(q)
            time.sleep(interval)
            lib.PdhCollectQueryData(q)
            for key, h in handles.items():
                vals[key], err = self._array(h)
                if err:
                    errs[key] = err
        finally:
            lib.PdhCloseQuery(q)
        return vals, errs

    def _array(self, h):
        size, n = self.wt.DWORD(0), self.wt.DWORD(0)
        fmt = 0x00000200 | 0x00008000  # PDH_FMT_DOUBLE | PDH_FMT_NOCAP100
        rc = self.lib.PdhGetFormattedCounterArrayW(h, fmt, ctypes.byref(size), ctypes.byref(n), None)
        if rc == 0:
            return {}, None
        if rc != 0x800007D2:  # PDH_MORE_DATA
            return {}, "0x%08x" % rc
        buf = ctypes.create_string_buffer(size.value)
        rc = self.lib.PdhGetFormattedCounterArrayW(h, fmt, ctypes.byref(size), ctypes.byref(n), buf)
        if rc:
            return {}, "0x%08x" % rc
        items = ctypes.cast(buf, ctypes.POINTER(self.Item))
        out = {}
        for i in range(n.value):
            it = items[i]
            if it.FmtValue.CStatus in (0, 1):  # PDH_CSTATUS_VALID_DATA / NEW_DATA
                out[it.szName] = out.get(it.szName, 0.0) + it.FmtValue.u.doubleValue
        return out, None

    def sample(self, interval=1.0):
        vals, errs = self.raw(interval)
        parsed = parse_pdh(vals)
        parsed["errors"] = errs
        return parsed


def parse_pdh(vals):
    """Counter values keyed by instance name -> per-process and per-adapter numbers."""
    procs, adapters = {}, {}
    for key, field in (("proc_dedicated", "dedicated_mb"), ("proc_shared", "shared_mb"),
                       ("proc_committed", "committed_mb")):
        for inst, v in vals.get(key, {}).items():
            m = _PROC_RE.match(inst)
            if m and m.group(6) is None:
                lk = luid_key(int(m.group(2), 16), int(m.group(3), 16))
                d = procs.setdefault("%s|%s" % (m.group(1), lk), {"pid": int(m.group(1)), "luid": lk, "engines": {}})
                d[field] = round(d.get(field, 0) + v / MIB, 1)
    for inst, v in vals.get("engine_util", {}).items():
        m = _PROC_RE.match(inst)
        if m and m.group(6) is not None:
            lk = luid_key(int(m.group(2), 16), int(m.group(3), 16))
            d = procs.setdefault("%s|%s" % (m.group(1), lk), {"pid": int(m.group(1)), "luid": lk, "engines": {}})
            d["engines"][m.group(6)] = round(d["engines"].get(m.group(6), 0) + v, 1)
    for key, field in (("adapter_dedicated", "dedicated_mb"), ("adapter_shared", "shared_mb"),
                       ("adapter_local", "local_mb")):
        for inst, v in vals.get(key, {}).items():
            m = _ADAPTER_RE.match(inst)
            if m:
                lk = luid_key(int(m.group(1), 16), int(m.group(2), 16))
                a = adapters.setdefault(lk, {})
                a[field] = round(a.get(field, 0) + v / MIB, 1)
    return {"procs": procs, "adapters": adapters}


def pdh_for(sample, pid, luid=None):
    """The counters of one process, on one adapter (or summed over all)."""
    out = {"dedicated_mb": 0.0, "shared_mb": 0.0, "committed_mb": 0.0, "engines": {}}
    found = False
    for d in sample.get("procs", {}).values():
        if d["pid"] == pid and (luid is None or d["luid"] == luid):
            found = True
            for f in ("dedicated_mb", "shared_mb", "committed_mb"):
                out[f] = round(out[f] + d.get(f, 0), 1)
            for e, v in d["engines"].items():
                out["engines"][e] = round(out["engines"].get(e, 0) + v, 1)
    out["found"] = found
    return out


# --------------------------------------------------------------------------- DXGI adapters


def dxgi_adapters():
    class GUID(ctypes.Structure):
        _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16),
                    ("Data4", ctypes.c_ubyte * 8)]

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

    class DESC1(ctypes.Structure):
        _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint),
                    ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint),
                    ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                    ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", LUID), ("Flags", ctypes.c_uint)]

    a, b, c, d, e = "770aae78-f26f-4dba-a829-253c83d1b387".split("-")  # IID_IDXGIFactory1
    iid = GUID(int(a, 16), int(b, 16), int(c, 16))
    for i, byte in enumerate(bytes.fromhex(d + e)):
        iid.Data4[i] = byte
    dxgi = ctypes.WinDLL("dxgi")
    dxgi.CreateDXGIFactory1.restype = ctypes.c_long
    dxgi.CreateDXGIFactory1.argtypes = [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]

    def method(obj, index, *argtypes):  # COM call through the object's vtable
        vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[index])

    factory = ctypes.c_void_p()
    hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory))
    if hr != 0:
        raise OSError("CreateDXGIFactory1: 0x%08x" % (hr & 0xFFFFFFFF))
    out = []
    try:
        enum = method(factory, 12, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))  # EnumAdapters1
        for i in range(16):
            ad = ctypes.c_void_p()
            hr = enum(factory, i, ctypes.byref(ad))
            if hr & 0xFFFFFFFF == 0x887A0002:  # DXGI_ERROR_NOT_FOUND: no more adapters
                break
            if hr != 0:
                raise OSError("EnumAdapters1(%d): 0x%08x" % (i, hr & 0xFFFFFFFF))
            try:
                desc = DESC1()
                if method(ad, 10, ctypes.POINTER(DESC1))(ad, ctypes.byref(desc)) == 0:  # GetDesc1
                    out.append({"index": i, "name": desc.Description, "vendor": "%04x" % desc.VendorId,
                                "device": "%04x" % desc.DeviceId,
                                "dedicated_mb": desc.DedicatedVideoMemory // MIB,
                                "shared_mb": desc.SharedSystemMemory // MIB,
                                "luid": luid_key(desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart),
                                "software": bool(desc.Flags & 2)})
            finally:
                method(ad, 2)(ad)  # Release
    finally:
        method(factory, 2)(factory)
    return out


# --------------------------------------------------------------------------- child processes


class Child:
    """A child process that reports in JSON lines; reads them on a thread so waits can time out."""

    def __init__(self, cmd, stdin=True, **kw):
        kw.setdefault("env", dict(os.environ, PYTHONIOENCODING="utf-8"))
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1, **kw)
        self.pid, self.q, self.log, self.msgs = self.p.pid, queue.Queue(), [], []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip("\r\n"))
        self.q.put(None)

    def expect(self, event, timeout):
        deadline = time.time() + timeout
        while True:
            left = deadline - time.time()
            if left <= 0:
                raise TimeoutError("no %r from the child within %ds; output: %s" % (event, timeout, self.log[-5:]))
            try:
                line = self.q.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError("child exited (rc %s) before %r; output: %s" % (self.p.poll(), event, self.log[-8:]))
            try:
                msg = json.loads(line)
            except ValueError:
                self.log.append(line)
                continue
            self.msgs.append(msg)
            if msg.get("event") == "error":
                raise RuntimeError("child failed: %s" % msg.get("error"))
            if msg.get("event") == event:
                return msg

    def drain(self, timeout=5):
        """Collect the remaining output after the child exits."""
        end = time.time() + timeout
        while time.time() < end:
            try:
                line = self.q.get(timeout=0.2)
            except queue.Empty:
                if self.p.poll() is not None:
                    break
                continue
            if line is None:
                break
            try:
                self.msgs.append(json.loads(line))
            except ValueError:
                self.log.append(line)

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def stop(self, timeout=15):
        try:
            if self.p.stdin and self.p.poll() is None:
                self.send("quit")
            self.p.wait(timeout=timeout)
        except Exception:
            self.p.kill()
            self.p.wait(timeout=10)


def child_cuda():
    """CUDA driver API only (nvcuda.dll ships with the NVIDIA driver): known allocations + memset load."""
    cu = ctypes.WinDLL("nvcuda.dll")
    P, ull, sz, i32 = ctypes.POINTER, ctypes.c_ulonglong, ctypes.c_size_t, ctypes.c_int
    for name, args in (("cuInit", [ctypes.c_uint]), ("cuDeviceGet", [P(i32), i32]),
                       ("cuDeviceGetName", [ctypes.c_char_p, i32, i32]),
                       ("cuDeviceGetPCIBusId", [ctypes.c_char_p, i32, i32]),
                       ("cuDevicePrimaryCtxRetain", [P(ctypes.c_void_p), i32]), ("cuCtxSetCurrent", [ctypes.c_void_p]),
                       ("cuMemGetInfo_v2", [P(sz), P(sz)]), ("cuMemAlloc_v2", [P(ull), sz]),
                       ("cuMemsetD32_v2", [ull, ctypes.c_uint, sz]), ("cuCtxSynchronize", []),
                       ("cuMemFree_v2", [ull])):
        fn = getattr(cu, name)
        fn.restype, fn.argtypes = ctypes.c_int, args
    cmds = queue.Queue()

    def ck(rc, what):
        if rc:
            raise RuntimeError("%s failed: CUresult %d" % (what, rc))

    def worker():
        try:
            ck(cu.cuInit(0), "cuInit")
            dev = i32()
            ck(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
            name, bus = ctypes.create_string_buffer(256), ctypes.create_string_buffer(64)
            cu.cuDeviceGetName(name, 256, dev)
            cu.cuDeviceGetPCIBusId(bus, 64, dev)
            ctx = ctypes.c_void_p()
            ck(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
            ck(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
            free, total = sz(), sz()

            def used_mb():
                cu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total))
                return (total.value - free.value) // MIB

            ctx_used = used_mb()
            emit(event="ready", pid=os.getpid(), device=name.value.decode(), bus=bus.value.decode(),
                 free_mb=free.value // MIB, total_mb=total.value // MIB, cuda_used_mb=ctx_used)
            bufs, busy, n = [], False, 0
            while True:
                try:
                    cmd = cmds.get_nowait() if busy and bufs else cmds.get(timeout=0.2)
                except queue.Empty:
                    cmd = None
                if cmd:
                    op, _, arg = cmd.partition(" ")
                    if op == "alloc":
                        ptr, size = ull(), int(arg) * MIB
                        rc = cu.cuMemAlloc_v2(ctypes.byref(ptr), size)
                        if rc == 0:
                            bufs.append((ptr.value, size))
                            cu.cuMemsetD32_v2(ptr.value, 0, size // 4)  # touch it: make it resident
                            cu.cuCtxSynchronize()
                        emit(event="allocated", rc=rc, alloc_mb=sum(b for _, b in bufs) // MIB, cuda_used_mb=used_mb())
                    elif op == "busy":
                        busy = arg == "1"
                        emit(event="busy", busy=busy)
                    elif op == "quit":
                        break
                if busy and bufs:
                    for p, size in bufs:
                        cu.cuMemsetD32_v2(p, n & 0xFFFFFFFF, size // 4)
                    cu.cuCtxSynchronize()
                    n += 1
            for p, _ in bufs:
                cu.cuMemFree_v2(p)
            emit(event="done")
        except Exception as e:
            emit(event="error", error=repr(e))
        finally:
            os._exit(0)

    threading.Thread(target=worker, daemon=True).start()
    for line in sys.stdin:
        cmds.put(line.strip())
    cmds.put("quit")
    time.sleep(30)


def child_torch():
    """A short PyTorch run: a 1 GiB tensor plus matmuls, to see what the counters show for torch."""
    stop = threading.Event()

    def watch_stdin():
        for line in sys.stdin:
            if line.strip() == "quit":
                break
        stop.set()

    threading.Thread(target=watch_stdin, daemon=True).start()
    import torch

    base = {"pid": os.getpid(), "torch": torch.__version__, "cuda": getattr(torch.version, "cuda", None)}
    if not torch.cuda.is_available():
        emit(event="ready", cuda_available=False, **base)
        stop.wait(60)
        return
    dev = torch.device("cuda")
    blob = torch.empty(1024 * MIB, dtype=torch.uint8, device=dev)
    blob.fill_(1)
    a = torch.randn(4096, 4096, device=dev)
    for _ in range(3):
        a = torch.tanh(a @ a)
    torch.cuda.synchronize()
    emit(event="ready", cuda_available=True, device=torch.cuda.get_device_name(0),
         reserved_mb=torch.cuda.memory_reserved() // MIB, allocated_mb=torch.cuda.memory_allocated() // MIB, **base)
    while not stop.is_set():
        a = torch.tanh(a @ a)
        torch.cuda.synchronize()
    emit(event="done", max_reserved_mb=torch.cuda.max_memory_reserved() // MIB)
    del blob


def child_tree():
    g = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    emit(event="ready", pid=os.getpid(), grandchild=g.pid)
    time.sleep(60)


def child_break(handler):
    if handler:  # what the gpuq guard would do in every gated Python it starts
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    emit(event="ready", pid=os.getpid(), exe=sys.executable)
    try:
        end = time.time() + 20
        while time.time() < end:
            time.sleep(0.05)
        emit(event="timeout")
        sys.exit(3)
    except KeyboardInterrupt:
        emit(event="caught")
        sys.exit(42)


def child_wrapper(spec):
    """Stand-in for `gpuq run` in a hidden console: start a process group, Ctrl+Break it."""
    spec = json.loads(spec)
    res = {"via": spec["via"], "handler": spec["handler"]}
    try:
        c = Child(spec["cmd"] + [HERE, "--child", "break"] + (["--handler"] if spec["handler"] else []),
                  stdin=False, creationflags=CREATE_NEW_PROCESS_GROUP)
        ready = c.expect("ready", 30)
        res.update(launcher_pid=c.pid, python_pid=ready["pid"], redirected=ready["pid"] != c.pid)
        time.sleep(0.3)
        os.kill(c.pid, signal.CTRL_BREAK_EVENT)
        try:
            rc = c.p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            c.p.kill()
            rc = "timeout"
        c.drain()
        res.update(rc=rc if not isinstance(rc, int) else rc & 0xFFFFFFFF,
                   caught=any(m.get("event") == "caught" for m in c.msgs))
    except Exception as e:
        res["error"] = repr(e)
    emit(event="result", **res)


# --------------------------------------------------------------------------- host checks


def host_checks(w, tmp, report):
    checks = report.setdefault("checks", {})

    def rec(name, ok, detail="", **data):
        checks[name] = dict(ok=ok, detail=detail, **data)

    def guarded(name, fn):
        try:
            fn()
        except Exception as e:
            rec(name, False, "raised %r" % e, trace=traceback.format_exc())

    def parents():
        procs = w.processes()
        me = next((p for p in procs if p["pid"] == os.getpid()), None)
        denied = [p["exe"] for p in procs if p["pid"] > 4 and w.start_time(p["pid"]) is None]
        rec("toolhelp_parent", bool(me) and me["ppid"] == os.getppid(),
            "%d processes; this probe's parent %s, os.getppid() %d" % (len(procs), me and me["ppid"], os.getppid()))
        rec("query_access", None, "%d of %d processes refuse a limited query (start time)" % (len(denied), len(procs)),
            denied=sorted(set(denied))[:30])

    def single():
        args = [sys.executable, "-c", "import time; time.sleep(30)", "arg with space", 'quote"d', "C:\\dir\\"]
        p = subprocess.Popen(args)
        try:
            time.sleep(0.3)
            st1, st2, mine = w.start_time(p.pid), None, w.start_time(os.getpid())
            time.sleep(0.2)
            st2 = w.start_time(p.pid)
            cl, img = w.cmdline(p.pid), w.image(p.pid)
            alive_before = w.alive(p.pid, st1)
            wrong_start = w.alive(p.pid, (st1 or 0) + 1)
        finally:
            p.kill()
            p.wait()
        alive_after = w.alive(p.pid, st1)
        expected = subprocess.list2cmdline(args)
        rec("start_time", bool(st1) and st1 == st2 and st1 != mine, "stable %s, differs from this process %s"
            % (st1 == st2, st1 != mine))
        rec("alive", alive_before and not wrong_start and not alive_after,
            "running %s, other start time %s, after exit %s" % (alive_before, wrong_start, alive_after))
        rec("cmdline", cl == expected, "matches" if cl == expected else "got %r, expected %r" % (cl, expected))
        rec("image_path", bool(img) and img.lower().endswith(".exe"), img or "none")

    def job_tree(terminate):
        job = w.new_job()
        p, ok, err, st = w.spawn_in_job(job, [sys.executable, HERE, "--child", "tree"], stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        gh = None
        try:
            lines = queue.Queue()
            threading.Thread(target=lambda: lines.put(p.stdout.readline()), daemon=True).start()
            try:
                g = json.loads(lines.get(timeout=30))["grandchild"]
            except queue.Empty:
                raise TimeoutError("no ready line from the child (assign %s, err %d, resume 0x%x)" % (ok, err, st))
            gh = w.open(g, w.QUERY_LIMITED | w.SYNCHRONIZE | 0x1)  # + PROCESS_TERMINATE for cleanup
            g_in = w.in_job(gh, job) if gh else None
            if terminate:
                w.k32.TerminateJobObject(job, 7)
            else:
                w.close(job)
                job = None
            try:
                rc = p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                rc = "still running"
            g_dead = bool(gh) and w.k32.WaitForSingleObject(gh, 10000) == 0
            name = "job_terminate" if terminate else "job_kill_on_close"
            how = "TerminateJobObject" if terminate else "closing the job handle"
            rec(name, ok and st == 0 and bool(g_in) and g_dead and rc != "still running",
                "assign %s (err %d), resume 0x%x, grandchild in job %s; after %s: child rc %s, grandchild ended %s"
                % (ok, err, st, g_in, how, rc, g_dead))
        finally:
            if p.poll() is None:
                p.kill()
            if gh:
                w.k32.TerminateProcess(gh, 1)
                w.close(gh)
            if job:
                w.close(job)

    def in_job():
        rec("probe_in_job", None, "this probe already runs inside a job object: %s"
            % w.in_job(w.k32.GetCurrentProcess(), None))

    def breaks():
        venv_py = None
        vdir = os.path.join(tmp, "venv")
        try:
            r = subprocess.run([sys.executable, "-m", "venv", "--without-pip", vdir], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=120)
            venv_err = r.stderr.strip()[-200:]
            if r.returncode == 0 and os.path.exists(os.path.join(vdir, "Scripts", "python.exe")):
                venv_py = os.path.join(vdir, "Scripts", "python.exe")
        except Exception as e:
            venv_err = repr(e)
        py = shutil.which("py")
        cases = [("break_handler", [sys.executable], True), ("break_no_handler", [sys.executable], False),
                 ("break_handler_venv", [venv_py] if venv_py else None, True),
                 ("break_handler_py_launcher", [py] if py else None, True)]
        for name, cmd, handler in cases:
            if cmd is None:
                rec(name, None, "skipped: %s" % ("could not create a venv: %s" % venv_err
                                                 if "venv" in name else "no py launcher"))
                continue
            spec = json.dumps({"cmd": cmd, "via": name, "handler": handler})
            c = Child([sys.executable, HERE, "--child", "wrapper", "--spec", spec], stdin=False,
                      creationflags=CREATE_NO_WINDOW)
            try:
                res = c.expect("result", 60)
            finally:
                c.stop()
            if handler:
                ok = res.get("caught") is True and res.get("rc") == 42
                want = "KeyboardInterrupt, exit 42"
            else:
                ok = None
                want = "informational: no handler, Python's default Ctrl+Break action"
            rc = res.get("rc")
            rec(name, ok, "%s -> caught %s, rc %s%s (%s)" % (
                "redirected launcher" if res.get("redirected") else "direct", res.get("caught"),
                "0x%x" % rc if isinstance(rc, int) and rc > 255 else rc,
                ", error %s" % res["error"] if res.get("error") else "", want), result=res)

    def sqlite_wal():
        db = os.path.join(tmp, "q.db")
        c1 = sqlite3.connect(db, timeout=5)
        mode = c1.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        c1.execute("CREATE TABLE t (x)")
        c1.commit()
        c2 = sqlite3.connect(db, timeout=5)
        c1.execute("BEGIN IMMEDIATE")
        c1.execute("INSERT INTO t VALUES (1)")
        during = c2.execute("SELECT count(*) FROM t").fetchone()[0]
        c1.commit()
        after = c2.execute("SELECT count(*) FROM t").fetchone()[0]
        c1.close()
        c2.close()
        rec("sqlite_wal", mode == "wal" and during == 0 and after == 1,
            "journal %s, reader saw %d during / %d after the write" % (mode, during, after))

    def lock():
        import msvcrt

        path = os.path.join(tmp, "init.lock")
        code = ("import msvcrt, sys\nf = open(sys.argv[1], 'a+b')\nf.seek(0)\ntry:\n"
                "    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)\n    print('acquired')\n"
                "except OSError:\n    print('blocked')\n")
        f = open(path, "a+b")
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        held = subprocess.run([sys.executable, "-c", code, path], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.strip()
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        f.close()
        free = subprocess.run([sys.executable, "-c", code, path], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.strip()
        rec("file_lock", held == "blocked" and free == "acquired",
            "other process while held: %s, after release: %s" % (held, free))

    for name, fn in (("toolhelp_parent", parents), ("single_process", single),
                     ("job_kill_on_close", lambda: job_tree(False)), ("job_terminate", lambda: job_tree(True)),
                     ("probe_in_job", in_job), ("break_tests", breaks), ("sqlite_wal", sqlite_wal),
                     ("file_lock", lock)):
        guarded(name, fn)


# --------------------------------------------------------------------------- Pythons and the hook

HOOK_CODE = ("import json, os, sys, importlib.util as u; print(json.dumps({'hook': os.environ.get('GPUQ_PROBE_HOOK'),"
             " 'version': sys.version.split()[0], 'exe': sys.executable,"
             " 'venv': sys.prefix != getattr(sys, 'base_prefix', sys.prefix),"
             " 'conda': os.path.isdir(os.path.join(sys.prefix, 'conda-meta')),"
             " 'torch': u.find_spec('torch') is not None, 'bits': 64 if sys.maxsize > 2**32 else 32}))")


def find_pythons(extra):
    seen, out, skipped = set(), [], []

    def add(path, source):
        if not path or not os.path.isfile(path) or len(out) >= 12:
            return
        low = path.lower()
        if os.path.basename(os.path.dirname(low)) == "windowsapps":
            # An app-execution alias: only real if a Store Python is installed (else it opens the Store).
            if not glob.glob(os.path.join(os.path.dirname(path), "PythonSoftwareFoundation.Python.*")):
                skipped.append("%s (Store alias, no Store Python installed)" % path)
                return
        key = os.path.normcase(os.path.abspath(path))
        if key not in seen:
            seen.add(key)
            out.append({"path": path, "source": source})

    add(sys.executable, "runs this probe")
    for p in extra:
        add(p, "--python")
    py = shutil.which("py")
    if py:
        try:
            r = subprocess.run([py, "-0p"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
            for line in r.stdout.splitlines():
                m = re.search(r"([A-Za-z]:\\.*?\.exe)\s*$", line)
                if m:
                    add(m.group(1), "py -0p")
        except Exception:
            pass
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if d.strip('" '):
            add(os.path.join(d.strip('" '), "python.exe"), "PATH")
    home = os.environ.get("USERPROFILE", "")
    roots = [os.path.join(b, n) for b in (home, os.environ.get("LOCALAPPDATA", ""),
                                          os.environ.get("ProgramData", r"C:\ProgramData"))
             for n in ("miniconda3", "anaconda3", "miniforge3", "mambaforge")]
    for root in roots:
        add(os.path.join(root, "python.exe"), "conda base")
        for env in sorted(glob.glob(os.path.join(root, "envs", "*", "python.exe"))):
            add(env, "conda env")
    return out, skipped


def hook_checks(tmp, pythons):
    hook = os.path.join(tmp, "hook")
    os.makedirs(hook, exist_ok=True)
    with open(os.path.join(hook, "sitecustomize.py"), "w") as f:
        f.write("import os\nos.environ['GPUQ_PROBE_HOOK'] = 'loaded'\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([hook] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    for py in pythons:
        try:
            r = subprocess.run([py["path"], "-c", HOOK_CODE], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, env=env)
            info = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else {}
            py.update(info)
            py["ok"] = info.get("hook") == "loaded"
            if not info:
                py["error"] = (r.stderr or r.stdout).strip()[-300:]
        except Exception as e:
            py.update(ok=False, error=repr(e))


# --------------------------------------------------------------------------- GPU workloads


def gpu_section(report, nv, pdh, adapters):
    gpu = report.setdefault("gpu", {})
    dev = nv.handle(0) if nv else None
    nv_luid = next((a["luid"] for a in adapters if a["vendor"] == "%04x" % NVIDIA_VENDOR), None)
    gpu["dxgi_nvidia_luid"] = nv_luid

    def sample(label, pid, alloc=None, extra=None):
        row = {"label": label, "alloc_mb": alloc}
        if pdh:
            s = pdh.sample(1.0)
            row["pdh_all_luids"] = pdh_for(s, pid)
            row["pdh"] = pdh_for(s, pid, nv_luid) if nv_luid else row["pdh_all_luids"]
            row["pdh_adapters"] = s["adapters"]
            row["pdh_errors"] = s["errors"]
            row["pdh_luids_of_pid"] = sorted({d["luid"] for d in s["procs"].values() if d["pid"] == pid})
            if nv_luid:
                top = sorted((d for d in s["procs"].values() if d["luid"] == nv_luid),
                             key=lambda d: -d.get("dedicated_mb", 0))[:12]
                row["pdh_top"] = [{"pid": d["pid"], "dedicated_mb": d.get("dedicated_mb", 0),
                                   "engines": {k: v for k, v in d["engines"].items() if v >= 0.5}} for d in top]
        if dev is not None:
            snap = nv.snapshot(dev)
            mine = snap["procs"].get(str(pid))
            row["nvml"] = {k: snap.get(k) for k in ("used_mb", "free_mb", "util", "temp_c", "power_w", "pstate")}
            row["nvml"]["proc"] = mine
            row["nvml"]["proc_util"] = snap["proc_util"].get(str(pid))
            row["nvml"]["proc_util_rc"] = snap["proc_util_rc"]
            row["nvml"]["proc_rc"] = snap["proc_rc"]
            row["nvml"]["nprocs"] = len(snap["procs"])
            row["nvml"]["procs"] = snap["procs"]
        if extra:
            row.update(extra)
        return row

    # Baseline: who is on the GPU before we start.
    if pdh or dev is not None:
        try:
            gpu["baseline"] = sample("baseline", -1)
        except Exception as e:
            gpu["baseline_error"] = repr(e)

    # 1. The CUDA driver API workload.
    rows = gpu.setdefault("cuda_steps", [])
    c = None
    try:
        c = Child([sys.executable, HERE, "--child", "cuda"])
        ready = c.expect("ready", 90)
        gpu["cuda_ready"] = ready
        pid = ready["pid"]
        free = ready.get("free_mb") or 4096
        step = max(64, min(2048, int(free * 0.4)) // 3 // 64 * 64)
        time.sleep(0.5)
        rows.append(sample("context only", pid, 0, {"cuda_used_mb": ready.get("cuda_used_mb")}))
        c.send("busy 1")
        c.expect("busy", 10)
        for _ in range(3):
            c.send("alloc %d" % step)
            a = c.expect("allocated", 60)
            if a["rc"]:
                gpu["alloc_error"] = "cuMemAlloc returned %d" % a["rc"]
                break
            time.sleep(1.0)
            rows.append(sample("busy, %d MB allocated" % a["alloc_mb"], pid, a["alloc_mb"],
                               {"cuda_used_mb": a.get("cuda_used_mb")}))
        smi = shutil.which("nvidia-smi") or os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32",
                                                         "nvidia-smi.exe")
        if os.path.exists(smi):
            try:
                gpu["nvidia_smi"] = subprocess.run([smi], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20).stdout[-6000:]
            except Exception as e:
                gpu["nvidia_smi"] = repr(e)
        c.send("busy 0")
        c.expect("busy", 10)
        time.sleep(2.0)
        last = rows[-1]["alloc_mb"] if rows else 0
        rows.append(sample("idle, %d MB allocated" % last, pid, last))
        c.stop()
        c = None
        time.sleep(1.5)
        rows.append(sample("after exit", pid, 0))
    except Exception as e:
        gpu["cuda_error"] = repr(e)
        gpu["cuda_trace"] = traceback.format_exc()
    finally:
        if c is not None:
            c.p.kill()

    # 2. PyTorch, with the first Python that has it.
    torch_py = next((p for p in report.get("pythons", []) if p.get("torch")), None)
    if torch_py:
        t = gpu.setdefault("torch", {"python": torch_py["path"]})
        c = None
        try:
            c = Child([torch_py["path"], HERE, "--child", "torch"])
            ready = c.expect("ready", 240)
            t["ready"] = ready
            if ready.get("cuda_available"):
                time.sleep(1.0)
                t["busy"] = [sample("torch busy", ready["pid"], ready.get("reserved_mb")) for _ in range(2)]
            c.send("quit")
            t["done"] = c.expect("done", 60) if ready.get("cuda_available") else None
            c.stop()
            c = None
        except Exception as e:
            t["error"] = repr(e)
            if c is not None:
                t["log"] = c.log[-20:]
        finally:
            if c is not None:
                c.p.kill()


# --------------------------------------------------------------------------- summary


def _mb(v):
    return "-" if v is None else ("%d" % round(v) if isinstance(v, (int, float)) else str(v))


def _engines(eng, floor=1.0):
    items = sorted(((k, v) for k, v in (eng or {}).items() if v >= floor), key=lambda kv: -kv[1])
    return ", ".join("%s %d%%" % (k, round(v)) for k, v in items[:3]) or "-"


def summarize(report):
    L = []
    s = report.get("system", {})
    L.append("probe v%s | %s | Python %s %s | admin %s" % (
        report.get("probe_version"), s.get("windows"), s.get("python"), s.get("machine"), s.get("admin")))
    gpu = report.get("gpu", {})
    for d in gpu.get("devices", []):
        L.append("GPU %s: %s | driver %s | %s | PCI %s | %s" % (
            d.get("index"), d.get("name"), gpu.get("driver"), d.get("driver_model"), d.get("pci_bus_id"),
            ", ".join("%s %s MB" % (k, v) for k, v in (d.get("mem_v2") or {}).items())))
    if gpu.get("nvml_error"):
        L.append("NVML: %s" % gpu["nvml_error"])
    ads = report.get("adapters", [])
    if ads:
        L.append("Adapters (DXGI): " + "; ".join("%s [%s, luid %s, %s MB%s]" % (
            a["name"], a["vendor"], a["luid"], a["dedicated_mb"], ", software" if a["software"] else "") for a in ads))
    elif report.get("adapters_error"):
        L.append("Adapters (DXGI): %s" % report["adapters_error"])
    r = report.get("registry", {})
    L.append("HAGS %s | PYTHONPATH user: %s | system: %s" % (r.get("hags"), r.get("pythonpath_user") or "not set",
                                                             r.get("pythonpath_system") or "not set"))

    rows = gpu.get("cuda_steps", [])
    L.append("")
    L.append("VRAM per process (CUDA driver API test process)")
    if gpu.get("cuda_error"):
        L.append("  CUDA test failed: %s" % gpu["cuda_error"])
    if rows:
        ready = gpu.get("cuda_ready", {})
        L.append("  device %s (%s), cuMemGetInfo total %s MB" % (ready.get("device"), ready.get("bus"),
                                                                ready.get("total_mb")))
        L.append("  %-26s %6s %9s %7s %9s %9s %9s  %-26s %s" % (
            "step", "alloc", "PDH ded", "shared", "NVML used", "CUDA used", "NVML proc", "PDH engines", "NVML SM%"))
        for row in rows:
            p, n = row.get("pdh") or {}, row.get("nvml") or {}
            proc = n.get("proc") or {}
            L.append("  %-26s %6s %9s %7s %9s %9s %9s  %-26s %s" % (
                row["label"][:26], _mb(row.get("alloc_mb")), _mb(p.get("dedicated_mb")) if p.get("found") else "absent",
                _mb(p.get("shared_mb")), _mb(n.get("used_mb")), _mb(row.get("cuda_used_mb")),
                proc.get("mem_mb", "absent") if n else "-", _engines(p.get("engines"))[:26],
                _mb(n.get("proc_util")) + " (rc %s)" % n.get("proc_util_rc") if n else "-"))
        ctx = next((r for r in rows if r["label"] == "context only"), {})
        base = ctx.get("pdh", {}).get("dedicated_mb") if ctx.get("pdh", {}).get("found") else None
        errs = []
        for row in rows:
            p = row.get("pdh") or {}
            if base is not None and p.get("found") and row["label"].startswith(("busy", "idle")):
                errs.append(p["dedicated_mb"] - base - row["alloc_mb"])
        if errs:
            worst = max(errs, key=abs)
            L.append("  verdict: PDH dedicated = context %s MB + allocations, worst error %+d MB -> %s" % (
                _mb(base), round(worst), "TRACKS" if abs(worst) <= max(64, 0.05 * max(r["alloc_mb"] for r in rows))
                else "DOES NOT TRACK"))
        work = [r for r in rows if r["label"].startswith(("busy", "idle"))]
        luids = work[-1].get("pdh_luids_of_pid") if work else None
        L.append("  NVIDIA luid: DXGI %s | counters of the test process on %s" % (gpu.get("dxgi_nvidia_luid"), luids))
        nproc = [r.get("nvml", {}).get("proc") for r in work]
        L.append("  NVML per-process VRAM for the test process: %s" % (
            ", ".join(str((x or {}).get("mem_mb", "absent")) for x in nproc) or "-"))
    t = gpu.get("torch")
    if t:
        L.append("")
        rd = t.get("ready") or {}
        if t.get("error"):
            L.append("PyTorch (%s): failed: %s" % (t.get("python"), t["error"]))
        elif not rd.get("cuda_available"):
            L.append("PyTorch %s (%s): CUDA not available" % (rd.get("torch"), t.get("python")))
        else:
            L.append("PyTorch %s / CUDA %s (%s)" % (rd.get("torch"), rd.get("cuda"), t.get("python")))
            for row in t.get("busy", []):
                p, n = row.get("pdh") or {}, row.get("nvml") or {}
                L.append("  reserved %s MB | PDH dedicated %s MB (overhead %s MB) | NVML proc %s | engines %s | "
                         "NVML util %s%%, proc SM %s" % (
                             rd.get("reserved_mb"), _mb(p.get("dedicated_mb")),
                             _mb((p.get("dedicated_mb") or 0) - (rd.get("reserved_mb") or 0)),
                             (n.get("proc") or {}).get("mem_mb", "absent"), _engines(p.get("engines")),
                             n.get("util"), n.get("proc_util")))
    base = gpu.get("baseline") or {}
    if base.get("pdh_top"):
        L.append("")
        L.append("Other processes on the NVIDIA adapter before the test (PDH dedicated MB):")
        names = report.get("process_names", {})
        L.append("  " + (", ".join("%s %s" % (names.get(str(d["pid"]), d["pid"]), _mb(d["dedicated_mb"]))
                                   for d in base["pdh_top"] if d["dedicated_mb"] >= 1) or "none"))
    L.append("")
    L.append("Process control")
    for name, c in report.get("checks", {}).items():
        mark = {True: " OK ", False: "FAIL", None: "info"}[c.get("ok")]
        L.append("  [%s] %s: %s" % (mark, name, c.get("detail")))
    L.append("")
    L.append("Pythons (PYTHONPATH sitecustomize hook)")
    for p in report.get("pythons", []):
        mark = " OK " if p.get("ok") else "FAIL"
        L.append("  [%s] %s %s | %s | venv %s, conda %s, torch %s%s" % (
            mark, p.get("version", "?"), p["path"], p["source"], p.get("venv"), p.get("conda"), p.get("torch"),
            " | %s" % p["error"] if p.get("error") else ""))
    for sk in report.get("pythons_skipped", []):
        L.append("  [skip] %s" % sk)
    if report.get("section_errors"):
        L.append("")
        L.append("Probe errors: %s" % report["section_errors"])
    return L


# --------------------------------------------------------------------------- redaction and main


def gpu_pids(report):
    gpu, pids = report.get("gpu", {}), set()
    rows = list(gpu.get("cuda_steps", [])) + list((gpu.get("torch") or {}).get("busy", []))
    if gpu.get("baseline"):
        rows.append(gpu["baseline"])
    for row in rows:
        pids.update(str(d["pid"]) for d in row.get("pdh_top", []))
        pids.update((row.get("nvml") or {}).get("procs", {}).keys())
    return pids


def redactor():
    pairs, values = [], []
    for var, label in (("USERPROFILE", "%USERPROFILE%"), ("COMPUTERNAME", "<computer>")):
        v = os.environ.get(var)
        if v and len(v) >= 3:
            values.append((v, label))
            if var == "USERPROFILE":
                try:
                    buf = ctypes.create_unicode_buffer(1024)
                    if ctypes.windll.kernel32.GetShortPathNameW(v, buf, 1024) and buf.value.lower() != v.lower():
                        values.append((buf.value, label))
                except Exception:
                    pass
    for v, label in values:
        pairs.append((re.compile(re.escape(v), re.I), label))
        pairs.append((re.compile(re.escape(v.replace("\\", "/")), re.I), label))
    user = os.environ.get("USERNAME")
    if user and len(user) >= 3:
        pairs.append((re.compile(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(user), re.I), "<user>"))

    def red(x):
        if isinstance(x, str):
            for rx, label in pairs:
                x = rx.sub(lambda m: label, x)
            return x
        if isinstance(x, dict):
            return {red(k): red(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [red(v) for v in x]
        return x

    return red


def system_info(report):
    s = report["system"] = {}
    v = sys.getwindowsversion()
    s["windows"] = "%s %s build %d" % (platform.system(), platform.release(), v.build)
    s["python"] = platform.python_version()
    s["machine"] = platform.machine()
    try:
        s["admin"] = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        s["admin"] = None
    import winreg

    def reg(root, path, name):
        try:
            with winreg.OpenKey(root, path) as k:
                return winreg.QueryValueEx(k, name)[0]
        except OSError:
            return None

    hags = reg(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers", "HwSchMode")
    report["registry"] = {
        "pythonpath_user": reg(winreg.HKEY_CURRENT_USER, "Environment", "PYTHONPATH"),
        "pythonpath_system": reg(winreg.HKEY_LOCAL_MACHINE,
                                 r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment", "PYTHONPATH"),
        "hags": {2: "on", 1: "off"}.get(hags, "default (%s)" % hags),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="gpuq hardware probe for Windows (changes nothing).")
    ap.add_argument("--python", action="append", default=[], help="another Python to test (repeatable)")
    ap.add_argument("--no-gpu-load", action="store_true", help="skip the CUDA and PyTorch test processes")
    ap.add_argument("--ci", action="store_true", help="CI mode: no GPU expected; exit 1 if a host check fails")
    ap.add_argument("--out", help="where to write the JSON report")
    ap.add_argument("--child", choices=["cuda", "torch", "tree", "break", "wrapper"], help=argparse.SUPPRESS)
    ap.add_argument("--handler", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--spec", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child == "cuda":
        return child_cuda()
    if a.child == "torch":
        return child_torch()
    if a.child == "tree":
        return child_tree()
    if a.child == "break":
        return child_break(a.handler)
    if a.child == "wrapper":
        return child_wrapper(a.spec)
    if not IS_WIN:
        print("This probe is for Windows. (gpuq runs natively on Linux.)")
        return 2

    t0 = time.time()
    report = {"probe_version": PROBE_VERSION, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "section_errors": {}}
    tmp = tempfile.mkdtemp(prefix="gpuq-probe-")
    try:
        return _run(a, report, tmp, t0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run(a, report, tmp, t0):

    def section(name, fn, *args):
        print("[%5.1fs] %s ..." % (time.time() - t0, name), flush=True)
        try:
            return fn(*args)
        except Exception as e:
            report["section_errors"][name] = repr(e)
            report.setdefault("traces", {})[name] = traceback.format_exc()
            return None

    section("system", system_info, report)
    w = section("win32", Win32)
    if w:
        section("process control", host_checks, w, tmp, report)

    def pythons():
        found, skipped = find_pythons(a.python)
        report["pythons_skipped"] = skipped
        hook_checks(tmp, found)
        report["pythons"] = found

    section("pythons", pythons)
    report["adapters"] = section("adapters", dxgi_adapters) or []
    if "adapters" in report["section_errors"]:
        report["adapters_error"] = report["section_errors"]["adapters"]

    gpu = report.setdefault("gpu", {})
    nv = None
    try:
        nv = Nvml()
        gpu["nvml_path"] = nv.path
        gpu["driver"] = nv.driver_version()
        gpu["devices"] = []
        for i in range(nv.count()):
            h = nv.handle(i)
            if h is not None:
                d = nv.info(h)
                d["index"] = i
                gpu["devices"].append(d)
    except Exception as e:
        gpu["nvml_error"] = repr(e)
    pdh = section("performance counters", Pdh)
    if not a.no_gpu_load and (nv is not None or not a.ci):
        section("gpu workloads", gpu_section, report, nv, pdh, report["adapters"])
    elif pdh:
        try:
            report["pdh_sample"] = pdh.sample(1.0)
        except Exception as e:
            report["section_errors"]["pdh_sample"] = repr(e)
    if w:  # names of the processes the GPU sections mention, and no others
        procs = section("process names", w.processes) or []
        report["process_names"] = {str(p["pid"]): p["exe"] for p in procs if str(p["pid"]) in gpu_pids(report)}
    if nv is not None:
        nv.lib.nvmlShutdown()
    report["seconds"] = round(time.time() - t0, 1)

    red = redactor()
    report = red(report)
    out = a.out or os.path.join(os.getcwd(), "gpuq-probe-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
    try:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, default=str)
    except OSError:
        out = os.path.join(tempfile.gettempdir(), os.path.basename(out))
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, default=str)
    try:
        lines = summarize(report)
    except Exception:
        lines = ["summary failed:"] + traceback.format_exc().splitlines()
    print()
    print("=" * 30 + " gpuq Windows probe: copy from here " + "=" * 30)
    for line in lines:
        print(red(line))
    print("Saved: %s" % red(out))
    print("=" * 40 + " to here " + "=" * 47)
    if a.ci:
        failed = [n for n, c in report.get("checks", {}).items() if c.get("ok") is False]
        me = next((p for p in report.get("pythons", []) if p.get("source") == "runs this probe"), {})
        if not me.get("ok"):
            failed.append("hook in this Python")
        if failed:
            print("CI: failed checks: %s" % ", ".join(failed))
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
