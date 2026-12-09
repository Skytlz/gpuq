"""Windows API through ctypes (no dependencies): processes, Job Objects, consoles, the
per-user environment and the GPU memory performance counters.

Imported only on Windows. docs/windows-port.md explains why each piece is needed;
tools/win_probe.py verified each of them on real hardware.
"""

from __future__ import annotations

import ctypes
import os
import signal
import threading
import time
from ctypes import wintypes as wt
from typing import Callable, Dict, List, Optional, Tuple

MIB = 1024 * 1024

PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
THREAD_SUSPEND_RESUME = 0x0002
STILL_ACTIVE = 259
ERROR_ACCESS_DENIED = 5

CREATE_SUSPENDED = 0x00000004
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008

_P = ctypes.POINTER
_INVALID = ctypes.c_void_p(-1).value


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ProcessID", wt.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wt.DWORD), ("cntThreads", wt.DWORD),
                ("th32ParentProcessID", wt.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", wt.DWORD),
                ("szExeFile", ctypes.c_wchar * 260)]


class _THREADENTRY32(ctypes.Structure):
    _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ThreadID", wt.DWORD),
                ("th32OwnerProcessID", wt.DWORD), ("tpBasePri", ctypes.c_long), ("tpDeltaPri", ctypes.c_long),
                ("dwFlags", wt.DWORD)]


class _BASIC_LIMIT(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wt.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wt.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wt.DWORD), ("SchedulingClass", wt.DWORD)]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]


class _EXTENDED_LIMIT(ctypes.Structure):
    _fields_ = [("Basic", _BASIC_LIMIT), ("Io", _IO_COUNTERS), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


class _UNICODE_STRING(ctypes.Structure):
    _fields_ = [("Length", ctypes.c_ushort), ("MaximumLength", ctypes.c_ushort), ("Buffer", ctypes.c_void_p)]


def _bind():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    nt = ctypes.WinDLL("ntdll")
    H, D, B = wt.HANDLE, wt.DWORD, wt.BOOL
    for name, res, args in (
        ("OpenProcess", H, [D, B, D]),
        ("OpenThread", H, [D, B, D]),
        ("CloseHandle", B, [H]),
        ("GetProcessTimes", B, [H] + [_P(wt.FILETIME)] * 4),
        ("GetExitCodeProcess", B, [H, _P(D)]),
        ("TerminateProcess", B, [H, ctypes.c_uint]),
        ("ResumeThread", D, [H]),
        ("CreateToolhelp32Snapshot", H, [D, D]),
        ("Process32FirstW", B, [H, _P(_PROCESSENTRY32W)]),
        ("Process32NextW", B, [H, _P(_PROCESSENTRY32W)]),
        ("Thread32First", B, [H, _P(_THREADENTRY32)]),
        ("Thread32Next", B, [H, _P(_THREADENTRY32)]),
        ("CreateJobObjectW", H, [ctypes.c_void_p, wt.LPCWSTR]),
        ("SetInformationJobObject", B, [H, ctypes.c_int, ctypes.c_void_p, D]),
        ("AssignProcessToJobObject", B, [H, H]),
        ("TerminateJobObject", B, [H, ctypes.c_uint]),
        ("GetConsoleProcessList", D, [_P(D), D]),
        ("AttachConsole", B, [D]),
        ("FreeConsole", B, []),
        ("GenerateConsoleCtrlEvent", B, [D, D]),
    ):
        fn = getattr(k, name)
        fn.restype, fn.argtypes = res, args
    nt.NtQueryInformationProcess.restype = ctypes.c_long
    nt.NtQueryInformationProcess.argtypes = [H, ctypes.c_int, ctypes.c_void_p, wt.ULONG, _P(wt.ULONG)]
    return k, nt


_k32, _nt = _bind()


def _close(h) -> None:
    if h:
        _k32.CloseHandle(h)


def _open(pid: int, access: int = PROCESS_QUERY_LIMITED_INFORMATION):
    return _k32.OpenProcess(access, False, pid) or None


# ------------------------------------------------------------------ processes

_SNAP: Dict[str, object] = {"ts": 0.0, "procs": {}}
_SNAP_LOCK = threading.Lock()


def process_table(max_age: float = 0.5) -> Dict[int, Tuple[int, str]]:
    """pid -> (parent pid, executable name), from a Toolhelp snapshot at most ``max_age`` old."""
    with _SNAP_LOCK:
        if time.time() - float(_SNAP["ts"]) <= max_age:  # type: ignore[arg-type]
            return _SNAP["procs"]  # type: ignore[return-value]
        snap = _k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
        if not snap or snap == _INVALID:
            raise OSError(ctypes.get_last_error(), "CreateToolhelp32Snapshot failed")
        out: Dict[int, Tuple[int, str]] = {}
        try:
            e = _PROCESSENTRY32W()
            e.dwSize = ctypes.sizeof(e)
            ok = _k32.Process32FirstW(snap, ctypes.byref(e))
            while ok:
                out[int(e.th32ProcessID)] = (int(e.th32ParentProcessID), e.szExeFile)
                ok = _k32.Process32NextW(snap, ctypes.byref(e))
        finally:
            _close(snap)
        _SNAP.update(ts=time.time(), procs=out)
        return out


def start_time(pid: Optional[int]) -> Optional[int]:
    """Creation time (FILETIME, 100 ns units): with the PID, identifies a process."""
    if not pid:
        return None
    h = _open(pid)
    if not h:
        return None
    try:
        t = [wt.FILETIME() for _ in range(4)]
        if not _k32.GetProcessTimes(h, *[ctypes.byref(x) for x in t]):
            return None
        return (t[0].dwHighDateTime << 32) | t[0].dwLowDateTime
    finally:
        _close(h)


def is_alive(pid: Optional[int], start: Optional[int] = None) -> bool:
    """True if ``pid`` runs and (if given) was created at ``start``.

    A process that refuses even a limited query is alive only when no start time was
    recorded: gpuq's own jobs can always be opened, so a recorded PID that now refuses
    belongs to some other (system) process that reused it.
    """
    if not pid:
        return False
    h = _open(pid)
    if not h:
        return ctypes.get_last_error() == ERROR_ACCESS_DENIED and start is None
    try:
        code = wt.DWORD()
        if not _k32.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != STILL_ACTIVE:
            return False
    finally:
        _close(h)
    return start is None or start_time(pid) == int(start)


def parent(pid: int) -> Optional[int]:
    entry = process_table().get(pid)
    return entry[0] if entry else None


def ancestors(pid: int, limit: int = 128) -> List[int]:
    """``pid`` followed by its parent, grandparent, ...

    Windows keeps a dead parent's PID in its children, and the PID can be reused, so
    the walk stops at a "parent" created after its child.
    """
    table = process_table()
    chain: List[int] = []
    cur: Optional[int] = pid
    cur_start = start_time(pid)
    while cur and len(chain) < limit and cur not in chain:
        chain.append(cur)
        entry = table.get(cur)
        if not entry or not entry[0] or entry[0] == cur:
            break
        par = entry[0]
        par_start = start_time(par)
        if par_start is not None and cur_start is not None and par_start > cur_start:
            break  # the real parent is gone and its PID was reused
        cur, cur_start = par, par_start
    return chain


def process_name(pid: int) -> str:
    entry = process_table().get(pid)
    if entry is None:
        entry = process_table(max_age=0).get(pid)
    return entry[1] if entry else ""


def cmdline(pid: int) -> str:
    """Another process's command line (ProcessCommandLineInformation, Windows 8.1+)."""
    h = _open(pid)
    if not h:
        return ""
    try:
        size, need = 4096, wt.ULONG(0)
        for _ in range(4):
            buf = ctypes.create_string_buffer(size)
            st = _nt.NtQueryInformationProcess(h, 60, buf, size, ctypes.byref(need)) & 0xFFFFFFFF
            if st in (0xC0000004, 0x80000005, 0xC0000023):  # length mismatch / overflow / too small
                size = max(need.value, size * 2)
                continue
            if st != 0:
                return ""
            us = _UNICODE_STRING.from_buffer(buf)
            return ctypes.wstring_at(us.Buffer, us.Length // 2) if us.Buffer else ""
        return ""
    finally:
        _close(h)


def terminate(pid: int, code: int = 1) -> bool:
    h = _open(pid, PROCESS_TERMINATE)
    if not h:
        return False
    try:
        return bool(_k32.TerminateProcess(h, code))
    finally:
        _close(h)


def resume(pid: int) -> int:
    """Resume every thread of a process started with CREATE_SUSPENDED. Returns how many."""
    snap = _k32.CreateToolhelp32Snapshot(0x4, 0)  # TH32CS_SNAPTHREAD
    if not snap or snap == _INVALID:
        raise OSError(ctypes.get_last_error(), "CreateToolhelp32Snapshot failed")
    n = 0
    try:
        e = _THREADENTRY32()
        e.dwSize = ctypes.sizeof(e)
        ok = _k32.Thread32First(snap, ctypes.byref(e))
        while ok:
            if e.th32OwnerProcessID == pid:
                th = _k32.OpenThread(THREAD_SUSPEND_RESUME, False, e.th32ThreadID)
                if th:
                    if _k32.ResumeThread(th) != 0xFFFFFFFF:
                        n += 1
                    _close(th)
            ok = _k32.Thread32Next(snap, ctypes.byref(e))
    finally:
        _close(snap)
    return n


class Job:
    """A Job Object that kills its processes when the last handle closes (gpuq exits)."""

    def __init__(self):
        self.handle = _k32.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
        info = _EXTENDED_LIMIT()
        info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not _k32.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            err = ctypes.get_last_error()
            self.close()
            raise OSError(err, "SetInformationJobObject failed")

    def assign(self, pid: int) -> None:
        h = _open(pid, PROCESS_SET_QUOTA | PROCESS_TERMINATE)
        if not h:
            raise OSError(ctypes.get_last_error(), "OpenProcess(%d) failed" % pid)
        try:
            if not _k32.AssignProcessToJobObject(self.handle, h):
                raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")
        finally:
            _close(h)

    def terminate(self, code: int = 1) -> bool:
        return bool(self.handle) and bool(_k32.TerminateJobObject(self.handle, code))

    def close(self) -> None:
        _close(self.handle)
        self.handle = None


def has_console() -> bool:
    """Is this process attached to a console (possibly a hidden one)? Ctrl+Break needs one."""
    buf = (wt.DWORD * 4)()
    return _k32.GetConsoleProcessList(buf, 4) > 0


CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT = 2, 5, 6
_SESSION_HANDLERS: List = []  # keeps the ctypes callbacks alive


def on_session_end(callback: Callable[[int], None]) -> Callable[[], None]:
    """Call ``callback(event)`` when this console closes (CTRL_CLOSE_EVENT), the user logs
    off or Windows shuts down. It runs on another thread, and Windows ends the process soon
    after it returns, so it must be quick. Returns a function that removes the hook."""

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.DWORD)
    def handler(event):
        if event not in (CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT):
            return False  # Ctrl+C / Ctrl+Break: Python's own handling
        try:
            callback(int(event))
        except Exception:
            pass
        return True

    _SESSION_HANDLERS.append(handler)
    _k32.SetConsoleCtrlHandler(handler, True)

    def undo() -> None:
        _k32.SetConsoleCtrlHandler(handler, False)
        if handler in _SESSION_HANDLERS:
            _SESSION_HANDLERS.remove(handler)

    return undo


def send_break(pid: int, attach: bool = False) -> bool:
    """Ctrl+Break to the process group led by ``pid``.

    The sender must share the target's console. With ``attach`` (for a process that has
    no console of its own), attach to the target's console just for the call.
    """
    if not attach:
        try:
            os.kill(pid, signal.CTRL_BREAK_EVENT)
            return True
        except OSError:
            return False
    if not _k32.AttachConsole(pid):
        return False
    try:
        return bool(_k32.GenerateConsoleCtrlEvent(signal.CTRL_BREAK_EVENT, pid))
    finally:
        _k32.FreeConsole()


# ------------------------------------------------------------------ user environment

ENV_KEY = "Environment"


def _env_key() -> str:
    # Tests point this at a throwaway key so they never touch the real environment.
    return os.environ.get("GPUQ_ENV_KEY") or ENV_KEY


def get_user_env(name: str) -> Optional[str]:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _env_key()) as k:
            return winreg.QueryValueEx(k, name)[0]
    except OSError:
        return None


def set_user_env(name: str, value: Optional[str]) -> None:
    """Set (or with None, delete) a per-user environment variable and tell running
    programs (Explorer, so new terminals and apps) that the environment changed."""
    import winreg

    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, _env_key(), 0,
                            winreg.KEY_SET_VALUE | winreg.KEY_QUERY_VALUE) as k:
        if value is None:
            try:
                winreg.DeleteValue(k, name)
            except FileNotFoundError:
                pass
        else:
            kind = winreg.REG_EXPAND_SZ if "%" in value else winreg.REG_SZ
            winreg.SetValueEx(k, name, 0, kind, value)
    if _env_key() == ENV_KEY:
        result = ctypes.c_size_t()
        ctypes.WinDLL("user32").SendMessageTimeoutW(0xFFFF, 0x001A, 0, "Environment", 0x0002, 5000,
                                                    ctypes.byref(result))  # HWND_BROADCAST, WM_SETTINGCHANGE


# ------------------------------------------------------------------ GPU memory counters


def luid_key(high: int, low: int) -> str:
    return "%08x_%08x" % (high & 0xFFFFFFFF, low & 0xFFFFFFFF)


def display_adapters() -> List[dict]:
    """DXGI adapters: name, vendor/device id, LUID (the key of the GPU performance counters)."""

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

    iid = GUID(0x770AAE78, 0xF26F, 0x4DBA)  # IID_IDXGIFactory1
    for i, byte in enumerate(bytes.fromhex("a829253c83d1b387")):
        iid.Data4[i] = byte
    dxgi = ctypes.WinDLL("dxgi")
    dxgi.CreateDXGIFactory1.restype = ctypes.c_long
    dxgi.CreateDXGIFactory1.argtypes = [_P(GUID), _P(ctypes.c_void_p)]

    def method(obj, index, *argtypes):  # a COM call through the object's vtable
        vtbl = ctypes.cast(obj, _P(_P(ctypes.c_void_p)))[0]
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[index])

    factory = ctypes.c_void_p()
    if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
        return []
    out = []
    try:
        enum = method(factory, 12, ctypes.c_uint, _P(ctypes.c_void_p))  # EnumAdapters1
        for i in range(16):
            ad = ctypes.c_void_p()
            if enum(factory, i, ctypes.byref(ad)) != 0:  # DXGI_ERROR_NOT_FOUND: no more
                break
            try:
                d = DESC1()
                if method(ad, 10, _P(DESC1))(ad, ctypes.byref(d)) == 0:  # GetDesc1
                    out.append({"name": d.Description, "vendor": d.VendorId, "device": d.DeviceId,
                                "luid": luid_key(d.AdapterLuid.HighPart, d.AdapterLuid.LowPart),
                                "dedicated_mb": d.DedicatedVideoMemory // MIB, "software": bool(d.Flags & 2)})
            finally:
                method(ad, 2)(ad)  # Release
    finally:
        method(factory, 2)(factory)
    return out


def nvidia_luid(pci_device_id: Optional[int] = None, nth: int = 0) -> Optional[str]:
    """The LUID of an NVIDIA adapter: the one whose PCI device id matches, else the nth."""
    ads = [a for a in display_adapters() if a["vendor"] == 0x10DE and not a["software"]]
    same = [a for a in ads if pci_device_id is not None and a["device"] == pci_device_id]
    pick = same if len(same) == 1 else (same or ads)
    if not pick:
        return None
    return pick[min(nth, len(pick) - 1)]["luid"]


class GpuMemoryCounters:
    """Per-process dedicated VRAM on one adapter, from ``\\GPU Process Memory(*)\\Dedicated Usage``.

    Under WDDM, NVML cannot report VRAM per process; these counters (what Task Manager
    shows) track it exactly. A fresh query per sample, so new processes always appear.
    An adapter's LUID changes when Windows re-enumerates it (a reboot, a driver reset or
    update). When no instance carries ours, ``resolve`` (if given) finds the adapter's
    current LUID, at most every RESOLVE_EVERY_S seconds.
    """

    PATH = r"\GPU Process Memory(*)\Dedicated Usage"
    RESOLVE_EVERY_S = 30.0

    def __init__(self, luid: str, resolve: Optional[Callable[[], Optional[str]]] = None):
        self.luid = luid.lower()
        self.resolve, self._resolved_at = resolve, time.time()
        lib = self.lib = ctypes.WinDLL("pdh")
        H, R = ctypes.c_void_p, ctypes.c_uint32
        for name, args in (("PdhOpenQueryW", [wt.LPCWSTR, ctypes.c_size_t, _P(H)]),
                           ("PdhAddEnglishCounterW", [H, wt.LPCWSTR, ctypes.c_size_t, _P(H)]),
                           ("PdhCollectQueryData", [H]),
                           ("PdhGetFormattedCounterArrayW", [H, wt.DWORD, _P(wt.DWORD), _P(wt.DWORD), ctypes.c_void_p]),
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

        self.Item = Item

    def sample(self) -> Dict[int, int]:
        """pid -> dedicated MiB on this adapter."""
        lib, q, h = self.lib, ctypes.c_void_p(), ctypes.c_void_p()
        if lib.PdhOpenQueryW(None, 0, ctypes.byref(q)):
            raise OSError("PdhOpenQueryW failed")
        try:
            rc = lib.PdhAddEnglishCounterW(q, self.PATH, 0, ctypes.byref(h))
            if rc:
                raise OSError("PdhAddEnglishCounterW: 0x%08x" % rc)
            lib.PdhCollectQueryData(q)
            size, n = wt.DWORD(0), wt.DWORD(0)
            fmt = 0x00000400  # PDH_FMT_LARGE
            rc = lib.PdhGetFormattedCounterArrayW(h, fmt, ctypes.byref(size), ctypes.byref(n), None)
            if rc == 0:
                return {}
            if rc != 0x800007D2:  # PDH_MORE_DATA
                raise OSError("PdhGetFormattedCounterArrayW: 0x%08x" % rc)
            buf = ctypes.create_string_buffer(size.value)
            rc = lib.PdhGetFormattedCounterArrayW(h, fmt, ctypes.byref(size), ctypes.byref(n), buf)
            if rc:
                raise OSError("PdhGetFormattedCounterArrayW: 0x%08x" % rc)
            items = ctypes.cast(buf, _P(self.Item))
            rows = []
            for i in range(n.value):
                it = items[i]
                if it.FmtValue.CStatus not in (0, 1):
                    continue
                pid, luid = parse_instance(it.szName)
                if pid is not None:
                    rows.append((pid, luid, int(it.FmtValue.u.largeValue // MIB)))
            return self._select(rows)
        finally:
            lib.PdhCloseQuery(q)

    def _select(self, rows: List[Tuple[int, Optional[str], int]]) -> Dict[int, int]:
        """pid -> MiB for our adapter, from (pid, luid, MiB) rows of all adapters."""
        if self.resolve is not None and not any(luid == self.luid for _, luid, _ in rows) \
                and time.time() - self._resolved_at >= self.RESOLVE_EVERY_S:
            self._resolved_at = time.time()
            new = self.resolve()
            if new:
                self.luid = new.lower()
        out: Dict[int, int] = {}
        for pid, luid, mb in rows:
            if luid == self.luid:
                out[pid] = out.get(pid, 0) + mb
        return out


def parse_instance(name: str) -> Tuple[Optional[int], Optional[str]]:
    """``pid_1234_luid_0x00000000_0x00009C62_phys_0`` -> (1234, '00000000_00009c62')."""
    parts = name.lower().split("_")
    try:
        if parts[0] == "pid" and parts[2] == "luid":
            return int(parts[1]), luid_key(int(parts[3], 16), int(parts[4], 16))
    except (IndexError, ValueError):
        pass
    return None, None
