"""Temporary CI diagnostic: which launch setups let a wrapper Ctrl+Break its child?"""
import ctypes
import json
import os
import subprocess
import sys
import time

HERE = os.path.abspath(__file__)
CHILD = ("import signal, sys, time\n"
         "signal.signal(signal.SIGBREAK, signal.default_int_handler)\n"
         "print('ready', flush=True)\n"
         "try:\n    time.sleep(20)\nexcept KeyboardInterrupt:\n    print('caught', flush=True); sys.exit(5)\n")


def wrapper(mode):
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    from gpuq import winapi
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | (winapi.CREATE_SUSPENDED if "susp" in mode else 0)
    p = subprocess.Popen([sys.executable, "-c", CHILD], creationflags=flags, stdout=subprocess.PIPE, text=True)
    job = None
    if "job" in mode:
        job = winapi.Job()
        job.assign(p.pid)
    if "susp" in mode:
        winapi.resume(p.pid)
    p.stdout.readline()
    time.sleep(0.3)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ok = k32.GenerateConsoleCtrlEvent(1, p.pid)
    err = ctypes.get_last_error()
    try:
        rc = p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = "timeout"
    print(json.dumps({"mode": mode, "has_console": winapi.has_console(),
                      "console_window": bool(k32.GetConsoleWindow()), "gen_ok": ok, "err": err, "rc": rc}))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--wrapper":
        wrapper(sys.argv[2])
        sys.exit(0)
    for launch in ("no_window", "no_window+new_group", "inherit"):
        for mode in ("plain", "susp", "susp+job"):
            flags = 0
            if "no_window" in launch:
                flags |= subprocess.CREATE_NO_WINDOW
            if "new_group" in launch:
                flags |= subprocess.CREATE_NEW_PROCESS_GROUP
            r = subprocess.run([sys.executable, HERE, "--wrapper", mode], capture_output=True, text=True,
                               creationflags=flags, timeout=60)
            print(launch, (r.stdout.strip() or r.stderr.strip()[-300:]))
