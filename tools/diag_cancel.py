"""Temporary CI diagnostic: in which launch setups does `gpuq cancel` stop a run job gracefully?"""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPUQ = [sys.executable, os.path.join(ROOT, "bin", "gpuq")]
CHILD = ("import sys, time\n"
         "g = sys.modules.get('gpuq.guard')\n"
         "print('started handler=%s' % (g is not None and g._BREAK_HANDLER is not None), flush=True)\n"
         "try:\n    time.sleep(40)\nexcept KeyboardInterrupt:\n    print('saved', flush=True)\n    sys.exit(5)\n")
HELPER = "import subprocess, sys; sys.exit(subprocess.call(sys.argv[1:]))"


def child_pid(home):
    for _ in range(200):
        try:
            c = sqlite3.connect(os.path.join(home, "queue.db"))
            r = c.execute("SELECT id, child_pid FROM jobs").fetchone()
            c.close()
            if r and r[1]:
                return r
        except sqlite3.OperationalError:
            pass
        time.sleep(0.1)
    return None


def variant(name, use_log=True, helper=False, delay=1.0, new_group=False):
    tmp = tempfile.mkdtemp(prefix="diag-")
    home = os.path.join(tmp, "home")
    os.makedirs(home)
    env = dict(os.environ, GPUQ_HOME=home, GPUQ_FAKE_GPU=json.dumps({"total_mb": 12288, "used_mb": 1536}),
               PYTHONPATH=os.path.join(ROOT, "pyhook"))
    log = os.path.join(tmp, "job.log")
    cmd = GPUQ + ["run"] + (["--log", log] if use_log else []) + ["--vram", "1G", "--util", "10", "--",
                                                                   sys.executable, "-c", CHILD]
    if helper:
        cmd = [sys.executable, "-c", HELPER] + cmd
    flags = subprocess.CREATE_NO_WINDOW | (subprocess.CREATE_NEW_PROCESS_GROUP if new_group else 0)
    t0 = time.time()
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=flags)
    job = child_pid(home)
    time.sleep(delay)
    c = subprocess.run(GPUQ + ["cancel", str(job[0])], env=env, capture_output=True, text=True)
    out, err = p.communicate(timeout=90)
    text = open(log).read() if use_log and os.path.exists(log) else out
    print(json.dumps({"variant": name, "rc": p.returncode, "secs": round(time.time() - t0, 1),
                      "child_out": text.strip().splitlines(), "cancel": c.stdout.strip() + c.stderr.strip(),
                      "wrapper_err": err.strip().splitlines()[-2:]}), flush=True)


if __name__ == "__main__":
    variant("owner+log (the test)")
    variant("owner, no log", use_log=False)
    variant("helper owns console", helper=True)
    variant("owner+log, delay 5s", delay=5.0)
    variant("owner+log, new group", new_group=True)
