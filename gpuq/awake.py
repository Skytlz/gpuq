"""Keep the computer from going to sleep while a job runs (config ``hold_sleep``).

The running job's own gpuq process holds the lock for as long as the job runs. The lock
goes when that process ends, however it ends, so a crash cannot keep the computer awake.

Linux: a systemd-logind "sleep" inhibitor in block mode (``systemd-inhibit --list`` shows
it). Automatic suspend is refused while it is held, and so is a suspend by hand that does
not override it (``systemctl suspend -i``, which asks for an admin password). Closing a
laptop's lid still suspends: logind handles the lid with a separate lock. The inhibitor
belongs to a ``systemd-inhibit ... cat`` child reading a pipe from this process; closing
the pipe, or this process ending, ends it.

Windows: SetThreadExecutionState(ES_SYSTEM_REQUIRED) keeps Windows from sleeping on its
own. Sleep chosen by hand (Start menu, power button) still works: Windows has no lock
against that.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Optional, Tuple

from . import config

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


class Hold:
    """A held lock; ``release()`` lets the computer sleep again."""

    def __init__(self, proc: Optional[subprocess.Popen] = None):
        self.proc = proc
        self.released = False

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        if os.name == "nt":
            try:
                import ctypes

                ctypes.WinDLL("kernel32").SetThreadExecutionState(ES_CONTINUOUS)
            except (OSError, AttributeError):
                pass
            return
        if self.proc is None:
            return
        for stream in (self.proc.stdin, self.proc.stderr):
            try:
                stream.close()  # stdin's end of file ends `cat`, and with it the inhibitor
            except (OSError, AttributeError):
                pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def hold(why: str, cfg: Optional[dict] = None) -> Tuple[Optional[Hold], Optional[str]]:
    """Keep the computer awake until the returned hold is released.

    Returns (hold, None); (None, None) when switched off; (None, reason) when it can't.
    """
    cfg = config.load() if cfg is None else cfg
    if not cfg.get("hold_sleep", True):
        return None, None
    if os.name == "nt":
        try:
            import ctypes

            ok = ctypes.WinDLL("kernel32").SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        except (OSError, AttributeError) as e:
            return None, str(e)
        return (Hold(), None) if ok else (None, "SetThreadExecutionState failed")
    exe = shutil.which("systemd-inhibit")
    if exe is None:
        return None, "systemd-inhibit not found"
    try:
        proc = subprocess.Popen(
            [exe, "--what=sleep", "--who=GPU Queue", "--why=" + why, "--mode=block", "--no-ask-password", "cat"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            start_new_session=True,  # out of the terminal's reach: Ctrl+C goes to the job, not the lock
        )
    except OSError as e:
        return None, str(e)
    try:
        proc.wait(timeout=0.3)  # refused (no logind, not allowed): it ends at once
    except subprocess.TimeoutExpired:
        return Hold(proc), None
    err = proc.stderr.read().decode("utf-8", "replace").strip() if proc.stderr else ""
    return None, err or "systemd-inhibit exited with %d" % proc.returncode
