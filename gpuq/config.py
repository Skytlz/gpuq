"""Locations and scheduling policy.

All state lives in ``$GPUQ_HOME`` (default ``~/.local/state/gpuq``; Windows ``%LOCALAPPDATA%\\gpuq``):
``queue.db`` (SQLite, WAL) and ``config.json`` (policy overrides).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

DEFAULTS: Dict[str, Any] = {
    # Which GPU (NVML index) the queue manages.
    "device_index": 0,
    # VRAM always kept free for the desktop / non-queued apps / fragmentation.
    "headroom_mb": 512,
    # Sum of declared utilization (%) of co-running jobs may not exceed this.
    "util_cap": 100,
    # Hard cap on concurrently running queued GPU jobs (CPU-only jobs are limited by cores).
    "max_running": 4,
    # Do not start *additional* jobs while the GPU is at/above this temperature.
    "max_temp_c": 83,
    # Cores the queue's jobs may keep busy, with what programs outside the queue use counted
    # against it (0: all logical CPUs but two, kept for the desktop and interactive work).
    "cpu_cap": 0.0,
    # RAM always left free (MiB): a job that would eat into it waits.
    "mem_headroom_mb": 4096,
    # Let short jobs jump ahead if they finish before the blocked head job could start.
    "backfill": True,
    # Seconds between scheduling polls of a waiting client.
    "poll_interval_s": 1.0,
    # Python modules whose *import* is gated (they grab the GPU eagerly).
    # torch is always handled separately and gated at CUDA init, not at import.
    "gated_imports": ["cupy", "jax", "tensorflow", "pycuda.autoinit", "numba.cuda"],
    # After a restart, start the jobs that were waiting as soon as you log in. Off: the
    # queue comes back paused and they wait for `gpuq resume` (Start in the app).
    "start_at_login": False,
    # Keep the computer from going to sleep while a job runs (gpuq/awake.py).
    "hold_sleep": True,
    # Electricity: the price of a kWh (0: show energy only) and the currency to show it in.
    "energy_price": 0.0,
    "currency": "$",
}


def home() -> str:
    explicit = os.environ.get("GPUQ_HOME")
    if explicit:
        return explicit
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    else:
        base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return os.path.join(base, "gpuq")


def ensure_home() -> str:
    h = home()
    os.makedirs(h, mode=0o700, exist_ok=True)
    return h


def db_path() -> str:
    return os.path.join(home(), "queue.db")


def config_path() -> str:
    return os.path.join(home(), "config.json")


def load() -> Dict[str, Any]:
    cfg = dict(DEFAULTS)
    try:
        with open(config_path()) as f:
            user = json.load(f)
        if isinstance(user, dict):
            cfg.update({k: v for k, v in user.items() if k in DEFAULTS})
    except (OSError, ValueError):
        pass
    return cfg


def save(cfg: Dict[str, Any]) -> None:
    ensure_home()
    overrides = {k: v for k, v in cfg.items() if k in DEFAULTS and DEFAULTS[k] != v}
    tmp = config_path() + ".tmp"
    with open(tmp, "w") as f:
        json.dump(overrides, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, config_path())


def coerce(key: str, raw: str) -> Any:
    """Convert a CLI ``key=value`` string to the type of the default."""
    if key not in DEFAULTS:
        raise KeyError(key)
    default = DEFAULTS[key]
    if isinstance(default, bool):
        if raw.lower() in ("1", "true", "yes", "on"):
            return True
        if raw.lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError("expected true/false for %s" % key)
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    if isinstance(default, list):
        return [x.strip() for x in raw.split(",") if x.strip()]
    return raw
