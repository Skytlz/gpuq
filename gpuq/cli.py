"""Command-line interface: ``gpuq <command> ...``."""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from typing import List, Optional, Tuple

from . import __version__, config
from .client import ENERGY_MAX_W, Queue, QueueError
from .energy import fmt_cost, fmt_energy, fmt_energy_cost
from .units import fmt_cpus, fmt_dur, fmt_mb, fmt_temp, parse_cpus, parse_duration_s, parse_size_mb, parse_util

# realpath: with pyhook on PYTHONPATH this module is imported via the pyhook/gpuq symlink.
# Frozen (the Windows build): gpuq.exe, gpuq-gui.exe, the plain-source package (for the
# guard in users' Pythons) and pyhook all live in the executables' folder.
FROZEN = bool(getattr(sys, "frozen", False))
REPO = getattr(sys, "_MEIPASS", "") if FROZEN else os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
PYHOOK = os.path.join(REPO, "pyhook")
BIN = os.path.join(REPO, "bin", "gpuq")
MARK_BEGIN, MARK_END = "# >>> gpuq guard >>>", "# <<< gpuq guard <<<"


def _split_cmd(argv: List[str]) -> Tuple[List[str], List[str]]:
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1 :]
    return argv, []


def _opt(fn, value):
    try:
        return fn(value) if value is not None else None
    except ValueError as e:
        raise SystemExit("gpuq: %s" % e)


# ------------------------------------------------------------------ commands


def cmd_run(a, cmd: List[str]) -> int:
    from .runner import resolve_estimate, run_job

    if not cmd:
        raise SystemExit("gpuq run: missing command (usage: gpuq run [opts] -- python train.py ...)")
    q = Queue()
    est = resolve_estimate(
        q, _opt(parse_size_mb, a.vram), _opt(parse_util, a.util), _opt(parse_duration_s, a.time),
        a.exclusive, a.from_profile, cpus=_opt(parse_cpus, a.cpus), mem_mb=_opt(parse_size_mb, a.mem),
        no_gpu=a.no_gpu,
    )
    q.db.close()
    return run_job(cmd, name=a.name, est=est, priority=a.priority, hard_limit=a.hard_limit,
                   wait_timeout=_opt(parse_duration_s, a.wait_timeout), log_file=a.log, now=a.now,
                   tb_dirs=a.tb)


def cmd_profile(a, cmd: List[str]) -> int:
    from .runner import format_profile, profile_job

    if not cmd:
        raise SystemExit("gpuq profile: missing command (usage: gpuq profile [opts] -- python train.py --max-steps 20)")
    max_time = _opt(parse_duration_s, a.max_time)
    res = profile_job(cmd, name=a.name, max_time=max_time or None, interval=a.interval,
                      extrapolate=a.extrapolate, wait_timeout=_opt(parse_duration_s, a.wait_timeout),
                      log_file=a.log, no_gpu=a.no_gpu, cpus=_opt(parse_cpus, a.cpus))
    if a.json:
        print(json.dumps(res.__dict__, indent=2))
    else:
        print(format_profile(res))
    return 0 if (res.exit_code == 0 or res.truncated) else 1


def _bar(frac: float, width: int = 20) -> str:
    frac = max(0.0, min(1.0, frac))
    n = int(round(frac * width))
    return "[" + "#" * n + "." * (width - n) + "]"


def _render_status(st: dict) -> str:
    g, pol, now = st["gpu"], st["policy"], st["now"]
    L = []
    used, total = g["used_mb"], g["total_mb"] or 1
    line = "GPU %s  %s %s/%s" % (g["name"], _bar(used / total), fmt_mb(used), fmt_mb(g["total_mb"]))
    line += "  (non-queue %s)" % fmt_mb(g["external_mb"])
    if g["util"] is not None:
        line += "  util %d%%" % g["util"]
    if g["temp_c"] is not None:
        line += "  %s" % fmt_temp(g["temp_c"], space="")
    if g["power_w"] is not None:
        line += "  %.0f/%.0fW" % (g["power_w"], g["power_limit_w"] or 0)
    if g["throttle"]:
        line += "  THROTTLE:" + ",".join(g["throttle"])
    L.append(line)
    if g.get("probe_error"):
        L.append("  probe: %s (source=%s)" % (g["probe_error"], g["source"]))
    h = st.get("host")
    if h:
        busy = h["busy_cpus"]
        line = "CPU %d threads  %s %s busy" % (h["ncpu"], _bar((busy or 0) / max(1, h["ncpu"])),
                                              "-" if busy is None else fmt_cpus(busy))
        line += "  (queued %s, outside %s)  free for jobs %s of %s" % (
            fmt_cpus(h["queued_cpus"]), fmt_cpus(h["outside_cpus"]), fmt_cpus(max(0.0, h["free_cpus"])),
            fmt_cpus(h["cpu_cap"]))
        if h.get("psi_some") is not None:
            line += "  waiting for a CPU %.0f%%" % h["psi_some"]
        L.append(line)
        L.append("RAM %s  %s %s/%s  (queued %s, outside %s)  free for jobs %s" % (
            fmt_mb(h["mem_total_mb"]).rjust(5), _bar(h["mem_used_mb"] / max(1, h["mem_total_mb"])),
            fmt_mb(h["mem_used_mb"]), fmt_mb(h["mem_total_mb"]), fmt_mb(h["queued_mem_mb"]),
            fmt_mb(h["outside_mem_mb"]), fmt_mb(max(0, h["free_mem_mb"]))))
    L.append("policy: headroom %s, util cap %d%%, max %d jobs, no new co-runners >= %s, backfill %s"
             % (fmt_mb(pol["headroom_mb"]), pol["util_cap"], pol["max_running"],
                "-" if pol["max_temp_c"] is None else fmt_temp(pol["max_temp_c"], space=""),
                "on" if pol["backfill"] else "off"))
    if h:
        L.append("        cores %s (cpu_cap%s), RAM headroom %s" % (
            fmt_cpus(h["cpu_cap"]), "" if pol.get("cpu_cap") else ": all but 2", fmt_mb(pol["mem_headroom_mb"])))
    en = st.get("energy") or {}
    if en.get("since"):
        def part(label: str, key: str) -> str:
            j = en[key]["gpu_j"]
            money = fmt_cost(j, en)
            return "%s %s%s" % (label, fmt_energy(j), " (%s)" % money if money else "")

        L.append("energy (GPU board): %s · %s · %s" % (
            part("today", "today"), part("this month", "month"),
            part("since " + time.strftime("%b %d", time.strptime(en["since"], "%Y-%m-%d")), "total")))
    qs = st.get("queue") or {}
    if qs.get("paused"):
        why = ("after the computer restarted" if qs.get("reason") == "restart"
               else "since %s" % time.strftime("%H:%M", time.localtime(qs["since"])) if qs.get("since") else "")
        L.append("QUEUE PAUSED %s: running jobs finish, nothing new starts. `gpuq resume` starts it." % why)
    if qs.get("parked"):
        L.append("%d waiting job%s lost %s gpuq process (shutdown, logout, closed terminal): `gpuq resume` restarts %s."
                 % (qs["parked"], "" if qs["parked"] == 1 else "s", "its" if qs["parked"] == 1 else "their",
                    "it" if qs["parked"] == 1 else "them"))
    L.append("")
    L.append("RUNNING (%d)" % len(st["running"]))
    if st["running"]:
        L.append("  %-5s %-22s %-13s %-5s %-10s %-11s %-17s %-8s %s" % (
            "ID", "NAME", "VRAM est/now", "UTIL", "CPU est/now", "RAM est/now", "ELAPSED/EST", "PID", "SRC"))
        for r in st["running"]:
            vram = "EXCL" if r["exclusive"] else fmt_mb(r["vram_mb"])
            el = now - (r["start_ts"] or now)
            over = " OVER" if r["time_s"] and el > r["time_s"] else ""
            L.append("  %-5d %-22.22s %-13s %-5s %-10s %-11s %-17s %-8s %s" % (
                r["id"], r["name"] or "",
                "%s/%s" % (vram, fmt_mb(r["cur_vram_mb"])) if r["gpu"] else "CPU only",
                "%d%%" % r["util"] if r["gpu"] else "-",
                "%s/%s" % (fmt_cpus(1 if r["cpus"] is None else r["cpus"]), fmt_cpus(r["cur_cpus"])),
                "%s/%s" % (fmt_mb(r["mem_mb"]), fmt_mb(r["cur_mem_mb"])),
                "%s/%s%s" % (fmt_dur(el), fmt_dur(r["time_s"]), over),
                r["child_pid"] or r["pid"], r["source"] + ("*" if r["claude"] else "")))
    L.append("")
    L.append("WAITING (%d)" % len(st["waiting"]))
    if st["waiting"]:
        L.append("  %-3s %-5s %-22s %-7s %-5s %-5s %-6s %-8s %-4s %-9s %-10s %s" % (
            "#", "ID", "NAME", "VRAM", "UTIL", "CPU", "RAM", "EST", "PRI", "WAITED", "EST.START", "SRC"))
        for w in st["waiting"]:
            es = w.get("est_start")
            eta = "unknown" if es is None else ("now" if es - now < 5 else "~" + fmt_dur(es - now))
            if w.get("parked_ts"):
                eta = "parked"
            elif qs.get("paused"):
                eta = "paused"
            L.append("  %-3d %-5d %-22.22s %-7s %-5s %-5s %-6s %-8s %-4d %-9s %-10s %s" % (
                w["position"], w["id"], w["name"] or "",
                ("EXCL" if w["exclusive"] else fmt_mb(w["vram_mb"])) if w["gpu"] else "-",
                "%d%%" % w["util"] if w["gpu"] else "-", fmt_cpus(1 if w["cpus"] is None else w["cpus"]),
                fmt_mb(w["mem_mb"]), fmt_dur(w["time_s"]), w["priority"], fmt_dur(now - w["submit_ts"]),
                eta, w["source"] + ("*" if w["claude"] else "")))
    busy = st.get("busiest")
    if busy:
        L.append("")
        L.append("BUSIEST OUTSIDE THE QUEUE (cores now)")
        home = os.path.expanduser("~")
        for g in busy:
            cwd = g["cwd"]
            if cwd == home or cwd.startswith(home + os.sep):
                cwd = "~" + cwd[len(home):]
            L.append("  %5s  %-26.26s %-6s %s%s" % (
                fmt_cpus(g["cpus"]), ("%d× " % g["count"] if g["count"] > 1 else "") + g["program"],
                fmt_mb(g["mem_mb"]), cwd, "  *" if g["claude"] else ""))
    L.append("")
    L.append("(* = from a Claude Code session)")
    return "\n".join(L)


def cmd_status(a, _cmd) -> int:
    q = Queue()
    while True:
        st = q.status(busiest=True)
        if a.json:
            print(json.dumps(st, indent=2, default=str))
        else:
            if a.watch:
                sys.stdout.write("\033[H\033[2J")
            print(_render_status(st))
        if not a.watch:
            return 0
        time.sleep(a.watch)


def cmd_exporter(a, _cmd) -> int:
    from . import exporter

    if a.once:
        # Bytes: the format is UTF-8 with \n, whatever the console's encoding and line ends are.
        sys.stdout.buffer.write(exporter.encode(exporter.render(Queue(), a.history)))
        return 0
    try:
        listen = exporter.parse_listen(a.listen)
        server = exporter.Server(listen, a.history)
    except (OSError, OverflowError, ValueError) as e:
        print("gpuq exporter: cannot listen on %s: %s" % (a.listen, e), file=sys.stderr)
        return 2
    host, port = server.server_address[:2]
    print("gpuq exporter: http://%s:%d/metrics" % ("[%s]" % host if ":" in host else host, port), flush=True)
    with server:
        server.serve_forever()
    return 0


def cmd_history(a, _cmd) -> int:
    q = Queue()
    rows = q.db.conn.execute(
        "SELECT * FROM jobs WHERE state NOT IN ('waiting','running') ORDER BY id DESC LIMIT ?", (a.n,)
    ).fetchall()
    if a.json:
        print(json.dumps([dict(r) for r in rows], indent=2))
        return 0
    cfg = q.cfg
    print("%-5s %-9s %-22s %-14s %-11s %-12s %-17s %-8s %-6s %-17s %s" % (
        "ID", "STATE", "NAME", "VRAM est/peak", "CPU est/avg", "RAM est/peak", "TIME real/est", "WAITED", "EXIT",
        "ENERGY", "SRC"))
    for r in rows:
        real = (r["end_ts"] - r["start_ts"]) if r["end_ts"] and r["start_ts"] else None
        waited = ((r["start_ts"] or r["end_ts"] or r["submit_ts"]) - r["submit_ts"])
        vram = "EXCL" if r["exclusive"] else fmt_mb(r["vram_mb"])
        cores = r["cpu_s"] / real if r["cpu_s"] is not None and real else None
        print("%-5d %-9s %-22.22s %-14s %-11s %-12s %-17s %-8s %-6s %-17s %s" % (
            r["id"], r["state"], r["name"] or "",
            "%s/%s" % (vram, fmt_mb(r["peak_vram_mb"] or r["torch_peak_mb"] or None)) if r["gpu"] else "CPU only",
            "%s/%s" % (fmt_cpus(r["cpus"]), fmt_cpus(cores)), "%s/%s" % (fmt_mb(r["mem_mb"]), fmt_mb(r["peak_mem_mb"])),
            "%s/%s" % (fmt_dur(real), fmt_dur(r["time_s"])), fmt_dur(waited),
            "-" if r["exit_code"] is None else r["exit_code"],
            "-" if r["energy_j"] is None else fmt_energy_cost(r["energy_j"], cfg, " "),
            r["source"] + ("*" if r["claude"] else "")))
    return 0


# ------------------------------------------------------------------ metrics

SPARKS = "▁▂▃▄▅▆▇█"

NO_CURVES = """\
gpuq finds a job's training curves in the files it writes while it runs:
  - TensorBoard logs of a SummaryWriter (PyTorch, tensorboardX, Lightning, Hugging Face
    Trainer, ...) inside a gpuq job: found on their own
  - TensorFlow and Keras TensorBoard logs: run the job with `gpuq run --tb DIR` (the folder
    it logs to)
  - numbers the script sends itself with gpuq.metrics.log(step, {"loss": loss})"""


def _finite(v):
    """``v``, or None if it isn't a finite number (JSON has no NaN or Infinity)."""
    return v if v is not None and math.isfinite(v) else None


def _match_tags(tags: List[str], patterns: List[str]) -> Tuple[List[str], List[str]]:
    """The tags that match any of ``patterns`` (in the order of ``tags``), and the patterns
    that match none. A pattern with * ? or [ is a glob over the whole tag, case-sensitive
    like TensorBoard's tags; any other matches the tags that contain it, in any case (like
    the filter of the app's Training section)."""
    hits = set()
    unmatched = []
    for pat in patterns:
        if any(c in pat for c in "*?["):
            found = {t for t in tags if fnmatch.fnmatchcase(t, pat)}
        else:
            low = pat.lower()
            found = {t for t in tags if low in t.lower()}
        if not found:
            unmatched.append(pat)
        hits |= found
    return [t for t in tags if t in hits], unmatched


def _close_tags(tags: List[str], patterns: List[str]) -> List[str]:
    """A few tags that look like ``patterns`` (for a pattern that matches nothing)."""
    import difflib

    by_lower = {}
    for t in tags:
        by_lower.setdefault(t.lower(), t)
    out: List[str] = []
    for pat in patterns:
        for low in difflib.get_close_matches(pat.lower(), list(by_lower), n=5, cutoff=0.6):
            if by_lower[low] not in out:
                out.append(by_lower[low])
    return out[:5]


def fmt_step(n: int) -> str:
    """A step in few characters, as the app's step axis labels them: 1,500, 262k, 200M."""
    from .gui.timeseries import fmt_tick

    a = abs(n)
    if a < 10000:
        return fmt_tick(n, 1, a)
    unit = 10 ** (len(str(a)) - 3)  # three significant digits
    return fmt_tick(round(n / unit) * unit, unit, a)


def fmt_steps(first: int, last: int) -> str:
    """A tag's steps, first to last: "262k–200M"."""
    from .gui.timeseries import fmt_count

    a, b = fmt_step(first), fmt_step(last)
    if first == last:
        return a
    if a == b:  # too close together for the short form
        a, b = fmt_count(first), fmt_count(last)
    return "%s–%s" % (a, b)


def sparkline(values, width: int) -> str:
    """``values`` as at most ``width`` characters from ▁ (their lowest) to █ (highest).
    With more values than characters, each character shows the mean of its share of them:
    picking one value per character would make a noisy curve's line depend on which ones
    were picked. Non-finite values are left out; a character with none is a space."""
    n = len(values)
    cols = min(n, max(width, 0))
    means: List[Optional[float]] = []
    for i in range(cols):
        part = [v for v in values[i * n // cols:(i + 1) * n // cols] if math.isfinite(v)]
        means.append(math.fsum(v / len(part) for v in part) if part else None)  # (can't overflow)
    finite = [m for m in means if m is not None]
    if not finite:
        return " " * cols
    lo, hi = min(finite) / 2, max(finite) / 2  # halved: hi - lo can't overflow
    out = []
    for m in means:
        if m is None:
            out.append(" ")
        elif hi == lo:  # a flat line: in the middle
            out.append(SPARKS[3])
        else:
            out.append(SPARKS[round((m / 2 - lo) / (hi - lo) * (len(SPARKS) - 1))])
    return "".join(out)


def _columns(head: Tuple[str, ...], rows: List[Tuple[str, ...]]) -> List[int]:
    return [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]


def _table(head: Tuple[str, ...], rows: List[Tuple[str, ...]], widths: Optional[List[int]] = None) -> str:
    widths = widths or _columns(head, rows)
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in [head] + rows)


def _json_rows(text: str) -> str:
    """json.dumps(indent=2) output with each innermost array of numbers on one line: a
    point is ``[262144, 1.37, 1796766900.5]``, not five lines. (Safe: a JSON string never
    holds a raw newline, and the arrays matched hold no strings.)"""
    return re.sub(r'\[\n([^\[\]{}"]*)\n\s*\]',
                  lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]", text)


def _add_tb(row, paths: List[str]) -> bool:
    """`gpuq metrics JOB --tb PATH`: add the logs in each of ``paths`` to the job, saying on
    stderr what was added. False if any wasn't."""
    from .curves import add_tb

    def when(ts):
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts)) if ts else "now"

    ok = True
    for path in paths:
        shown = os.path.abspath(os.path.expanduser(path))
        try:
            counted, total = add_tb(row["id"], path, row["start_ts"], row["end_ts"])
        except OSError as e:
            print("gpuq metrics: %s" % (e.args[0] if len(e.args) == 1 else e), file=sys.stderr)
            ok = False
            continue
        if os.path.isfile(shown):
            done = "added %s" % shown
        elif row["start_ts"] is None:
            done = "added %s: its event files will count from when the job starts" % shown
        elif counted:
            done = "added %s: %s from the job's run" % (shown, (
                "%d event file%s" % (counted, "" if counted == 1 else "s") if counted == total else
                "%d of its %d event files %s" % (counted, total, "is" if counted == 1 else "are")))
        else:
            print("gpuq metrics: %s, not added: %s" % (shown, (
                "it holds no TensorBoard event file (events.out.tfevents.*)" if not total else
                "%s created while job %d ran (%s to %s)" % (
                    "its event file wasn't" if total == 1 else "none of its %d event files was" % total, row["id"],
                    when(row["start_ts"]), when(row["end_ts"])))),
                file=sys.stderr)
            ok = False
            continue
        print("job %d: %s" % (row["id"], done), file=sys.stderr)
    return ok


def cmd_metrics(a, _cmd) -> int:
    from .curves import Curves, downsample, smooth
    from .db import DB
    from .gui.timeseries import fmt_count, fmt_value, group_tags, training_summary

    db = DB()
    try:
        row = db.job(a.job)
    finally:
        db.close()
    if row is None:
        print("gpuq metrics: no job %d (`gpuq status` and `gpuq history` list the jobs)" % a.job, file=sys.stderr)
        return 2
    job = {k: row[k] for k in ("id", "name", "state", "start_ts", "end_ts")}
    if a.tb and not _add_tb(row, a.tb):
        return 1
    c = Curves(a.job, row["start_ts"], row["end_ts"])
    c.refresh()
    snap = c.snapshot()
    sources = snap.sources()
    tags = [t for _group, group in group_tags(snap.tags()) for t in group]  # in the app's order
    title = "job %d%s (%s)" % (row["id"], " " + row["name"] if row["name"] else "", row["state"])

    shown, unmatched = _match_tags(tags, a.patterns) if a.patterns else (tags, [])
    no_match = bool(sources and a.patterns and not shown)  # exit 1 (no files at all: a message, exit 0)

    def note() -> None:
        """Say on stderr which patterns matched nothing."""
        if not (sources and unmatched):
            return
        sys.stdout.flush()  # after the output, also when both go to one pipe
        if shown:
            print("gpuq metrics: no tag matches %s" % " or ".join(repr(p) for p in unmatched), file=sys.stderr)
        elif not tags:
            print("gpuq metrics: %s has recorded nothing yet" % title, file=sys.stderr)
        else:
            close = _close_tags(tags, unmatched)
            if close:
                hint = "Close: " + ", ".join(close)
            else:
                hint = "Its tags: " + ", ".join(tags[:5])
                if len(tags) > 5:
                    hint += ", ... (%d in all; `gpuq metrics %d` lists them)" % (len(tags), row["id"])
            print("gpuq metrics: no tag of %s matches %s. %s" % (title, " or ".join(repr(p) for p in unmatched), hint),
                  file=sys.stderr)

    def summary(tag) -> dict:
        s = snap.summary(tag)
        return {"count": s.count, "first_step": s.first_step, "last_step": s.last_step,
                "last": _finite(s.last_value), "min": _finite(s.min), "max": _finite(s.max)}

    if a.json:
        out = {"job": job,
               "sources": [{"kind": s.kind, "path": s.path, "label": s.label, "exists": s.exists, "points": s.points}
                           for s in sources],
               "last_step": snap.last_step,
               "last_update": _finite(snap.last_wall) or None}  # (0: lines of a .jsonl file without a time)
        if a.patterns:
            out.update(patterns=a.patterns, smoothing=a.smooth, max_points=a.max_points,
                       point_fields=["step", "value", "smoothed", "wall_time"] if a.smooth
                       else ["step", "value", "wall_time"])
        out["tags"] = {}
        for tag in shown:
            out["tags"][tag] = d = summary(tag)
            if not a.patterns:
                continue
            pts = snap.series(tag)
            sm = smooth([p[1] for p in pts], a.smooth) if a.smooth else None
            keep = downsample(range(len(pts)), a.max_points) if a.max_points else range(len(pts))
            d["points"] = [[pts[i][0], _finite(pts[i][1])] + ([] if sm is None else [_finite(sm[i])])
                           + [_finite(pts[i][2])] for i in keep]
        print(_json_rows(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False)))
        note()
        return 1 if no_match else 0

    if not sources:
        print("%s has no training curves%s.\n%s" % (
            title, " yet" if row["state"] in ("waiting", "running") else "", NO_CURVES))
        return 0
    if no_match:
        note()
        return 1
    lines = ["%s · %s" % (title, training_summary(sources, snap.last_step, snap.last_wall))]
    lines += ["  not found: %s" % s.path for s in sources if not s.exists]
    if not shown:  # (no patterns: nothing recorded yet, as the line above says)
        print("\n".join(lines))
        return 0
    lines.append("")

    def numbers(tag) -> Tuple[str, ...]:
        s = snap.summary(tag)
        return (fmt_steps(s.first_step, s.last_step), fmt_value(s.last_value),
                "-" if s.min is None else fmt_value(s.min), "-" if s.max is None else fmt_value(s.max))

    if not a.patterns:
        lines.append(_table(("TAG", "POINTS", "STEPS", "LAST", "MIN", "MAX"),
                            [(t, fmt_count(snap.summary(t).count)) + numbers(t) for t in shown]))
    else:
        head = ("TAG", "STEPS", "LAST", "MIN", "MAX", "CURVE" + (" (smoothed %g)" % a.smooth if a.smooth else ""))
        rows = [(t,) + numbers(t) for t in shown]
        widths = _columns(head[:-1], rows)
        room = shutil.get_terminal_size((100, 24)).columns - 1 - sum(w + 2 for w in widths)
        rows = [r + (sparkline(smooth([p[1] for p in snap.series(r[0])], a.smooth), max(room, 10)),) for r in rows]
        lines.append(_table(head, rows, widths + [0]))
    print("\n".join(lines))
    note()
    return 0


def cmd_energy(a, _cmd) -> int:
    q = Queue()
    if a.repair:
        return _repair_energy(q, a.dry_run)
    q.schedule_pass()  # count the energy up to now
    st = q.energy_summary()
    rows = q.energy_days(a.days)
    if a.json:
        print(json.dumps({"summary": st, "days": [dict(r) for r in rows]}, indent=2))
        return 0
    if not rows:
        print("No GPU energy recorded yet: gpuq measures it while the app is open or jobs are queued.")
        return 0
    priced = st["energy_price"] > 0
    print("GPU board energy per day (the rest of the computer not included)%s" % (
        ", at %s per kWh" % fmt_cost(3.6e6, st) if priced else ""))
    print("%-12s %-12s %-12s %-12s %s" % ("DAY", "GPU", "JOBS", "OTHER", "COST" if priced else ""))
    for r in rows:
        print("%-12s %-12s %-12s %-12s %s" % (r["day"], fmt_energy(r["gpu_j"]), fmt_energy(r["jobs_j"]),
                                               fmt_energy(max(0.0, r["gpu_j"] - r["jobs_j"])),
                                               fmt_cost(r["gpu_j"], st) if priced else ""))
    t = st["total"]
    print("%-12s %-12s %-12s %-12s %s" % ("since " + st["since"][5:], fmt_energy(t["gpu_j"]), fmt_energy(t["jobs_j"]),
                                           fmt_energy(max(0.0, t["gpu_j"] - t["jobs_j"])),
                                           fmt_cost(t["gpu_j"], st) if priced else ""))
    if not priced:
        print("\nSet your electricity price to see costs: gpuq config energy_price=0.15 currency=$")
    return 0


def _repair_energy(q: Queue, dry_run: bool) -> int:
    """`gpuq energy --repair`: rebuild the hours that hold more than the GPU can draw."""
    from . import energy_repair
    from .energy import fmt_energy

    snap = q.probe.snapshot()
    max_w = snap.power_limit_w if snap.power_limit_w and snap.power_limit_w > 0 else ENERGY_MAX_W
    with q.db.tx() as c:
        out = energy_repair.repair(c, max_w, dry_run=dry_run)
    if not out["hours"]:
        print("Every hour holds no more than the GPU can draw at %d W: nothing to repair." % round(max_w))
        return 0
    verb = "would be" if dry_run else "were"
    print("%d hour%s held more than the GPU can draw at %d W; they %s rebuilt from gpuq's samples%s:" % (
        len(out["hours"]), "" if len(out["hours"]) == 1 else "s", round(max_w), verb,
        " (power model scaled %.2fx to the hours counted right)" % out["scale"] if out["scale"] else ""))
    for day, old, new in out["days"]:
        print("  %s  %s -> %s" % (day, fmt_energy(old), fmt_energy(new)))
    changed = [(j, o, n) for j, o, n in out["jobs"] if abs((o or 0) - n) >= 1800]  # (half a Wh)
    if changed:
        print("and the energy of %d job%s that ran in them: %s" % (
            len(changed), "" if len(changed) == 1 else "s",
            ", ".join("%d %s -> %s" % (j, fmt_energy(o), fmt_energy(n)) for j, o, n in changed)))
    return 0


def cmd_profiles(a, _cmd) -> int:
    q = Queue()
    rows = q.db.conn.execute("SELECT * FROM profiles ORDER BY id DESC LIMIT ?", (a.n,)).fetchall()
    if a.json:
        print(json.dumps([dict(r) for r in rows], indent=2))
        return 0
    print("%-4s %-8s %-8s %-15s %-12s %-8s %-9s %-44s %s" % (
        "ID", "VRAM", "UTIL", "util mean/p90", "CPU mean/p90", "RAM", "DURATION", "RECOMMENDED", "CMD"))
    for r in rows:
        if r["rec_vram_mb"] is None and r["rec_cpus"] is not None:
            rec = "--no-gpu"
        else:
            rec = "--vram %s --util %s" % (fmt_mb(r["rec_vram_mb"]), r["rec_util"])
        if r["rec_cpus"] is not None:
            rec += " --cpus %s --mem %s" % (fmt_cpus(r["rec_cpus"]), fmt_mb(r["rec_mem_mb"]))
        rec += " --time %s" % fmt_dur(r["rec_time_s"])
        mean = "-" if r["util_mean"] is None else "%.0f/%.0f%%" % (r["util_mean"], r["util_p90"])
        cpu = "-" if r["cpus_mean"] is None else "%s/%s" % (fmt_cpus(r["cpus_mean"]), fmt_cpus(r["cpus_p90"]))
        print("%-4d %-8s %-8s %-15s %-12s %-8s %-9s %-44s %s" % (
            r["id"], fmt_mb(r["peak_vram_mb"] or None), "%s%%" % r["rec_util"] if r["rec_util"] is not None else "-",
            mean, cpu, fmt_mb(r["peak_mem_mb"]), fmt_dur(r["duration_s"]) + ("*" if r["truncated"] else ""), rec,
            r["cmd"]))
    return 0


def cmd_cancel(a, _cmd) -> int:
    q = Queue()
    for jid in a.ids:
        print("job %d: %s" % (jid, q.cancel(jid, reason="cancelled via gpuq cancel")))
    return 0


def cmd_move(a, _cmd) -> int:
    if (a.before is not None) + (a.after is not None) + (a.where is not None) != 1:
        raise SystemExit("gpuq move: give one of WHERE (top, bottom, up, down, N), --before ID or --after ID")
    q = Queue()
    try:
        if a.before is not None:
            msg = q.move(a.id, "before", a.before)
        elif a.after is not None:
            msg = q.move(a.id, "after", a.after)
        else:
            msg = q.move(a.id, a.where)
    except QueueError as e:
        print("gpuq move: job %d: %s" % (a.id, e), file=sys.stderr)
        return 1
    print("job %d: %s" % (a.id, msg))
    return 0


def cmd_pause(a, _cmd) -> int:
    q = Queue()
    if q.pause("user"):
        print("queue paused: running jobs finish, waiting jobs stay in line and nothing new starts. "
              "`gpuq resume` starts it again.")
    else:
        print("the queue was already paused (`gpuq resume` starts it)")
    return 0


def cmd_resume(a, _cmd) -> int:
    from .runner import resume_queue

    for line in resume_queue(Queue(), at_login=a.login):
        print(line)
    return 0


def cmd_start(a, _cmd) -> int:
    q = Queue()
    rc = 0
    for jid in a.ids:
        try:
            msg, warnings = q.start_now(jid, reason="started via gpuq start")
        except QueueError as e:
            print("gpuq start: job %d: %s" % (jid, e), file=sys.stderr)
            rc = 1
            continue
        print("job %d: %s" % (jid, msg))
        for w in warnings:
            print("  warning: %s" % w)
    return rc


def cmd_config(a, _cmd) -> int:
    cfg = config.load()
    before = cfg.get("start_at_login")
    if a.assignments:
        for kv in a.assignments:
            if "=" not in kv:
                raise SystemExit("gpuq config: expected KEY=VALUE, got %r" % kv)
            k, v = kv.split("=", 1)
            try:
                cfg[k] = config.coerce(k, v)
            except KeyError:
                raise SystemExit("gpuq config: unknown key %r (known: %s)" % (k, ", ".join(config.DEFAULTS)))
        config.save(cfg)
        if cfg.get("start_at_login") != before:
            print(set_autostart(bool(cfg["start_at_login"])))
    for k in config.DEFAULTS:
        print("%-16s %s%s" % (k, json.dumps(cfg[k], ensure_ascii=False), "" if cfg[k] == config.DEFAULTS[k]
                               else "   (default %s)" % json.dumps(config.DEFAULTS[k], ensure_ascii=False)))
    print("\nfile: %s" % config.config_path())
    return 0


def cmd_gui(a, _cmd) -> int:
    if FROZEN:  # the console gpuq.exe hands over to the windowed gpuq-gui.exe
        subprocess.Popen([os.path.join(REPO, "gpuq-gui.exe")] + a.gui_args, close_fds=True,
                         creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
        return 0
    try:
        import gi  # noqa: F401

        gi.require_version("Gtk", "4.0")
        gi.require_version("Adw", "1")
    except (ImportError, ValueError):
        if os.name == "nt":
            raise SystemExit("gpuq gui needs PyGObject with GTK 4 and libadwaita; the Windows installer includes them")
        # Inside a venv without PyGObject: hand over to the system interpreter.
        sys_py = "/usr/bin/python3"
        if os.path.exists(sys_py) and os.path.realpath(sys.executable) != os.path.realpath(sys_py):
            os.execv(sys_py, [sys_py, BIN, "gui"] + a.gui_args)
        raise SystemExit("gpuq gui needs PyGObject with GTK 4 and libadwaita "
                         "(Arch: pacman -S python-gobject gtk4 libadwaita)")
    from .gui.app import main as gui_main

    return gui_main(a.gui_args)


# ----------------------------------------------------------- install/doctor

DESKTOP_ID = "io.gpuq.Monitor"


def _desktop_paths():
    data = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return (os.path.join(data, "applications", DESKTOP_ID + ".desktop"),
            os.path.join(data, "icons", "hicolor", "scalable", "apps", DESKTOP_ID + ".svg"))


AUTOSTART_ID = "io.gpuq.Resume"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"


def _autostart_path() -> str:
    cfg = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(cfg, "autostart", AUTOSTART_ID + ".desktop")


def _autostart_command() -> str:
    if os.name == "nt":
        if FROZEN:  # the windowed exe: no console window at login
            return '"%s" --resume-at-login' % os.path.join(REPO, "gpuq-gui.exe")
        pyw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
        return '"%s" "%s" resume --login' % (pyw if os.path.exists(pyw) else sys.executable, BIN)
    py = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable
    return '"%s" "%s" resume --login' % (py, BIN)


def autostart_enabled() -> bool:
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, os.environ.get("GPUQ_RUN_KEY") or RUN_KEY) as k:
                winreg.QueryValueEx(k, "gpuq")
            return True
        except OSError:
            return False
    return os.path.exists(_autostart_path())


def set_autostart(enabled: bool) -> str:
    """Add (or remove) the login entry that runs `gpuq resume --login`, which starts the
    jobs a restart left waiting (only while the start_at_login setting is on)."""
    if os.name == "nt":
        import winreg

        key = os.environ.get("GPUQ_RUN_KEY") or RUN_KEY  # tests use a scratch key
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, key, 0, winreg.KEY_SET_VALUE) as k:
            if enabled:
                winreg.SetValueEx(k, "gpuq", 0, winreg.REG_SZ, _autostart_command())
                return "added    gpuq to the programs Windows starts at login (HKCU\\%s)" % key
            try:
                winreg.DeleteValue(k, "gpuq")
                return "removed  gpuq from the programs Windows starts at login"
            except OSError:
                return "unchanged: gpuq was not started at login"
    path = _autostart_path()
    if enabled:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write("[Desktop Entry]\n"
                    "Type=Application\n"
                    "Name=GPU Queue: start waiting jobs\n"
                    "Comment=Starts the GPU jobs that were waiting when the computer shut down\n"
                    "Exec=%s\n"
                    "Icon=%s\n"
                    "Terminal=false\n"
                    "NoDisplay=true\n"
                    "X-GNOME-Autostart-enabled=true\n" % (_autostart_command(), DESKTOP_ID))
        return "wrote    %s (starts the queue's waiting jobs at login)" % path
    if os.path.exists(path):
        os.unlink(path)
        return "removed  %s" % path
    return "unchanged: no login entry"


def _desktop_entry() -> str:
    py = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=GPU Queue\n"
        "GenericName=GPU Job Queue\n"
        "Comment=Monitor the GPU and manage the jobs queued for it\n"
        'Exec="%s" "%s" gui\n'
        "Icon=%s\n"
        "Terminal=false\n"
        "Categories=System;Monitor;\n"
        "Keywords=gpu;cuda;pytorch;nvidia;queue;vram;monitor;\n"
        "StartupNotify=true\n"
        "StartupWMClass=%s\n" % (py, BIN, DESKTOP_ID, DESKTOP_ID)
    )


def install_desktop() -> None:
    entry, icon = _desktop_paths()
    os.makedirs(os.path.dirname(entry), exist_ok=True)
    os.makedirs(os.path.dirname(icon), exist_ok=True)
    with open(entry, "w") as f:
        f.write(_desktop_entry())
    shutil.copyfile(os.path.join(REPO, "data", "icons", "hicolor", "scalable", "apps", DESKTOP_ID + ".svg"), icon)
    if shutil.which("update-desktop-database"):
        subprocess.run(["update-desktop-database", os.path.dirname(entry)], capture_output=True)
    theme = os.path.dirname(os.path.dirname(os.path.dirname(icon)))  # .../icons/hicolor
    if os.path.exists(os.path.join(theme, "icon-theme.cache")) and shutil.which("gtk-update-icon-cache"):
        # a stale cache hides icons added after it was built
        subprocess.run(["gtk-update-icon-cache", "-f", "-t", theme], capture_output=True)
    print("wrote    %s (+ icon); find it as \"GPU Queue\" in your app grid" % entry)


def _bashrc_block() -> str:
    return (
        "%s\n"
        "# Route every CUDA Python program through the gpuq GPU queue (see %s).\n"
        'case ":${PYTHONPATH}:" in *":%s:"*) ;; *) export PYTHONPATH="%s${PYTHONPATH:+:$PYTHONPATH}" ;; esac\n'
        "%s\n" % (MARK_BEGIN, os.path.join(REPO, "README.md"), PYHOOK, PYHOOK, MARK_END)
    )


def _strip_block(text: str) -> str:
    if MARK_BEGIN not in text:
        return text
    pre, rest = text.split(MARK_BEGIN, 1)
    post = rest.split(MARK_END, 1)[1] if MARK_END in rest else ""
    return pre + post.lstrip("\n")


def _paths():
    home = os.path.expanduser("~")
    return (
        os.path.join(home, ".local", "bin", "gpuq"),
        os.path.join(home, ".bashrc"),
        os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.join(home, ".config"), "environment.d", "60-gpuq.conf"),
    )


def system_install() -> bool:
    """Installed by a distro package (/usr/lib/gpuq): gpuq is already on PATH and
    the package ships the app entry, so per-user install only enables the guard."""
    return REPO.startswith(("/usr/", "/opt/"))


def _file_has(path: str, needle: str) -> bool:
    try:
        with open(path) as f:
            return needle in f.read()
    except OSError:
        return False


def _win_guard_on() -> bool:
    from . import winapi

    pp = winapi.get_user_env("PYTHONPATH") or ""
    return any(os.path.normcase(p) == os.path.normcase(PYHOOK) for p in pp.split(os.pathsep) if p)


def guard_installed() -> bool:
    """Has `gpuq install` enabled the guard for programs started from now on?"""
    if os.name == "nt":
        return _win_guard_on()
    return _file_has(_paths()[1], MARK_BEGIN)


def install_checks() -> List[Tuple[str, str, bool, str, str]]:
    """What `gpuq install` set up, for the app: (key, title, ok, detail if ok, detail if not)."""
    exe = shutil.which("gpuq")
    if os.name == "nt":
        return [
            ("guard", "Guard for Python programs", _win_guard_on(),
             "Your PYTHONPATH (per-user environment) starts with %s" % PYHOOK, "Not installed: run gpuq install"),
            ("cli", "gpuq command", bool(exe), exe or "", "gpuq is not on PATH"),
        ]
    link, bashrc, envd = _paths()
    return [
        ("bashrc", "Guard for terminals", _file_has(bashrc, MARK_BEGIN), "PYTHONPATH block in %s" % bashrc,
         "Not installed: run gpuq install"),
        ("session", "Guard for desktop apps", _file_has(envd, PYHOOK), "%s (applies after logging in)" % envd,
         "Not installed: run gpuq install"),
        ("cli", "gpuq command", bool(exe) or os.path.exists(link), exe or link, "gpuq is not on PATH"),
    ]


def gpuq_argv() -> List[str]:
    """The command line that starts this gpuq's CLI (for the app)."""
    if FROZEN:
        return [os.path.join(REPO, "gpuq.exe")]
    return [sys.executable, BIN]


def background_popen_kwargs() -> dict:
    """Popen options for a `gpuq run` the app starts: it outlives the window, and can
    still be stopped gracefully."""
    if os.name == "nt":
        # A hidden console of its own, not a window: Ctrl+Break needs a console.
        return {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _win_env_list(var: str, entry: str, enable: bool, first: bool = True) -> str:
    """Windows: add ``entry`` to (or remove it from) a per-user list variable in the registry."""
    from . import winapi

    current = winapi.get_user_env(var) or ""
    parts = [p for p in current.split(os.pathsep) if p and os.path.normcase(p) != os.path.normcase(entry)]
    if enable:
        if first:
            parts.insert(0, entry)
        else:
            parts.append(entry)
    new = os.pathsep.join(parts)
    if new != current:
        winapi.set_user_env(var, new or None)
    return new


def _win_pythonpath(enable: bool) -> str:
    return _win_env_list("PYTHONPATH", PYHOOK, enable)


def smart_app_control() -> Optional[str]:
    """Windows 11 Smart App Control: "on", "evaluation", "off", or None if unknown."""
    if os.name != "nt":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\CI\Policy") as k:
            v = winreg.QueryValueEx(k, "VerifiedAndReputablePolicyState")[0]
        return {0: "off", 1: "on", 2: "evaluation"}.get(v)
    except OSError:
        return None


def cmd_install(a, _cmd) -> int:
    if os.name == "nt":
        if not a.no_shell:
            _win_pythonpath(True)
            print("updated  per-user PYTHONPATH (HKCU\\Environment), %s first" % PYHOOK)
        if FROZEN and not a.no_path:
            _win_env_list("Path", REPO, True, first=False)
            print("updated  per-user PATH: added %s" % REPO)
        if config.load().get("start_at_login"):
            print(set_autostart(True))  # its command line points at this install
        config.ensure_home()
        if not os.path.exists(config.config_path()):
            config.save(config.load())
        print("\nPrograms started from now on get the guard: open a new terminal, then run `gpuq doctor`.")
        return 0
    link, bashrc, envd = _paths()
    system = system_install()
    if system:
        print("package  gpuq is installed system-wide (%s); enabling the guard for this user" % REPO)
    elif os.path.islink(link) or not os.path.exists(link):
        os.makedirs(os.path.dirname(link), exist_ok=True)
        if os.path.islink(link):
            os.unlink(link)
        os.symlink(BIN, link)
        print("linked   %s -> %s" % (link, BIN))
    else:
        print("skipped  %s exists and is not a symlink" % link)
    if not a.no_shell:
        text = open(bashrc).read() if os.path.exists(bashrc) else ""
        # Put the block first: ~/.bashrc returns early for non-interactive shells.
        new = _bashrc_block() + "\n" + _strip_block(text)
        with open(bashrc, "w") as f:
            f.write(new)
        print("updated  %s (PYTHONPATH block at the top)" % bashrc)
    if not a.no_session:
        os.makedirs(os.path.dirname(envd), exist_ok=True)
        with open(envd, "w") as f:
            f.write("# gpuq: route every CUDA Python program through the GPU queue (%s)\n" % REPO)
            f.write("PYTHONPATH=%s${PYTHONPATH:+:$PYTHONPATH}\n" % PYHOOK)
        print("wrote    %s (applies to GUI-launched apps after the next login)" % envd)
    if not a.no_desktop and not system:
        install_desktop()
    if config.load().get("start_at_login"):
        print(set_autostart(True))  # its command line points at this install
    config.ensure_home()
    if not os.path.exists(config.config_path()):
        config.save(config.load())
    print("\nOpen a new shell (or `export PYTHONPATH=%s${PYTHONPATH:+:$PYTHONPATH}`), then run `gpuq doctor`." % PYHOOK)
    return 0


def cmd_uninstall(a, _cmd) -> int:
    if os.name == "nt":
        _win_pythonpath(False)
        print("cleaned  per-user PYTHONPATH (HKCU\\Environment)")
        if FROZEN:
            _win_env_list("Path", REPO, False)
            print("cleaned  per-user PATH")
        if autostart_enabled():
            print(set_autostart(False))
        print("Queue state in %s was kept." % config.home())
        return 0
    link, bashrc, envd = _paths()
    if os.path.islink(link) and os.path.realpath(link) == os.path.realpath(BIN):
        os.unlink(link)
        print("removed  %s" % link)
    if os.path.exists(bashrc):
        text = open(bashrc).read()
        if MARK_BEGIN in text:
            with open(bashrc, "w") as f:
                f.write(_strip_block(text))
            print("cleaned  %s" % bashrc)
    if os.path.exists(envd):
        os.unlink(envd)
        print("removed  %s" % envd)
    for path in _desktop_paths():
        if os.path.exists(path):
            os.unlink(path)
            print("removed  %s" % path)
    if autostart_enabled():
        print(set_autostart(False))
    print("Queue state in %s was kept." % config.home())
    return 0


def cmd_doctor(a, _cmd) -> int:
    ok = True

    def check(cond: bool, good: str, bad: str) -> None:
        nonlocal ok
        print(("  ok    " + good) if cond else ("  FAIL  " + bad))
        ok = ok and cond

    from .nvml import get_probe

    print("gpuq %s  (repo %s)" % (__version__, REPO))
    probe = get_probe(int(config.load().get("device_index", 0)))
    snap = probe.snapshot()
    check(snap.source in ("nvml", "nvidia-smi", "fake"), "GPU probe: %s via %s, %s total" % (snap.name, snap.source, fmt_mb(snap.total_mb)),
          "GPU probe unavailable: %s" % probe.error)
    nv = getattr(probe, "_nvml", None)
    if os.name == "nt" and nv is not None:
        check(nv.win_mem is not None and nv.win_mem_error is None,
              "VRAM per process: GPU performance counters (adapter %s)" % (nv.win_mem.luid if nv.win_mem else "-"),
              "VRAM per process unavailable: %s" % nv.win_mem_error)
    sac = smart_app_control()
    if sac in ("on", "evaluation"):
        print("  note  Smart App Control is %s: Windows blocks unsigned DLLs, which can stop PyTorch or other CUDA\n"
              "        libraries from loading (WinError 4551). That is Windows' decision, not gpuq's." % sac)
    try:
        Queue().status()
        check(True, "queue db: %s" % config.db_path(), "")
    except Exception as e:
        check(False, "", "queue db %s: %r" % (config.db_path(), e))
    check(shutil.which("gpuq") is not None, "gpuq on PATH: %s" % shutil.which("gpuq"), "gpuq is not on PATH (run `gpuq install`)")
    pp = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    check(PYHOOK in pp, "PYTHONPATH contains %s" % PYHOOK, "PYTHONPATH lacks %s in this shell (open a new shell after `gpuq install`)" % PYHOOK)
    probe_code = "import sys; import gpuq.guard as g; print(g._INSTALLED, sys.modules['sitecustomize'].__file__)"
    default = ["python", "py"] if os.name == "nt" else ["python3", "python"]
    pythons = [p for p in dict.fromkeys(a.python or default) if shutil.which(p) or os.path.exists(p)]
    env = dict(os.environ)
    if PYHOOK not in pp:
        env["PYTHONPATH"] = os.pathsep.join([PYHOOK] + [p for p in pp if p])
    for py in pythons:
        try:
            out = subprocess.run([py, "-c", probe_code], capture_output=True, text=True, timeout=30, env=env)
            good = out.returncode == 0 and out.stdout.startswith("True")
            where = "" if PYHOOK in pp else " [with pyhook added to PYTHONPATH for this check only]"
            check(good, "guard loads in %s (%s)%s" % (py, out.stdout.split()[-1] if good else "", where),
                  "guard NOT active in %s: %s" % (py, (out.stderr or out.stdout).strip().splitlines()[-1:] ))
        except Exception as e:
            check(False, "", "could not run %s: %r" % (py, e))
    print("\nall good" if ok else "\nsome checks failed")
    return 0 if ok else 1


# -------------------------------------------------------------------- parser


def _smoothing(text: str) -> float:
    from .curves import MAX_SMOOTHING

    try:
        w = float(text)
    except ValueError:
        w = math.nan
    if not 0 <= w <= MAX_SMOOTHING:
        raise argparse.ArgumentTypeError("a weight from 0 to %g, not %r" % (MAX_SMOOTHING, text))
    return w


def _max_points(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        n = -1
    if n < 0:
        raise argparse.ArgumentTypeError("a number of points (0 = all), not %r" % text)
    return n


def _history(text: str) -> int:
    n = int(text)
    if n < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return n


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gpuq",
        description="Cooperative queue for the shared GPU. Every CUDA Python program goes through it.",
        epilog="Typical flow: gpuq profile -- python train.py --max-steps 20   then   "
               "gpuq run --vram 3.5G --util 60 --time 25m -- python train.py",
    )
    p.add_argument("--version", action="version", version="gpuq " + __version__)
    sub = p.add_subparsers(dest="command", metavar="COMMAND")
    sub.required = True

    r = sub.add_parser("run", help="queue a command and run it when the GPU (and the CPU) has room",
                       description="Queue CMD with resource estimates; block until admitted; run it.")
    r.add_argument("--vram", help="peak VRAM estimate, e.g. 3.5G / 800M (from `gpuq profile`)")
    r.add_argument("--util", help="GPU saturation estimate in %% (GPU-Util), e.g. 60")
    r.add_argument("--time", help="expected runtime, e.g. 90s, 25m, 2h")
    r.add_argument("--exclusive", action="store_true", help="need the whole GPU (default when --vram is missing)")
    r.add_argument("--cpus", help="cores it keeps busy, e.g. 8 or 1.5 (from `gpuq profile`; default 1). Thread "
                                  "pools (OMP_NUM_THREADS, ...) and GPUQ_CPUS are set to it")
    r.add_argument("--mem", help="peak RAM, e.g. 6G (from `gpuq profile`)")
    r.add_argument("--no-gpu", action="store_true",
                   help="a CPU job that doesn't use the GPU: it waits for cores and RAM only")
    r.add_argument("--from-profile", type=int, metavar="ID", help="use the recommendations of a stored profile")
    r.add_argument("--name", help="short job name shown in `gpuq status`")
    r.add_argument("--priority", type=int, default=0, help="higher runs first (default 0)")
    r.add_argument("--hard-limit", action="store_true", help="make --vram a hard torch allocator limit (OOM instead of overrun)")
    r.add_argument("--wait-timeout", help="give up if not admitted within this time")
    r.add_argument("--log", metavar="FILE", help="append the command's output to FILE (shown by the GUI)")
    r.add_argument("--now", action="store_true",
                   help="start right away, even next to running jobs; gpuq does not check that it fits")
    r.add_argument("--tb", metavar="DIR", action="append",
                   help="folder the command writes TensorBoard logs to, so gpuq can show its training curves "
                        "(needed for TensorFlow and Keras; PyTorch's SummaryWriter and tensorboardX are found "
                        "without it). Can be given more than once")
    r.set_defaults(fn=cmd_run, takes_cmd=True)

    pr = sub.add_parser("profile", help="measure peak VRAM, GPU saturation, cores, RAM and runtime of a command",
                        description="Run CMD alone and measure its peak VRAM, GPU utilization, cores, RAM and duration; "
                                    "prints recommended `gpuq run` flags. Profile a SHORT version of the workload.")
    pr.add_argument("--max-time", default="5m", help="stop the run after this long (default 5m; 0 = no limit)")
    pr.add_argument("--no-gpu", action="store_true",
                    help="a CPU job: measure its cores and RAM without taking the GPU")
    pr.add_argument("--cpus", help="cores to keep for it while it runs (default: every core the queue hands out)")
    pr.add_argument("--extrapolate", metavar="RUN/TOTAL",
                    help="the profiled run did RUN units (steps/epochs) of a TOTAL-unit real run; scales the GPU phase")
    pr.add_argument("--interval", type=float, default=0.2, help="sampling interval in seconds (default 0.2)")
    pr.add_argument("--name", help="job name")
    pr.add_argument("--wait-timeout", help="give up if not admitted within this time")
    pr.add_argument("--json", action="store_true", help="machine-readable output")
    pr.add_argument("--log", metavar="FILE", help="append the command's output to FILE")
    pr.set_defaults(fn=cmd_profile, takes_cmd=True)

    s = sub.add_parser("status", aliases=["st", "ls"], help="show the GPU, running and waiting jobs")
    s.add_argument("--json", action="store_true")
    s.add_argument("--watch", type=float, nargs="?", const=2.0, metavar="SECS", help="refresh continuously")
    s.set_defaults(fn=cmd_status)

    h = sub.add_parser("history", help="finished jobs: estimates vs. measured")
    h.add_argument("-n", type=int, default=20)
    h.add_argument("--json", action="store_true")
    h.set_defaults(fn=cmd_history)

    m = sub.add_parser("metrics", help="a job's training curves (loss, entropy, ...)",
                       formatter_class=argparse.RawDescriptionHelpFormatter,  # (the examples' lines)
                       description="Show the training curves of a job: the scalars it logs with a TensorBoard\n"
                                   "SummaryWriter (found on its own), to a `gpuq run --tb DIR` folder, or with\n"
                                   "gpuq.metrics.log(). Without TAG-PATTERN: every tag, with its number of\n"
                                   "points, steps, last value, lowest and highest. With patterns: the matching\n"
                                   "tags, each with a sparkline of its curve.",
                       epilog="examples:\n"
                              "  gpuq metrics 12                                  every tag of job 12\n"
                              "  gpuq metrics 12 'loss/*' entropy --smooth 0.6    the loss/ tags and any with \"entropy\"\n"
                              "  gpuq metrics 12 loss/approx_kl --json --max-points 100\n"
                              "                                                   one tag's points, for a script\n"
                              "  gpuq metrics 12 --tb runs/ppo/tb                 add logs gpuq didn't see to job 12")
    m.add_argument("job", type=int, metavar="JOB", help="job id (as in `gpuq status` and `gpuq history`)")
    m.add_argument("patterns", nargs="*", metavar="TAG-PATTERN",
                   help="tags to show. With * ? or [ a pattern is matched against the whole tag, upper and lower "
                        "case apart ('loss/*'); without, it picks every tag that contains it, in any case (entropy)")
    m.add_argument("--smooth", type=_smoothing, default=0.0, metavar="W",
                   help="TensorBoard's smoothing for the sparklines and the --json points: a weight from 0 (raw "
                        "values, the default) to 0.999; TensorBoard starts at 0.6")
    m.add_argument("--max-points", type=_max_points, default=500, metavar="N",
                   help="--json with patterns: at most N points per tag, evenly spread, always with the first and "
                        "the last (default 500; 0 = all)")
    m.add_argument("--json", action="store_true",
                   help="machine-readable output: the job, its files (\"sources\") and a summary of each tag "
                        "(\"tags\": count, first_step, last_step, last, min, max). With patterns, only the matching "
                        "tags, each with its \"points\": [step, value, wall_time], or [step, value, smoothed, "
                        "wall_time] with --smooth (\"point_fields\" names them). Values that aren't finite are null")
    m.add_argument("--tb", action="append", metavar="PATH",
                   help="add the TensorBoard logs in PATH to the job (more than once for several), for a job whose "
                        "writer gpuq didn't see: TensorFlow's, or one from before gpuq looked for writers. A folder "
                        "counts as with `gpuq run --tb`: the event files in it that were created while the job ran; "
                        "an event file counts as it is")
    m.set_defaults(fn=cmd_metrics)

    en = sub.add_parser("energy", help="GPU energy and its cost, per day",
                        description="GPU energy per day, all of it and the part jobs used, with its cost at "
                                    "energy_price (gpuq config energy_price=0.15 currency=$). It covers the GPU "
                                    "board alone, measured while the app is open or jobs are queued.")
    en.add_argument("--days", type=int, default=14)
    en.add_argument("--json", action="store_true")
    en.add_argument("--repair", action="store_true",
                    help="rebuild hours that hold more than the GPU can draw (a gpuq up to 0.1.0rc3 could add "
                         "its whole energy counter), their days, and the energy of the jobs that ran in them, "
                         "from gpuq's samples. gpuq does this on its own too, as it counts")
    en.add_argument("--dry-run", action="store_true", help="with --repair: say what would change, change nothing")
    en.set_defaults(fn=cmd_energy)

    ex = sub.add_parser("exporter", help="serve the queue and the GPU as Prometheus metrics",
                        description="Serve /metrics in the Prometheus text format: the GPU, the queue, every running "
                                    "and waiting job and the last finished ones. Each scrape is a scheduling pass, "
                                    "like `gpuq status`. There is no login: keep it on localhost or a trusted "
                                    "network. Run it as the user whose jobs are queued (Windows: with the same "
                                    "rights), or gpuq takes jobs it may not look at for ended.")
    ex.add_argument("--listen", metavar="HOST:PORT", default="127.0.0.1:9853",
                    help="address to serve on (default 127.0.0.1:9853)")
    ex.add_argument("--history", type=_history, default=20, metavar="N",
                    help="list the last N finished jobs (default 20; 0 = none)")
    ex.add_argument("--once", action="store_true",
                    help="print the metrics and exit, e.g. for node_exporter's textfile collector")
    ex.set_defaults(fn=cmd_exporter)

    pf = sub.add_parser("profiles", help="stored profiles and their recommendations")
    pf.add_argument("-n", type=int, default=20)
    pf.add_argument("--json", action="store_true")
    pf.set_defaults(fn=cmd_profiles)

    c = sub.add_parser("cancel", help="cancel waiting jobs / SIGTERM running ones")
    c.add_argument("ids", type=int, nargs="+")
    c.set_defaults(fn=cmd_cancel)

    mv = sub.add_parser("move", help="change a waiting job's place in the queue",
                        description="Move a waiting job: to the top or bottom, one place up or down, to position N "
                                    "(as in the # column of `gpuq status`), or before/after another waiting job.")
    mv.add_argument("id", type=int, help="job id")
    mv.add_argument("where", nargs="?", metavar="WHERE", help="top, bottom, up, down or a position N (1 = next)")
    mv.add_argument("--before", type=int, metavar="ID", help="put it just before waiting job ID")
    mv.add_argument("--after", type=int, metavar="ID", help="put it just after waiting job ID")
    mv.set_defaults(fn=cmd_move)

    sn = sub.add_parser("start", help="start waiting jobs now, even if other jobs are running",
                        description="Start waiting jobs right away, ahead of the queue and next to whatever is "
                                    "running. gpuq does not check that they fit: if the GPU runs out of memory, "
                                    "they or other jobs can crash.")
    sn.add_argument("ids", type=int, nargs="+")
    sn.set_defaults(fn=cmd_start)

    pz = sub.add_parser("pause", help="pause the queue: running jobs finish, nothing new starts",
                        description="Pause the whole queue. Running jobs carry on; waiting jobs keep their place "
                                    "and none starts until `gpuq resume`. `gpuq start ID` still starts one.")
    pz.set_defaults(fn=cmd_pause)
    rs = sub.add_parser("resume", help="start the queue again, and restart jobs left waiting by a shutdown",
                        description="Start the queue. Jobs whose gpuq process ended while they waited (a shutdown, "
                                    "a logout, a closed terminal) are restarted first, in the background, with "
                                    "their output in a log file; each keeps its place in the queue.")
    rs.add_argument("--login", action="store_true",
                    help="as run at login: act only if start_at_login is on and you didn't pause the queue")
    rs.set_defaults(fn=cmd_resume)

    cf = sub.add_parser("config", help="show or set policy, e.g. gpuq config headroom_mb=768")
    cf.add_argument("assignments", nargs="*", metavar="KEY=VALUE")
    cf.set_defaults(fn=cmd_config)

    i = sub.add_parser("install", help="put gpuq on PATH and enable the CUDA guard for all Python programs")
    i.add_argument("--no-shell", action="store_true", help="do not touch ~/.bashrc (Windows: the per-user PYTHONPATH)")
    i.add_argument("--no-path", action="store_true", help="Windows build: do not add gpuq's folder to the per-user PATH")
    i.add_argument("--no-session", action="store_true", help="do not write ~/.config/environment.d/60-gpuq.conf")
    i.add_argument("--no-desktop", action="store_true", help="do not add the GPU Queue app to the app grid")
    i.set_defaults(fn=cmd_install)

    u = sub.add_parser("uninstall", help="undo `gpuq install` (keeps queue history)")
    u.set_defaults(fn=cmd_uninstall)

    g = sub.add_parser("gui", help="open the GPU Queue desktop app (GTK 4)", add_help=False)
    g.add_argument("gui_args", nargs=argparse.REMAINDER)
    g.set_defaults(fn=cmd_gui)

    d = sub.add_parser("doctor", help="check that the queue and the guard are working")
    d.add_argument("--python", action="append", help="interpreter to check (repeatable; e.g. a venv's python)")
    d.set_defaults(fn=cmd_doctor)
    return p


def pipe_encoding() -> Optional[str]:
    """Windows: the encoding for gpuq's output when it goes to a pipe or a file.

    PowerShell and cmd decode a program's piped output with the console's output code page,
    but Python encodes it with the ANSI code page, so "40°C" arrived as "40\ufffdC". This
    matches the console (UTF-8 without one). None where nothing needs changing: not Windows,
    or PYTHONIOENCODING / PYTHONUTF8 already chose."""
    if os.name != "nt" or os.environ.get("PYTHONIOENCODING") or os.environ.get("PYTHONUTF8"):
        return None
    import codecs
    import ctypes

    cp = ctypes.WinDLL("kernel32").GetConsoleOutputCP()  # 0 without a console
    enc = "utf-8" if cp in (0, 65001) else "cp%d" % cp
    try:
        codecs.lookup(enc)
    except LookupError:
        enc = "utf-8"
    return enc


def _match_pipe_encoding() -> None:
    enc = pipe_encoding()
    if enc is None:
        return
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and not stream.isatty():  # a console gets Unicode as it is
                stream.reconfigure(encoding=enc, errors="replace")
        except (AttributeError, OSError, ValueError):
            pass


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    _match_pipe_encoding()
    if argv[:1] == ["_hold"] and len(argv) == 2:  # internal: a background gpuq restarting a parked job
        from .runner import hold_job

        return hold_job(int(argv[1]))
    if argv[:1] == ["gui"]:  # everything after `gui` belongs to the app's own parser
        return int(cmd_gui(argparse.Namespace(gui_args=argv[1:]), []) or 0)
    opts, cmd = _split_cmd(argv)
    parser = build_parser()
    if not cmd and opts and opts[0] in ("run", "profile"):
        # Allow `gpuq run python x.py` without `--`: options stop at the first non-option word.
        a, rest = parser.parse_known_args(opts)
        cmd = rest
    else:
        a = parser.parse_args(opts)
    if cmd and not getattr(a, "takes_cmd", False):
        parser.error("unexpected command after --")
    try:
        return int(a.fn(a, cmd) or 0)
    except KeyboardInterrupt:
        return 130
