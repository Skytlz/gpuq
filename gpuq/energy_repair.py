"""Rebuild GPU energy that can't be real: hours holding more than the card can draw.

Up to 0.1.0rc3, a reading of the GPU's energy counter that one gpuq process took a moment
before another's, but counted after it, was taken for a driver restart, and the whole
counter (megajoules) was added to the hour, the day and the running jobs. Processes still
running that code keep doing it until they end.

An hour over what the card can draw in an hour is rebuilt from what gpuq still has:

* the GPU's power samples (gpu_samples: every few seconds, kept a day), where they are;
* else each job's GPU-Util samples (job_samples: kept 30 days), through a model of power
  by GPU-Util fitted on the power samples and scaled to the hours that were counted right;
* time neither covers at the model's idle power.

The jobs that ran in a rebuilt hour get their energy rebuilt the same way over their whole
run (it holds an unknown part of the bad additions), and each rebuilt hour's change goes
to its day. Hours that are fine are left as counted.
"""

from __future__ import annotations

import bisect
import sqlite3
import time
from typing import Dict, List, Optional, Tuple

from .energy import split_days

IMPOSSIBLE = 1.05      # an hour over its power limit's worth by this much can't be real
SAMPLE_GAP_S = 12.0    # samples further apart than this don't cover the time between them
POWER_NEAR_S = 6.0     # a power sample this close to a moment gives its power
MIN_FIT_SAMPLES = 50


class PowerModel:
    """The GPU's power at a moment: its power sample if there is one near, else
    ``scale * (idle + per_util * util)``, at most ``max_w``."""

    def __init__(self, c: sqlite3.Connection, max_w: float):
        rows = c.execute("SELECT ts, util, power_w FROM gpu_samples WHERE power_w IS NOT NULL ORDER BY ts").fetchall()
        self.ts = [r[0] for r in rows]
        self.power = [r[2] for r in rows]
        self.max_w = max_w
        pts = [(r[1], r[2]) for r in rows if r[1] is not None]
        if len(pts) >= MIN_FIT_SAMPLES and sum(1 for u, _ in pts if u >= 20) >= 10:
            n = float(len(pts))
            mu, mp = sum(u for u, _ in pts) / n, sum(p for _, p in pts) / n
            var = sum((u - mu) ** 2 for u, _ in pts)
            b = sum((u - mu) * (p - mp) for u, p in pts) / var if var else 0.0
            self.per_util, self.idle = max(0.0, b), max(0.0, mp - max(0.0, b) * mu)
        else:  # too little to fit: an idle card's few watts, and about half its limit when busy
            self.idle, self.per_util = 10.0, max_w * 0.5 / 100.0
        self.scale = 1.0

    def modeled(self, util: Optional[float]) -> float:
        return min(self.max_w, self.scale * (self.idle + self.per_util * (util or 0)))

    def energy(self, a: float, b: float, util: Optional[float]) -> float:
        """Joules from a to b: the power samples where they are (each holds until the next,
        up to SAMPLE_GAP_S), the model at ``util`` for the rest."""
        joules = covered = 0.0
        i = max(0, bisect.bisect_right(self.ts, a) - 1)
        while i < len(self.ts) and self.ts[i] < b:
            nxt = self.ts[i + 1] if i + 1 < len(self.ts) else None
            end = nxt if nxt is not None and nxt - self.ts[i] <= SAMPLE_GAP_S else self.ts[i] + POWER_NEAR_S
            lo, hi = max(a, self.ts[i]), min(b, end)
            if hi > lo:
                joules += self.power[i] * (hi - lo)
                covered += hi - lo
            i += 1
        return joules + self.modeled(util) * max(0.0, (b - a) - covered)


def _moments(c: sqlite3.Connection, t0: float, t1: float) -> List[list]:
    """[ts, device GPU-Util, {job: SM %}] for the GPU jobs' samples from t0 to t1, one entry per
    scheduling pass (the jobs it sampled within a second). CPU-only jobs get no GPU energy."""
    rows = c.execute("SELECT s.ts, s.job_id, s.gpu_util, s.sm_util FROM job_samples s JOIN jobs j ON j.id = s.job_id"
                     " WHERE j.gpu AND s.ts >= ? AND s.ts < ? ORDER BY s.ts", (t0, t1)).fetchall()
    out: List[list] = []
    for ts, jid, gu, sm in rows:
        if out and ts - out[-1][0] < 1.0:
            out[-1][2][jid] = sm
            if gu is not None:
                out[-1][1] = max(out[-1][1] or 0, gu)
        else:
            out.append([ts, gu, {jid: sm}])
    return out


def _shares(sm: Dict[int, Optional[int]]) -> Dict[int, float]:
    tot = sum(v or 0 for v in sm.values())
    return {j: ((v or 0) / tot if tot else 1.0 / len(sm)) for j, v in sm.items()}


def rebuild_span(c: sqlite3.Connection, model: PowerModel, t0: float, t1: float) -> Tuple[float, Dict[int, float]]:
    """(GPU joules, {job: joules}) from t0 to t1: while jobs were sampled, the GPU's energy
    over each sample's interval, split by their SM %; between, the GPU's alone."""
    total, jobs = 0.0, {}  # type: float, Dict[int, float]
    moments = _moments(c, t0 - SAMPLE_GAP_S, t1)
    t = t0
    for k, (ts, gu, sm) in enumerate(moments):
        nxt = moments[k + 1][0] if k + 1 < len(moments) else None
        a, b = max(ts, t), min(nxt if nxt is not None and nxt - ts <= SAMPLE_GAP_S else ts + 2.0, t1)
        if b <= a:
            continue
        if a > t:
            total += model.energy(t, a, None)  # no job sampled: the power samples, else idle
        e = model.energy(a, b, gu)
        total += e
        for j, f in _shares(sm).items():
            jobs[j] = jobs.get(j, 0.0) + e * f
        t = b
    if t < t1:
        total += model.energy(t, t1, None)
    return total, jobs


def _calibrate(c: sqlite3.Connection, model: PowerModel, limit: float) -> None:
    """Scale the model to the hours counted right that are mostly job samples."""
    rec = mod = 0.0
    saved = (model.ts, model.power)
    model.ts, model.power = [], []  # (the model alone, not the power samples)
    try:
        for hour, gpu_j in c.execute("SELECT hour, gpu_j FROM energy_hours WHERE gpu_j <= ? AND jobs_j > 0",
                                     (limit,)).fetchall():
            moments = _moments(c, hour, hour + 3600)
            if len(moments) < 0.8 * 3600 / 2.5:
                continue
            rec += gpu_j
            mod += rebuild_span(c, model, hour, hour + 3600)[0]
    finally:
        model.ts, model.power = saved
    if rec > 0.25 * 3.6e6 and mod > 0:  # at least a quarter of a kWh to go by
        model.scale = min(2.0, max(0.5, rec / mod))


def repair(c: sqlite3.Connection, max_w: float, dry_run: bool = False) -> dict:
    """Rebuild every hour over ``max_w``'s worth (and its day, and the jobs that ran in it).
    Returns what changed: {"hours": [(hour, old J, new J)], "jobs": [(id, old J, new J)],
    "days": [(day, old J, new J)], "scale": the model's scale}."""
    limit = max_w * 3600 * IMPOSSIBLE
    bad = c.execute("SELECT hour, gpu_j, jobs_j FROM energy_hours WHERE gpu_j > ? ORDER BY hour", (limit,)).fetchall()
    out = {"hours": [], "jobs": [], "days": [], "scale": None}
    if not bad:
        return out
    model = PowerModel(c, max_w)
    _calibrate(c, model, limit)
    out["scale"] = model.scale
    day_delta: Dict[str, List[float]] = {}
    touched = set()
    for hour, gpu_j, jobs_j in bad:
        new_gpu, per_job = rebuild_span(c, model, hour, hour + 3600)
        new_jobs = sum(per_job.values())
        touched.update(per_job)
        out["hours"].append((hour, gpu_j, new_gpu))
        for day, frac in split_days(hour, hour + 3600):
            d = day_delta.setdefault(day, [0.0, 0.0])
            d[0] += (new_gpu - gpu_j) * frac
            d[1] += (new_jobs - jobs_j) * frac
        if not dry_run:
            c.execute("UPDATE energy_hours SET gpu_j=?, jobs_j=? WHERE hour=?", (new_gpu, new_jobs, hour))
    # jobs whose run overlaps a bad hour, sampled or not
    for hour, _g, _j in bad:
        for (jid,) in c.execute("SELECT id FROM jobs WHERE start_ts IS NOT NULL AND start_ts < ?"
                                " AND (end_ts IS NULL OR end_ts > ?)", (hour + 3600, hour)).fetchall():
            touched.add(jid)
    now = time.time()
    for jid in sorted(touched):
        row = c.execute("SELECT start_ts, end_ts, energy_j FROM jobs WHERE id=?", (jid,)).fetchone()
        if row is None or row[0] is None:
            continue
        end = max(row[0], row[1] if row[1] is not None else now)
        gpu, per_job = rebuild_span(c, model, row[0], end)
        joules = per_job.get(jid)
        if joules is None:  # never sampled: no more than the whole GPU's over its run
            joules = min(row[2] or 0.0, gpu)
        out["jobs"].append((jid, row[2], joules))
        if not dry_run:
            c.execute("UPDATE jobs SET energy_j=? WHERE id=?", (joules, jid))
    for day, (dg, dj) in sorted(day_delta.items()):
        row = c.execute("SELECT gpu_j, jobs_j FROM energy_days WHERE day=?", (day,)).fetchone()
        if row is None:
            continue
        new_g, new_j = max(0.0, row[0] + dg), max(0.0, row[1] + dj)
        out["days"].append((day, row[0], new_g))
        if not dry_run:
            c.execute("UPDATE energy_days SET gpu_j=?, jobs_j=? WHERE day=?", (new_g, min(new_j, new_g), day))
    return out
