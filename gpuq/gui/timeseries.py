"""Helpers for the app's charts that need no GTK: averaging long histories into buckets,
packing job spans into lanes, and saying when a moment was (the Monitor page); grouping,
smoothing and labelling a job's training curves (Job details → Training)."""

from __future__ import annotations

import math
import time
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from ..curves import MAX_SMOOTHING, smooth
from ..energy import step_decimals


class JobSpan(NamedTuple):
    """When a job ran, for the charts' job overlay. ``end`` is None while it runs."""

    id: int
    name: str
    start: float
    end: Optional[float]
    state: str

    def until(self, now: float) -> float:
        return self.end if self.end is not None else now


def bucket_means(rows: Sequence[Sequence[Optional[float]]], width: float) -> List[Tuple[Optional[float], ...]]:
    """Average rows ``(ts, v1, v2, ...)`` (oldest first) over buckets ``width`` seconds
    wide. Buckets sit on multiples of the width, so they don't shift as time passes. A
    bucket is placed at its middle, except the newest, which ends at its latest sample.
    Missing values (None) are left out; a bucket with none for a field gets None. Buckets
    without any rows are left out too, so the chart shows a gap there."""
    out: List[Tuple[Optional[float], ...]] = []
    key = None
    sums: List[float] = []
    counts: List[int] = []
    last_ts = 0.0

    def flush(final: bool) -> None:
        mid = (key + 0.5) * width
        vals = tuple(s / n if n else None for s, n in zip(sums, counts))
        out.append((min(mid, last_ts) if final else mid,) + vals)

    for row in rows:
        k = int(row[0] // width)
        if k != key:
            if key is not None:
                flush(False)
            key, sums, counts = k, [0.0] * (len(row) - 1), [0] * (len(row) - 1)
        last_ts = row[0]
        for i, v in enumerate(row[1:]):
            if v is not None:
                sums[i] += v
                counts[i] += 1
    if key is not None:
        flush(True)
    return out


def assign_lanes(spans: Sequence[Tuple[float, float]], min_gap: float, max_lanes: int) -> List[int]:
    """Lane of each span ``(start, end)``: the lowest lane whose last span ended at least
    ``min_gap`` before this one starts, so spans in a lane never touch. Past ``max_lanes``
    lanes, a span shares the lane that frees up first."""
    lanes = [0] * len(spans)
    ends: List[float] = []
    for i in sorted(range(len(spans)), key=lambda i: spans[i][0]):
        start, end = spans[i]
        for lane, last in enumerate(ends):
            if start >= last + min_gap:
                break
        else:
            if len(ends) < max_lanes:
                ends.append(float("-inf"))
                lane = len(ends) - 1
            else:
                lane = min(range(len(ends)), key=lambda k: ends[k])
        ends[lane] = max(ends[lane], end)
        lanes[i] = lane
    return lanes


def when_text(ts: float, now: Optional[float] = None) -> str:
    """"now", "40 s ago", "12 min ago", then the clock time: "at 14:05", "yesterday 23:10"."""
    now = time.time() if now is None else now
    age = now - ts
    if age < 2:
        return "now"
    if age < 120:
        return "%d s ago" % age
    if age < 3600:
        return "%d min ago" % (age // 60)
    day = lambda t: time.localtime(t)[:3]  # noqa: E731  (year, month, day)
    hm = time.strftime("%H:%M", time.localtime(ts))
    if day(ts) == day(now):
        return "at " + hm
    if day(ts) == day(now - 86400):
        return "yesterday " + hm
    return time.strftime("%b %d %H:%M", time.localtime(ts))


# ------------------------------------------------------------ training curves


def group_tags(tags: Sequence[str]) -> List[Tuple[str, List[str]]]:
    """A job's tags in groups, ``[(group, tags)]``, as TensorBoard groups them: by the part
    before their first "/" ("loss/entropy" goes in "loss"), groups sorted by name, tags in
    the order given. A tag without "/" goes in the group of its own name when there is
    one ("loss" next to "loss/entropy"); the others share one group named "" at the end
    (shown as "Other"): TensorBoard gives each of them a group of its own, and a row of
    one-chart groups to open one by one is clutter."""

    def head(tag: str) -> Optional[str]:
        h, sep, _rest = tag.partition("/")
        return h if sep and h else None

    names = {h for h in map(head, tags) if h is not None}
    groups: Dict[str, List[str]] = {}
    for tag in tags:
        h = head(tag)
        if h is None:
            h = tag if tag in names else ""
        groups.setdefault(h, []).append(tag)
    order = sorted((g for g in groups if g), key=lambda g: (g.lower(), g))
    if "" in groups:
        order.append("")
    return [(g, groups[g]) for g in order]


def group_title(name: str, n_groups: int) -> str:
    """What a group of ``group_tags`` is called on screen."""
    return name or ("Other" if n_groups > 1 else "All")


def fmt_count(n: float) -> str:
    """A whole number in full: 200,015,872."""
    return "{:,}".format(int(n))


_UNITS = ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k"))


def _unit(a: float) -> Tuple[float, str]:
    for div, suffix in _UNITS:
        if a >= div:
            return div, suffix
    return 1.0, ""


def _trim(s: str) -> str:
    """Without the trailing zeros of its decimals: 2.50 -> 2.5, 3.00 -> 3."""
    return s.rstrip("0").rstrip(".") if "." in s else s


def _minus(s: str, negative: bool) -> str:
    return "\u2212" + s if negative else s


def fmt_tick(v: float, step: float, top: float) -> str:
    """The label of tick ``v`` on an axis with ticks ``step`` apart whose largest label is
    ``top`` (in absolute value). One style for a whole axis, chosen by ``top``: in full
    below 10,000 (0 / 2,500 / 5,000; 0.25 / 0.5), compact from there (0 / 50M / 100M;
    1.5k), and powers of ten for tiny numbers (5e-5 / 1e-4). Never more decimals than
    the step needs, and no trailing zeros."""
    if v == 0:
        return "0"
    a, step, top = abs(v), abs(step), abs(top)
    if top >= 10000:
        div, _suffix = _unit(top)
        if step_decimals(step / div) <= 3:  # else compact labels would all look alike
            div, suffix = _unit(a)
            return _minus(_trim("%.*f" % (min(3, step_decimals(step / div)), a / div)) + suffix, v < 0)
    elif top < 1e-3:
        e = math.floor(math.log10(a))
        mant = a / 10 ** e
        if round(mant, 3) >= 10:  # (9.9999... rounded)
            e, mant = e + 1, mant / 10
        return _minus("%se%d" % (_trim("%.*f" % (min(2, step_decimals(step / 10 ** e)), mant)), e), v < 0)
    return _minus(_trim("{:,.{d}f}".format(a, d=step_decimals(step))), v < 0)


def fmt_value(v: float) -> str:
    """A curve's value in a readout: whole numbers in full (1,024), others to 4 significant
    digits (1.371, 0.0047; 3.2e-5 for tiny ones)."""
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return _minus("inf", v < 0)
    a = abs(v)
    if a == int(a) and a < 1e15:
        s = fmt_count(a)
    elif a >= 1000:
        s = "{:,.0f}".format(a)
    elif a >= 1e-3:
        s = "%.4g" % a
    else:
        s = ("%.3g" % a).replace("e-0", "e-")
    return _minus(s, v < 0)


def training_summary(sources: Sequence, last_step: Optional[int], last_wall: Optional[float],
                     now: Optional[float] = None) -> str:
    """The line under a job's Training heading, e.g. "1 TensorBoard file · step 200,015,872
    · updated 3 min ago". ``sources`` are ``curves.SourceState``s."""
    parts = []
    for kind, what in (("tb", "TensorBoard file"), ("jsonl", "gpuq.metrics file")):
        files = [s for s in sources if s.kind == kind]
        if not files:
            continue
        text = "%d %s%s" % (len(files), what, "" if len(files) == 1 else "s")
        missing = sum(1 for s in files if not s.exists)
        if missing:
            text += " (not found)" if len(files) == 1 else " (%d not found)" % missing
        parts.append(text)
    if last_step is None:
        parts.append("nothing recorded yet")
    else:
        parts.append("step %s" % fmt_count(last_step))
        if last_wall:  # (0: lines of a .jsonl file without a time)
            when = when_text(last_wall, now)
            parts.append("updated " + ("just now" if when == "now" else when))
    return " · ".join(parts)


class SmoothedCurve:
    """One tag's points as lists, ``steps`` and ``raw`` values, and their ``smoothed``
    values (TensorBoard's smoothing: ``curves.smooth``), kept up to date cheaply while a
    job runs. When the points given to ``update`` only add to the last ones (the usual
    case), just the new ones are smoothed, the moving average carrying on from where it
    was; anything else (other points, another weight) smooths the whole series again."""

    def __init__(self) -> None:
        self.points: Sequence = ()
        self.weight: Optional[float] = None
        self.steps: List[float] = []
        self.raw: List[float] = []
        self.smoothed: List[float] = []
        self._avg = 0.0  # smooth()'s moving average (before debiasing) and the values in it
        self._count = 0
        self._flat = True  # all the values are equal: smooth() leaves such a series as it is

    def update(self, points: Sequence[Sequence[float]], weight: float) -> bool:
        """Take ``points``, ``(step, value, ...)`` sorted by step (``Curves.series()``), and
        the smoothing ``weight``. Returns whether anything changed."""
        weight = min(max(float(weight), 0.0), MAX_SMOOTHING)
        old = self.points
        if points is old and weight == self.weight:
            return False
        k = len(old)
        # Curves makes a longer series by adding to the old one: its first and old-last points are the same.
        if weight == self.weight and 0 < k <= len(points) and points[k - 1] == old[-1] and points[0] == old[0]:
            self.points = points
            return k < len(points) and (self._extend(points[k:]) or self._smooth_all(points, weight))
        return self._smooth_all(points, weight)

    def _smooth_all(self, points, weight: float) -> bool:
        self.points, self.weight = points, weight
        self.steps = [p[0] for p in points]
        self.raw = [p[1] for p in points]
        self.smoothed = smooth(self.raw, weight)
        self._flat = all(v == self.raw[0] for v in self.raw)
        finite = [i for i, v in enumerate(self.raw) if math.isfinite(v)]
        self._count = len(finite)
        # The average smooth() ended with: what it showed last, before debiasing.
        self._avg = self.smoothed[finite[-1]] * (1 - weight ** self._count) if finite else 0.0
        return True

    def _extend(self, new) -> bool:
        """Add points ``new`` after the others; False if the whole series must be smoothed
        again instead (it was all one value, which smooth() leaves unsmoothed, and now
        isn't)."""
        raw = [p[1] for p in new]
        w = self.weight
        if self._flat and not all(v == self.raw[0] for v in raw):
            if w > 0:
                return False
            self._flat = False
        if w > 0 and not self._flat:
            out = []
            avg, count = self._avg, self._count
            for v in raw:  # smooth()'s loop, carried on
                if math.isfinite(v):
                    avg = avg * w + (1 - w) * v
                    count += 1
                    out.append(avg / (1 - w ** count))
                else:
                    out.append(v)
            self._avg, self._count = avg, count
        else:  # no smoothing, or still all the same value
            out = raw
            self._count += sum(1 for v in raw if math.isfinite(v))
        self.steps += [p[0] for p in new]
        self.raw += raw
        self.smoothed += out
        return True
