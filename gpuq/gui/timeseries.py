"""Helpers for the Monitor page's charts that need no GTK: averaging long histories into
buckets, packing job spans into lanes, and saying when a moment was."""

from __future__ import annotations

import time
from typing import List, NamedTuple, Optional, Sequence, Tuple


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
