"""GPU energy and what it costs: units, money, and splitting a time span across days.

The figures cover the GPU board alone (its own energy counter, or its power reading),
not the rest of the computer. A cost is energy times the price set now
(``gpuq config energy_price=...``), so changing the price changes every cost shown.
"""

from __future__ import annotations

import math
import time
from typing import List, NamedTuple, Optional, Sequence, Tuple

J_PER_KWH = 3.6e6
_PREFIXED = ("£", "¥", "₹", "₩", "₱", "€")  # shown before the amount; others after it ("12.40 kr")


def day_of(ts: float) -> str:
    """The local date of ``ts``, as stored in energy_days."""
    return time.strftime("%Y-%m-%d", time.localtime(ts))


def split_days(t0: float, t1: float) -> List[Tuple[str, float]]:
    """The share of the span [t0, t1] that falls on each local day."""
    if t1 <= t0:
        return [(day_of(t1), 1.0)]
    out, t = [], t0
    while t < t1:
        lt = time.localtime(t)
        midnight = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday + 1, 0, 0, 0, 0, 0, -1))
        end = min(max(midnight, t + 1), t1)
        out.append((day_of(t), (end - t) / (t1 - t0)))
        t = end
    return out


def day_start(ts: float) -> float:
    """Local midnight at the start of the day holding ``ts``."""
    lt = time.localtime(ts)
    return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))


def hour_start(ts: float) -> int:
    """The start of the local hour holding ``ts`` (also right in the hour a DST change repeats)."""
    lt = time.localtime(ts)
    return int(math.floor(ts)) - lt.tm_min * 60 - lt.tm_sec


def split_hours(t0: float, t1: float) -> List[Tuple[int, float]]:
    """The share of the span [t0, t1] that falls in each local hour, by the hour's start."""
    if t1 <= t0:
        return [(hour_start(t1), 1.0)]
    out, t = [], t0
    while t < t1:
        h = hour_start(t)
        end = min(h + 3600, t1)
        out.append((h, (end - t) / (t1 - t0)))
        t = end
    return out


class Slot(NamedTuple):
    """An hour or a day of the energy chart (joules; None: nothing was recorded)."""
    start: float
    end: float
    jobs_j: Optional[float]
    other_j: Optional[float]
    axis: Optional[str]   # its label under the axis, if it gets one
    when: str             # what it is, for its tooltip and the readout
    current: bool         # still going on


def hour_slots(rows: Sequence[Tuple[int, float, float]], n: int, now: float) -> List[Slot]:
    """The last ``n`` hours up to the current one, from (hour, gpu_j, jobs_j) rows."""
    got = {int(h): (g, j) for h, g, j in rows}
    cur, today, yesterday = hour_start(now), day_of(now), day_of(day_start(now) - 1)
    out = []
    for k in range(n - 1, -1, -1):
        h = cur - k * 3600
        lt = time.localtime(h)
        g, j = got.get(h, (None, None))
        when = "%s–%s" % (time.strftime("%H:%M", lt), time.strftime("%H:%M", time.localtime(h + 3600)))
        if day_of(h) != today:
            when = "%s %s" % ("yesterday" if day_of(h) == yesterday else time.strftime("%a", lt), when)
        out.append(Slot(h, h + 3600, j, None if g is None else max(0.0, g - (j or 0.0)),
                        time.strftime("%H:%M", lt) if lt.tm_hour % 6 == 0 else None, when, k == 0))
    return out


def day_slots(rows: Sequence[Tuple[str, float, float]], n: int, now: float) -> List[Slot]:
    """The last ``n`` days up to today, from (day, gpu_j, jobs_j) rows."""
    got = {d: (g, j) for d, g, j in rows}
    starts = [day_start(now)]
    while len(starts) < n:
        starts.append(day_start(starts[-1] - 1))
    out = []
    for k, d in enumerate(reversed(starts)):
        back = n - 1 - k
        lt = time.localtime(d)
        g, j = got.get(day_of(d), (None, None))
        date = "%s %d" % (time.strftime("%b", lt), lt.tm_mday)
        if back == 0:
            axis, when = "Today", "Today"
        elif n <= 7:
            axis, when = time.strftime("%a", lt), "%s %s" % (time.strftime("%a", lt), date)
        else:
            axis, when = (date if back % 7 == 0 else None), "%s %s" % (time.strftime("%a", lt), date)
        out.append(Slot(d, day_start(d + 26 * 3600), j, None if g is None else max(0.0, g - (j or 0.0)),
                        axis, when, back == 0))
    return out


def fmt_energy(joules: Optional[float]) -> str:
    """'4.2 Wh', '420 Wh', '1.24 kWh', '18.6 kWh'."""
    if joules is None:
        return "—"
    wh = joules / 3600.0
    if wh < 10:
        return "%.1f Wh" % wh
    if wh < 1000:
        return "%d Wh" % round(wh)
    kwh = wh / 1000.0
    return "%.2f kWh" % kwh if kwh < 10 else "%.1f kWh" % kwh


def cost(joules: Optional[float], price: Optional[float]) -> Optional[float]:
    """What ``joules`` cost at ``price`` per kWh; None without a price."""
    if not price or price <= 0 or joules is None:
        return None
    return joules / J_PER_KWH * price


def fmt_money(amount: Optional[float], currency: str = "$", decimals: int = 2) -> str:
    """'$0.18', '€3.60', '12.40 kr', '< $0.01'."""
    if amount is None:
        return ""
    cur = (currency or "").strip()
    least = 10 ** -decimals
    small = 0 < amount < least
    num = "%.*f" % (decimals, least if small else amount)
    text = cur + num if (not cur or cur.endswith("$") or cur in _PREFIXED) else "%s %s" % (num, cur)
    return "< " + text if small else text


def step_decimals(step: float) -> int:
    """The fewest decimals that show multiples of ``step`` exactly (0.25 -> 2)."""
    for d in range(6):
        if abs(step * 10 ** d - round(step * 10 ** d)) < 1e-6:
            return d
    return 6


def fmt_money_fine(amount: Optional[float], currency: str = "$") -> str:
    """Like fmt_money, with a third decimal under 0.10 (an hour's cost is often a fraction of a cent)."""
    return fmt_money(amount, currency, 3 if amount is not None and 0 < amount < 0.1 else 2)


def fmt_cost(joules: Optional[float], cfg: dict) -> str:
    """The cost of ``joules`` at the configured price, or '' when no price is set."""
    return fmt_money(cost(joules, cfg.get("energy_price")), cfg.get("currency", "$"))


def fmt_energy_cost(joules: Optional[float], cfg: dict, sep: str = " · ") -> str:
    """'420 Wh · $0.06', or '420 Wh' without a price."""
    if joules is None:
        return "—"
    money = fmt_cost(joules, cfg)
    return fmt_energy(joules) + (sep + money if money else "")
