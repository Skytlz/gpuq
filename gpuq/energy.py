"""GPU energy and what it costs: units, money, and splitting a time span across days.

The figures cover the GPU board alone (its own energy counter, or its power reading),
not the rest of the computer. A cost is energy times the price set now
(``gpuq config energy_price=...``), so changing the price changes every cost shown.
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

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


def fmt_money(amount: Optional[float], currency: str = "$") -> str:
    """'$0.18', '€3.60', '12.40 kr', '< $0.01'."""
    if amount is None:
        return ""
    cur = (currency or "").strip()
    small = 0 < amount < 0.01
    num = "%.2f" % (0.01 if small else amount)
    text = cur + num if (not cur or cur.endswith("$") or cur in _PREFIXED) else "%s %s" % (num, cur)
    return "< " + text if small else text


def fmt_cost(joules: Optional[float], cfg: dict) -> str:
    """The cost of ``joules`` at the configured price, or '' when no price is set."""
    return fmt_money(cost(joules, cfg.get("energy_price")), cfg.get("currency", "$"))


def fmt_energy_cost(joules: Optional[float], cfg: dict, sep: str = " · ") -> str:
    """'420 Wh · $0.06', or '420 Wh' without a price."""
    if joules is None:
        return "—"
    money = fmt_cost(joules, cfg)
    return fmt_energy(joules) + (sep + money if money else "")
