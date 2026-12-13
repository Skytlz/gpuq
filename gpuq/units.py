"""Parsing and formatting of sizes (MiB), durations (s), utilization (%), cores and temperatures."""

from __future__ import annotations

import math
import re
from typing import Optional, Union

Number = Union[int, float]

_SIZE_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([kmgt]?)(?:i?b)?\s*$", re.IGNORECASE)
_SIZE_MULT = {"": 1.0, "k": 1.0 / 1024, "m": 1.0, "g": 1024.0, "t": 1024.0 * 1024}

_DUR_RE = re.compile(
    r"^(?:(?P<h>\d+(?:\.\d+)?)h)?(?:(?P<m>\d+(?:\.\d+)?)m)?(?:(?P<s>\d+(?:\.\d+)?)s?)?$"
)


def parse_size_mb(value: Union[str, Number]) -> int:
    """'3.5G' -> 3584, '800M' -> 800, '2048' -> 2048. Bare numbers are MiB."""
    if isinstance(value, (int, float)):
        return int(math.ceil(value))
    m = _SIZE_RE.match(str(value))
    if not m:
        raise ValueError("bad size %r (use e.g. 3.5G, 800M, 2048)" % (value,))
    return int(math.ceil(float(m.group(1)) * _SIZE_MULT[m.group(2).lower()]))


def parse_duration_s(value: Union[str, Number]) -> float:
    """'1h30m' -> 5400, '25m' -> 1500, '90s' / '90' -> 90."""
    if isinstance(value, (int, float)):
        return float(value)
    txt = str(value).strip().lower().replace(" ", "")
    m = _DUR_RE.match(txt)
    if not txt or not m or not any(m.groupdict().values()):
        raise ValueError("bad duration %r (use e.g. 90s, 25m, 1h30m)" % (value,))
    h, mi, s = (float(m.group(k) or 0) for k in ("h", "m", "s"))
    return h * 3600 + mi * 60 + s


def parse_util(value: Union[str, Number]) -> int:
    """'60', '60%' -> 60; '0.6' -> 60. Clamped to 0..100."""
    txt = str(value).strip().rstrip("%")
    try:
        v = float(txt)
    except ValueError:
        raise ValueError("bad utilization %r (use a percentage, e.g. 60)" % (value,))
    if "." in txt and 0 < v <= 1:
        v *= 100
    return int(max(0, min(100, math.ceil(v))))


def parse_cpus(value: Union[str, Number]) -> float:
    """Cores a job keeps busy: '4' -> 4.0, '1.5' -> 1.5 (logical CPUs; more than 0)."""
    try:
        v = float(str(value).strip())
    except ValueError:
        raise ValueError("bad core count %r (use e.g. 4 or 1.5)" % (value,))
    if not v > 0 or v != v or v == float("inf"):
        raise ValueError("bad core count %r (more than 0, e.g. 4 or 1.5)" % (value,))
    return round(v, 2)


def fmt_cpus(n: Optional[Number]) -> str:
    """Cores: 4 -> '4', 1.5 -> '1.5', 0.25 -> '0.25', 12.345 -> '12.3'."""
    if n is None:
        return "-"
    n = float(n)
    if n >= 10:
        return ("%.1f" % n).rstrip("0").rstrip(".")
    return ("%.2f" % n).rstrip("0").rstrip(".") or "0"


def fmt_mb(mb: Optional[Number]) -> str:
    if mb is None:
        return "-"
    mb = float(mb)
    if mb >= 1024:
        return "%.1fG" % (mb / 1024)
    return "%dM" % round(mb)


def fmt_dur(s: Optional[Number]) -> str:
    if s is None:
        return "-"
    s = int(round(max(0.0, float(s))))
    if s >= 3600:
        return "%dh%02dm" % (s // 3600, (s % 3600) // 60)
    if s >= 60:
        return "%dm%02ds" % (s // 60, s % 60)
    return "%ds" % s


def c_to_f(c: Number) -> int:
    return int(round(float(c) * 9 / 5 + 32))


def fmt_temp(c: Optional[Number], space: str = " ") -> str:
    """Celsius, then Fahrenheit: 40 -> '40 °C (104 °F)'; ``space=""`` gives '40°C (104°F)'."""
    if c is None:
        return "-"
    return "%d%s°C (%d%s°F)" % (round(c), space, c_to_f(c), space)


def flag_size(mb: int) -> str:
    """Render MiB as a compact CLI flag value ('3.5G' / '768M')."""
    if mb >= 1024 and mb % 128 == 0:
        return ("%.3f" % (mb / 1024)).rstrip("0").rstrip(".") + "G"
    return "%dM" % mb


def flag_dur(s: float) -> str:
    s = int(math.ceil(s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    out = ""
    if h:
        out += "%dh" % h
    if m:
        out += "%dm" % m
    if sec or not out:
        out += "%ds" % sec
    return out


def ceil_to(x: float, step: float) -> float:
    return math.ceil(x / step) * step
