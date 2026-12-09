"""Cairo chart widgets: time-series chart, training-curve chart (by step), bar chart,
segmented bar, meter, legend swatch.

Colors follow the dataviz method: two validated categorical slots (blue, orange;
checked with validate_palette.js against the libadwaita card surface in light
and dark mode), a neutral gray for non-data "reserved" space, status colors only
for status, and all text drawn in the widget's own text color, never a series
color. One y-axis per chart; two measures means two charts.
"""

from __future__ import annotations

import bisect
import math
import time
from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Adw, Gdk, GLib, Gtk, Pango, PangoCairo  # noqa: E402

from ..curves import downsample  # noqa: E402
from .timeseries import JobSpan, assign_lanes, fmt_count, fmt_tick, fmt_value, when_text  # noqa: E402

RGBA = Tuple[float, float, float, float]

PALETTE = {
    False: {  # light, card surface #ffffff
        "surface": "#ffffff",
        "series": ["#257de0", "#f47230"],
        "neutral": "#c2c2c2",
        "warning": "#fbb315",
        "critical": "#dc3c3d",
    },
    True: {  # dark, card surface = 8% white over #222226
        "surface": "#343437",
        "series": ["#338ced", "#e76624"],
        "neutral": "#6b6b70",
        "warning": "#fbb315",
        "critical": "#dc3c3d",
    },
}


def hex_rgba(h: str, a: float = 1.0) -> RGBA:
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, a)


def is_dark() -> bool:
    return Adw.StyleManager.get_default().get_dark()


def color(role: str, index: int = 0, alpha: float = 1.0) -> RGBA:
    value = PALETTE[is_dark()][role]
    if isinstance(value, list):
        value = value[index]
    return hex_rgba(value, alpha)


def _rounded_rect(cr, x, y, w, h, r) -> None:
    r = max(0.0, min(r, w / 2, h / 2))
    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    cr.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    cr.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    cr.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    cr.close_path()


def nice_step(span: float, target_ticks: int = 3) -> float:
    raw = max(span, 1e-9) / target_ticks
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def fit_step(span: float) -> Tuple[float, bool]:
    """Tick step for a fixed range: one that divides it into 2-5 parts if any
    (12 GB -> 4 GB), else a nice step. Returns (step, divides)."""
    best = None
    e = math.floor(math.log10(max(span, 1e-9)))
    for mag in (10 ** (e - 1), 10 ** e):
        for m in (1, 2, 2.5, 3, 4, 5, 6, 8):
            step = m * mag
            n = span / step
            if abs(n - round(n)) < 1e-6 and 2 <= round(n) <= 5:
                score = (abs(round(n) - 3.5), round(n))
                if best is None or score < best[0]:
                    best = (score, step)
    return (best[1], True) if best else (nice_step(span), False)


TIME_STEPS = (5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400)


def time_step(span: float, max_ticks: int = 5) -> float:
    for st in TIME_STEPS:
        if span / st <= max_ticks:
            return st
    return TIME_STEPS[-1]


class _Chart(Gtk.DrawingArea):
    """Base: redraws on light/dark switches; text ink from the widget's CSS color."""

    def __init__(self, accessible_label: str):
        super().__init__()
        self.add_css_class("chart")
        self.set_draw_func(self._draw)
        self._style_handler = Adw.StyleManager.get_default().connect("notify::dark", lambda *_: self.queue_draw())
        self.connect("realize", self._on_realize)
        self.connect("unrealize", self._on_unrealize)
        self.update_property([Gtk.AccessibleProperty.LABEL], [accessible_label])

    def _on_realize(self, *_):
        # Realized again after an unrealize (e.g. a collapsed expander's chart, shown again).
        if not self._style_handler:
            self._style_handler = Adw.StyleManager.get_default().connect("notify::dark", lambda *_: self.queue_draw())

    def _on_unrealize(self, *_):
        if self._style_handler:
            Adw.StyleManager.get_default().disconnect(self._style_handler)
            self._style_handler = None

    def ink(self, alpha: float = 1.0) -> RGBA:
        c: Gdk.RGBA = self.get_color()
        return (c.red, c.green, c.blue, c.alpha * alpha)

    def layout(self, s: str, scale: float = 0.82, tabular: bool = True) -> Pango.Layout:
        """Text in the widget's own font, scaled relative to it (caption size by default)."""
        layout = self.create_pango_layout(s)
        attrs = Pango.AttrList()
        attrs.insert(Pango.attr_scale_new(scale))
        if tabular:
            attrs.insert(Pango.attr_font_features_new("tnum=1"))
        layout.set_attributes(attrs)
        return layout

    def text(self, cr, s: str, x: float, y: float, align: str = "left", alpha: float = 0.62,
             scale: float = 0.82, tabular: bool = True) -> Tuple[float, float]:
        layout = self.layout(s, scale, tabular)
        w, h = layout.get_pixel_size()
        if align == "right":
            x -= w
        elif align == "center":
            x -= w / 2
        cr.set_source_rgba(*self.ink(alpha))
        cr.move_to(x, y)
        PangoCairo.show_layout(cr, layout)
        return w, h

    def _draw(self, area, cr, width, height):  # pragma: no cover - overridden
        raise NotImplementedError


class Series:
    """A chart's series: ``(x, value)`` points (None: no value there). A ``faint`` series
    is context behind the others (a training curve's raw values behind the smoothed
    ones): a thin line in its slot's color at low alpha, with no area wash and no marker."""

    def __init__(self, name: str, slot: int, points: Optional[Sequence[Tuple[float, Optional[float]]]] = None,
                 fmt: Optional[Callable[[float], str]] = None, faint: bool = False):
        self.name, self.slot = name, slot
        self.points: List[Tuple[float, Optional[float]]] = list(points or [])
        self.fmt = fmt
        self.faint = faint


class TimeChart(_Chart):
    """Line/area chart over time with one y-axis, hairline grid, an optional
    threshold line, and a crosshair (pointer or arrow keys) whose readout - every
    series at that moment - is reported through ``on_cursor``.

    ``stacked`` draws the series as stacked areas (they must share timestamps).
    The time range is either a live window ending now, or an explicit range.

    With ``set_jobs``, a strip above the plot shows when each job ran, one bar per job
    (overlapping jobs in separate lanes), with hairlines where each started and stopped.
    Jobs are drawn in the text color: there are more of them than any palette has hues,
    and the series colors are taken. A job's name comes with the tooltip of its bar, and
    the crosshair readout lists the jobs running at that moment.
    """

    PAD_T, PAD_R, AXIS_H = 8, 10, 18
    LANE, BAR, MAX_LANES = 8, 4, 4  # job strip: lane pitch, bar thickness (px), most lanes
    FAINT_ALPHA, FAINT_WIDTH = 0.3, 1.0  # a faint series' line

    def __init__(self, accessible_label: str, fmt_tick: Callable[[float], str], *, stacked: bool = False,
                 y_range: Optional[Tuple[float, float]] = None, min_span: float = 1.0, height: int = 150,
                 gap_s: float = 10.0, axis_mode: str = "ago", zero_based: bool = True):
        super().__init__(accessible_label)
        self.fmt_tick, self.stacked, self.y_range = fmt_tick, stacked, y_range
        self.zero_based = zero_based
        self.min_span, self.gap_s, self.axis_mode = min_span, gap_s, axis_mode
        self.area = True  # a ~10% wash under each line
        self.empty_text = "collecting…"
        self.series: List[Series] = []
        self.window_s = 300.0
        self.t_range: Optional[Tuple[float, float]] = None
        self.threshold: Optional[Tuple[float, str]] = None
        self.cursor: Optional[int] = None
        self.on_cursor: Optional[Callable[[Optional[str]], None]] = None
        self._plot = (0.0, 0.0, 1.0, 1.0)
        self.base_height = height
        self.jobs: List[JobSpan] = []
        self.lanes: List[int] = []
        self.n_lanes = 0
        self.hover_job: Optional[int] = None  # index into self.jobs
        self.set_has_tooltip(True)
        self.connect("query-tooltip", self._on_tooltip)
        self.set_content_height(height)
        self.set_hexpand(True)
        self.set_focusable(True)
        motion = Gtk.EventControllerMotion()
        motion.connect("motion", self._on_motion)
        motion.connect("leave", lambda *_: (self._set_hover(None), self._set_cursor(None)))
        self.add_controller(motion)
        keys = Gtk.EventControllerKey()
        keys.connect("key-pressed", self._on_key)
        self.add_controller(keys)
        focus = Gtk.EventControllerFocus()
        focus.connect("enter", lambda *_: self._set_cursor(self._n() - 1 if self._n() else None))
        focus.connect("leave", lambda *_: self._set_cursor(None))
        self.add_controller(focus)

    # ---------------------------------------------------------------- data
    def set_data(self, series: List[Series], t_range: Optional[Tuple[float, float]] = None) -> None:
        self.series, self.t_range = series, t_range
        if self.cursor is not None and self.cursor >= self._n():
            self.cursor = None
        if self.jobs or self.n_lanes:
            self._layout_jobs()  # a live window moves: jobs leave it
        self.queue_draw()
        self._report()

    def set_window(self, seconds: float) -> None:
        self.window_s = seconds
        self._layout_jobs()
        self.queue_draw()

    def set_jobs(self, jobs: List[JobSpan]) -> None:
        """Jobs to mark on the chart (empty: no job strip)."""
        if jobs == self.jobs:
            return
        self.jobs = list(jobs)
        self.hover_job = None
        self._layout_jobs()
        self.queue_draw()
        self._report()

    def _layout_jobs(self) -> None:
        """Pack the visible jobs into lanes; the strip grows the chart by its height."""
        t0, t1 = self._times()
        now = time.time()
        gap = (t1 - t0) / 200  # about 3 px at the usual widths: bars in a lane never touch
        self.lanes = assign_lanes([(j.start, j.until(now)) for j in self.jobs], gap, self.MAX_LANES)
        shown = [ln for j, ln in zip(self.jobs, self.lanes) if j.start < t1 and j.until(now) > t0]
        n = (max(shown) + 1) if shown else 0
        if n != self.n_lanes:
            self.n_lanes = n
            self.set_content_height(self.base_height + self._strip_h())

    def _strip_h(self) -> int:
        return self.n_lanes * self.LANE + 4 if self.n_lanes else 0

    def jobs_at(self, ts: float) -> List[JobSpan]:
        now = time.time()
        return [j for j in self.jobs if j.start <= ts <= j.until(now)]

    def _n(self) -> int:
        return len(self.series[0].points) if self.series else 0

    def _times(self) -> Tuple[float, float]:
        if self.t_range:
            return self.t_range
        now = time.time()
        return (now - self.window_s, now)

    def _visible(self, i: int) -> bool:
        t0, _ = self._times()
        return self.series[0].points[i][0] >= t0 - 1

    def _stacked_values(self) -> List[List[Optional[float]]]:
        """Per series, the top of its band (cumulative when stacked)."""
        out, acc = [], [0.0] * self._n()
        for s in self.series:
            col = []
            for i, (_, v) in enumerate(s.points[: self._n()]):
                if v is None:
                    col.append(None)
                    continue
                if self.stacked:
                    acc[i] += v
                    col.append(acc[i])
                else:
                    col.append(v)
            out.append(col)
        return out

    def _y_bounds(self, tops) -> Tuple[float, float, float]:
        if self.y_range:  # fixed: keep it exactly; ticks need not reach the top
            lo, hi = self.y_range
            return lo, hi, fit_step(hi - lo)[0]
        else:
            vals = [v for col in tops for i, v in enumerate(col) if v is not None and self._visible(i)]
            if self.threshold:
                vals.append(self.threshold[0])
            if not vals:
                vals = [0.0, self.min_span]
            lo = 0.0 if (self.stacked or self.zero_based) and min(vals) >= 0 else min(vals)
            hi = max(vals)
            if hi - lo < self.min_span:
                mid = (hi + lo) / 2
                lo, hi = mid - self.min_span / 2, mid + self.min_span / 2
        step = nice_step(hi - lo)
        lo = math.floor(lo / step) * step
        hi = math.ceil(hi / step) * step
        if hi <= lo:
            hi = lo + step
        return lo, hi, step

    def _x(self, ts: float) -> float:
        px, _py, pw, _ph = self._plot
        t0, t1 = self._times()
        return px + pw * (ts - t0) / max(1e-9, t1 - t0)

    # --------------------------------------------------------- interaction
    def _job_hit(self, x: float, y: float) -> Optional[int]:
        """The job whose bar is under (x, y): its lane's whole row, 4 px either side."""
        if not self.n_lanes:
            return None
        px, py, pw, _ph = self._plot
        top = py - self._strip_h()
        if not (top <= y < py) or not (px - 4 <= x <= px + pw + 4):
            return None
        lane = int((y - top - 2) // self.LANE)
        now = time.time()
        best = None
        for i, (j, ln) in enumerate(zip(self.jobs, self.lanes)):
            if ln == lane and self._x(j.start) - 4 <= x <= self._x(j.until(now)) + 4:
                best = i  # later jobs are drawn on top: the last hit wins
        return best

    def _set_hover(self, idx: Optional[int]) -> None:
        if idx != self.hover_job:
            self.hover_job = idx
            self.queue_draw()

    def _on_tooltip(self, _w, x, y, _kbd, tooltip) -> bool:
        idx = self._job_hit(x, y)
        if idx is None:
            return False
        j = self.jobs[idx]
        now = time.time()
        if j.end is None:
            when = "started %s · running for %s" % (when_text(j.start, now), _fmt_dur(now - j.start))
        else:
            when = "%s – %s · %s · %s" % (time.strftime("%H:%M", time.localtime(j.start)),
                                          time.strftime("%H:%M", time.localtime(j.end)), _fmt_dur(j.end - j.start),
                                          j.state)
        tooltip.set_text("%s (job %d)\n%s" % (j.name, j.id, when))
        return True

    def _on_motion(self, _ctrl, x, y):
        self._set_hover(self._job_hit(x, y))
        if not self._n():
            return
        pts = self.series[0].points
        best = min(range(len(pts)), key=lambda i: abs(self._x(pts[i][0]) - x))
        self._set_cursor(best if self._visible(best) else None)

    def _on_key(self, _ctrl, keyval, _code, _state):
        n = self._n()
        if not n:
            return False
        cur = self.cursor if self.cursor is not None else n - 1
        moves = {Gdk.KEY_Left: cur - 1, Gdk.KEY_Right: cur + 1, Gdk.KEY_Home: 0, Gdk.KEY_End: n - 1}
        if keyval not in moves:
            return False
        nxt = max(0, min(n - 1, moves[keyval]))
        while nxt < n - 1 and not self._visible(nxt):
            nxt += 1
        self._set_cursor(nxt)
        return True

    def _set_cursor(self, idx: Optional[int]) -> None:
        if idx == self.cursor:
            return  # the pointer moved within one sample: nothing to redraw
        self.cursor = idx
        self.queue_draw()
        self._report()

    def describe(self, idx: int) -> str:
        ts = self.series[0].points[idx][0]
        parts = []
        for s in self.series:
            v = s.points[idx][1] if idx < len(s.points) else None
            if v is not None:
                val = (s.fmt or self.fmt_tick)(v)
                parts.append(val if len(self.series) == 1 else "%s %s" % (val, s.name.lower()))
        if self.axis_mode == "elapsed" and self.t_range:
            when = "at %s" % _fmt_elapsed(ts - self.t_range[0])
        else:
            when = when_text(ts)
        text = "%s · %s" % (" · ".join(parts) or "no data", when)
        running = [j.name for j in self.jobs_at(ts)]
        if running:
            text += " · running " + ", ".join(running[:2]) + (" +%d" % (len(running) - 2) if len(running) > 2 else "")
        return text

    def _report(self) -> None:
        if self.on_cursor is not None:
            self.on_cursor(self.describe(self.cursor) if self.cursor is not None and self._n() else None)

    # ------------------------------------------------------------- drawing
    def _tick_label(self, value: float, step: float, lo: float, hi: float) -> str:
        """The label of y tick ``value`` (ticks ``step`` apart, from ``lo`` to ``hi``)."""
        return self.fmt_tick(value)

    def _x_labels(self, plot_width: float) -> List[Tuple[float, str]]:
        """The x axis labels, ``(x, text)``, most important first: one that would
        collide with an earlier one is left out."""
        t0, t1 = self._times()
        span = max(1.0, t1 - t0)
        st = time_step(span)
        if self.axis_mode == "elapsed":
            return [(t0 + k * st, _fmt_span(k * st) if k else "start") for k in range(int(span // st) + 1)]
        return [(t1, "now")] + [(t1 - k * st, "\u2212" + _fmt_span(k * st)) for k in range(1, int(span // st) + 1)]

    def _draw(self, _area, cr, width, height):
        tops = self._stacked_values()
        lo, hi, step = self._y_bounds(tops)
        ticks = []
        v = lo
        while v <= hi + step * 0.001:
            ticks.append(v)
            v += step
        gutter = max(self.layout(self._tick_label(t, step, lo, hi)).get_pixel_size()[0] for t in ticks) + 8
        px, py = gutter, self.PAD_T + self._strip_h()
        pw, ph = max(10, width - gutter - self.PAD_R), max(10, height - py - self.AXIS_H)
        self._plot = (px, py, pw, ph)

        def y_of(val: float) -> float:
            return py + ph * (1 - (val - lo) / (hi - lo))

        # grid + y ticks (recessive hairlines; baseline one step stronger)
        cr.set_line_width(1)
        for t in ticks:
            yy = round(y_of(t)) + 0.5
            cr.set_source_rgba(*self.ink(0.22 if t == lo else 0.08))
            cr.move_to(px, yy)
            cr.line_to(px + pw, yy)
            cr.stroke()
            self.text(cr, self._tick_label(t, step, lo, hi), px - 6, yy - 8, align="right")

        # x axis labels
        taken: List[Tuple[float, float]] = []
        for ts, lab in self._x_labels(pw):
            w = self.layout(lab).get_pixel_size()[0]
            x = self._x(ts) - w / 2
            x = min(max(x, px), px + pw - w)  # keep edge labels inside the plot
            if any(x < b + 12 and x + w > a - 12 for a, b in taken):
                continue
            taken.append((x, x + w))
            self.text(cr, lab, x, py + ph + 3)

        # threshold (reference line, labeled)
        if self.threshold and lo <= self.threshold[0] <= hi:
            yy = round(y_of(self.threshold[0])) + 0.5
            cr.set_source_rgba(*self.ink(0.45))
            cr.move_to(px, yy)
            cr.line_to(px + pw, yy)
            cr.stroke()
            th = self.layout(self.threshold[1]).get_pixel_size()[1]
            ty = yy - th - 1 if yy - th - 1 >= py - 4 else yy + 2
            self.text(cr, self.threshold[1], px + pw - 2, ty, align="right", alpha=0.75)

        self._draw_jobs(cr)

        n = self._n()
        if not n:
            self.text(cr, self.empty_text, px + pw / 2, py + ph / 2 - 8, align="center")
            return

        cr.save()
        cr.rectangle(px, py - 2, pw, ph + 4)
        cr.clip()
        pts0 = self.series[0].points
        for si in reversed(range(len(self.series))) if self.stacked else range(len(self.series)):
            s, col = self.series[si], tops[si]
            below = tops[si - 1] if (self.stacked and si > 0) else None
            rgba = color("series", s.slot)
            for seg in _segments(pts0, col, self.gap_s):
                if self.area and not s.faint:
                    # area wash (~10%)
                    cr.new_path()
                    for k, i in enumerate(seg):
                        (cr.move_to if k == 0 else cr.line_to)(self._x(pts0[i][0]), y_of(col[i]))
                    for i in reversed(seg):
                        base = below[i] if below is not None and below[i] is not None else lo
                        cr.line_to(self._x(pts0[i][0]), y_of(base))
                    cr.close_path()
                    cr.set_source_rgba(rgba[0], rgba[1], rgba[2], 0.12)
                    cr.fill()
                # 2px line (a faint series: thin and see-through)
                cr.new_path()
                for k, i in enumerate(seg):
                    (cr.move_to if k == 0 else cr.line_to)(self._x(pts0[i][0]), y_of(col[i]))
                cr.set_line_width(self.FAINT_WIDTH if s.faint else 2)
                cr.set_line_join(1)
                cr.set_line_cap(1)
                cr.set_source_rgba(*(rgba[:3] + (self.FAINT_ALPHA,) if s.faint else rgba))
                cr.stroke()
        cr.restore()

        idx = self.cursor
        if idx is not None:
            x = round(self._x(pts0[idx][0])) + 0.5
            cr.set_line_width(1)
            cr.set_source_rgba(*self.ink(0.35))
            cr.move_to(x, py)
            cr.line_to(x, py + ph)
            cr.stroke()
        else:
            idx = n - 1
        for si, s in enumerate(self.series):
            val = tops[si][idx] if idx < len(tops[si]) else None
            if val is None or s.faint:
                continue
            x, yy = self._x(pts0[idx][0]), y_of(val)
            cr.set_source_rgba(*color("surface"))
            cr.arc(x, yy, 6, 0, 2 * math.pi)  # 2px surface ring
            cr.fill()
            cr.set_source_rgba(*color("series", s.slot))
            cr.arc(x, yy, 4, 0, 2 * math.pi)  # 8px marker
            cr.fill()


    def _draw_jobs(self, cr) -> None:
        """The job strip above the plot, and hairlines where each job started and stopped
        (the hovered job's run shaded)."""
        if not self.n_lanes:
            return
        px, py, pw, ph = self._plot
        t0, t1 = self._times()
        now = time.time()
        top = py - self._strip_h() + 2
        cr.save()
        cr.rectangle(px, top - 2, pw, py + ph - top + 2)
        cr.clip()
        cr.set_line_width(1)
        order = [i for i in range(len(self.jobs)) if i != self.hover_job] + \
            ([self.hover_job] if self.hover_job is not None else [])
        for i in order:
            j, lane = self.jobs[i], self.lanes[i]
            end = j.until(now)
            if end < t0 or j.start > t1:
                continue
            hot = i == self.hover_job
            x0, x1 = self._x(j.start), self._x(end)
            if hot:
                cr.set_source_rgba(*self.ink(0.06))
                cr.rectangle(x0, py, max(1.0, x1 - x0), ph)
                cr.fill()
            cr.set_source_rgba(*self.ink(0.55 if hot else 0.11))
            for ts in (j.start, j.end):
                if ts is not None and t0 <= ts <= t1:
                    xx = round(self._x(ts)) + 0.5
                    cr.move_to(xx, py)
                    cr.line_to(xx, py + ph)
                    cr.stroke()
            y = top + lane * self.LANE
            _rounded_rect(cr, x0, y, max(self.BAR, x1 - x0), self.BAR, self.BAR / 2)
            cr.set_source_rgba(*self.ink(0.9 if hot else 0.5))
            cr.fill()
        cr.restore()


class StepChart(TimeChart):
    """A training curve, drawn the way TensorBoard draws one: x is the training step (not
    time), y fits the values, the raw values are a faint line and their smoothed values
    the 2px line on top (``set_curve``). No time gaps: a line breaks only where a value is
    missing (nan). The crosshair readout gives the step, the smoothed value and the raw
    one. Each line is downsampled to about the chart's width in pixels (at most
    ``MAX_POINTS``), after smoothing; the crosshair stays put when the data changes."""

    MAX_POINTS = 1000
    # The width it asks for (it needs none): a grid of these cards, which flows by the cards'
    # natural width, puts two on a line in the wide dialog and one when narrower.
    NATURAL_WIDTH = 340
    X_LABEL_PITCH = 70  # about one step label every this many pixels

    def __init__(self, accessible_label: str, height: int = 150):
        super().__init__(accessible_label, fmt_value, gap_s=math.inf, axis_mode="step", zero_based=False,
                         height=height)
        self.area = False  # a wash down to an axis that doesn't start at 0 would mean nothing
        self.empty_text = "no values"
        self._curve: Tuple[Sequence[float], Sequence[float], Optional[Sequence[float]]] = ((), (), None)
        self._idx: List[int] = []  # the index in _curve of each point drawn
        self._size = 0.0  # the largest value drawn (in absolute value)
        self._sampled = 0  # points drawn per line, from the width
        self._pointer_x: Optional[float] = None
        self._resize_idle = 0
        motion = Gtk.EventControllerMotion()
        motion.connect("leave", lambda *_: setattr(self, "_pointer_x", None))
        self.add_controller(motion)
        self.connect("resize", self._on_resize)

    def do_measure(self, orientation, for_size):
        if orientation == Gtk.Orientation.HORIZONTAL:
            return 0, self.NATURAL_WIDTH, -1, -1
        h = self.get_content_height()
        return h, h, -1, -1

    # ---------------------------------------------------------------- data
    def set_curve(self, steps: Sequence[float], raw: Sequence[float], smoothed: Optional[Sequence[float]] = None) -> None:
        """Show a curve: ``steps`` ascending, the ``raw`` value at each and the ``smoothed``
        ones (None: the raw values are the line). The crosshair stays under the pointer,
        else at the same step."""
        keep = self.series[0].points[self.cursor][0] if self.cursor is not None and self._n() else None
        self._curve = (steps, raw, smoothed)
        self._resample(keep)

    def _target(self) -> int:
        return max(2, min(self.MAX_POINTS, self.get_width() or self.NATURAL_WIDTH))

    def _on_resize(self, *_):
        if self._curve[0] and self._target() != self._sampled and not self._resize_idle:
            self._resize_idle = GLib.idle_add(self._resample_now)  # (not in the middle of a size allocation)

    def _resample_now(self) -> bool:
        self._resize_idle = 0
        if self._target() != self._sampled:
            self._resample(self.series[0].points[self.cursor][0] if self.cursor is not None and self._n() else None)
        return False

    def _resample(self, keep_step: Optional[float]) -> None:
        steps, raw, smoothed = self._curve
        self._sampled = self._target()
        self._idx = downsample(range(len(steps)), self._sampled)
        xs = [steps[i] for i in self._idx]
        series = []
        if smoothed is not None:
            series.append(Series("raw", 0, [(x, _finite(raw[i])) for x, i in zip(xs, self._idx)], faint=True))
        line = smoothed if smoothed is not None else raw
        series.append(Series("smoothed", 0, [(x, _finite(line[i])) for x, i in zip(xs, self._idx)]))
        self._size = max((abs(v) for s in series for _x, v in s.points if v is not None), default=0.0)
        cursor = None
        if xs and self.cursor is not None:
            if self._pointer_x is not None:  # under the pointer: the step at its x on the new scale
                px, _py, pw, _ph = self._plot
                x0, x1 = _x_span(xs[0], xs[-1])
                keep_step = x0 + (self._pointer_x - px) / max(1e-9, pw) * (x1 - x0)
            if keep_step is not None:
                cursor = _nearest(xs, keep_step)
        self.cursor = cursor
        self.set_data(series)

    def _times(self) -> Tuple[float, float]:
        if self.t_range:
            return self.t_range
        pts = self.series[0].points if self.series else ()
        return _x_span(pts[0][0], pts[-1][0]) if pts else (0.0, 1.0)

    def _y_bounds(self, tops) -> Tuple[float, float, float]:
        vals = [v for col in tops for v in col if v is not None]
        lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
        if hi - lo <= 1e-9 * max(abs(lo), abs(hi)):  # one value: a band around it (0 to 1 for 0)
            pad = abs(lo) * 0.1
            lo, hi = (lo - pad, hi + pad) if pad else (0.0, 1.0)
        step = nice_step(hi - lo)
        lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step
        if hi <= lo:
            hi = lo + step
        return lo, hi, step

    # --------------------------------------------------------- interaction
    def _on_motion(self, ctrl, x, y):
        self._pointer_x = x
        super()._on_motion(ctrl, x, y)

    def last_text(self) -> str:
        """The readout of the last point (the card's caption while nothing is hovered)."""
        return self.describe(self._n() - 1) if self._n() else ""

    def describe(self, idx: int) -> str:
        steps, raw, smoothed = self._curve
        i = self._idx[idx]

        def fmt(v: float) -> str:  # what the eye sees as 0 is 0 (a smoothed 0/1 flag decays to 4e-143)
            return fmt_value(0.0 if abs(v) < self._size * 1e-9 else v)

        line = smoothed[i] if smoothed is not None else raw[i]
        text = "step %s · %s" % (fmt_count(steps[i]), fmt(line))
        if smoothed is not None and fmt(raw[i]) != fmt(line):
            text += " (raw %s)" % fmt(raw[i])
        return text

    # ------------------------------------------------------------- drawing
    def _tick_label(self, value: float, step: float, lo: float, hi: float) -> str:
        return fmt_tick(value, step, max(abs(lo), abs(hi)))

    def _x_labels(self, plot_width: float) -> List[Tuple[float, str]]:
        pts = self.series[0].points if self.series else ()
        if not pts:
            return []
        first, last = pts[0][0], pts[-1][0]
        if first == last:
            return [(first, fmt_tick(first, 1, abs(first)))]
        st = max(1.0, nice_step(last - first, max(2, int(plot_width // self.X_LABEL_PITCH))))
        ks = range(math.ceil(first / st), math.floor(last / st) + 1)
        top = max(abs(ks[0] * st), abs(ks[-1] * st)) if ks else 0.0
        return [(k * st, fmt_tick(k * st, st, top)) for k in ks]


def _finite(v: float) -> Optional[float]:
    return v if math.isfinite(v) else None


def _x_span(first: float, last: float) -> Tuple[float, float]:
    """The x range of points from ``first`` to ``last``; one step alone sits in the middle."""
    return (first, last) if last > first else (first - 1, first + 1)


def _nearest(xs: Sequence[float], x: float) -> int:
    """The index of the value of ascending ``xs`` nearest to ``x``."""
    i = bisect.bisect_left(xs, x)
    if i == len(xs) or (i > 0 and x - xs[i - 1] <= xs[i] - x):
        i -= 1
    return max(0, i)


class Bar(NamedTuple):
    values: Sequence[Optional[float]]  # one per series slot, stacked from the baseline; all None: no data
    axis: Optional[str]                # label under the axis, if any
    text: str                          # the readout while it is hovered or selected
    tip: str                           # its tooltip


class BarChart(_Chart):
    """Stacked columns, one per hour or day, with one y-axis from zero.

    Thin bars with a 2px surface gap between neighbours and between stacked segments;
    the top of each stack is rounded (4px) and its base sits square on the baseline. The
    bar under the pointer (or chosen with the arrow keys) is shaded, described through
    ``on_cursor`` and in its tooltip.
    """

    PAD_T, PAD_R, AXIS_H = 8, 10, 18
    MAX_BAR, RADIUS, GAP = 28, 4, 2

    def __init__(self, accessible_label: str, fmt_tick: Callable[[float, float], str], height: int = 170):
        super().__init__(accessible_label)
        self.fmt_tick = fmt_tick  # (value, tick step) -> label
        self.bars: List[Bar] = []
        self.cursor: Optional[int] = None
        self.on_cursor: Optional[Callable[[Optional[str]], None]] = None
        self.empty_text = "nothing recorded yet"
        self._plot = (0.0, 0.0, 1.0, 1.0)
        self.set_content_height(height)
        self.set_hexpand(True)
        self.set_focusable(True)
        self.set_has_tooltip(True)
        self.connect("query-tooltip", self._on_tooltip)
        motion = Gtk.EventControllerMotion()
        motion.connect("motion", lambda _c, x, _y: self._set_cursor(self._slot_at(x)))
        motion.connect("leave", lambda *_: self._set_cursor(None))
        self.add_controller(motion)
        keys = Gtk.EventControllerKey()
        keys.connect("key-pressed", self._on_key)
        self.add_controller(keys)
        focus = Gtk.EventControllerFocus()
        focus.connect("enter", lambda *_: self._set_cursor(len(self.bars) - 1 if self.bars else None))
        focus.connect("leave", lambda *_: self._set_cursor(None))
        self.add_controller(focus)

    def set_bars(self, bars: List[Bar]) -> None:
        self.bars = list(bars)
        if self.cursor is not None and self.cursor >= len(self.bars):
            self.cursor = None
        self.queue_draw()
        self._report()

    # --------------------------------------------------------- interaction
    def _slot_at(self, x: float) -> Optional[int]:
        px, _py, pw, _ph = self._plot
        if not self.bars or not (px <= x < px + pw):
            return None
        return min(len(self.bars) - 1, int((x - px) / (pw / len(self.bars))))

    def _on_tooltip(self, _w, x, _y, _kbd, tooltip) -> bool:
        i = self._slot_at(x)
        if i is None:
            return False
        tooltip.set_text(self.bars[i].tip)
        return True

    def _on_key(self, _ctrl, keyval, _code, _state):
        n = len(self.bars)
        if not n:
            return False
        cur = self.cursor if self.cursor is not None else n - 1
        moves = {Gdk.KEY_Left: cur - 1, Gdk.KEY_Right: cur + 1, Gdk.KEY_Home: 0, Gdk.KEY_End: n - 1}
        if keyval not in moves:
            return False
        self._set_cursor(max(0, min(n - 1, moves[keyval])))
        return True

    def _set_cursor(self, idx: Optional[int]) -> None:
        if idx != self.cursor:
            self.cursor = idx
            self.queue_draw()
            self._report()

    def _report(self) -> None:
        if self.on_cursor is not None:
            self.on_cursor(self.bars[self.cursor].text if self.cursor is not None and self.bars else None)

    # ------------------------------------------------------------- drawing
    def _draw(self, _area, cr, width, height):
        tops = [sum(v for v in b.values if v) if any(v is not None for v in b.values) else None for b in self.bars]
        hi = max([t for t in tops if t is not None] + [0.0])
        step = nice_step(hi if hi > 0 else 1.0)
        hi = max(step, math.ceil(hi / step - 1e-9) * step)
        ticks = [k * step for k in range(int(round(hi / step)) + 1)]
        gutter = max(self.layout(self.fmt_tick(t, step)).get_pixel_size()[0] for t in ticks) + 8
        px, py = gutter, self.PAD_T
        pw, ph = max(10, width - gutter - self.PAD_R), max(10, height - py - self.AXIS_H)
        self._plot = (px, py, pw, ph)

        def y_of(v: float) -> float:
            return py + ph * (1 - v / hi)

        n = len(self.bars)
        slot = pw / max(1, n)
        if self.cursor is not None and n:  # hover band behind the chosen slot
            cr.set_source_rgba(*self.ink(0.06))
            cr.rectangle(px + self.cursor * slot, py, slot, ph)
            cr.fill()

        cr.set_line_width(1)
        for t in ticks:
            yy = round(y_of(t)) + 0.5
            cr.set_source_rgba(*self.ink(0.22 if t == 0 else 0.08))
            cr.move_to(px, yy)
            cr.line_to(px + pw, yy)
            cr.stroke()
            self.text(cr, self.fmt_tick(t, step), px - 6, yy - 8, align="right")

        taken: List[Tuple[float, float]] = []
        for i, b in enumerate(self.bars):
            if not b.axis:
                continue
            w = self.layout(b.axis).get_pixel_size()[0]
            x = min(max(px + (i + 0.5) * slot - w / 2, px), px + pw - w)
            if any(x < r + 10 and x + w > l - 10 for l, r in taken):
                continue
            taken.append((x, x + w))
            self.text(cr, b.axis, x, py + ph + 3)

        if all(t is None for t in tops):
            self.text(cr, self.empty_text, px + pw / 2, py + ph / 2 - 8, align="center")
            return

        bw = min(self.MAX_BAR, max(1.0, slot - max(self.GAP, slot * 0.3)))
        base = round(y_of(0))
        for i, b in enumerate(self.bars):
            if tops[i] is None or tops[i] <= 0:
                continue
            x = px + (i + 0.5) * slot - bw / 2
            last = max(k for k, v in enumerate(b.values) if v)
            acc, bottom = 0.0, float(base)
            for k, v in enumerate(b.values):
                if not v:
                    continue
                acc += v
                top = min(bottom - 1, y_of(acc))  # at least 1px, so a sliver still shows
                cr.set_source_rgba(*color("series", k))
                if k == last:
                    r = min(self.RADIUS, bw / 2, bottom - top)
                    cr.new_path()
                    cr.move_to(x, bottom)
                    cr.line_to(x, top + r)
                    cr.arc(x + r, top + r, r, math.pi, 3 * math.pi / 2)
                    cr.arc(x + bw - r, top + r, r, 3 * math.pi / 2, 2 * math.pi)
                    cr.line_to(x + bw, bottom)
                    cr.close_path()
                else:
                    cr.rectangle(x, top, bw, bottom - top)
                cr.fill()
                bottom = top - self.GAP  # the surface shows between stacked segments


def _fmt_dur(s: float) -> str:
    s = int(max(0, s))
    if s >= 3600:
        return "%d h %02d min" % (s // 3600, (s % 3600) // 60)
    return "%d min" % (s // 60) if s >= 60 else "%d s" % s


def _segments(points, col, gap_s):
    """Split indices into runs without missing values or long time gaps."""
    seg: List[int] = []
    for i, (ts, _) in enumerate(points):
        if i >= len(col) or col[i] is None:
            if seg:
                yield seg
            seg = []
            continue
        if seg and ts - points[seg[-1]][0] > gap_s:
            yield seg
            seg = []
        seg.append(i)
    if seg:
        yield seg


def _fmt_span(s: float) -> str:
    if s >= 3600 and s % 3600 == 0:
        return "%d h" % (s // 3600)
    return "%d min" % round(s / 60) if s >= 60 and s % 60 == 0 else "%d s" % round(s)


def _fmt_elapsed(s: float) -> str:
    s = int(max(0, s))
    return "%d:%02d:%02d" % (s // 3600, (s % 3600) // 60, s % 60) if s >= 3600 else "%d:%02d" % (s // 60, s % 60)


class SegmentedBar(_Chart):
    """One whole split into parts: thin 8px bar, fully rounded ends, 2px surface
    gaps, no text on the bar (the legend beside it carries names and figures)."""

    HEIGHT = 8

    def __init__(self, accessible_label: str):
        super().__init__(accessible_label)
        self.parts: List[Tuple[float, RGBA, str]] = []  # (value, rgba, tooltip)
        self.total = 0.0
        self.set_content_height(24)  # 8px bar inside a 24px hit area
        self.set_hexpand(True)
        self.set_has_tooltip(True)
        self.connect("query-tooltip", self._on_tooltip)

    def set_parts(self, parts, total: float) -> None:
        self.parts, self.total = list(parts), float(total)
        self.queue_draw()

    def _spans(self, width: float):
        x, out = 0.0, []
        for value, rgba, tip in self.parts:
            if value <= 0 or self.total <= 0:
                continue
            w = width * min(value, self.total) / self.total
            out.append((x, w, rgba, tip))
            x += w
        return out

    def _on_tooltip(self, _w, x, _y, _kbd, tooltip):
        for sx, sw, _rgba, tip in self._spans(self.get_width()):
            if sx <= x < sx + sw:
                tooltip.set_text(tip)
                return True
        return False

    def _draw(self, _area, cr, width, height):
        y = (height - self.HEIGHT) / 2
        _rounded_rect(cr, 0, y, width, self.HEIGHT, self.HEIGHT / 2)
        cr.clip()
        cr.set_source_rgba(*self.ink(0.10))  # unfilled remainder
        cr.paint()
        spans = self._spans(width)
        for i, (sx, sw, rgba, _tip) in enumerate(spans):
            last = i == len(spans) - 1 and sx + sw >= width - 0.5
            gap = 0 if last else 2  # 2px surface gap after every part
            cr.set_source_rgba(*rgba)
            cr.rectangle(sx, y, max(0.0, sw - gap), self.HEIGHT)
            cr.fill()
            if gap:
                cr.set_source_rgba(*color("surface"))
                cr.rectangle(sx + sw - gap, y, gap, self.HEIGHT)
                cr.fill()


class Meter(_Chart):
    """A single ratio against a limit. The fill carries severity; the track is the
    fill's own hue at low alpha. Severity always ships with a text label too."""

    HEIGHT = 8

    def __init__(self, accessible_label: str, width: int = -1):
        super().__init__(accessible_label)
        self.fraction = 0.0
        self.severity = "normal"  # normal | warning | critical
        self.set_content_height(16)
        if width > 0:
            self.set_content_width(width)
        else:
            self.set_hexpand(True)
        self.set_valign(Gtk.Align.CENTER)

    def set_value(self, fraction: float, severity: str = "normal") -> None:
        self.fraction, self.severity = max(0.0, fraction), severity
        self.queue_draw()

    def _draw(self, _area, cr, width, height):
        rgba = {"normal": color("series", 0), "warning": color("warning"), "critical": color("critical")}[self.severity]
        y = (height - self.HEIGHT) / 2
        _rounded_rect(cr, 0, y, width, self.HEIGHT, self.HEIGHT / 2)
        cr.set_source_rgba(rgba[0], rgba[1], rgba[2], 0.20)
        cr.fill()
        frac = min(1.0, self.fraction)
        if frac > 0:
            _rounded_rect(cr, 0, y, max(self.HEIGHT, width * frac), self.HEIGHT, self.HEIGHT / 2)
            cr.set_source_rgba(*rgba)
            cr.fill()


class Swatch(_Chart):
    """Legend key. ``shape`` "box" for areas/bars, "line" for line series."""

    def __init__(self, rgba_fn: Callable[[], RGBA], shape: str = "box"):
        super().__init__("legend key")
        self.rgba_fn, self.shape = rgba_fn, shape
        self.set_content_width(14 if shape == "line" else 10)
        self.set_content_height(10)
        self.set_valign(Gtk.Align.CENTER)
        self.update_state([Gtk.AccessibleState.HIDDEN], [True])  # decorative; the legend text names it

    def _draw(self, _area, cr, width, height):
        cr.set_source_rgba(*self.rgba_fn())
        if self.shape == "line":
            cr.set_line_width(2)
            cr.set_line_cap(1)
            cr.move_to(1, height / 2)
            cr.line_to(width - 1, height / 2)
            cr.stroke()
        else:
            _rounded_rect(cr, 0, 0, width, height, 3)
            cr.fill()
