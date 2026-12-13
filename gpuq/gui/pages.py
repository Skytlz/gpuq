"""The window's pages: Monitor, Queue, Job Log, Profiles, Policy."""

from __future__ import annotations

import bisect
import os
import shlex
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gio, GLib, GObject, Gtk  # noqa: E402

from .. import config  # noqa: E402
from ..energy import (J_PER_KWH, day_slots, fmt_cost, fmt_energy, fmt_energy_cost, fmt_money,  # noqa: E402
                      fmt_money_fine, hour_slots, step_decimals)
from ..units import c_to_f, flag_dur, flag_size, fmt_temp  # noqa: E402
from .charts import Bar, BarChart, Meter, SegmentedBar, Series, TimeChart, color  # noqa: E402
from .timeseries import JobSpan, bucket_means  # noqa: E402
from .widgets import (SOURCE, ChartCard, KeyedRows, StatTile, ago, cores, detail_row, dur, gb, label,  # noqa: E402
                      legend, set_text, state_badge)

THROTTLE = {"sw-power-cap": "power cap", "hw-slowdown": "hardware slowdown", "sw-thermal": "thermal",
            "hw-thermal": "thermal", "hw-power-brake": "power brake"}


def _page_box() -> Gtk.Box:
    return Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=18, margin_top=24, margin_bottom=24,
                   margin_start=18, margin_end=18)


def _scrolled(child: Gtk.Widget, max_width: int = 1180) -> Gtk.ScrolledWindow:
    clamp = Adw.Clamp(maximum_size=max_width, tightening_threshold=max_width - 200)
    clamp.set_child(child)
    sw = Gtk.ScrolledWindow(hscrollbar_policy=Gtk.PolicyType.NEVER, vexpand=True)
    sw.set_child(clamp)
    return sw


def _flow(max_per_line: int, min_per_line: int = 1) -> Gtk.FlowBox:
    fb = Gtk.FlowBox(selection_mode=Gtk.SelectionMode.NONE, homogeneous=True, column_spacing=12, row_spacing=12,
                     max_children_per_line=max_per_line, min_children_per_line=min_per_line)
    return fb


def _flow_add(fb: Gtk.FlowBox, w: Gtk.Widget) -> None:
    child = Gtk.FlowBoxChild(focusable=False)
    child.set_child(w)
    fb.append(child)


def _fmt_secs(s: float) -> str:
    return "%d-min" % round(s / 60) if s >= 60 else "%d-second" % round(s)


def _section(title: str, subtitle: str = "") -> Gtk.Box:
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
    box.append(label(title, ["title-4"]))
    if subtitle:
        box.append(label(subtitle, ["dim-label"], wrap=True))
    return box


def _flat_button(icon: str, tooltip: str, cb: Callable[[], None]) -> Gtk.Button:
    b = Gtk.Button(icon_name=icon, tooltip_text=tooltip, valign=Gtk.Align.CENTER)
    b.add_css_class("flat")
    b.update_property([Gtk.AccessibleProperty.LABEL], [tooltip])
    b.connect("clicked", lambda *_: cb())
    return b


# ============================================================== Monitor


class MonitorPage(Gtk.Box):
    """Live GPU monitor: headline numbers, time series, VRAM split, and every
    program on the GPU split into queued jobs vs. everything else."""

    HISTORY_S = 15 * 60  # ranges up to this use this window's own samples, about one a second
    RANGES = ((60, "1 min"), (300, "5 min"), (900, "15 min"), (3600, "1 h"), (6 * 3600, "6 h"), (86400, "24 h"))
    BUCKETS = 360        # longer ranges average the stored samples (every 5 s) into this many points
    COST_RANGES = ((1, "24 h"), (7, "7 days"), (30, "30 days"))  # in days; 1 is shown by the hour

    def __init__(self, window):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.window = window
        self.samples: Deque[Dict[str, Any]] = deque(maxlen=self.HISTORY_S + 120)
        self.host_samples: Deque[tuple] = deque(maxlen=self.HISTORY_S + 120)
        self.host_telemetry: List[tuple] = []
        self._host_bucketed: Tuple[Any, list] = (None, [])
        prefs = window.prefs
        self.window_s = prefs["chart_range"] if prefs["chart_range"] in dict(self.RANGES) else 300
        self.telemetry: List[tuple] = []
        self.history: List[dict] = []
        self.last_status: Optional[dict] = None
        self._bucketed: Tuple[Any, list] = (None, [])
        self.cost_days = prefs["cost_range"] if prefs["cost_range"] in dict(self.COST_RANGES) else 1
        self.energy_hours: List[tuple] = []
        self.energy_days: List[tuple] = []
        self._cost_sig: Any = None
        box = _page_box()

        # headline stat tiles
        self.tiles = {k: StatTile(t) for k, t in (("util", "GPU utilization"), ("vram", "VRAM in use"),
                                                   ("temp", "Temperature"), ("power", "Power draw"),
                                                   ("energy", "GPU energy today"), ("cpu", "CPU in use"),
                                                   ("ram", "RAM in use"))}
        tiles = _flow(4, 2)
        for t in self.tiles.values():
            _flow_add(tiles, t)
        box.append(tiles)

        # range and job overlay: one row above everything they scope
        head = self.live_head = Gtk.Box(spacing=12)  # stacked vertically by the window's narrow breakpoint
        intro = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2, hexpand=True)
        self.live_title = label("", ["title-4"])
        self.live_sub = label("", ["dim-label"], wrap=True)
        intro.append(self.live_title)
        intro.append(self.live_sub)
        head.append(intro)
        controls = self.live_controls = Gtk.Box(spacing=12, valign=Gtk.Align.CENTER, halign=Gtk.Align.START)
        self.jobs_check = Gtk.CheckButton(label="Show jobs", active=prefs["chart_jobs"],
                                          tooltip_text="Mark when each job started and stopped on the charts")
        self.jobs_check.connect("toggled", self._on_jobs)
        controls.append(self.jobs_check)
        # One choice in two linked groups, this window's samples and the stored ones; the
        # window's narrow breakpoint stacks them.
        ranges = self.live_ranges = Gtk.Box(spacing=6, halign=Gtk.Align.START)
        first = None
        for group in (self.RANGES[:3], self.RANGES[3:]):
            linked = Gtk.Box(halign=Gtk.Align.START)
            linked.add_css_class("linked")
            for secs, text in group:
                b = Gtk.ToggleButton(label=text)
                if first is None:
                    first = b
                else:
                    b.set_group(first)
                if secs == self.window_s:
                    b.set_active(True)
                b.connect("toggled", self._on_range, secs)
                linked.append(b)
            ranges.append(linked)
        controls.append(ranges)
        head.append(controls)
        box.append(head)

        pct = lambda v: "%d%%" % round(v)  # noqa: E731
        self.c_util = TimeChart("GPU utilization over time", pct, y_range=(0, 100))
        self.c_vram = TimeChart("VRAM in use over time, queued jobs and other programs stacked",
                                lambda v: "%g GB" % round(v, 1), stacked=True)
        self.c_temp = TimeChart("GPU temperature over time", fmt_temp, min_span=10, zero_based=False)
        self.c_power = TimeChart("Power draw over time", lambda v: "%d W" % round(v))
        self.card_util = ChartCard("GPU utilization", self.c_util)
        self.card_vram = ChartCard("VRAM", self.c_vram, [
            (lambda: color("series", 0), "Queued jobs", ""),
            (lambda: color("series", 1), "Not queued", "")], legend_shape="box")
        self.card_temp = ChartCard("Temperature", self.c_temp)
        self.card_power = ChartCard("Power draw", self.c_power)
        self.c_cpu = TimeChart("Cores busy over time, queued jobs and other programs stacked",
                               lambda v: cores(v, unit=False), stacked=True)
        self.c_ram = TimeChart("RAM in use over time, queued jobs and other programs stacked",
                               lambda v: "%g GB" % round(v, 1), stacked=True)
        self.card_cpu = ChartCard("CPU", self.c_cpu, [
            (lambda: color("series", 0), "Queued jobs", ""),
            (lambda: color("series", 1), "Not queued", "")], legend_shape="box")
        self.card_ram = ChartCard("RAM", self.c_ram, [
            (lambda: color("series", 0), "Queued jobs", ""),
            (lambda: color("series", 1), "Not queued", "")], legend_shape="box")
        self.charts = (self.c_util, self.c_vram, self.c_temp, self.c_power, self.c_cpu, self.c_ram)
        for c in self.charts:
            c.set_window(self.window_s)
        self._describe_range()
        charts = _flow(2, 1)
        for card in (self.card_util, self.card_vram, self.card_temp, self.card_power, self.card_cpu, self.card_ram):
            _flow_add(charts, card)
        box.append(charts)

        # VRAM split
        split = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        split.add_css_class("card")
        split.add_css_class("chart-card")
        sh = Gtk.Box(spacing=8)
        sh.append(label("VRAM by owner", ["heading"]))
        self.split_caption = label("", ["caption", "dim-label"], xalign=1.0, ellipsize=True)
        self.split_caption.set_hexpand(True)
        sh.append(self.split_caption)
        split.append(sh)
        self.split_bar = SegmentedBar("VRAM split between queued jobs, other programs, driver and free memory")
        split.append(self.split_bar)
        leg, self.split_figs = legend([
            (lambda: color("series", 0), "Queued jobs", "—"),
            (lambda: color("series", 1), "Other programs", "—"),
            (lambda: color("neutral"), "Driver & unattributed", "—"),
            (lambda: self.split_bar.ink(0.10), "Free", "—"),
        ])
        split.append(leg)
        box.append(split)

        # electricity: what the GPU used, and cost, per hour or day
        head = self.cost_head = Gtk.Box(spacing=12)  # stacked vertically by the window's narrow breakpoint
        intro = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2, hexpand=True)
        intro.append(label("Electricity", ["title-4"]))
        self.cost_sub = label("", ["dim-label"], wrap=True)
        intro.append(self.cost_sub)
        head.append(intro)
        linked = Gtk.Box(halign=Gtk.Align.START, valign=Gtk.Align.CENTER)
        linked.add_css_class("linked")
        first = None
        for days, text in self.COST_RANGES:
            b = Gtk.ToggleButton(label=text)
            if first is None:
                first = b
            else:
                b.set_group(first)
            if days == self.cost_days:
                b.set_active(True)
            b.connect("toggled", self._on_cost_range, days)
            linked.append(b)
        head.append(linked)
        box.append(head)
        self.c_cost = BarChart("GPU electricity per hour or day, queued jobs and the rest stacked", self._cost_tick)
        self.card_cost = ChartCard("Cost", self.c_cost, [
            (lambda: color("series", 0), "Queued jobs", ""),
            (lambda: color("series", 1), "Not queued", "")], legend_shape="box")
        self.card_cost.figures[0].set_tooltip_text("Energy while queued jobs ran, split among them")
        self.card_cost.figures[1].set_tooltip_text("The desktop, other programs, and the GPU idling")
        box.append(self.card_cost)

        # programs on the GPU
        box.append(_section("Programs on the GPU",
                            "Every process holding GPU memory, from NVML. Queued programs belong to a gpuq job."))
        self.g_queued = Adw.PreferencesGroup(title="Queued jobs")
        self.g_other = Adw.PreferencesGroup(
            title="Not queued", description="The desktop and other programs using the GPU outside the queue.")
        self.queued_sum = label("", ["dim-label", "numeric"])
        self.other_sum = label("", ["dim-label", "numeric"])
        self.g_queued.set_header_suffix(self.queued_sum)
        self.g_other.set_header_suffix(self.other_sum)
        box.append(self.g_queued)
        box.append(self.g_other)
        self.rows_queued = KeyedRows(self.g_queued, self._make_proc, self._update_proc, lambda p: p["pid"],
                                     "No queued job is using the GPU")
        self.rows_other = KeyedRows(self.g_other, self._make_proc, self._update_proc, lambda p: p["pid"],
                                    "No other programs are using the GPU")
        self.append(_scrolled(box))

    # ---------------------------------------------------------------- range
    def _on_range(self, button: Gtk.ToggleButton, secs: int) -> None:
        if not button.get_active():
            return
        self.window_s = secs
        self._save_pref("chart_range", secs)
        for c in self.charts:
            c.set_window(secs)
        self._describe_range()
        self._render_charts()

    def _on_cost_range(self, button: Gtk.ToggleButton, days: int) -> None:
        if not button.get_active():
            return
        self.cost_days = days
        self._save_pref("cost_range", days)
        self.c_cost.cursor = None
        self._render_cost()

    def _cost_cfg(self) -> dict:
        return self.window.energy_cfg()

    def _cost_tick(self, v: float, step: float) -> str:
        cfg = self._cost_cfg()
        if cfg["energy_price"] > 0:
            return fmt_money(v, cfg["currency"], 0 if step >= 1 else max(2, step_decimals(step)))
        return "%.*f %s" % (step_decimals(step), v, self._cost_unit[0])

    _cost_unit = ("Wh", 3600.0)

    def _render_cost(self) -> None:
        cfg = self._cost_cfg()
        price, cur = cfg["energy_price"], cfg["currency"]
        now = time.time()
        sig = (self.cost_days, price, cur, int(now // 60), tuple(self.energy_hours), tuple(self.energy_days))
        if sig == self._cost_sig:
            return
        self._cost_sig = sig
        slots = (hour_slots(self.energy_hours, 24, now) if self.cost_days == 1
                 else day_slots(self.energy_days, self.cost_days, now))
        priced = price > 0
        tops = [(s.jobs_j or 0) + (s.other_j or 0) for s in slots]
        if priced:
            per = J_PER_KWH / price  # joules per currency unit
        else:
            self._cost_unit = ("kWh", J_PER_KWH) if max(tops + [0]) >= 1000 * 3600 else ("Wh", 3600.0)
            per = self._cost_unit[1]
        money = lambda j: fmt_money_fine(j / J_PER_KWH * price, cur)  # noqa: E731

        def show(j: float) -> str:
            return "%s (%s)" % (money(j), fmt_energy(j)) if priced else fmt_energy(j)

        bars = []
        for s in slots:
            if s.jobs_j is None and s.other_j is None:
                text = "%s · nothing recorded" % s.when
                bars.append(Bar((None, None), s.axis, text, text))
                continue
            total = (s.jobs_j or 0) + (s.other_j or 0)
            when = s.when + (" (so far)" if s.current else "")
            text = "%s · %s · queued jobs %s" % (when, show(total), money(s.jobs_j or 0) if priced
                                                  else fmt_energy(s.jobs_j or 0))
            tip = "%s\n%s\nQueued jobs %s\nNot queued %s" % (when, show(total), show(s.jobs_j or 0),
                                                           show(s.other_j or 0))
            bars.append(Bar(((s.jobs_j or 0) / per, (s.other_j or 0) / per), s.axis, text, tip))
        self.c_cost.empty_text = "nothing recorded yet" if self.energy_days else "measured from now on"
        self.c_cost.set_bars(bars)

        span = "the last 24 h" if self.cost_days == 1 else "the last %d days" % self.cost_days
        jobs = sum(s.jobs_j or 0 for s in slots)
        other = sum(s.other_j or 0 for s in slots)
        recorded = any(s.jobs_j is not None or s.other_j is not None for s in slots)
        set_text(self.card_cost.title, "Cost" if priced else "Energy")
        self.card_cost.set_default_readout("%s in %s" % (show(jobs + other), span) if recorded else "")
        for fig, j in zip(self.card_cost.figures, (jobs, other)):
            set_text(fig, (fmt_cost(j, cfg) if priced else fmt_energy(j)) if recorded else "—")
        if priced:
            unit = fmt_money(price, cur, max(2, step_decimals(price)))
            set_text(self.cost_sub, "What the GPU board used, at %s per kWh, by the hour or by the day. The rest of "
                                    "the computer is not included." % unit)
        else:
            set_text(self.cost_sub, "What the GPU board used, by the hour or by the day. Set your electricity price "
                                    "on the Policy page to see what it costs.")

    def _on_jobs(self, check: Gtk.CheckButton) -> None:
        self._save_pref("chart_jobs", check.get_active())
        self._render_charts()

    def _save_pref(self, key: str, value) -> None:
        from .dialogs import save_prefs

        self.window.prefs[key] = value
        try:
            save_prefs(self.window.prefs)
        except OSError:
            pass  # a preference that isn't kept is no reason to complain

    def _long(self) -> bool:
        return self.window_s > self.HISTORY_S

    def _describe_range(self) -> None:
        if self._long():
            set_text(self.live_title, "History")
            set_text(self.live_sub, "Recorded every 5 s while this app is open or gpuq has jobs waiting or running; "
                                    "gaps mean nothing was recording. Each point is a %s average."
                     % _fmt_secs(self.window_s / self.BUCKETS))
        else:
            set_text(self.live_title, "Live")
            set_text(self.live_sub, "Sampled about once a second while this window is open; before it opened, "
                                    "every 5 s from what gpuq recorded.")

    def _series_rows(self) -> List[tuple]:
        """(ts, util, used, queued, other, temp, power) for the selected range, VRAM in MB:
        this window's own samples for short ranges, stored ones averaged for long ones."""
        tele = self.telemetry
        if not self._long():
            live = [(s["ts"], s["util"], s["used"], s["queued"], s["other"], s["temp"], s["power"])
                    for s in self.samples]
            # before this window's first sample: the ones gpuq stored (every 5 s), e.g. from before a restart
            first = live[0][0] if live else time.time()
            lo = bisect.bisect_left(tele, (time.time() - self.window_s - 10,))
            hi = bisect.bisect_left(tele, (first - 0.5,))
            return [(t, u, used, q, None if used is None or q is None else max(0, used - q), temp, pw)
                    for t, u, used, q, temp, pw in tele[lo:hi]] + live
        width = self.window_s / self.BUCKETS
        key = (len(tele), tele[-1][0] if tele else None, width)
        if self._bucketed[0] != key:
            since = time.time() - self.window_s - width
            start = bisect.bisect_left(tele, (since,))
            rows = [(t, u, used, q, None if used is None or q is None else max(0, used - q), temp, pw)
                    for t, u, used, q, temp, pw in tele[start:]]
            self._bucketed = (key, bucket_means(rows, width))
        return self._bucketed[1]

    def _host_rows(self) -> List[tuple]:
        """(ts, queued cores, other cores, queued RAM MB, other RAM MB) for the selected range,
        like _series_rows."""
        def rows_of(tele):
            return [(t, q, None if busy is None or q is None else max(0.0, busy - q),
                     qm, None if used is None or qm is None else max(0, used - qm))
                    for t, _n, busy, q, _total, used, qm in tele]

        tele = self.host_telemetry
        if not self._long():
            live = list(self.host_samples)
            first = live[0][0] if live else time.time()
            lo = bisect.bisect_left(tele, (time.time() - self.window_s - 10,))
            hi = bisect.bisect_left(tele, (first - 0.5,))
            return rows_of(tele[lo:hi]) + live
        width = self.window_s / self.BUCKETS
        key = (len(tele), tele[-1][0] if tele else None, width)
        if self._host_bucketed[0] != key:
            start = bisect.bisect_left(tele, (time.time() - self.window_s - width,))
            self._host_bucketed = (key, bucket_means(rows_of(tele[start:]), width))
        return self._host_bucketed[1]

    def _job_spans(self) -> List[JobSpan]:
        if not self.jobs_check.get_active():
            return []
        now = time.time()
        st = self.last_status or {}
        spans = [JobSpan(r["id"], r["name"] or "job %d" % r["id"], r["start_ts"], None, "running")
                 for r in st.get("running", []) if r["start_ts"]]
        spans += [JobSpan(r["id"], r["name"] or "job %d" % r["id"], r["start_ts"], r["end_ts"], r["state"])
                  for r in self.history if r["start_ts"] and r["end_ts"] and r["end_ts"] > now - 86400 - 3600]
        return sorted(spans, key=lambda j: j.start)

    def _render_charts(self) -> None:
        st = self.last_status
        if st is None:
            return
        g = st["gpu"]
        total = g["total_mb"] or 0
        hold = st["policy"].get("max_temp_c")
        rows = self._series_rows()
        gap = 1.6 * self.window_s / self.BUCKETS if self._long() else 10.0
        jobs = self._job_spans()
        for c in self.charts:
            c.gap_s = gap
            c.set_jobs(jobs)
        ts = [r[0] for r in rows]
        to_gb = lambda mb: None if mb is None else mb / 1024  # noqa: E731
        col = lambda i: list(zip(ts, (r[i] for r in rows)))  # noqa: E731
        self.c_util.set_data([Series("GPU utilization", 0, col(1), fmt=lambda v: "%d%%" % round(v))])
        self.c_vram.y_range = (0, max(1.0, round(total / 1024 * 2) / 2))  # whole card, e.g. 12 GB
        self.c_vram.set_data([
            Series("Queued jobs", 0, list(zip(ts, (to_gb(r[3]) for r in rows))), fmt=lambda v: "%.1f GB" % v),
            Series("Not queued", 1, list(zip(ts, (to_gb(r[4]) for r in rows))), fmt=lambda v: "%.1f GB" % v),
        ])
        self.c_temp.threshold = (hold, "new co-runners held at %s" % fmt_temp(hold)) if hold else None
        self.c_temp.set_data([Series("Temperature", 0, col(5), fmt=fmt_temp)])
        if g["power_limit_w"]:
            self.c_power.y_range = (0, g["power_limit_w"] * 1.1)
            self.c_power.threshold = (g["power_limit_w"], "limit %d W" % round(g["power_limit_w"]))
        self.c_power.set_data([Series("Power", 0, col(6), fmt=lambda v: "%d W" % round(v))])
        h = st.get("host")
        if h is not None:
            hrows = self._host_rows()
            hts = [r[0] for r in hrows]
            hcol = lambda i, f=None: list(zip(hts, (r[i] if f is None or r[i] is None else f(r[i])  # noqa: E731
                                                     for r in hrows)))
            self.c_cpu.y_range = (0, h["ncpu"])
            self.c_cpu.threshold = (h["cpu_cap"], "jobs' cap %s" % cores(h["cpu_cap"], unit=False))
            fmt_c = lambda v: cores(v)  # noqa: E731
            self.c_cpu.set_data([Series("Queued jobs", 0, hcol(1), fmt=fmt_c),
                                 Series("Not queued", 1, hcol(2), fmt=fmt_c)])
            self.c_ram.y_range = (0, max(1.0, round(h["mem_total_mb"] / 1024)))
            fmt_g = lambda v: "%.1f GB" % v  # noqa: E731
            self.c_ram.set_data([Series("Queued jobs", 0, hcol(3, lambda mb: mb / 1024), fmt=fmt_g),
                                 Series("Not queued", 1, hcol(4, lambda mb: mb / 1024), fmt=fmt_g)])

    # ------------------------------------------------------------ processes
    def _make_proc(self, p: dict) -> Adw.ActionRow:
        row = Adw.ActionRow()
        row.set_use_markup(False)
        row.set_title_lines(1)
        row.set_subtitle_lines(1)
        row.warn = Gtk.Image(icon_name="dialog-warning-symbolic", tooltip_text="Uses CUDA outside the queue")
        row.warn.add_css_class("warning")
        row.add_prefix(row.warn)
        suffix = Gtk.Box(spacing=12, valign=Gtk.Align.CENTER)
        row.meter = Meter("share of GPU memory", width=70)
        row.vram = label("", ["numeric"], xalign=1.0)
        row.vram.set_width_chars(8)
        row.sm = label("", ["numeric", "dim-label"], xalign=1.0)
        row.sm.set_width_chars(8)
        for w in (row.meter, row.vram, row.sm):
            suffix.append(w)
        row.add_suffix(suffix)
        return row

    def _update_proc(self, row: Adw.ActionRow, p: dict) -> None:
        total = max(1, self.window.total_mb)
        if p["job_id"]:
            title = p["job_name"] or "job %d" % p["job_id"]
            sub = "job %d · pid %d · %s" % (p["job_id"], p["pid"], p["cmdline"] or p["name"])
        else:
            title = p["name"]
            sub = "%s · pid %d · %s" % (p["kind"], p["pid"], p["cmdline"] or p["name"])
        if row.get_title() != title:
            row.set_title(title)
        if row.get_subtitle() != sub:
            row.set_subtitle(sub)
        row.warn.set_visible(not p["job_id"] and p["kind"] == "compute")
        row.meter.set_value(p["vram_mb"] / total)
        set_text(row.vram, gb(p["vram_mb"]))
        set_text(row.sm, "%d%% SM" % p["sm_util"] if p.get("sm_util") is not None else "idle")

    # --------------------------------------------------------------- update
    def update(self, st: dict, telemetry: Optional[List[tuple]] = None, history: Optional[List[dict]] = None,
               energy: Optional[Tuple[List[tuple], List[tuple]]] = None,
               host_telemetry: Optional[List[tuple]] = None) -> None:
        self.last_status = st
        if telemetry is not None:
            self.telemetry = telemetry
        if host_telemetry is not None:
            self.host_telemetry = host_telemetry
        h = st.get("host")
        for w in (self.tiles["cpu"], self.tiles["ram"], self.card_cpu, self.card_ram):
            (w.get_parent() or w).set_visible(h is not None)  # the flow box's cell, not just its content
        if h is not None and h["busy_cpus"] is not None:
            q, qm = h["queued_cpus"], h["queued_mem_mb"]
            self.host_samples.append((time.time(), q, max(0.0, h["busy_cpus"] - q), qm,
                                      max(0, h["mem_used_mb"] - qm)))
            self.tiles["cpu"].update("%s of %d" % (cores(h["busy_cpus"], unit=False), h["ncpu"]),
                                     "%s queued · %s free for jobs" % (cores(q, unit=False),
                                                                      cores(max(0.0, h["free_cpus"]), unit=False)))
            self.tiles["ram"].update(gb(h["mem_used_mb"]), "of %s · %s queued" % (gb(h["mem_total_mb"]), gb(qm)))
        if history is not None:
            self.history = history
        if energy is not None:
            self.energy_hours, self.energy_days = energy
        g, pol = st["gpu"], st["policy"]
        procs = st["processes"]
        queued_mb = sum(p["vram_mb"] for p in procs if p["job_id"])
        other_mb = sum(p["vram_mb"] for p in procs if not p["job_id"])
        total, used = g["total_mb"] or 0, g["used_mb"] or 0
        driver_mb = max(0, used - queued_mb - other_mb)
        self.samples.append({"ts": g.get("ts") or time.time(), "util": g["util"], "used": used, "queued": queued_mb,
                             "other": max(0, used - queued_mb), "temp": g["temp_c"], "power": g["power_w"]})

        # tiles
        queued_sm = [p["sm_util"] for p in procs if p["job_id"] and p.get("sm_util") is not None]
        util_ctx = "device-wide"
        if queued_sm:
            util_ctx = "queued jobs: %d%% SM" % min(100, sum(queued_sm))
        self.tiles["util"].update("—" if g["util"] is None else "%d%%" % g["util"], util_ctx)
        self.tiles["vram"].update(gb(used), "of %s · %s queued" % (gb(total), gb(queued_mb)))
        hold = pol.get("max_temp_c")
        hot = g["temp_c"] is not None and hold is not None and g["temp_c"] >= hold
        self.tiles["temp"].update("—" if g["temp_c"] is None else fmt_temp(g["temp_c"]),
                                  ("at hold limit: no new co-runners" if hot else "new co-runners held at %s" % fmt_temp(hold))
                                  if hold else "", "dialog-warning-symbolic" if hot else None)
        limits = sorted({THROTTLE.get(t, t) for t in g["throttle"]})
        self.tiles["power"].update(
            "—" if g["power_w"] is None else "%d W" % round(g["power_w"]),
            ("clocks limited: " + ", ".join(limits)) if limits else "of %d W limit" % round(g["power_limit_w"] or 0),
            "dialog-warning-symbolic" if limits else None)

        en = st.get("energy") or {}
        if en.get("since"):
            today, month = en["today"]["gpu_j"], en["month"]["gpu_j"]
            money_today, money_month = fmt_cost(today, en), fmt_cost(month, en)
            ctx = ("%s · %s this month" % (money_today, money_month) if money_today
                   else "%s this month" % fmt_energy(month))
            self.tiles["energy"].update(fmt_energy(today), ctx)
        else:
            self.tiles["energy"].update("—", "measured from now on")

        # charts
        self._render_charts()
        self._render_cost()
        self.card_util.set_default_readout("now %s" % ("—" if g["util"] is None else "%d%%" % g["util"]))
        self.card_vram.set_default_readout("now %s of %s" % (gb(used), gb(total)))
        self.card_temp.set_default_readout("now %s" % ("—" if g["temp_c"] is None else fmt_temp(g["temp_c"])))
        self.card_power.set_default_readout("now %s" % ("—" if g["power_w"] is None else "%d W" % g["power_w"]))
        set_text(self.card_vram.figures[0], gb(queued_mb))
        set_text(self.card_vram.figures[1], gb(max(0, used - queued_mb)))
        if h is not None and h["busy_cpus"] is not None:
            self.card_cpu.set_default_readout("now %s of %d busy" % (cores(h["busy_cpus"], unit=False), h["ncpu"]))
            self.card_ram.set_default_readout("now %s of %s" % (gb(h["mem_used_mb"]), gb(h["mem_total_mb"])))
            set_text(self.card_cpu.figures[0], cores(h["queued_cpus"]))
            set_text(self.card_cpu.figures[1], cores(max(0.0, h["busy_cpus"] - h["queued_cpus"])))
            set_text(self.card_ram.figures[0], gb(h["queued_mem_mb"]))
            set_text(self.card_ram.figures[1], gb(max(0, h["mem_used_mb"] - h["queued_mem_mb"])))

        # split
        free = max(0, total - used)
        parts = [(queued_mb, color("series", 0), "Queued jobs: %s" % gb(queued_mb)),
                 (other_mb, color("series", 1), "Other programs: %s" % gb(other_mb)),
                 (driver_mb, color("neutral"), "Driver & unattributed: %s" % gb(driver_mb))]
        self.split_bar.set_parts(parts, total)
        for lab, mb in zip(self.split_figs, (queued_mb, other_mb, driver_mb, free)):
            set_text(lab, gb(mb))
        cap_left = max(0, free - pol["headroom_mb"])
        set_text(self.split_caption, "%s of %s used · queue can still hand out %s (keeps %s free)"
                 % (gb(used), gb(total), gb(cap_left), gb(pol["headroom_mb"])))

        # processes
        q = [p for p in procs if p["job_id"]]
        o = [p for p in procs if not p["job_id"]]
        self.rows_queued.sync(q)
        self.rows_other.sync(o)
        set_text(self.queued_sum, "%d · %s" % (len(q), gb(queued_mb)) if q else "")
        set_text(self.other_sum, "%d · %s" % (len(o), gb(other_mb)) if o else "")


# ================================================================ Queue


class QueuePage(Gtk.Box):
    def __init__(self, window):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.window = window
        box = _page_box()

        cap = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        cap.add_css_class("card")
        cap.add_css_class("chart-card")
        cap.append(label("Queue capacity", ["heading"]))
        cap.append(label("What running jobs have claimed. A waiting job starts when its estimates fit in what is "
                         "left. Cores and RAM also count what programs outside the queue use.",
                         ["caption", "dim-label"], wrap=True))
        meters = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12, margin_top=4)
        self.meters = {}
        for key, name in (("vram", "VRAM"), ("util", "GPU saturation"), ("jobs", "GPU jobs"),
                          ("cpus", "Cores"), ("mem", "RAM")):
            # name · status · figure on one line, the bar full width below (fits any window width)
            head = Gtk.Box(spacing=8)
            name_l = label(name)
            name_l.set_hexpand(True)
            status = Gtk.Box(spacing=4)
            status.icon = Gtk.Image(icon_name="dialog-warning-symbolic")
            status.icon.add_css_class("warning")
            status.text = label("", ["caption"])
            status.append(status.icon)
            status.append(status.text)
            fig = label("", ["numeric"], xalign=1.0)
            for w in (name_l, status, fig):
                head.append(w)
            m = Meter("%s claimed by running jobs" % name)
            item = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
            item.append(head)
            item.append(m)
            meters.append(item)
            self.meters[key] = (m, fig, status)
            item.set_visible(key not in ("cpus", "mem"))  # until the computer's load is known
            m.item = item
        cap.append(meters)
        self.cap_note = label("", ["caption"], wrap=True)
        cap.append(self.cap_note)
        box.append(cap)

        self.g_running = Adw.PreferencesGroup(title="Running")
        self.g_waiting = Adw.PreferencesGroup(
            title="Waiting", description="In the order they will be considered. Use a job's menu to move it or start it now.")
        self.n_waiting = 0
        self.paused = False
        box.append(self.g_running)
        box.append(self.g_waiting)
        # Says when the queue is paused, or holds jobs a shutdown left behind.
        self.banner = Adw.Banner()
        self.banner.connect("button-clicked", lambda *_: self.window.start_queue())
        self.append(self.banner)
        self.rows_running = KeyedRows(self.g_running, lambda j: self._make_job(j, True), self._update_job,
                                      lambda j: j["id"], "Nothing is running")
        self.rows_waiting = KeyedRows(self.g_waiting, lambda j: self._make_job(j, False), self._update_job,
                                      lambda j: j["id"], "Nothing is waiting")
        self.append(_scrolled(box, 1000))

    def _make_job(self, j: dict, running: bool) -> Adw.ExpanderRow:
        row = Adw.ExpanderRow()
        row.set_use_markup(False)
        row.job = j
        row.running = running
        if not running:
            row.pos = label("", ["badge", "numeric"], xalign=0.5)
            row.pos.set_valign(Gtk.Align.CENTER)
            row.add_prefix(row.pos)
        side = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2, valign=Gtk.Align.CENTER)
        row.meter = Meter("elapsed versus estimated runtime", width=110)
        row.progress = label("", ["caption", "numeric"], xalign=1.0)
        if running:
            side.append(row.meter)
        else:
            row.progress.set_width_chars(21)  # "starts in ~1 h 02 min": keeps the buttons in line
        side.append(row.progress)
        row.add_suffix(side)
        if not running:
            # Start it now, or change its place in the queue.
            group = Gio.SimpleActionGroup()
            row.actions = {}
            for name, cb in (("start", lambda *_: self.window.confirm_start(row.job)),
                             *[(w, lambda *_a, w=w: self.window.move_job(row.job, w))
                               for w in ("top", "up", "down", "bottom")]):
                act = Gio.SimpleAction.new(name, None)
                act.connect("activate", cb)
                group.add_action(act)
                row.actions[name] = act
            row.insert_action_group("job", group)
            menu, start, move = Gio.Menu(), Gio.Menu(), Gio.Menu()
            start.append("Start Now…", "job.start")
            for text, name in (("Move to Top", "top"), ("Move Up", "up"), ("Move Down", "down"),
                               ("Move to Bottom", "bottom")):
                move.append(text, "job." + name)
            menu.append_section(None, start)
            menu.append_section(None, move)
            more = Gtk.MenuButton(icon_name="view-more-symbolic", menu_model=menu, valign=Gtk.Align.CENTER,
                                  tooltip_text="More actions")
            more.add_css_class("flat")
            row.add_suffix(more)
        row.add_suffix(_flat_button("process-stop-symbolic", "Stop job" if running else "Remove from queue",
                                    lambda: self.window.confirm_cancel(row.job)))
        row.r_cmd, row.v_cmd = detail_row("Command", monospace=True)
        row.r_cwd, row.v_cwd = detail_row("Working directory")
        row.r_src, row.v_src = detail_row("Submitted")
        row.r_est, row.v_est = detail_row("Estimates")
        row.r_note, row.v_note = detail_row("Note")
        row.r_energy, row.v_energy = detail_row("Energy so far")
        row.r_energy.set_visible(False)
        for r in (row.r_cmd, row.r_cwd, row.r_src, row.r_est, row.r_note, row.r_energy):
            row.add_row(r)
        usage = Adw.ActionRow(title="Usage and training so far",
                              subtitle="VRAM and GPU use over this job's run, and its training curves")
        usage.add_suffix(_flat_button("power-profile-performance-symbolic", "Show usage and training",
                                      lambda: self.window.show_job(row.job)))
        row.add_row(usage)
        row.r_log = Adw.ActionRow(title="Output log")
        row.r_log.set_use_markup(False)
        row.r_log.add_suffix(_flat_button("document-open-symbolic", "Open log",
                                          lambda: self.window.open_path(row.job.get("log_path"))))
        row.add_row(row.r_log)
        return row

    def _update_job(self, row: Adw.ExpanderRow, j: dict) -> None:
        row.job = j
        now = time.time()
        who = " · from Claude" if j["claude"] else ""
        want = 1 if j.get("cpus") is None else j["cpus"]
        if row.running:
            if j.get("gpu", 1):
                est = "whole GPU" if j["exclusive"] else "%s est" % gb(j["vram_mb"])
                sub = "job %d · %s, %s now · %d%%%s" % (j["id"], est, gb(j["cur_vram_mb"]), j["util"], who)
            else:
                sub = "job %d · CPU only · %s, %s now · RAM %s%s" % (
                    j["id"], cores(want), cores(j.get("cur_cpus") or 0, unit=False), gb(j.get("cur_mem_mb")), who)
            el = now - (j["start_ts"] or now)
            if j["time_s"]:
                frac = el / j["time_s"]
                row.meter.set_value(frac, "warning" if frac > 1 else "normal")
                set_text(row.progress, ("%s of %s" if frac <= 1 else "%s · over %s estimate") % (dur(el), dur(j["time_s"])))
            else:
                row.meter.set_value(0)
                set_text(row.progress, "%s · no estimate" % dur(el))
        else:
            if j.get("gpu", 1):
                est = "%s · %d%%" % ("whole GPU" if j["exclusive"] else gb(j["vram_mb"]), j["util"])
            else:
                est = "CPU only · %s%s" % (cores(want), " · %s" % gb(j["mem_mb"]) if j.get("mem_mb") else "")
            sub = "job %d · %s · %s · waiting %s%s" % (j["id"], est, dur(j["time_s"]), dur(now - j["submit_ts"]), who)
            es = j.get("est_start")
            if j.get("parked_ts"):
                text = "waits for Start"  # its gpuq process ended: Start restarts it
            elif self.paused:
                text = "queue paused"
            else:
                text = "start time unknown" if es is None else ("next up" if es - now < 5 else "starts in ~%s" % dur(es - now))
            set_text(row.progress, text)
            row.actions["start"].set_enabled(not j.get("parked_ts"))
            pos = j.get("position") or 0
            set_text(row.pos, str(pos or ""))
            for name, ok in (("top", pos > 1), ("up", pos > 1), ("down", 0 < pos < self.n_waiting),
                             ("bottom", 0 < pos < self.n_waiting)):
                row.actions[name].set_enabled(ok)
        if row.get_title() != (j["name"] or "job %d" % j["id"]):
            row.set_title(j["name"] or "job %d" % j["id"])
        if row.get_subtitle() != sub:
            row.set_subtitle(sub)
        set_text(row.v_cmd, j["cmd"] or "")
        set_text(row.v_cwd, j["cwd"] or "")
        set_text(row.v_src, "%s · %s%s" % (SOURCE.get(j["source"], j["source"]), ago(j["submit_ts"]), who))
        gpu_est = ("%s · %d%% · " % ("exclusive" if j["exclusive"] else gb(j["vram_mb"]), j["util"])
                   if j.get("gpu", 1) else "CPU only · ")
        set_text(row.v_est, "%s%s%s · %s · priority %d" % (
            gpu_est, cores(want) if j.get("cpus") is not None else "1 core (not given)",
            " · RAM %s" % gb(j["mem_mb"]) if j.get("mem_mb") else "",
            dur(j["time_s"]) if j["time_s"] else "no time estimate", j["priority"]))
        row.r_note.set_visible(bool(j["note"]))
        set_text(row.v_note, j["note"] or "")
        row.r_energy.set_visible(row.running and j.get("energy_j") is not None)
        if row.running and j.get("energy_j") is not None:
            set_text(row.v_energy, fmt_energy_cost(j["energy_j"], self.window.energy_cfg()))
        row.r_log.set_visible(bool(j.get("log_path")))
        if j.get("log_path") and row.r_log.get_subtitle() != j["log_path"]:
            row.r_log.set_subtitle(j["log_path"])

    def update(self, st: dict) -> None:
        g, pol, running, waiting = st["gpu"], st["policy"], st["running"], st["waiting"]
        cap_mb = max(0, (g["total_mb"] or 0) - g["external_mb"] - pol["headroom_mb"])
        excl = any(r["exclusive"] for r in running)
        gpu_jobs = [r for r in running if r.get("gpu", 1)]
        claimed = sum(max(r["vram_mb"] or 0, r["cur_vram_mb"] or 0) for r in gpu_jobs)
        util = sum(r["util"] for r in gpu_jobs)
        vals = {
            "vram": (cap_mb if excl else claimed, cap_mb, "%s of %s" % (gb(claimed), gb(cap_mb))),
            "util": (pol["util_cap"] if excl else util, pol["util_cap"], "%d of %d%%" % (util, pol["util_cap"])),
            "jobs": (len(gpu_jobs), pol["max_running"], "%d of %d" % (len(gpu_jobs), pol["max_running"])),
        }
        h = st.get("host")
        for key in ("cpus", "mem"):
            self.meters[key][0].item.set_visible(h is not None)
        if h is not None:
            cap_cpus = h["cpu_cap"]
            used_cpus = max(0.0, cap_cpus - h["free_cpus"])
            vals["cpus"] = (used_cpus, cap_cpus, "%s of %s · %s outside the queue" % (
                cores(used_cpus - h["outside_cpus"], unit=False), cores(cap_cpus, unit=False),
                cores(h["outside_cpus"], unit=False)))
            cap_mem = h["mem_total_mb"] - h["mem_headroom_mb"]
            used_mem = max(0, cap_mem - h["free_mem_mb"])
            vals["mem"] = (used_mem, cap_mem, "%s of %s · %s outside" % (
                gb(used_mem - h["outside_mem_mb"]), gb(cap_mem), gb(h["outside_mem_mb"])))
        for key, (used, cap, text) in vals.items():
            m, fig, status = self.meters[key]
            frac = used / cap if cap else 1.0
            sev = "warning" if frac >= 0.9 else "normal"
            m.set_value(frac, sev)
            set_text(fig, text)
            status.icon.set_visible(frac >= 0.9)
            set_text(status.text, "Full" if frac >= 1 else ("Nearly full" if frac >= 0.9 else ""))
        notes = []
        if excl:
            notes.append("An exclusive job is running, so no other GPU job can start until it ends.")
        if h is not None and h["free_cpus"] < 0.5 and any(not w.get("gpu", 1) for w in waiting):
            notes.append("The cores are full%s: waiting CPU jobs start as they free up." % (
                ", most of them used outside the queue" if h["outside_cpus"] > cap_cpus / 2 else ""))
        hold = pol.get("max_temp_c")
        if hold and g["temp_c"] is not None and g["temp_c"] >= hold and running:
            notes.append("GPU at %s: no new jobs start next to running ones until it cools below %s."
                         % (fmt_temp(g["temp_c"]), fmt_temp(hold)))
        set_text(self.cap_note, " ".join(notes))
        self.cap_note.set_visible(bool(notes))
        qs = st.get("queue") or {}
        self.paused = bool(qs.get("paused"))
        parked = qs.get("parked") or 0
        held = ("%d waiting job%s lost %s gpuq process: Start restarts %s"
                % (parked, "" if parked == 1 else "s", "its" if parked == 1 else "their", "it" if parked == 1 else "them"))
        if self.paused and qs.get("reason") == "restart":
            title = "The computer restarted, so the queue is paused" + (". " + held if parked else "")
        elif self.paused:
            title = ("Queue paused. " + held) if parked else \
                "Queue paused: running jobs finish, and nothing new starts until you start it"
        elif parked:
            title = held[:1].upper() + held[1:]
        else:
            title = ""
        if title and self.banner.get_title() != title:
            self.banner.set_title(title)
            self.banner.set_button_label("Start" if self.paused else "Restart")
        self.banner.set_revealed(bool(title))
        for i, w in enumerate(waiting):
            w["position"] = i + 1
        self.n_waiting = len(waiting)
        self.rows_running.sync(running)
        self.rows_waiting.sync(waiting)
        self.g_running.set_title("Running (%d)" % len(running) if running else "Running")
        self.g_waiting.set_title("Waiting (%d)" % len(waiting) if waiting else "Waiting")


# ============================================================== Job Log


class JobItem(GObject.Object):
    __gtype_name__ = "GpuqJobItem"

    def __init__(self, row: dict):
        super().__init__()
        self.row = row


def _order(a, b) -> Gtk.Ordering:
    a = float("-inf") if a is None else a
    b = float("-inf") if b is None else b
    return Gtk.Ordering.SMALLER if a < b else (Gtk.Ordering.LARGER if a > b else Gtk.Ordering.EQUAL)


def _runtime(r: dict) -> Optional[float]:
    return (r["end_ts"] - r["start_ts"]) if r.get("end_ts") and r.get("start_ts") else None


def _avg_cores(r: dict) -> Optional[float]:
    rt = _runtime(r)
    return r["cpu_s"] / rt if r.get("cpu_s") is not None and rt else None


def _waited(r: dict) -> Optional[float]:
    end = r.get("start_ts") or r.get("end_ts")
    return (end - r["submit_ts"]) if end else None


class LogPage(Gtk.Box):
    """Every queued job that finished, with its measured usage."""

    STATES = ["All results", "Done", "Failed", "Cancelled", "Lost"]

    def __init__(self, window):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.window = window
        self.signature = None

        bar = Gtk.Box(spacing=8, margin_top=12, margin_bottom=12, margin_start=18, margin_end=18)
        self.search = Gtk.SearchEntry(placeholder_text="Filter by job name, command or ID")
        self.search.set_hexpand(True)
        self.search.connect("search-changed", lambda *_: self.filter.changed(Gtk.FilterChange.DIFFERENT))
        self.state = Gtk.DropDown.new_from_strings(self.STATES)
        self.state.connect("notify::selected", lambda *_: self.filter.changed(Gtk.FilterChange.DIFFERENT))
        self.count = label("", ["dim-label", "numeric"])
        for w in (self.search, self.state, self.count):
            bar.append(w)
        self.append(bar)

        self.store = Gio.ListStore.new(JobItem)
        self.filter = Gtk.CustomFilter.new(self._match)
        filtered = Gtk.FilterListModel.new(self.store, self.filter)
        self.sorted = Gtk.SortListModel.new(filtered, None)
        sel = Gtk.SingleSelection.new(self.sorted)
        sel.set_autoselect(False)
        sel.set_can_unselect(True)
        self.view = Gtk.ColumnView.new(sel)
        self.view.add_css_class("data-table")
        self.view.set_show_row_separators(True)
        self.view.set_reorderable(False)
        self.sorted.set_sorter(self.view.get_sorter())
        self.view.connect("activate", lambda _v, pos: self.window.show_job(self.sorted.get_item(pos).row))

        id_col = self._col("ID", lambda r: str(r["id"]), lambda r: r["id"], numeric=True)
        self._col_job()
        self._col_result()
        self._col("Finished", lambda r: ago(r.get("end_ts")), lambda r: r.get("end_ts"))
        self._col("Waited", lambda r: dur(_waited(r)), _waited, numeric=True)
        self._col("Runtime", lambda r: dur(_runtime(r)), _runtime, numeric=True,
                  warn=lambda r: bool(r["time_s"] and _runtime(r) and _runtime(r) > r["time_s"] * 1.25 + 30),
                  tip=lambda r: "estimate %s" % dur(r["time_s"]) if r["time_s"] else "no estimate given")
        self._col("Peak VRAM", lambda r: gb(r["peak_vram_mb"] or r["torch_peak_mb"]),
                  lambda r: r["peak_vram_mb"] or r["torch_peak_mb"], numeric=True,
                  warn=lambda r: bool(r["vram_mb"] and not r["exclusive"] and (r["peak_vram_mb"] or 0) > r["vram_mb"] * 1.1 + 128),
                  tip=lambda r: "estimate %s" % ("whole GPU" if r["exclusive"] else gb(r["vram_mb"])))
        self._col("Avg GPU use", lambda r: "—" if r["mean_util"] is None or not r.get("gpu", 1)
                  else "%d%%" % round(r["mean_util"]),
                  lambda r: r["mean_util"] if r.get("gpu", 1) else None, numeric=True,
                  tip=lambda r: "declared %d%%" % r["util"] if r.get("gpu", 1) else "a CPU-only job")
        self._col("Avg cores", lambda r: cores(_avg_cores(r), unit=False), _avg_cores, numeric=True,
                  warn=lambda r: bool(r.get("cpus") and (_avg_cores(r) or 0) > r["cpus"] * 1.25 + 0.5),
                  tip=lambda r: "declared %s" % cores(r["cpus"]) if r.get("cpus") is not None else "none declared (1 counted)")
        self._col("Peak RAM", lambda r: gb(r.get("peak_mem_mb")), lambda r: r.get("peak_mem_mb"), numeric=True,
                  warn=lambda r: bool(r.get("mem_mb") and (r.get("peak_mem_mb") or 0) > r["mem_mb"] * 1.1 + 128),
                  tip=lambda r: "estimate %s" % gb(r["mem_mb"]) if r.get("mem_mb") else "no estimate given")
        self._col("Energy", lambda r: fmt_energy_cost(r.get("energy_j"), self.window.energy_cfg()),
                  lambda r: r.get("energy_j"), numeric=True,
                  tip=lambda r: "GPU energy while it ran, shared with jobs running beside it"
                  if r.get("energy_j") is not None else "not measured (finished before gpuq measured energy)")
        self.view.sort_by_column(id_col, Gtk.SortType.DESCENDING)

        sw = Gtk.ScrolledWindow(vexpand=True)
        sw.set_child(self.view)
        self.empty = Adw.StatusPage(icon_name="document-open-recent-symbolic", title="No finished jobs yet",
                                    description="Every queued job appears here when it ends, with its runtime, "
                                                "peak VRAM and GPU use.")
        self.stack = Gtk.Stack()
        self.stack.add_named(sw, "list")
        self.stack.add_named(self.empty, "empty")
        self.stack.set_vexpand(True)
        self.append(self.stack)
        hint = label("Double-click a job (or press Enter) for its usage charts, training curves and output log.",
                     ["caption", "dim-label"], xalign=0.5, wrap=True)
        hint.set_justify(Gtk.Justification.CENTER)
        hint.set_margin_top(6)
        hint.set_margin_bottom(8)
        self.append(hint)

    # columns ------------------------------------------------------------
    def _col(self, title, text, key, numeric=False, warn=None, tip=None, expand=False):
        f = Gtk.SignalListItemFactory()

        def setup(_f, item):
            lab = label("", ["numeric"] if numeric else [], xalign=1.0 if numeric else 0.0)
            item.set_child(lab)

        def bind(_f, item):
            lab, r = item.get_child(), item.get_item().row
            lab.set_label(text(r))
            if warn is not None:
                (lab.add_css_class if warn(r) else lab.remove_css_class)("warning")
            lab.set_tooltip_text(tip(r) if tip else None)

        f.connect("setup", setup)
        f.connect("bind", bind)
        col = Gtk.ColumnViewColumn.new(title, f)
        col.set_sorter(Gtk.CustomSorter.new(lambda a, b, *_: _order(key(a.row), key(b.row))))
        col.set_resizable(True)
        col.set_expand(expand)
        self.view.append_column(col)
        return col

    def _col_job(self):
        f = Gtk.SignalListItemFactory()

        def setup(_f, item):
            box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
            box.append(label("", ellipsize=True))
            box.append(label("", ["caption", "dim-label"], ellipsize=True))
            item.set_child(box)

        def bind(_f, item):
            box, r = item.get_child(), item.get_item().row
            box.get_first_child().set_label(r["name"] or "job %d" % r["id"])
            src = SOURCE.get(r["source"], r["source"] or "")
            box.get_last_child().set_label(src + (" · from Claude" if r["claude"] else ""))
            box.set_tooltip_text(r["cmd"] or None)

        f.connect("setup", setup)
        f.connect("bind", bind)
        col = Gtk.ColumnViewColumn.new("Job", f)
        col.set_expand(True)
        col.set_resizable(True)
        col.set_sorter(Gtk.CustomSorter.new(
            lambda a, b, *_: _order((a.row["name"] or "").lower(), (b.row["name"] or "").lower())
            if (a.row["name"] or "") != (b.row["name"] or "") else Gtk.Ordering.EQUAL))
        self.view.append_column(col)

    def _col_result(self):
        f = Gtk.SignalListItemFactory()

        def setup(_f, item):
            item.set_child(Gtk.Box())

        def bind(_f, item):
            holder, r = item.get_child(), item.get_item().row
            child = holder.get_first_child()
            if child is not None:
                holder.remove(child)
            badge = state_badge(r["state"])
            if r["state"] == "failed" and r["exit_code"] is not None:
                badge.get_last_child().set_label("Failed (%d)" % r["exit_code"])
            holder.append(badge)

        f.connect("setup", setup)
        f.connect("bind", bind)
        col = Gtk.ColumnViewColumn.new("Result", f)
        col.set_sorter(Gtk.CustomSorter.new(lambda a, b, *_: _order(a.row["state"], b.row["state"])
                                            if a.row["state"] != b.row["state"] else Gtk.Ordering.EQUAL))
        self.view.append_column(col)

    # filtering ----------------------------------------------------------
    def _match(self, item) -> bool:
        r = item.row
        want = self.STATES[self.state.get_selected()].lower()
        if want != "all results" and r["state"] != want:
            return False
        q = self.search.get_text().strip().lower()
        if not q:
            return True
        return q in (r["name"] or "").lower() or q in (r["cmd"] or "").lower() or q == str(r["id"])

    def update(self, history: List[dict]) -> None:
        cfg = self.window.energy_cfg()
        sig = (cfg.get("energy_price"), cfg.get("currency")) + tuple(
            (r["id"], r["state"], r["peak_vram_mb"], r["mean_util"], r.get("energy_j")) for r in history)
        if sig != self.signature:
            self.signature = sig
            self.store.splice(0, self.store.get_n_items(), [JobItem(r) for r in history])
        self.stack.set_visible_child_name("list" if history else "empty")
        set_text(self.count, ("1 job" if len(history) == 1 else "%d jobs" % len(history)) if history else "")


# ============================================================= Profiles


class ProfilesPage(Gtk.Box):
    def __init__(self, window):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.window = window
        page = Adw.PreferencesPage()
        self.group = Adw.PreferencesGroup(
            title="Measured jobs",
            description="Results of `gpuq profile`: peak VRAM, GPU saturation, cores, RAM and runtime, with "
                        "the `gpuq run` flags they recommend.")
        page.add(self.group)
        self.rows = KeyedRows(self.group, self._make, self._update, lambda p: p["id"],
                              "No profiles yet. Measure a job with: gpuq profile -- python train.py --max-steps 20")
        self.append(page)
        page.set_vexpand(True)

    @staticmethod
    def flags(p: dict) -> str:
        if p["rec_vram_mb"]:
            out = "--vram %s --util %d" % (flag_size(p["rec_vram_mb"]), p["rec_util"] or 100)
        elif p.get("rec_cpus") is not None:
            out = "--no-gpu"
        else:
            return ""
        if p.get("rec_cpus") is not None:
            out += " --cpus %s" % cores(p["rec_cpus"], unit=False)
        if p.get("rec_mem_mb"):
            out += " --mem %s" % flag_size(p["rec_mem_mb"])
        if p["rec_time_s"]:
            out += " --time %s" % flag_dur(p["rec_time_s"])
        return out

    def _make(self, p: dict) -> Adw.ExpanderRow:
        row = Adw.ExpanderRow()
        row.set_use_markup(False)
        row.profile = p
        row.add_suffix(_flat_button("edit-copy-symbolic", "Copy recommended gpuq run flags",
                                    lambda: self.window.copy(self.flags(row.profile), "Copied gpuq run flags")))
        row.details = []
        return row

    def _update(self, row: Adw.ExpanderRow, p: dict) -> None:
        if row.details:
            return  # profiles never change once written
        row.profile = p
        try:
            argv = shlex.split(p["cmd"] or "")
        except ValueError:
            argv = (p["cmd"] or "").split()
        name = next((os.path.basename(a) for a in argv if a.endswith(".py")), argv[0] if argv else "?")
        row.set_title("#%d · %s" % (p["id"], name))
        bits = ["CPU only"] if not p.get("gpu", 1) else [
            "peak %s" % gb(p["peak_vram_mb"] or None),
            "p90 saturation %s" % ("—" if p["util_p90"] is None else "%d%%" % p["util_p90"])]
        if p.get("cpus_p90") is not None:
            bits.append("p90 %s" % cores(p["cpus_p90"]))
        bits += [dur(p["duration_s"]), ago(p["ts"])]
        if p["truncated"]:
            bits.append("stopped early")
        row.set_subtitle(" · ".join(bits))
        rows = [
            ("Command", p["cmd"] or "", True),
            ("Recommended", ("gpuq run %s -- <full command>" % self.flags(p)) if self.flags(p) else
             "no recommendation (the run never used the GPU)", True),
            ("Duration", "%s (startup %s, GPU phase %s)%s" % (
                dur(p["duration_s"]), dur(p["startup_s"]),
                dur((p["duration_s"] or 0) - (p["startup_s"] or 0)) if p["startup_s"] is not None else "—",
                " · stopped at --max-time" if p["truncated"] else ""), False),
            ("Peak VRAM", "%s whole process tree; torch reserved %s / allocated %s" % (
                gb(p["peak_vram_mb"] or None), gb(p["torch_reserved_mb"]), gb(p["torch_alloc_mb"])), False),
            ("GPU saturation", "—" if p["util_mean"] is None else "mean %d%%, p90 %d%%, max %d%%" % (
                p["util_mean"], p["util_p90"], p["util_max"]), False),
            ("Cores", "—" if p.get("cpus_mean") is None else "mean %s, p90 %s%s%s" % (
                cores(p["cpus_mean"], unit=False), cores(p["cpus_p90"], unit=False),
                ", %d threads at most" % p["threads"] if p.get("threads") else "",
                "; waited for a CPU %d%% of its ready time" % round(100 * p["cpu_wait"])
                if p.get("cpu_wait") is not None else ""), False),
            ("Peak RAM", "%s, private memory of the whole process tree" % gb(p.get("peak_mem_mb")), False),
            ("Thermals", "max %s, max %s%s" % (
                "—" if p["max_temp_c"] is None else fmt_temp(p["max_temp_c"]),
                "—" if p["max_power_w"] is None else "%d W" % p["max_power_w"],
                (" · clocks limited: " + ", ".join(THROTTLE.get(t, t) for t in p["throttle"].split(","))) if p["throttle"] else ""), False),
        ]
        if p["extrapolate"]:
            rows.append(("Extrapolated", "%s of the real run → %s" % (p["extrapolate"], dur(p["rec_time_s"] and p["rec_time_s"] / 1.2)), False))
        for title, value, mono in rows:
            r, _ = detail_row(title, value, monospace=mono)
            row.add_row(r)
            row.details.append(r)

    def update(self, profiles: List[dict]) -> None:
        self.rows.sync(profiles)


# =============================================================== Policy


class PolicyPage(Gtk.Box):
    """Scheduling policy (shared by every gpuq client) and installation health."""

    def __init__(self, window):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.window = window
        self._loading = False
        self._save_source = 0
        page = Adw.PreferencesPage()
        self.append(page)
        page.set_vexpand(True)

        g = Adw.PreferencesGroup(
            title="Scheduling policy",
            description="Shared by every gpuq client on this machine, saved to %s." % config.config_path())
        page.add(g)
        self.rows: Dict[str, Gtk.Widget] = {}

        def spin(key, title, subtitle, lo, hi, step, digits=0):
            r = Adw.SpinRow.new_with_range(lo, hi, step)
            r.set_title(title)
            r.set_subtitle(subtitle)
            r.set_digits(digits)
            r.connect("notify::value", self._changed)
            g.add(r)
            self.rows[key] = r

        spin("headroom_mb", "VRAM headroom (MB)", "Always kept free for the desktop and other programs", 0, 8192, 128)
        spin("util_cap", "Saturation budget (%)", "Running jobs' declared GPU use may add up to this", 10, 400, 5)
        spin("max_running", "Concurrent GPU jobs", "Most queued GPU jobs allowed to run at once", 1, 32, 1)
        spin("max_temp_c", "Thermal hold (°C)", "", 50, 100, 1)
        hold = self.rows["max_temp_c"]

        def hold_in_f(*_):
            hold.set_subtitle("At this temperature (%d °F) no new job starts next to running ones"
                              % c_to_f(hold.get_value()))
        hold.connect("notify::value", hold_in_f)
        hold_in_f()
        bf = Adw.SwitchRow(title="Backfill short jobs",
                           subtitle="Let a job jump ahead if it finishes before the blocked one could start")
        bf.connect("notify::active", self._changed)
        g.add(bf)
        self.rows["backfill"] = bf
        spin("poll_interval_s", "Poll interval (s)", "How often waiting jobs re-check the queue", 0.2, 10, 0.1, 1)
        gi_row = Adw.EntryRow(title="Frameworks gated at import (comma-separated)")
        gi_row.set_show_apply_button(True)
        gi_row.connect("apply", self._changed)
        g.add(gi_row)
        self.rows["gated_imports"] = gi_row
        reset = Adw.ActionRow(title="Restore defaults")
        rb = Gtk.Button(label="Restore", valign=Gtk.Align.CENTER)
        rb.connect("clicked", lambda *_: self._restore())
        reset.add_suffix(rb)
        g.add(reset)

        from ..host import ncpu
        from ..scheduler import CPU_SPARE

        cpu = Adw.PreferencesGroup(
            title="Cores and RAM",
            description="Every job needs them: a CPU-only job (gpuq run --no-gpu) only them. What programs outside "
                        "the queue use counts against them.")
        page.add(cpu)
        g, g_gpu = cpu, g
        spin("cpu_cap", "Cores for jobs", "Logical CPUs the queue may keep busy, outside programs included. "
             "0: all but %d (%d of %d here)" % (CPU_SPARE, max(1, ncpu() - CPU_SPARE), ncpu()), 0, ncpu(), 0.5, 1)
        spin("mem_headroom_mb", "RAM headroom (MB)", "Always kept free: a job that would eat into it waits",
             0, 262144, 512)
        g = g_gpu

        power = Adw.PreferencesGroup(
            title="Electricity",
            description="For the energy and cost of the GPU and of each job. Measured on the GPU board alone, not "
                        "the rest of the computer; a job's share is the GPU's energy while it ran, split with jobs "
                        "running beside it. Costs use the price set here, also for past jobs.")
        page.add(power)
        price = Adw.SpinRow.new_with_range(0, 10, 0.01)
        price.set_title("Price per kWh")
        price.set_subtitle("0 shows energy only")
        price.set_digits(3)
        price.connect("notify::value", self._changed)
        power.add(price)
        self.rows["energy_price"] = price
        cur = Adw.EntryRow(title="Currency symbol")
        cur.set_show_apply_button(True)
        cur.connect("apply", self._changed)
        power.add(cur)
        self.rows["currency"] = cur

        boot = Adw.PreferencesGroup(
            title="Sleep, shutdown and restart",
            description="Jobs waiting when the computer shuts down stay in the queue. Jobs that were running are "
                        "marked interrupted and not run again.")
        page.add(boot)
        hs = Adw.SwitchRow(title="Keep the computer awake while a job runs",
                           subtitle="Sleep chosen by hand still works; only sleeping on its own waits" if os.name == "nt"
                           else "Suspend, automatic or by hand, waits until running jobs end")
        hs.connect("notify::active", self._changed)
        boot.add(hs)
        self.rows["hold_sleep"] = hs
        sl = Adw.SwitchRow(title="Start waiting jobs when I log in",
                           subtitle="Off: after a restart the queue stays paused until you press Start")
        sl.connect("notify::active", self._changed)
        boot.add(sl)
        self.rows["start_at_login"] = sl

        self.health = Adw.PreferencesGroup(title="Installation",
                                           description="What makes every CUDA program go through the queue.")
        page.add(self.health)
        self.health_rows = {}
        from ..cli import install_checks

        rows = [(key, title) for key, title, *_ in install_checks()]
        for key, title in rows + [("claude", "Claude policy"), ("probe", "GPU telemetry"), ("db", "Queue database")]:
            r = Adw.ActionRow(title=title)
            r.set_use_markup(False)
            r.icon = Gtk.Image()
            r.add_prefix(r.icon)
            self.health.add(r)
            self.health_rows[key] = r
        self.health_rows["db"].add_suffix(_flat_button("folder-open-symbolic", "Open folder",
                                                       lambda: self.window.open_path(config.home())))
        self.load()

    def load(self) -> None:
        cfg = config.load()
        self._loading = True
        for key, row in self.rows.items():
            if isinstance(row, Adw.SpinRow):
                row.set_value(float(cfg[key]))
            elif isinstance(row, Adw.SwitchRow):
                row.set_active(bool(cfg[key]))
            elif isinstance(config.DEFAULTS[key], list):
                row.set_text(", ".join(cfg[key]))
            else:
                row.set_text(str(cfg[key]))
        self._loading = False

    def _changed(self, *_):
        if self._loading:
            return
        if self._save_source:
            GLib.source_remove(self._save_source)
        self._save_source = GLib.timeout_add(600, self._save)

    def _save(self) -> bool:
        self._save_source = 0
        cfg = config.load()
        for key, row in self.rows.items():
            if isinstance(row, Adw.SpinRow):
                cfg[key] = float(row.get_value()) if isinstance(config.DEFAULTS[key], float) else int(row.get_value())
            elif isinstance(row, Adw.SwitchRow):
                cfg[key] = row.get_active()
            elif isinstance(config.DEFAULTS[key], list):
                cfg[key] = [x.strip() for x in row.get_text().split(",") if x.strip()]
            else:
                cfg[key] = row.get_text().strip()
        before = bool(config.load().get("start_at_login"))
        try:
            config.save(cfg)
            self._sync_autostart(before, bool(cfg["start_at_login"]))
            self.window.toast("Policy saved. It applies to every gpuq client.")
        except OSError as e:
            self.window.toast("Could not save policy: %s" % e)
        return False

    @staticmethod
    def _sync_autostart(before: bool, now: bool) -> None:
        """Add or remove the login entry that starts the queue after a restart."""
        from ..cli import autostart_enabled, set_autostart

        if now != before or now != autostart_enabled():
            set_autostart(now)

    KEEP_ON_RESTORE = ("energy_price", "currency", "start_at_login", "hold_sleep")  # not scheduling policy

    def _restore(self) -> None:
        try:
            cfg = config.load()
            config.save(dict(config.DEFAULTS, **{k: cfg[k] for k in self.KEEP_ON_RESTORE}))
        except OSError as e:
            self.window.toast("Could not save policy: %s" % e)
            return
        self.load()
        self.window.toast("Policy restored to defaults")

    def update_health(self, st: Optional[dict]) -> None:
        from ..cli import _file_has, install_checks

        claude_md = os.path.join(os.path.expanduser("~"), ".claude", "CLAUDE.md")
        checks = {key: (ok, good, bad) for key, _title, ok, good, bad in install_checks()}
        checks["claude"] = (_file_has(claude_md, "gpuq"), "%s tells every Claude session to measure, then queue"
                            % claude_md, "%s has no GPU policy" % claude_md)
        if st:
            g = st["gpu"]
            ok = g["source"] in ("nvml", "nvidia-smi", "fake")
            checks["probe"] = (ok, "%s via %s%s" % (g["name"], g["source"],
                                                    ", per-process utilization" if g.get("per_process_util") else ""),
                               g.get("probe_error") or "No GPU telemetry")
        checks["db"] = (os.path.exists(config.db_path()), config.db_path(), "Not created yet")
        for key, (ok, good, bad) in checks.items():
            r = self.health_rows[key]
            r.icon.set_from_icon_name("object-select-symbolic" if ok else "dialog-warning-symbolic")
            for c in ("success", "warning"):
                r.icon.remove_css_class(c)
            r.icon.add_css_class("success" if ok else "warning")
            if r.get_subtitle() != (good if ok else bad):
                r.set_subtitle(good if ok else bad)
