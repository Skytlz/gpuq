"""Reusable UI pieces: formatting, stat tiles, chart cards, keyed row lists."""

from __future__ import annotations

import time
from typing import Callable, Dict, Hashable, Iterable, List, Optional, Tuple

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gtk, Pango  # noqa: E402

from .charts import RGBA, Swatch  # noqa: E402

# ---------------------------------------------------------------- formatting


def gb(mb: Optional[float]) -> str:
    if mb is None:
        return "—"
    return "%.1f GB" % (mb / 1024) if mb >= 1024 else "%d MB" % round(mb)


def cores(n: Optional[float], unit: bool = True) -> str:
    """4 -> '4 cores', 1 -> '1 core', 1.5 -> '1.5 cores' (``unit`` False: the number alone)."""
    from ..units import fmt_cpus

    if n is None:
        return "—"
    text = fmt_cpus(n)
    return text if not unit else "%s core%s" % (text, "" if text == "1" else "s")


def dur(s: Optional[float]) -> str:
    if s is None:
        return "—"
    s = int(round(max(0.0, s)))
    if s < 60:
        return "%d s" % s
    if s < 3600:
        return "%d min %02d s" % (s // 60, s % 60) if s < 600 else "%d min" % round(s / 60)
    return "%d h %02d min" % (s // 3600, (s % 3600) // 60)


def ago(ts: Optional[float]) -> str:
    if not ts:
        return "—"
    d = time.time() - ts
    if d < 45:
        return "just now"
    if d < 3600:
        return "%d min ago" % max(1, round(d / 60))
    if d < 86400:
        return "%d h ago" % round(d / 3600)
    return time.strftime("%b %d, %H:%M", time.localtime(ts))


def clock(ts: Optional[float]) -> str:
    return time.strftime("%b %d %H:%M:%S", time.localtime(ts)) if ts else "—"


SOURCE = {"run": "gpuq run", "profile": "gpuq profile", "guard": "auto-queued at CUDA start"}

STATE = {  # result -> (icon, label, css class)
    "done": ("object-select-symbolic", "Done", "success"),
    "failed": ("dialog-error-symbolic", "Failed", "error"),
    "cancelled": ("process-stop-symbolic", "Cancelled", "dim-label"),
    "lost": ("dialog-warning-symbolic", "Lost", "warning"),
    "interrupted": ("system-shutdown-symbolic", "Interrupted", "warning"),
    "running": ("media-playback-start-symbolic", "Running", "accent"),
    "waiting": ("content-loading-symbolic", "Waiting", "dim-label"),
}


def label(text: str = "", css: Iterable[str] = (), xalign: float = 0.0, wrap: bool = False,
          ellipsize: bool = False, selectable: bool = False) -> Gtk.Label:
    lab = Gtk.Label(label=text, xalign=xalign)
    for c in css:
        lab.add_css_class(c)
    if wrap:
        lab.set_wrap(True)
        lab.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
    if ellipsize:
        lab.set_ellipsize(Pango.EllipsizeMode.END)
    lab.set_selectable(selectable)
    return lab


def state_badge(state: str) -> Gtk.Box:
    icon, text, css = STATE.get(state, ("dialog-question-symbolic", state.title(), "dim-label"))
    box = Gtk.Box(spacing=6)
    img = Gtk.Image.new_from_icon_name(icon)
    box.append(img)
    box.append(label(text))
    box.add_css_class(css)
    return box


def set_text(lab: Gtk.Label, text: str) -> None:
    if lab.get_label() != text:
        lab.set_label(text)


# ---------------------------------------------------------------- stat tile


class StatTile(Gtk.Box):
    """label · value (proportional figures) · context line (with optional status icon)."""

    def __init__(self, title: str):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        self.add_css_class("card")
        self.add_css_class("stat-tile")
        self.title = label(title, ["caption-heading", "dim-label"])
        self.value = label("—", ["stat-value"])
        ctx = Gtk.Box(spacing=4)
        self.icon = Gtk.Image()
        self.icon.set_visible(False)
        self.context = label("", ["caption", "dim-label"], ellipsize=True)
        self.context.set_max_width_chars(16)  # caps the natural width only; full text in the tooltip
        self.context.set_hexpand(True)  # ...while still using all the width the tile gets
        ctx.append(self.icon)
        ctx.append(self.context)
        for w in (self.title, self.value, ctx):
            self.append(w)

    def update(self, value: str, context: str, status_icon: Optional[str] = None, status_css: str = "warning") -> None:
        set_text(self.value, value)
        set_text(self.context, context)
        self.context.set_tooltip_text(context or None)
        self.icon.set_visible(bool(status_icon))
        if status_icon:
            self.icon.set_from_icon_name(status_icon)
            for c in ("warning", "error", "success"):
                self.icon.remove_css_class(c)
            self.icon.add_css_class(status_css)


# ---------------------------------------------------------------- legend


def legend(items: List[Tuple[Callable[[], RGBA], str, str]], shape: str = "box") -> Tuple[Gtk.FlowBox, List[Gtk.Label]]:
    """Legend entries: swatch + name + figure. Returns the box and the figure labels."""
    box = Gtk.FlowBox(selection_mode=Gtk.SelectionMode.NONE, column_spacing=18, row_spacing=4,
                      max_children_per_line=8, homogeneous=False)
    figures = []
    for rgba_fn, name, figure in items:
        entry = Gtk.Box(spacing=6)
        entry.append(Swatch(rgba_fn, shape))
        entry.append(label(name, ["caption"]))
        fig = label(figure, ["caption-heading", "numeric"])
        entry.append(fig)
        figures.append(fig)
        child = Gtk.FlowBoxChild(focusable=False)
        child.set_child(entry)
        box.append(child)
    return box, figures


class ChartCard(Gtk.Box):
    """Card: title, a readout line (crosshair value, else a default caption), chart, legend.
    The readout is right of the title, or under it with ``readout_below`` (long titles)."""

    def __init__(self, title: str, chart, legend_items=None, legend_shape: str = "line", readout_below: bool = False):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.add_css_class("card")
        self.add_css_class("chart-card")
        head = Gtk.Box(spacing=8) if not readout_below else Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        self.title = label(title, ["heading"])
        head.append(self.title)
        self.readout = label("", ["caption", "numeric", "dim-label"], xalign=0.0 if readout_below else 1.0,
                             ellipsize=True)
        # Ask for no width, whatever the text, and fill what the card gets. The text
        # changes as the pointer moves: if it asked for its width, a long crosshair
        # readout could flow the chart grid to one column, which moves the chart from
        # under the pointer, which shortens the readout, which flows it back, and so on.
        self.readout.set_max_width_chars(1)
        self.readout.set_hexpand(True)
        head.append(self.readout)
        self.append(head)
        self.chart = chart
        self.default_readout = ""
        chart.on_cursor = self._on_cursor
        self.append(chart)
        self.figures: List[Gtk.Label] = []
        if legend_items:
            box, self.figures = legend(legend_items, legend_shape)
            self.append(box)

    def _on_cursor(self, text: Optional[str]) -> None:
        set_text(self.readout, text or self.default_readout)
        if text:
            self.readout.remove_css_class("dim-label")
        else:
            self.readout.add_css_class("dim-label")

    def set_default_readout(self, text: str) -> None:
        self.default_readout = text
        if self.chart.cursor is None:
            set_text(self.readout, text)


# ---------------------------------------------------------------- keyed rows


class KeyedRows:
    """Keeps an Adw.PreferencesGroup in sync with keyed data without rebuilding
    rows (expanded state, focus and scroll position survive refreshes)."""

    def __init__(self, group: Adw.PreferencesGroup, make: Callable[[dict], Gtk.Widget],
                 update: Callable[[Gtk.Widget, dict], None], key: Callable[[dict], Hashable],
                 placeholder: str):
        self.group, self.make, self.update, self.key = group, make, update, key
        self.rows: Dict[Hashable, Gtk.Widget] = {}
        self.order: List[Hashable] = []
        self.placeholder = Adw.ActionRow(title=placeholder)
        self.placeholder.add_css_class("dim-label")
        self.group.add(self.placeholder)
        self.showing_placeholder = True

    def sync(self, items: List[dict]) -> None:
        keys = [self.key(it) for it in items]
        if not items and not self.showing_placeholder:
            for row in self.rows.values():
                self.group.remove(row)
            self.rows, self.order = {}, []
            self.group.add(self.placeholder)
            self.showing_placeholder = True
            return
        if items and self.showing_placeholder:
            self.group.remove(self.placeholder)
            self.showing_placeholder = False
        for k in list(self.rows):
            if k not in keys:
                self.group.remove(self.rows.pop(k))
        for k, it in zip(keys, items):
            if k not in self.rows:
                self.rows[k] = self.make(it)
            self.update(self.rows[k], it)
        if keys != self.order:
            for k in self.order:
                if k in self.rows:
                    self.group.remove(self.rows[k])
            for k in keys:
                if self.rows[k].get_parent() is not None:
                    self.group.remove(self.rows[k])
                self.group.add(self.rows[k])
            self.order = keys


def detail_row(title: str, value: str = "", monospace: bool = False) -> Tuple[Adw.ActionRow, Gtk.Label]:
    """A row whose value is selectable, wrapping text (commands, paths)."""
    row = Adw.ActionRow(title=title)
    row.set_use_markup(False)
    val = label(value, ["monospace"] if monospace else [], wrap=True, selectable=True)
    val.set_hexpand(True)
    val.set_xalign(1.0)
    val.set_max_width_chars(60)
    row.add_suffix(val)
    return row, val
