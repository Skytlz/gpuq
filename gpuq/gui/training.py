"""Job details → Training: the training curves a job records, read by gpuq/curves.py from
its TensorBoard event files and the files of ``gpuq.metrics.log()``.

Tags are grouped as TensorBoard groups them (``timeseries.group_tags``), one collapsible
group each; a group's charts are made when it is first opened, so a job with many tags
opens as fast as one with few. Files are read on a thread of their own (the first read
of a big file takes seconds), every few seconds while the job runs.
"""

from __future__ import annotations

import os
import threading
from typing import Dict, List, Optional

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Gio, GLib, Gtk, Pango  # noqa: E402

from ..curves import MAX_SMOOTHING, Curves, Snapshot, add_tb, job_sources  # noqa: E402
from .charts import StepChart  # noqa: E402
from .timeseries import SmoothedCurve, fmt_count, group_tags, group_title, training_summary  # noqa: E402
from .widgets import ChartCard, label, set_text  # noqa: E402

LIVE = ("running", "waiting")
DEFAULT_SMOOTHING = 0.6  # TensorBoard's
MAX_REMEMBERED = 300  # group names whose open/closed state is kept in the prefs


def smoothing_pref(prefs: dict) -> float:
    try:
        w = float(prefs.get("curve_smoothing", DEFAULT_SMOOTHING))
    except (TypeError, ValueError):
        return DEFAULT_SMOOTHING
    return min(max(w, 0.0), MAX_SMOOTHING) if w == w else DEFAULT_SMOOTHING


def fmt_weight(w: float) -> str:
    """0.6 -> "0.60", 0.995 -> "0.995"."""
    s = "%.3f" % w
    return s[:-1] if s.endswith("0") else s


class _Curve:
    """One tag's chart card."""

    def __init__(self, tag: str, title: str):
        self.tag = tag
        self.data = SmoothedCurve()
        self.chart = StepChart("%s by training step" % tag)
        self.card = ChartCard(title, self.chart, readout_below=True)  # (tags can be long)
        self.card.title.set_ellipsize(Pango.EllipsizeMode.END)
        self.card.title.set_max_width_chars(28)  # a long tag can't widen every card of the grid
        self.card.title.set_tooltip_text(tag)
        self.child = Gtk.FlowBoxChild(focusable=False)
        self.child.set_child(self.card)

    def update(self, points, weight: float) -> None:
        d = self.data
        if d.update(points, weight):
            self.chart.set_curve(d.steps, d.raw, d.smoothed if d.weight > 0 else None)
            self.card.set_default_readout(self.chart.last_text())


class _Group:
    """The tags before one "/": an expander holding a grid of their charts. The charts are
    made when the group is first opened, and only for the tags the filter shows."""

    def __init__(self, section: "TrainingSection", name: str):
        self.section, self.name = section, name
        self.tags: List[str] = []
        self.shown: List[str] = []  # the tags the filter lets through
        self.curves: Dict[str, _Curve] = {}  # the charts made so far
        self.flow: Optional[Gtk.FlowBox] = None
        head = Gtk.Box(spacing=8)
        self.title = label("", ["heading"])
        self.count = label("", ["dim-label", "numeric"])
        head.append(self.title)
        head.append(self.count)
        self.expander = Gtk.Expander(label_widget=head)
        self.expander.connect("notify::expanded", self._on_expanded)

    def _on_expanded(self, *_):
        self.sync()
        self.section.group_toggled()

    def chart_title(self, tag: str) -> str:
        return tag[len(self.name) + 1:] if self.name and tag.startswith(self.name + "/") else tag

    def sync(self) -> None:
        """Counts, and the charts of an open group: made, shown or hidden by the filter, in
        tag order, with the data of the moment."""
        n, shown = len(self.tags), len(self.shown)
        set_text(self.count, str(n) if shown == n else "%d of %d" % (shown, n))
        self.expander.update_property([Gtk.AccessibleProperty.LABEL], ["%s, %s chart%s" % (
            self.title.get_label(), str(n) if shown == n else "%d of %d" % (shown, n), "" if n == 1 else "s")])
        if not self.expander.get_expanded():
            return
        if self.flow is None:
            self.flow = Gtk.FlowBox(selection_mode=Gtk.SelectionMode.NONE, homogeneous=True, column_spacing=12,
                                    row_spacing=12, max_children_per_line=2, min_children_per_line=1, margin_top=10,
                                    margin_bottom=8)
            self.expander.set_child(self.flow)
        for tag in [t for t in self.curves if t not in self.tags]:  # gone (its files were read again)
            self.flow.remove(self.curves.pop(tag).child)
        shown = set(self.shown)
        built = 0
        for tag in self.tags:
            c = self.curves.get(tag)
            if c is None and tag in shown:
                c = self.curves[tag] = _Curve(tag, self.chart_title(tag))
                self.flow.insert(c.child, built)
            if c is None:
                continue
            if c.child.get_index() != built:  # (a tag that came later sorts before others)
                self.flow.remove(c.child)
                self.flow.insert(c.child, built)
            built += 1
            c.child.set_visible(tag in shown)
            if tag in shown:
                c.update(self.section.snap.series(tag), self.section.weight)


class TrainingSection(Gtk.Box):
    """Job details → Training: the job's curves, or how it can get some (Add Folder…).
    Hidden for a job that ended without starting."""

    REFRESH_S = 5

    def __init__(self, window, job: dict):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        self.window = window
        self.curves = Curves(job["id"], job.get("start_ts"), job.get("end_ts"))
        self.state = job["state"]
        self.cwd = job.get("cwd")
        self.snap = Snapshot()  # the data on screen
        self.weight = smoothing_pref(window.prefs)
        self.groups: Dict[str, _Group] = {}
        self.order: List[str] = []  # group names, as shown
        self.query = ""
        self._sources = None
        self._timer = self._smooth_timer = 0
        self._busy = self._again = self._closed = self._syncing = False
        self.on_found = None  # called once, when the job turns out to have curves
        self._update_visible(job)

        head = Gtk.Box(spacing=12)
        intro = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2, hexpand=True)
        intro.append(label("Training", ["title-4"]))
        self.sub = label("", ["dim-label"], wrap=True)
        intro.append(self.sub)
        head.append(intro)
        self.add_button = Gtk.Button(label="Add Folder…", valign=Gtk.Align.CENTER,
                              tooltip_text="Add a folder of TensorBoard logs this job wrote, for logs gpuq didn't "
                                           "find on its own")
        self.add_button.add_css_class("flat")
        self.add_button.connect("clicked", self._on_add)
        head.append(self.add_button)
        self.files = Gtk.MenuButton(label="Files", valign=Gtk.Align.CENTER,
                                    tooltip_text="The files these curves are read from")
        self.files.add_css_class("flat")
        self.files.update_property([Gtk.AccessibleProperty.LABEL], ["Files the training curves are read from"])
        self.files_list = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12, margin_top=6, margin_bottom=6,
                                  margin_start=6, margin_end=6)
        pop = Gtk.Popover()
        pop.set_child(self.files_list)
        self.files.set_popover(pop)
        head.append(self.files)
        self.append(head)
        self.added = label("", ["caption"], wrap=True)  # what Add Folder… did
        self.added.set_visible(False)
        self.append(self.added)
        self.empty = label("TensorBoard writers a job opens are found on their own. For other logs (TensorFlow, "
                           "Keras, or a job from before gpuq looked for writers), add their folder.", ["dim-label"],
                           wrap=True)
        self.empty.set_visible(False)
        self.append(self.empty)

        # one row of controls above every chart they scope
        controls = self.controls = Gtk.Box(spacing=18)  # stacked by the dialog's narrow breakpoint
        self.filter = Gtk.SearchEntry(placeholder_text="Filter by tag", hexpand=True, valign=Gtk.Align.CENTER)
        self.filter.update_property([Gtk.AccessibleProperty.LABEL], ["Filter the training charts by tag"])
        self.filter.connect("search-changed", self._on_filter)
        self.filter.connect("stop-search", lambda e: e.set_text(""))
        controls.append(self.filter)
        smoothing = Gtk.Box(spacing=6)
        self.scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0, MAX_SMOOTHING, 0.01)
        self.scale.set_digits(3)
        self.scale.set_value(self.weight)
        self.scale.set_draw_value(True)
        self.scale.set_value_pos(Gtk.PositionType.RIGHT)
        self.scale.set_format_value_func(lambda _s, v: fmt_weight(v))
        self.scale.set_size_request(140, -1)
        self.scale.set_tooltip_text("Averages each curve over the steps before, as TensorBoard does; 0 shows the "
                                    "values as they are. The values themselves stay as a faint line.")
        self.scale.update_property([Gtk.AccessibleProperty.LABEL], ["Smoothing"])
        self.scale.connect("value-changed", self._on_smoothing)
        smoothing.append(Gtk.Label(label="Smoothing", mnemonic_widget=self.scale))
        smoothing.append(self.scale)
        controls.append(smoothing)
        self.append(controls)

        self.box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.append(self.box)
        self.note = label("", ["dim-label"], wrap=True)
        self.note.set_visible(False)
        self.append(self.note)
        for w in (self.files, self.controls, self.box):  # until there are curves
            w.set_visible(False)

    def _update_visible(self, job: dict) -> None:
        self.set_visible(job.get("start_ts") is not None or job["state"] in LIVE)

    # -------------------------------------------------------------- reading
    def start(self) -> None:
        self._refresh(first=True)
        if self.state in LIVE:
            self._timer = GLib.timeout_add_seconds(self.REFRESH_S, self._tick)

    def stop(self) -> None:
        """The dialog closed: no more reading."""
        self._closed = True
        for t in (self._timer, self._smooth_timer):
            if t:
                GLib.source_remove(t)
        self._timer = self._smooth_timer = 0

    def set_job(self, row: dict) -> None:
        """The job's row of the moment: its start and end times go to the reader; once it
        has ended, the curves are read one last time and no more."""
        self.curves.start_ts, self.curves.end_ts = row.get("start_ts"), row.get("end_ts")
        self._update_visible(row)
        state, self.state = self.state, row["state"]
        if self._closed or state == self.state:
            return
        if self.state in LIVE:
            if not self._timer:
                self._timer = GLib.timeout_add_seconds(self.REFRESH_S, self._tick)
        elif self._timer:
            GLib.source_remove(self._timer)
            self._timer = 0
            self._refresh()

    def _tick(self) -> bool:
        self._refresh()
        return True

    def _refresh(self, first: bool = False) -> None:
        """Read what is new, on a thread of its own (not the poller's: a big file's first
        read must not hold up the queue's updates)."""
        if self._busy:
            self._again = True  # once this one is done
            return
        self._busy = True
        curves = self.curves

        def work():
            if first:  # say so if reading takes a while
                found = job_sources(curves.job_id, curves.start_ts, curves.end_ts)
                if found:
                    GLib.timeout_add(400, self._reading, found)
            try:
                curves.refresh()
            except Exception:  # (refresh() handles missing and unreadable files itself)
                pass
            GLib.idle_add(self._refreshed)

        threading.Thread(target=work, name="gpuq-curves-%d" % curves.job_id, daemon=True).start()

    def _reading(self, found) -> bool:
        if not self._closed and self.snap.generation == 0 and self._busy:
            n = len(found)
            set_text(self.sub, "Reading %d file%s…" % (n, "" if n == 1 else "s"))
            self.empty.set_visible(False)
        return False

    def _refreshed(self) -> bool:
        self._busy = False
        if self._closed:
            return False
        self._show(self.curves.snapshot())
        if self._again:
            self._again = False
            self._refresh()
        return False

    def _show(self, snap: Snapshot) -> None:
        sources = snap.sources()
        for w in (self.files, self.controls, self.box):
            w.set_visible(bool(sources))
        self.empty.set_visible(not sources)
        if not sources:
            set_text(self.sub, "No training curves recorded for this job.")
            self.note.set_visible(False)
            return
        if self.on_found is not None:
            found, self.on_found = self.on_found, None
            found()
        set_text(self.sub, training_summary(sources, snap.last_step, snap.last_wall))
        if sources != self._sources:
            self._sources = sources
            self._fill_files(sources)
        if snap.generation != self.snap.generation:
            self.snap = snap
            self._layout(snap.tags())

    def _fill_files(self, sources) -> None:
        while self.files_list.get_first_child() is not None:
            self.files_list.remove(self.files_list.get_first_child())
        for s in sources:
            row = Gtk.Box(spacing=10)
            icon = Gtk.Image.new_from_icon_name("text-x-generic-symbolic" if s.exists else "dialog-warning-symbolic")
            icon.set_valign(Gtk.Align.START)
            if not s.exists:
                icon.add_css_class("warning")
            row.append(icon)
            col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2, hexpand=True)
            path = label(s.path, ["caption"], wrap=True)
            path.set_max_width_chars(64)
            col.append(path)
            info = ["TensorBoard event file" if s.kind == "tb" else "gpuq.metrics.log() file"]
            if s.label:
                info.append("tags shown under %s/" % s.label)
            info.append("not found" if not s.exists else
                        "%s value%s" % (fmt_count(s.points), "" if s.points == 1 else "s"))
            col.append(label(" · ".join(info), ["caption", "dim-label"]))
            row.append(col)
            folder = os.path.dirname(s.path)
            if os.path.isdir(folder):
                b = Gtk.Button(icon_name="folder-open-symbolic", valign=Gtk.Align.CENTER, tooltip_text="Open its folder")
                b.add_css_class("flat")
                b.update_property([Gtk.AccessibleProperty.LABEL], ["Open the folder of %s" % os.path.basename(s.path)])
                b.connect("clicked", lambda _b, f=folder: (self.files.popdown(), self.window.open_path(f)))
                row.append(b)
            self.files_list.append(row)

    # ----------------------------------------------------------- add folder
    def _on_add(self, _button) -> None:
        start = self.cwd if self.cwd and os.path.isdir(self.cwd) else os.path.expanduser("~")
        dlg = Gtk.FileDialog(title="TensorBoard Folder", initial_folder=Gio.File.new_for_path(start))

        def done(d, res):
            try:
                f = d.select_folder_finish(res)
            except GLib.Error:
                return
            if f is not None and f.get_path():
                self.add_folder(f.get_path())

        dlg.select_folder(self.get_root() or self.window, None, done)

    def add_folder(self, path: str) -> None:
        """Add the TensorBoard logs in ``path`` to the job (curves.add_tb), on a thread of its
        own (a big folder takes a while to look through), then say what was added."""
        c = self.curves
        self._say("Looking through %s…" % path)

        def work():
            try:
                res, err = add_tb(c.job_id, path, c.start_ts, c.end_ts), None
            except OSError as e:
                res, err = None, (e.args[0] if len(e.args) == 1 else str(e))
            GLib.idle_add(self._folder_added, path, res, err)

        threading.Thread(target=work, name="gpuq-add-tb-%d" % c.job_id, daemon=True).start()

    def _folder_added(self, path: str, res, err) -> bool:
        if self._closed:
            return False
        name = "“%s”" % (os.path.basename(path.rstrip("/\\")) or path)
        if err:
            self._say("Couldn't add %s: %s." % (name, err), warning=True)
            return False
        counted, total = res
        if counted or self.curves.start_ts is None:
            if self.curves.start_ts is None:
                self._say("Added %s: its TensorBoard files will count from when the job starts." % name)
            else:
                self._say("Added %s: %s from this job's run." % (name, (
                    "%d TensorBoard file%s" % (counted, "" if counted == 1 else "s") if counted == total else
                    "%d of its %d TensorBoard files %s" % (counted, total, "is" if counted == 1 else "are"))))
            self._refresh()
        elif total:
            self._say("Nothing added: %s while this job ran." % (
                "the TensorBoard file in %s wasn't written" % name if total == 1 else
                "none of the %d TensorBoard files in %s was written" % (total, name)), warning=True)
        else:
            self._say("Nothing added: %s holds no TensorBoard files (events.out.tfevents.*)." % name, warning=True)
        return False

    def _say(self, text: str, warning: bool = False) -> None:
        set_text(self.added, text)
        (self.added.add_css_class if warning else self.added.remove_css_class)("warning")
        self.added.set_visible(True)

    # --------------------------------------------------------------- groups
    def _layout(self, tags: List[str]) -> None:
        """Group the tags: groups that are new get their remembered state (or the
        default), the others keep theirs; the open ones get the new data."""
        grouped = group_tags(tags)
        names = [name for name, _tags in grouped]
        new = []
        for name, group_tags_ in grouped:
            g = self.groups.get(name)
            if g is None:
                g = self.groups[name] = _Group(self, name)
                new.append(g)
            set_text(g.title, group_title(name, len(grouped)))
            g.tags = group_tags_
        for name in [n for n in self.groups if n not in names]:
            self.box.remove(self.groups.pop(name).expander)
        prev = None
        for name in names:
            w = self.groups[name].expander
            if w.get_parent() is None:
                self.box.append(w)
            self.box.reorder_child_after(w, prev)
            prev = w
        self.order = names
        self._filter(new)

    def _wanted_open(self, name: str, remembered: dict, known: bool) -> bool:
        if self.query:
            return bool(self.groups[name].shown)  # every group with a match
        if known:
            return bool(remembered.get(name, False))
        return name == self.order[0]  # nothing remembered for this job's groups: the first one

    def _filter(self, reset) -> None:
        """Apply the filter: groups without a match hidden; the groups in ``reset`` opened
        or closed as they should be (open if they have a match while filtering, else as
        remembered); every open group's charts brought up to date."""
        q = self.query
        remembered = self._remembered()
        known = any(name in remembered for name in self.order)
        self._syncing = True
        try:
            for name in self.order:
                g = self.groups[name]
                g.shown = [t for t in g.tags if q in t.lower()] if q else list(g.tags)
                g.expander.set_visible(bool(g.shown))
                if g in reset:
                    g.expander.set_expanded(self._wanted_open(name, remembered, known))
                g.sync()
        finally:
            self._syncing = False
        if not self.order:
            set_text(self.note, "Nothing recorded yet.")
        elif not any(self.groups[n].shown for n in self.order):
            set_text(self.note, "No chart matches “%s”." % self.filter.get_text().strip())
        self.note.set_visible(not any(self.groups[n].shown for n in self.order))

    def _on_filter(self, entry: Gtk.SearchEntry) -> None:
        q = entry.get_text().strip().lower()
        if q != self.query:
            self.query = q
            self._filter([self.groups[n] for n in self.order])

    def group_toggled(self) -> None:
        """A group was opened or closed: by the user (not by the filter), remember which
        groups are open."""
        if self._syncing or self.query:
            return
        groups = dict(self._remembered())
        for name in self.order:
            groups.pop(name, None)  # (back in at the end: the newest are kept)
            groups[name] = self.groups[name].expander.get_expanded()
        while len(groups) > MAX_REMEMBERED:
            groups.pop(next(iter(groups)))
        self._save(curve_groups=groups)

    def _remembered(self) -> dict:
        groups = self.window.prefs.get("curve_groups")
        return groups if isinstance(groups, dict) else {}

    # ------------------------------------------------------------ smoothing
    def _on_smoothing(self, scale: Gtk.Scale) -> None:
        self.weight = min(max(round(scale.get_value(), 3), 0.0), MAX_SMOOTHING)
        if self._smooth_timer:
            GLib.source_remove(self._smooth_timer)
        self._smooth_timer = GLib.timeout_add(120, self._smoothing_done)  # once the slider rests

    def _smoothing_done(self) -> bool:
        self._smooth_timer = 0
        for name in self.order:
            self.groups[name].sync()
        self._save(curve_smoothing=self.weight)
        return False

    def _save(self, **prefs) -> None:
        from .dialogs import save_prefs

        self.window.prefs.update(prefs)
        try:
            save_prefs(self.window.prefs)
        except OSError:
            pass  # a preference that isn't kept is no reason to complain
