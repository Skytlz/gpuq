"""Dialogs: job details with usage charts, queue-a-job, app preferences."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from typing import List, Optional

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gio, GLib, Gtk  # noqa: E402

from .. import config  # noqa: E402
from ..units import parse_duration_s, parse_size_mb, parse_util  # noqa: E402
from .charts import Series, TimeChart, color  # noqa: E402
from .poller import load_samples  # noqa: E402
from .widgets import SOURCE, ChartCard, StatTile, clock, detail_row, dur, gb, label  # noqa: E402
from ..energy import fmt_cost, fmt_energy  # noqa: E402

# ------------------------------------------------------------- app prefs

PREFS_DEFAULTS = {"refresh_s": 1.0, "notify": True,
                  "chart_range": 300, "chart_jobs": True,  # the Monitor page's range and job overlay
                  "cost_range": 1}  # ...and its electricity chart's, in days (1: the last 24 h by hour)


def prefs_path() -> str:
    return os.path.join(config.home(), "gui.json")


def load_prefs() -> dict:
    p = dict(PREFS_DEFAULTS)
    try:
        with open(prefs_path()) as f:
            p.update({k: v for k, v in json.load(f).items() if k in PREFS_DEFAULTS})
    except (OSError, ValueError):
        pass
    return p


def save_prefs(p: dict) -> None:
    config.ensure_home()
    with open(prefs_path(), "w") as f:
        json.dump(p, f, indent=2)


class PrefsDialog(Adw.PreferencesDialog):
    def __init__(self, window):
        super().__init__(title="Preferences")
        self.window = window
        page = Adw.PreferencesPage(title="App", icon_name="preferences-system-symbolic")
        g = Adw.PreferencesGroup(title="This app",
                                 description="Settings for this window only. The queue policy is on the Policy page.")
        self.refresh = Adw.SpinRow.new_with_range(0.5, 10, 0.5)
        self.refresh.set_digits(1)
        self.refresh.set_title("Refresh every (seconds)")
        self.refresh.set_value(window.prefs["refresh_s"])
        self.notify = Adw.SwitchRow(title="Notify when jobs finish",
                                    subtitle="Desktop notification when a queued job ends while this window is in the background")
        self.notify.set_active(window.prefs["notify"])
        g.add(self.refresh)
        g.add(self.notify)
        page.add(g)
        self.add(page)
        self.refresh.connect("notify::value", self._save)
        self.notify.connect("notify::active", self._save)

    def _save(self, *_):
        self.window.prefs.update(refresh_s=float(self.refresh.get_value()), notify=self.notify.get_active())
        self.window.poller.interval = self.window.prefs["refresh_s"]
        try:
            save_prefs(self.window.prefs)
        except OSError:
            pass


# ----------------------------------------------------------- job details


class JobDetailsDialog(Adw.Dialog):
    """One job: outcome, measured usage over its run, and every detail."""

    def __init__(self, window, job: dict):
        super().__init__(title="Job %d · %s" % (job["id"], job["name"] or ""), content_width=820, content_height=760)
        self.window, self.job = window, job
        self._timer = 0
        tv = Adw.ToolbarView()
        tv.add_top_bar(Adw.HeaderBar())
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16, margin_top=12, margin_bottom=24,
                      margin_start=18, margin_end=18)

        tiles = Gtk.FlowBox(selection_mode=Gtk.SelectionMode.NONE, homogeneous=True, column_spacing=12,
                            row_spacing=12, max_children_per_line=5, min_children_per_line=2)
        self.t_result, self.t_runtime = StatTile("Result"), StatTile("Runtime")
        self.t_vram, self.t_util = StatTile("Peak VRAM"), StatTile("Average GPU use")
        self.t_energy = StatTile("Energy")
        for t in (self.t_result, self.t_runtime, self.t_vram, self.t_util, self.t_energy):
            child = Gtk.FlowBoxChild(focusable=False)
            child.set_child(t)
            tiles.append(child)
        box.append(tiles)

        self.c_vram = TimeChart("VRAM of this job over its run", lambda v: "%g GB" % round(v, 1),
                                axis_mode="elapsed", gap_s=12, height=160)
        self.c_util = TimeChart("GPU use of this job and of the whole GPU over its run",
                                lambda v: "%d%%" % round(v), y_range=(0, 100), axis_mode="elapsed", gap_s=12,
                                height=160)
        self.card_vram = ChartCard("VRAM", self.c_vram)
        self.card_util = ChartCard("GPU use", self.c_util, [
            (lambda: color("series", 0), "This job (SM %)", ""),
            (lambda: color("series", 1), "Whole GPU", "")])
        box.append(self.card_vram)
        box.append(self.card_util)
        self.no_samples = label("", ["dim-label"], wrap=True)
        self.no_samples.set_visible(False)
        box.append(self.no_samples)

        group = Adw.PreferencesGroup(title="Details")
        j = job
        runtime = (j["end_ts"] or time.time()) - j["start_ts"] if j.get("start_ts") else None
        rows = [
            ("Command", j["cmd"] or "", True),
            ("Working directory", j["cwd"] or "", False),
            ("Submitted by", "%s%s" % (SOURCE.get(j["source"], j["source"]), " · from a Claude Code session" if j["claude"] else ""), False),
            ("Timeline", "submitted %s · started %s · ended %s" % (clock(j["submit_ts"]), clock(j.get("start_ts")), clock(j.get("end_ts"))), False),
            ("Estimates", "%s · %d%% · %s · priority %d" % ("whole GPU" if j["exclusive"] else gb(j["vram_mb"]), j["util"],
                                                            dur(j["time_s"]) if j["time_s"] else "no time estimate", j["priority"]), False),
            ("Torch allocator peak", gb(j["torch_peak_mb"]), False),
            ("Exit code", "—" if j.get("exit_code") is None else str(j["exit_code"]), False),
        ]
        if j.get("note"):
            rows.append(("Note", j["note"], False))
        for title, value, mono in rows:
            r, _ = detail_row(title, value, monospace=mono)
            group.add(r)
        if j.get("log_path"):
            r = Adw.ActionRow(title="Output log", subtitle=j["log_path"])
            r.set_use_markup(False)
            b = Gtk.Button(label="Open", valign=Gtk.Align.CENTER)
            b.connect("clicked", lambda *_: window.open_path(j["log_path"]))
            r.add_suffix(b)
            group.add(r)
        box.append(group)

        sw = Gtk.ScrolledWindow(hscrollbar_policy=Gtk.PolicyType.NEVER, vexpand=True)
        sw.set_child(box)
        tv.set_content(sw)
        self.set_child(tv)

        state = j["state"]
        from .widgets import STATE
        icon, text, css = STATE.get(state, ("dialog-question-symbolic", state, "dim-label"))
        if state == "failed" and j.get("exit_code") is not None:
            text = "Failed (exit %d)" % j["exit_code"]
        self.t_result.update(text, "waited %s" % dur(((j.get("start_ts") or j.get("end_ts") or time.time()) - j["submit_ts"])),
                             icon, css)
        over = bool(j["time_s"] and runtime and runtime > j["time_s"] * 1.25 + 30)
        self.t_runtime.update(dur(runtime), "estimate %s" % dur(j["time_s"]) if j["time_s"] else "no estimate given",
                              "dialog-warning-symbolic" if over else None)
        self._show_energy(j.get("energy_j"))
        self.connect("closed", self._on_closed)
        self._request()
        if state in ("running", "waiting"):
            self._timer = GLib.timeout_add_seconds(3, self._tick)

    def _tick(self) -> bool:
        self._request()
        return True

    def _on_closed(self, *_):
        if self._timer:
            GLib.source_remove(self._timer)
            self._timer = 0

    def _show_energy(self, joules: Optional[float]) -> None:
        cfg = self.window.energy_cfg()
        money = fmt_cost(joules, cfg)
        if joules is None:
            self.t_energy.update("—", "not measured")
        elif money:
            self.t_energy.update(money, fmt_energy(joules) + (" so far" if self.job["state"] == "running" else ""))
        else:
            self.t_energy.update(fmt_energy(joules), "set a price on the Policy page")

    def _request(self) -> None:
        jid, samples = self.job["id"], load_samples(self.job["id"])

        def fetch(q):
            row = q.db.job(jid)
            return samples(q), (row["energy_j"] if row is not None else None)

        self.window.poller.call(fetch, self._on_samples)

    def _on_samples(self, res, err: Optional[str]) -> None:
        j = self.job
        samples, energy_j = res if res else ([], j.get("energy_j"))
        self._show_energy(energy_j)
        samples = samples or []
        start = j.get("start_ts") or (samples[0]["ts"] if samples else time.time())
        end = j.get("end_ts") or time.time()
        if end - start < 10:
            end = start + 10
        ts = [s["ts"] for s in samples]
        peak = max([s["vram_mb"] or 0 for s in samples] + [j["peak_vram_mb"] or 0])
        est = None if j["exclusive"] else j["vram_mb"]
        if est:
            self.c_vram.threshold = (est / 1024, "estimate %s" % gb(est))
        self.c_vram.y_range = (0, max(peak, est or 0, 1024) * 1.15 / 1024)
        self.c_vram.set_data([Series("VRAM", 0, list(zip(ts, ((s["vram_mb"] or 0) / 1024 for s in samples))),
                                     fmt=lambda v: "%.1f GB" % v)], t_range=(start, end))
        self.c_util.set_data([
            Series("This job", 0, list(zip(ts, (s["sm_util"] for s in samples))), fmt=lambda v: "%d%%" % round(v)),
            Series("Whole GPU", 1, list(zip(ts, (s["gpu_util"] for s in samples))), fmt=lambda v: "%d%%" % round(v)),
        ], t_range=(start, end))
        self.card_vram.set_default_readout("%d samples" % len(samples) if samples else "")
        over = bool(est and peak > est * 1.1 + 128)
        self.t_vram.update(gb(peak or j["torch_peak_mb"]),
                           ("estimate %s" % gb(est)) if est else "ran exclusive (whole GPU)",
                           "dialog-warning-symbolic" if over else None)
        job_util = [s["sm_util"] for s in samples if s["sm_util"] is not None]
        dev_util = [s["gpu_util"] for s in samples if s["gpu_util"] is not None]
        if job_util:
            self.t_util.update("%d%%" % round(sum(job_util) / len(job_util)), "declared %d%%" % j["util"])
        elif dev_util:
            self.t_util.update("%d%%" % round(sum(dev_util) / len(dev_util)), "whole GPU · declared %d%%" % j["util"])
        else:
            self.t_util.update("—" if j["mean_util"] is None else "%d%%" % round(j["mean_util"]),
                               "declared %d%%" % j["util"])
        self.no_samples.set_visible(not samples)
        if not samples:
            self.no_samples.set_label(
                "No usage samples were recorded for this job. Samples are taken while a gpuq client is active "
                "(gpuq run / profile, a waiting job, gpuq status, or this app)." if not err else "Could not load samples: %s" % err)
        self.card_vram.set_visible(bool(samples))
        self.card_util.set_visible(bool(samples))


# ------------------------------------------------------------- new job


class NewJobDialog(Adw.Dialog):
    """Queue a command from the GUI: measure it (gpuq profile) or run it (gpuq run)."""

    def __init__(self, window, profiles: List[dict]):
        super().__init__(title="Queue a Job", content_width=560)
        self.window = window
        self.profiles = profiles
        self.cwd = os.path.expanduser("~")
        tv = Adw.ToolbarView()
        header = Adw.HeaderBar(show_end_title_buttons=False, show_start_title_buttons=False)
        cancel = Gtk.Button(label="Cancel")
        cancel.connect("clicked", lambda *_: self.close())
        self.submit = Gtk.Button(label="Queue")
        self.submit.add_css_class("suggested-action")
        self.submit.connect("clicked", lambda *_: self._submit())
        header.pack_start(cancel)
        header.pack_end(self.submit)
        tv.add_top_bar(header)

        page = Adw.PreferencesPage()
        g = Adw.PreferencesGroup(description="Output goes to a log file you can open from the Job Log.")
        self.cmd = Adw.EntryRow(title="Command, e.g. uv run train.py --epochs 3")
        self.cmd.connect("changed", lambda *_: self._validate())
        self.name = Adw.EntryRow(title="Name (optional)")
        self.dir_row = Adw.ActionRow(title="Working directory", subtitle=self.cwd)
        self.dir_row.set_use_markup(False)
        pick = Gtk.Button(icon_name="folder-open-symbolic", valign=Gtk.Align.CENTER, tooltip_text="Choose folder")
        pick.add_css_class("flat")
        pick.connect("clicked", lambda *_: self._pick_dir())
        self.dir_row.add_suffix(pick)
        self.mode = Adw.ComboRow(title="Mode", model=Gtk.StringList.new(
            ["Measure it first (gpuq profile)", "Run it (gpuq run)"]))
        self.mode.set_selected(1 if profiles else 0)
        self.mode.connect("notify::selected", lambda *_: self._mode_changed())
        for w in (self.cmd, self.name, self.dir_row, self.mode):
            g.add(w)
        page.add(g)

        self.g_prof = Adw.PreferencesGroup(title="Measurement",
                                           description="Runs exclusively. Profile a SHORT version (a few steps), not the full run.")
        self.extrap = Adw.EntryRow(title="Extrapolate RUN/TOTAL, e.g. 20/5000 (optional)")
        self.extrap.connect("changed", lambda *_: self._validate())
        self.max_time = Adw.SpinRow.new_with_range(1, 120, 1)
        self.max_time.set_title("Stop after (minutes)")
        self.max_time.set_value(5)
        self.g_prof.add(self.extrap)
        self.g_prof.add(self.max_time)
        page.add(self.g_prof)

        self.g_run = Adw.PreferencesGroup(title="Estimates",
                                          description="From a profile, or entered by hand. Without VRAM the job gets the whole GPU.")
        labels = ["Enter by hand"] + ["#%d · %s" % (p["id"], (p["cmd"] or "")[-50:]) for p in profiles if p["rec_vram_mb"]]
        self.prof_ids = [None] + [p["id"] for p in profiles if p["rec_vram_mb"]]
        self.from_prof = Adw.ComboRow(title="Use profile", model=Gtk.StringList.new(labels))
        self.from_prof.connect("notify::selected", lambda *_: self._validate())
        self.vram = Adw.EntryRow(title="Peak VRAM, e.g. 3.5G")
        self.util = Adw.EntryRow(title="GPU saturation %, e.g. 60")
        self.tim = Adw.EntryRow(title="Runtime, e.g. 25m")
        for w in (self.vram, self.util, self.tim):
            w.connect("changed", lambda *_: self._validate())
        self.prio = Adw.SpinRow.new_with_range(-10, 10, 1)
        self.prio.set_title("Priority")
        self.prio.set_subtitle("Goes ahead of waiting jobs with a lower priority")
        self.prio.set_value(0)
        self.now = Adw.SwitchRow(title="Start now",
                                 subtitle="Don't wait for room: start even if other jobs are running. "
                                          "gpuq won't check that it fits.")
        self.now.connect("notify::active", lambda *_: self._mode_changed())
        for w in (self.from_prof, self.vram, self.util, self.tim, self.prio, self.now):
            self.g_run.add(w)
        page.add(self.g_run)
        tv.set_content(page)
        self.set_child(tv)
        self._mode_changed()

    def _pick_dir(self) -> None:
        dlg = Gtk.FileDialog(title="Working directory", initial_folder=Gio.File.new_for_path(self.cwd))

        def done(d, res):
            try:
                f = d.select_folder_finish(res)
            except GLib.Error:
                return
            if f is not None and f.get_path():
                self.cwd = f.get_path()
                self.dir_row.set_subtitle(self.cwd)

        dlg.select_folder(self.window, None, done)

    def _mode_changed(self) -> None:
        run = self.mode.get_selected() == 1
        self.g_run.set_visible(run)
        self.g_prof.set_visible(not run)
        self.submit.set_label("Start" if run and self.now.get_active() else "Queue")
        self._validate()

    def _parsed(self):
        errors = {}
        out = {}
        try:
            out["argv"] = shlex.split(self.cmd.get_text())
        except ValueError:
            out["argv"] = []
        if not out["argv"]:
            errors["cmd"] = True
        if self.mode.get_selected() == 1 and self.prof_ids[self.from_prof.get_selected()] is None:
            for key, row, fn in (("vram", self.vram, parse_size_mb), ("util", self.util, parse_util),
                                 ("time", self.tim, parse_duration_s)):
                txt = row.get_text().strip()
                if txt:
                    try:
                        out[key] = fn(txt)
                    except ValueError:
                        errors[key] = True
        if self.mode.get_selected() == 0 and self.extrap.get_text().strip():
            try:
                a, b = self.extrap.get_text().replace(":", "/").split("/")
                if float(a) <= 0 or float(b) <= 0:
                    raise ValueError
            except ValueError:
                errors["extrap"] = True
        return out, errors

    def _validate(self) -> None:
        out, errors = self._parsed()
        for key, row in (("vram", self.vram), ("util", self.util), ("time", self.tim), ("extrap", self.extrap)):
            (row.add_css_class if errors.get(key) else row.remove_css_class)("error")
        manual = self.prof_ids[self.from_prof.get_selected()] is None
        for row in (self.vram, self.util, self.tim):
            row.set_sensitive(manual)
        self.submit.set_sensitive(not errors)

    def _submit(self) -> None:
        out, errors = self._parsed()
        if errors:
            return
        from ..cli import PYHOOK, background_popen_kwargs, gpuq_argv
        from ..runner import default_name
        argv = out["argv"]
        name = self.name.get_text().strip() or default_name(argv)
        logs = os.path.join(config.home(), "logs")
        os.makedirs(logs, exist_ok=True)
        log = os.path.join(logs, "%s-%s.log" % (time.strftime("%Y%m%d-%H%M%S"), "".join(
            c if c.isalnum() or c in "-_." else "_" for c in name)[:40]))
        cmd = gpuq_argv()
        shown = len(cmd)
        if self.mode.get_selected() == 0:
            cmd += ["profile", "--name", name, "--max-time", "%dm" % self.max_time.get_value()]
            if self.extrap.get_text().strip():
                cmd += ["--extrapolate", self.extrap.get_text().strip()]
        else:
            cmd += ["run", "--name", name, "--priority", str(int(self.prio.get_value()))]
            if self.now.get_active():
                cmd += ["--now"]
            pid = self.prof_ids[self.from_prof.get_selected()]
            if pid is not None:
                cmd += ["--from-profile", str(pid)]
            else:
                if "vram" in out:
                    cmd += ["--vram", "%dM" % out["vram"]]
                if "util" in out:
                    cmd += ["--util", str(out["util"])]
                if "time" in out:
                    cmd += ["--time", "%ds" % out["time"]]
        cmd += ["--log", log, "--", *argv]
        env = dict(os.environ)
        pp = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        if PYHOOK not in pp:
            env["PYTHONPATH"] = os.pathsep.join([PYHOOK] + pp)
        if os.name == "nt":  # one encoding for the whole log: gpuq's lines and a Python job's own
            env.setdefault("PYTHONIOENCODING", "utf-8")
        try:
            with open(log, "ab") as f:
                f.write(("$ gpuq %s\n" % shlex.join(cmd[shown:])).encode())
                f.flush()
                proc = subprocess.Popen(cmd, cwd=self.cwd, env=env, stdin=subprocess.DEVNULL, stdout=f,
                                        stderr=subprocess.STDOUT, **background_popen_kwargs())
        except OSError as e:
            self.window.toast("Could not start: %s" % e)
            return
        self.window.track_child(proc)
        started = self.mode.get_selected() == 1 and self.now.get_active()
        self.window.toast("%s “%s”" % ("Started" if started else "Queued", name), "Open log",
                          lambda: self.window.open_path(log))
        self.window.poller.refresh_now()
        self.close()
