"""GPU Queue: GTK 4 / libadwaita desktop app for gpuq.

Pages: Monitor (live GPU charts + every program on the GPU, queued or not),
Queue (capacity, running and waiting jobs; cancel, reorder, start now), Job Log (every finished
job with its measured usage; details with usage charts), Profiles, Policy.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Callable, Dict, List, Optional

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("Gsk", "4.0")
gi.require_version("Graphene", "1.0")
from gi.repository import Adw, Gdk, Gio, GLib, Graphene, Gsk, Gtk  # noqa: E402

from .. import __version__, config  # noqa: E402
from .dialogs import JobDetailsDialog, NewJobDialog, PrefsDialog, load_prefs  # noqa: E402
from .pages import LogPage, MonitorPage, PolicyPage, ProfilesPage, QueuePage  # noqa: E402
from .poller import Poller, Snapshot  # noqa: E402
from .widgets import dur, gb  # noqa: E402

APP_ID = "io.gpuq.Monitor"
HERE = os.path.dirname(os.path.realpath(__file__))
REPO = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.dirname(HERE))  # frozen: the build folder

PAGES = [  # name, title, icon
    ("monitor", "Monitor", "power-profile-performance-symbolic"),
    ("queue", "Queue", "view-list-symbolic"),
    ("log", "Job Log", "document-open-recent-symbolic"),
    ("profiles", "Profiles", "applications-science-symbolic"),
    ("policy", "Policy", "preferences-system-symbolic"),
]


class MainWindow(Adw.ApplicationWindow):
    def __init__(self, app: "GpuqApp", opts: argparse.Namespace):
        w, h = (int(x) for x in (opts.size or "1120x860").split("x"))
        super().__init__(application=app, title="GPU Queue", default_width=w, default_height=h)
        self.set_size_request(360, 400)
        self.opts = opts
        self.prefs = load_prefs()
        self.total_mb = 0
        self.profiles: List[dict] = []
        self.children: List = []
        self.active: Dict[int, dict] = {}
        self.snapshots = 0
        self._shot_done = False

        self.stack = Adw.ViewStack()
        self.monitor, self.queue, self.log = MonitorPage(self), QueuePage(self), LogPage(self)
        self.profiles_page, self.policy = ProfilesPage(self), PolicyPage(self)
        self.view_pages = {}
        for (name, title, icon), page in zip(PAGES, (self.monitor, self.queue, self.log, self.profiles_page, self.policy)):
            self.view_pages[name] = self.stack.add_titled_with_icon(page, name, title, icon)

        header = Adw.HeaderBar()
        switcher = Adw.ViewSwitcher(stack=self.stack, policy=Adw.ViewSwitcherPolicy.WIDE)
        header.set_title_widget(switcher)
        add = Gtk.Button(icon_name="list-add-symbolic", tooltip_text="Queue a Job… (Ctrl+N)", action_name="win.new-job")
        header.pack_start(add)
        # Pause or start the whole queue: running jobs always carry on.
        self.pause_btn = Gtk.Button(icon_name="media-playback-pause-symbolic", tooltip_text="Pause the Queue")
        self.pause_btn.connect("clicked", lambda *_: self.toggle_queue())
        self.pause_btn.set_sensitive(False)  # until the first snapshot says which it is
        header.pack_start(self.pause_btn)
        menu = Gio.Menu()
        section = Gio.Menu()
        section.append("Refresh", "win.refresh")
        section.append("Preferences", "app.preferences")
        section.append("About GPU Queue", "app.about")
        menu.append_section(None, section)
        quit_section = Gio.Menu()
        quit_section.append("Quit", "app.quit")
        menu.append_section(None, quit_section)
        header.pack_end(Gtk.MenuButton(icon_name="open-menu-symbolic", menu_model=menu, primary=True,
                                       tooltip_text="Main Menu"))

        self.banner = Adw.Banner()
        self.banner.connect("button-clicked", lambda *_: self.stack.set_visible_child_name("policy"))
        tv = Adw.ToolbarView()
        tv.add_top_bar(header)
        tv.add_top_bar(self.banner)
        tv.set_content(self.stack)
        self.switcher_bar = Adw.ViewSwitcherBar(stack=self.stack)
        tv.add_bottom_bar(self.switcher_bar)
        self.toasts = Adw.ToastOverlay()
        self.toasts.set_child(tv)
        self.set_content(self.toasts)

        narrow = Adw.Breakpoint.new(Adw.BreakpointCondition.parse("max-width: 760sp"))
        narrow.add_setter(self.switcher_bar, "reveal", True)
        narrow.add_setter(header, "title-widget", Adw.WindowTitle(title="GPU Queue"))
        narrow.add_setter(self.monitor.live_head, "orientation", Gtk.Orientation.VERTICAL)
        narrow.add_setter(self.monitor.live_controls, "orientation", Gtk.Orientation.VERTICAL)
        narrow.add_setter(self.monitor.live_ranges, "orientation", Gtk.Orientation.VERTICAL)
        narrow.add_setter(self.monitor.cost_head, "orientation", Gtk.Orientation.VERTICAL)
        self.add_breakpoint(narrow)

        for name, cb, accels in (("refresh", lambda *_: self.poller.refresh_now(), ["<Control>r", "F5"]),
                                 ("new-job", lambda *_: self.new_job(), ["<Control>n"])):
            act = Gio.SimpleAction.new(name, None)
            act.connect("activate", cb)
            self.add_action(act)
            app.set_accels_for_action("win." + name, accels)
        for i, (name, _t, _i) in enumerate(PAGES):
            act = Gio.SimpleAction.new("page-" + name, None)
            act.connect("activate", lambda *_a, n=name: self.stack.set_visible_child_name(n))
            self.add_action(act)
            app.set_accels_for_action("win.page-" + name, ["<Alt>%d" % (i + 1)])

        if opts.page:
            self.stack.set_visible_child_name(opts.page)
        self.poller = Poller(self.on_snapshot, self.prefs["refresh_s"])
        self.poller.start()
        self.connect("close-request", self._on_close)

    # ------------------------------------------------------------ data flow
    def on_snapshot(self, snap: Snapshot) -> bool:
        self.snapshots += 1
        for p in list(self.children):  # reap jobs we launched
            if p.poll() is not None:
                self.children.remove(p)
        if snap.error or snap.status is None:
            self.banner.set_title("Queue unavailable: %s" % (snap.error or "no data"))
            self.banner.set_button_label(None)
            self.banner.set_revealed(True)
            return False
        st = snap.status
        self.last_status = st
        self.total_mb = st["gpu"]["total_mb"] or 0
        self.profiles = snap.profiles
        self.monitor.update(st, snap.telemetry, snap.history, (snap.energy_hours, snap.energy_days),
                            snap.host_telemetry)
        self.queue.update(st)
        self._update_pause_button(st)
        self.log.update(snap.history)
        self.profiles_page.update(snap.profiles)
        if self.snapshots % 10 == 1:
            self.policy.update_health(st)
            self._guard_missing = PYHOOK_MISSING()
        waiting = len(st["waiting"])
        self.view_pages["queue"].set_badge_number(waiting)
        self.view_pages["queue"].set_needs_attention(waiting > 0)
        self._update_banner(st)
        self._notify_finished(st, snap.history)
        if self.opts.screenshot and not self._shot_done and self.snapshots >= self.opts.shot_after:
            self._shot_done = True
            GLib.timeout_add(600, self._take_screenshot)
        return False

    def _update_banner(self, st: dict) -> None:
        g = st["gpu"]
        msg, button = None, None
        if g["source"] == "none":
            msg = "No GPU telemetry: %s" % (g.get("probe_error") or "NVML and nvidia-smi unavailable")
        elif getattr(self, "_guard_missing", False):
            msg, button = "The CUDA guard is not installed, so un-queued programs can still use the GPU.", "Details"
        if msg:
            self.banner.set_title(msg)
            self.banner.set_button_label(button)
        self.banner.set_revealed(bool(msg))

    def _notify_finished(self, st: dict, history: List[dict]) -> None:
        now_active = {j["id"]: j for j in st["running"] + st["waiting"]}
        ended = [jid for jid in self.active if jid not in now_active]
        self.active = now_active
        if not ended or self.snapshots <= 1 or self.opts.screenshot:  # no toasts in captures
            return
        by_id = {r["id"]: r for r in history}
        for jid in ended:
            r = by_id.get(jid)
            if r is None or r["state"] == "cancelled":
                continue
            runtime = (r["end_ts"] - r["start_ts"]) if r["end_ts"] and r["start_ts"] else None
            title = {"done": "Job finished", "failed": "Job failed", "lost": "Job lost",
                     "interrupted": "Job interrupted"}.get(r["state"], "Job ended")
            body = "%s ran %s · peak %s" % (r["name"] or "job %d" % jid, dur(runtime), gb(r["peak_vram_mb"] or None))
            if r["state"] == "failed" and r["exit_code"] is not None:
                body += " · exit %d" % r["exit_code"]
            # GLib has no notification backend for Windows: show a toast there instead.
            if self.prefs["notify"] and not self.is_active() and os.name != "nt":
                n = Gio.Notification.new(title)
                n.set_body(body)
                n.set_icon(Gio.ThemedIcon.new(APP_ID))
                n.set_default_action("app.activate")
                self.get_application().send_notification("job-%d" % jid, n)
            else:
                self.toast("%s: %s" % (title, body))

    # -------------------------------------------------------------- helpers
    def toast(self, title: str, button: Optional[str] = None, cb: Optional[Callable[[], None]] = None) -> None:
        t = Adw.Toast.new(title)
        t.set_timeout(5)
        if button and cb:
            t.set_button_label(button)
            t.connect("button-clicked", lambda *_: cb())
        self.toasts.add_toast(t)

    def copy(self, text: str, message: str) -> None:
        if not text:
            self.toast("Nothing to copy")
            return
        self.get_clipboard().set(text)
        self.toast(message)

    def open_path(self, path: Optional[str]) -> None:
        if not path or not os.path.exists(path):
            self.toast("Not found: %s" % path)
            return
        Gtk.FileLauncher.new(Gio.File.new_for_path(path)).launch(self, None, None)

    def track_child(self, proc) -> None:
        self.children.append(proc)

    def show_job(self, job: dict) -> None:
        JobDetailsDialog(self, job).present(self)

    def new_job(self) -> None:
        NewJobDialog(self, self.profiles).present(self)

    def confirm_cancel(self, job: dict) -> None:
        name = job["name"] or "job %d" % job["id"]
        running = job["state"] == "running"
        if running:
            heading, verb = "Stop “%s”?" % name, "Stop Job"
            if os.name != "nt":
                body = "Job %d is running. gpuq will send it SIGTERM, so unsaved progress may be lost." % job["id"]
            elif job["source"] in ("run", "profile"):
                body = ("Job %d is running. gpuq will press Ctrl+Break for it, which a Python program handles like "
                        "Ctrl+C, and end it if it doesn't stop soon after. Unsaved progress may be lost." % job["id"])
            else:
                body = ("Job %d is running. It wasn't started by gpuq, so Windows offers no way to ask it to stop: "
                        "gpuq will end it right away, and unsaved progress will be lost." % job["id"])
        else:
            heading, verb = "Remove “%s” from the queue?" % name, "Remove"
            body = "Job %d has not started. Its command will exit without running." % job["id"]
        if job["claude"]:
            body += "\n\nThis job was submitted by a Claude Code session, which may be waiting for it."
        d = Adw.AlertDialog(heading=heading, body=body)
        d.add_response("keep", "Keep")
        d.add_response("stop", verb)
        d.set_response_appearance("stop", Adw.ResponseAppearance.DESTRUCTIVE)
        d.set_default_response("keep")
        d.set_close_response("keep")

        def on_response(_d, response):
            if response != "stop":
                return
            jid = job["id"]
            self.poller.call(lambda q: q.cancel(jid, reason="cancelled from the GPU Queue app"),
                             lambda res, err: self.toast("Job %d: %s" % (jid, err or res)))

        d.connect("response", on_response)
        d.present(self)

    def energy_cfg(self) -> dict:
        """The electricity price and currency, as the last status reported them."""
        en = (getattr(self, "last_status", None) or {}).get("energy") or {}
        return {"energy_price": en.get("energy_price", 0.0), "currency": en.get("currency", "$")}

    def _update_pause_button(self, st: dict) -> None:
        paused = bool((st.get("queue") or {}).get("paused"))
        icon, tip = (("media-playback-start-symbolic", "Start the Queue") if paused
                     else ("media-playback-pause-symbolic", "Pause the Queue"))
        if self.pause_btn.get_icon_name() != icon:
            self.pause_btn.set_icon_name(icon)
            self.pause_btn.set_tooltip_text(tip)
        if paused:
            self.pause_btn.add_css_class("suggested-action")
        else:
            self.pause_btn.remove_css_class("suggested-action")
        self.pause_btn.set_sensitive(True)

    def toggle_queue(self) -> None:
        qs = (getattr(self, "last_status", None) or {}).get("queue") or {}
        if qs.get("paused"):
            self.start_queue()
        else:
            self.pause_queue()

    def pause_queue(self) -> None:
        def done(_res, err):
            if err:
                self.toast("Could not pause the queue: %s" % err)
            else:
                self.toast("Queue paused. Running jobs finish; waiting jobs keep their place.")
            self.poller.refresh_now()

        self.pause_btn.set_sensitive(False)
        self.poller.call(lambda q: q.pause("user"), done)

    def start_queue(self) -> None:
        """Start the queue, restarting first the jobs a shutdown or a closed terminal left
        without a gpuq process (`gpuq resume`)."""
        from ..runner import resume_queue

        def done(res, err):
            if err:
                self.toast("Could not start the queue: %s" % err)
            else:
                restarted = sum(1 for line in res if " restarted" in line)
                self.toast("Queue started" + (": %d job%s restarted in the background" % (
                    restarted, "" if restarted == 1 else "s") if restarted else ""))
            self.poller.refresh_now()

        self.pause_btn.set_sensitive(False)
        self.poller.call(lambda q: resume_queue(q), done)

    def move_job(self, job: dict, where: str) -> None:
        jid = job["id"]

        def done(_res, err):
            if err:
                self.toast("Job %d: %s" % (jid, err))

        self.poller.call(lambda q: q.move(jid, where), done)

    def confirm_start(self, job: dict) -> None:
        jid, name = job["id"], job["name"] or "job %d" % job["id"]

        def done(res, err):
            if err:
                self.toast("Job %d: %s" % (jid, err))
            else:
                _msg, warnings = res
                self.toast("Started “%s”%s" % (name, ". " + warnings[0][:1].upper() + warnings[0][1:] if warnings else ""))

        def start():
            self.poller.call(lambda q: q.start_now(jid, reason="started from the GPU Queue app"), done)

        running = (getattr(self, "last_status", None) or {}).get("running") or []
        if not running:
            start()  # nothing to collide with
            return
        n = len(running)
        body = ("%d job%s running. Job %d will start next to %s right away, without waiting for room."
                % (n, " is" if n == 1 else "s are", jid, "it" if n == 1 else "them"))
        if job["exclusive"]:
            body += (" It asked for the whole GPU: nothing else will start until it ends, and gpuq can't tell "
                     "how much memory it needs.")
        else:
            body += " gpuq won't check that its %s of VRAM fits." % gb(job["vram_mb"])
        body += " If the GPU runs out of memory, this job or a running one can crash."
        if job["claude"]:
            body += "\n\nThis job was submitted by a Claude Code session."
        d = Adw.AlertDialog(heading="Start “%s” now?" % name, body=body)
        d.add_response("cancel", "Cancel")
        d.add_response("start", "Start Now")
        d.set_default_response("cancel")
        d.set_close_response("cancel")
        d.connect("response", lambda _d, response: response == "start" and start())
        d.present(self)

    def _on_close(self, *_):
        self.poller.stop()
        return False

    # ------------------------------------------------------- debug capture
    def _take_screenshot(self) -> bool:
        if self.opts.open_job is not None:
            st = getattr(self, "last_status", None) or {"running": [], "waiting": []}
            rows = [j.row for j in self.log.store] + st["running"] + st["waiting"]
            job = next((j for j in rows if j["id"] == self.opts.open_job), None)
            if job is not None and not getattr(self, "_job_opened", False):
                self._job_opened = True
                self.show_job(job)
                GLib.timeout_add(1500, self._take_screenshot)
                return False
        if self.opts.start_job is not None and not getattr(self, "_start_opened", False):
            st = getattr(self, "last_status", None) or {"waiting": []}
            job = next((j for j in st["waiting"] if j["id"] == self.opts.start_job), None)
            if job is not None:
                self._start_opened = True
                self.confirm_start(job)
                GLib.timeout_add(800, self._take_screenshot)
                return False
        if self.opts.new_job and not getattr(self, "_new_opened", False):
            self._new_opened = True
            self.new_job()
            GLib.timeout_add(800, self._take_screenshot)
            return False
        save_png(self, self.opts.screenshot, self.opts.shot_scale)
        print("screenshot saved: %s" % self.opts.screenshot, flush=True)
        if self.opts.quit:
            self.get_application().quit()
        return False


def PYHOOK_MISSING() -> bool:
    from ..cli import guard_installed

    try:
        return not guard_installed()
    except OSError:
        return True


def save_png(widget: Gtk.Widget, path: str, scale: float = 1.0) -> None:
    """Render a window's contents (dialogs included) to a PNG, for headless checks
    and docs. ``scale`` renders at a higher pixel density (text and charts stay sharp)."""
    if isinstance(widget, Gtk.Window) and widget.get_first_child() is not None:
        widget = widget.get_first_child()  # a toplevel's own paintable renders nothing
    w, h = widget.get_width(), widget.get_height()
    paintable = Gtk.WidgetPaintable.new(widget)
    snap = Gtk.Snapshot.new()
    snap.scale(scale, scale)
    bg = Gdk.RGBA()
    bg.parse("#222226" if Adw.StyleManager.get_default().get_dark() else "#fafafb")  # libadwaita window bg
    full = Graphene.Rect()
    full.init(0, 0, w, h)
    snap.append_color(bg, full)
    paintable.snapshot(snap, w, h)
    node = snap.to_node()
    if node is None:
        raise RuntimeError("widget rendered nothing")
    renderer = Gsk.CairoRenderer.new()
    if hasattr(renderer, "realize_for_display"):
        renderer.realize_for_display(widget.get_display())
    else:
        renderer.realize(None)
    rect = Graphene.Rect()
    rect.init(0, 0, w * scale, h * scale)
    texture = renderer.render_texture(node, rect)
    texture.save_to_png(path)
    renderer.unrealize()


class GpuqApp(Adw.Application):
    def __init__(self, opts: argparse.Namespace):
        flags = Gio.ApplicationFlags.NON_UNIQUE if opts.screenshot else Gio.ApplicationFlags.DEFAULT_FLAGS
        super().__init__(application_id=APP_ID, flags=flags)
        self.opts = opts
        self.connect("startup", self._on_startup)
        self.connect("activate", self._on_activate)

    def _on_startup(self, *_):
        display = Gdk.Display.get_default()
        css = Gtk.CssProvider()
        css.load_from_path(os.path.join(HERE, "style.css"))
        Gtk.StyleContext.add_provider_for_display(display, css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        Gtk.IconTheme.get_for_display(display).add_search_path(os.path.join(REPO, "data", "icons"))
        Gtk.Window.set_default_icon_name(APP_ID)
        if self.opts.screenshot:  # deterministic captures (and dialogs render even off-screen)
            Gtk.Settings.get_default().set_property("gtk-enable-animations", False)
        if self.opts.dark:
            Adw.StyleManager.get_default().set_color_scheme(Adw.ColorScheme.FORCE_DARK)
        elif self.opts.light:
            Adw.StyleManager.get_default().set_color_scheme(Adw.ColorScheme.FORCE_LIGHT)
        for name, cb, accels in (("quit", lambda *_: self.quit(), ["<Control>q"]),
                                 ("about", lambda *_: self._about(), []),
                                 ("preferences", lambda *_: self._prefs(), ["<Control>comma"])):
            act = Gio.SimpleAction.new(name, None)
            act.connect("activate", cb)
            self.add_action(act)
            if accels:
                self.set_accels_for_action("app." + name, accels)

    def _on_activate(self, *_):
        win = self.get_active_window() or MainWindow(self, self.opts)
        win.present()

    def _about(self):
        about = Adw.AboutDialog(
            application_name="GPU Queue", application_icon=APP_ID, version=__version__,
            developer_name="gpuq", comments="Monitor and manage the queue every CUDA program on this machine goes "
                                            "through, so jobs share the GPU without crashing or throttling it.",
            debug_info="repo: %s\nstate: %s" % (REPO, config.home()))
        about.present(self.get_active_window())

    def _prefs(self):
        win = self.get_active_window()
        if win is not None:
            PrefsDialog(win).present(win)


def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gpuq gui", description="GPU Queue desktop app (GTK 4 / libadwaita)")
    p.add_argument("--page", choices=[n for n, _t, _i in PAGES], help="page to open")
    p.add_argument("--size", help="initial window size, e.g. 1120x860")
    p.add_argument("--dark", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--light", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--screenshot", help=argparse.SUPPRESS)
    p.add_argument("--shot-after", type=int, default=3, help=argparse.SUPPRESS)
    p.add_argument("--shot-scale", type=float, default=1.0, help=argparse.SUPPRESS)
    p.add_argument("--open-job", type=int, help=argparse.SUPPRESS)
    p.add_argument("--new-job", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--start-job", type=int, help=argparse.SUPPRESS)
    p.add_argument("--quit", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    opts = parse_args(list(sys.argv[1:] if argv is None else argv))
    app = GpuqApp(opts)
    return app.run([sys.argv[0]])
