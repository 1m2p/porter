# Live Link listener: local HTTP server that receives pushes from the Figma
# and Penpot plugins and imports them into the scene.
#
# Threading model: the HTTP server runs in a daemon thread and only enqueues
# raw payloads. A bpy.app.timers callback (main thread) drains the queue and
# does all bpy work — bpy is not thread-safe, nothing else touches it.

import contextlib
import json
import os
import queue
import textwrap
import threading
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import bpy

try:
    from .core import build, payload, font_matcher
except ImportError:  # running under the test harness, outside the package
    from core import build, payload, font_matcher

DEFAULT_PORT = 8787

# Anything that arrives on the port is treated as foreign, even on loopback:
# the body is read whole into memory before the main thread ever sees it, and
# nothing else bounds it. A four-screen port with packed images is a few tens
# of MB; 256 MB leaves room without letting a stray request eat the machine.
MAX_BODY_BYTES = 256 * 1024 * 1024


def origin_allowed(origin) -> bool:
    """Whether a POST may land in the scene, judged by its `Origin` header.

    A POST with `Content-Type: text/plain` is a simple request: the browser
    sends it without a preflight, and CORS only decides whether the page may
    READ the answer, not whether the server receives it. So without this
    check any web page open while Blender runs could push a port into the
    scene, or replace one (audit Sep 2026, 1.1).

    Allowed:
    - no Origin at all: not a browser (curl, the tests). A local process
      can reach the port anyway, with or without this check.
    - `null`: Figma's plugin UI runs in a sandboxed iframe, whose origin is
      opaque. Seen in real pushes from the desktop app on 03-12-2026
      (`tools/capture_payload.py`, macOS): `Origin: 'null'`.
    - http on localhost, 127.0.0.1 or [::1], any port: the Penpot plugin is
      served by this same listener.
    Everything else gets a 403."""
    if origin is None or origin.strip() in ("", "null"):
        return True
    try:
        parts = urllib.parse.urlsplit(origin.strip())
    except ValueError:
        return False
    return parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")

# The port can move, but only within this range, and the reason is the Figma
# plugin: its manifest has to declare every localhost port it may talk to, a
# published manifest cannot be edited from Blender, and Figma gives no way to
# allow a whole range. So the list lives in two places that must agree —
# here and figma-plugin/manifest.json — and the plugin finds the live one by
# probing (GET /ping).
#
# Why the port moves at all: two Blender instances fight over one port,
# and so do two installs of the add-on when the id changed and the old
# one wasn't removed. Three covers that with one spare (down from five —
# every entry is a line in the plugin's public Community page, so the
# list stays as short as the real scenario needs).
# start_first_available() below tries the whole range in silence, so nobody
# has to pick a port by hand for this to work.
PORT_RANGE = tuple(range(DEFAULT_PORT, DEFAULT_PORT + 3))   # 8787..8789
MIN_PORT = PORT_RANGE[0]
MAX_PORT = PORT_RANGE[-1]

_state = {
    "server": None,
    "thread": None,
    "queue": queue.Queue(),
    "status": "",
    "error": "",  # why auto-start failed, shown in the panel
    "idle_ticks": 0,  # ticks with no work: sets the timer's pace
    "last_body": None,  # the last push that PARSED, for "Rebuild last push"
}


def is_running() -> bool:
    return _state["server"] is not None


def status_text() -> str:
    """Artist-facing status for the sidebar panel: plain words, no ports.
    The technical detail lives in tech_status() (add-on preferences)."""
    return _state["status"] or "Ready — waiting for transfers."


def current_port() -> int:
    """The port actually in use right now, or DEFAULT_PORT as a placeholder
    when not running (there's no more "preferred port" setting to fall back
    to since the port picker went away — start_first_available() already
    picks silently, so exposing a choice in preferences had nothing left
    to do)."""
    return _state.get("port") or DEFAULT_PORT


def tech_status() -> str:
    return f"Listening on 127.0.0.1:{current_port()}"


def error_text() -> str:
    return _state["error"]


def error_lines(region_width: float, ui_scale: float) -> list:
    """error_text() cut into lines that fit the preferences region.

    A Blender label never wraps: it cuts the MIDDLE out of a long text and
    offers no way to read the rest. The width is an estimate on purpose
    (about 5.2 px per character at scale 1, measured on a real panel; 6 here
    to leave room), and 100 px go to the margins and the icon."""
    chars = int((region_width / (ui_scale or 1.0) - 100) / 6)
    return textwrap.wrap(error_text(), max(30, chars))


# The Penpot plugin is SERVED by this listener (Penpot installs plugins from
# a URL; ours is http://localhost:<port>/penpot/manifest.json). Self-contained:
# nothing to host, and the plugin UI POSTs to its own origin — no CORS issues,
# and the port can never mismatch.
_PENPOT_DIR = os.path.realpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "penpot"))
_MIME = {
    ".json": "application/json",
    ".js": "text/javascript",
    ".html": "text/html",
    ".png": "image/png",
    ".svg": "image/svg+xml",
}


def addon_version() -> str:
    """This add-on's version as "major.minor.patch".

    Read from blender_manifest.toml, which is the version Blender itself
    honours for an extension, and read with a plain scan rather than a TOML
    parser so it works the same inside the package and under the test harness.
    `bl_info` is only the fallback: importing it needs the package context, and
    when that fails the answer would be a silent "0.0.0" — which the Figma
    plugin would report as a version mismatch on every single port.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "blender_manifest.toml")
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("version") and "=" in line:
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    try:
        from . import bl_info
        return ".".join(str(n) for n in bl_info["version"])
    except Exception:
        return "0.0.0"


def ping_body() -> bytes:
    """What GET /ping answers. One endpoint, three jobs, and that is why it
    holds the version rather than just saying "yes":

    - The Figma plugin FINDS THE PORT with it. Its manifest can only allow a
      fixed list of localhost ports, so it probes them; anything that answers
      this is the add-on and not some other server that happens to hold 8787.
    - It tells "Blender isn't running" from "the add-on isn't installed at
      all", which are the same silence today and need opposite answers: one is
      a pause, the other is half the product missing.
    - It catches a VERSION MISMATCH. Once both halves are published separately,
      people will update one and not the other, and today the only symptom of
      that is something coming in subtly wrong with nothing saying why (it has
      already happened here three times, with "reload the Figma plugin" as the
      fix nobody could have guessed).
    """
    return json.dumps({
        "ok": True,
        "name": "Porter",
        "version": addon_version(),
    }).encode("utf-8")


class _Handler(BaseHTTPRequestHandler):
    def _cors(self):
        # Figma's plugin UI runs in a sandboxed iframe (null origin), and
        # Penpot fetches manifest.json/plugin.js from its own origin
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):  # noqa: N802 (Figma may preflight)
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/health", "/ping"):
            body = ping_body()
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path.startswith("/penpot/"):
            rel = os.path.normpath(path[len("/penpot/"):])
            full = os.path.realpath(os.path.join(_PENPOT_DIR, rel))
            # Never step outside the plugin folder: the resolved path must
            # still hang from it (commonpath is the canonical test — it also
            # covers an absolute `rel` and a symlink pointing out).
            if (os.path.commonpath([full, _PENPOT_DIR]) == _PENPOT_DIR
                    and os.path.isfile(full)):
                with open(full, "rb") as f:
                    body = f.read()
                ext = os.path.splitext(full)[1].lower()
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", _MIME.get(ext, "application/octet-stream"))
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        self.send_response(404)
        self._cors()
        self.end_headers()

    def do_POST(self):  # noqa: N802
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY_BYTES:
            self.send_response(413 if length > MAX_BODY_BYTES else 400)
            self._cors()
            self.end_headers()
            return
        if not origin_allowed(self.headers.get("Origin")):
            self.send_response(403)
            self._cors()
            self.end_headers()
            return
        try:
            body = self.rfile.read(length).decode("utf-8", "replace")
        except OSError:
            self.send_response(400)
            self._cors()
            self.end_headers()
            return
        _state["queue"].put(body)
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok": true}')

    def log_message(self, *args):  # keep Blender's console clean
        pass


def _redraw_3d_views(area_types=('VIEW_3D',)):
    wm = bpy.context.window_manager
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type in area_types:
                area.tag_redraw()


def _notify_missing_fonts(fonts):
    """Best-effort popup — the silent-fallback font is the one failure the
    user must not discover three hours later."""
    try:
        def draw(menu, _context):
            col = menu.layout.column()
            col.label(text="This transfer uses fonts not on this system:")
            for f in fonts:
                col.label(text=f"    {f}", icon='FILE_FONT')
            col.separator()
            col.label(text="Affected texts use the default font for now.")
            col.label(text="Add the missing font(s) to Blender, then press")
            col.label(text=f"'{font_matcher.MATCH_FONTS_LABEL}'.")

        bpy.context.window_manager.popup_menu(draw, title="Missing Fonts", icon='ERROR')
    except Exception:
        pass  # headless or no window: the console warning still fires


def _notify_failure(title: str, reason):
    """A push that fails used to say so only in the system console: the POST
    had already answered 200, so Figma showed the design as ported and Blender
    showed nothing. Best effort, like the fonts popup."""
    try:
        def draw(menu, _context):
            col = menu.layout.column()
            col.label(text=str(reason)[:120] or "Unknown error")
            col.label(text="Undo brings back what was in the scene before.")
            col.label(text="The system console has the details.")

        bpy.context.window_manager.popup_menu(draw, title=title, icon='ERROR')
    except Exception:
        pass  # headless or no window: the traceback is already printed


def _window_context():
    """A context with a window in it. A timer callback may run without one,
    and operators and screen members (`selected_objects`) need it. When there
    already is a window, nothing changes."""
    try:
        if getattr(bpy.context, "window", None) is None:
            windows = bpy.context.window_manager.windows
            if len(windows):
                return bpy.context.temp_override(window=windows[0])
    except Exception:
        pass
    return contextlib.nullcontext()


def _push_undo_step(message: str):
    """Give the push its own step in the undo history.

    Blender records a step when an OPERATOR finishes; a build launched from a
    timer leaves none, so undoing right after a push would go back past the
    user's own last action and take both away. A failed push gets its step
    too: a replace wipes the previous port before building the new one, and
    this is what makes that recoverable."""
    try:
        bpy.ops.ed.undo_push(message=message)
    except Exception as exc:
        print(f"[Porter] Couldn't record an undo step: {exc}")


def _render_running() -> bool:
    """Changing the scene while a render or a bake reads it can crash Blender,
    so a push that lands in the middle of one waits in the queue."""
    check = getattr(bpy.app, "is_job_running", None)
    if check is None:
        return False
    try:
        return bool(check('RENDER') or check('OBJECT_BAKE'))
    except (TypeError, ValueError):
        return False


def _mirror_settings(target, overrides: dict):
    """Copy the settings this push arrived with into the Blender panel.

    The sender's settings win over the scene's, and until now they were not
    written anywhere: the panel could show a Text Bevel of 0 while the port used
    2. Nothing on screen said so, which cost a whole session of measurements
    that did not add up. The field now says what the port was made with, which
    is what anyone expects of a field.

    These are the settings of the Rebuild tab. The Import tab has its own
    (`Scene.ai2b_import`), so a push never changes how the next SVG comes in.

    `Scene.ai2b_settings` lives INSIDE the .blend, so this is not forgotten
    when Blender restarts. It is forgotten when a new file is opened.

    A setting this Blender does not have is skipped silently on purpose: a
    sender newer than the add-on must not bring down a push that otherwise
    works.
    """
    for attr, value in overrides.items():
        if not hasattr(target, attr):
            continue
        try:
            setattr(target, attr, value)
        except (AttributeError, TypeError, ValueError):
            pass


def _import_payload(body: str):
    scene = bpy.context.scene
    settings = scene.ai2b_settings
    try:
        doc, overrides = payload.parse_payload(body)
        _state["last_body"] = body  # it parsed: worth rebuilding later
        if overrides:
            settings = payload.SettingsOverlay(settings, overrides)
            _mirror_settings(scene.ai2b_settings, overrides)
        stats = build.build_document(doc, settings, bpy.context)
    except Exception as exc:  # a bad push must never kill the timer
        traceback.print_exc()
        _state["status"] = f"Push failed: {exc}"
        _notify_failure("Porter couldn't import this transfer", exc)
        return
    # Report by NAME, not by count: people recognize their frames, not how
    # many shapes Blender counted inside them.
    msg = f"Imported: {', '.join(stats.parents) if stats.parents else doc.name}"
    msg += stats.warning_summary()
    if stats.missing_fonts:
        msg += (
            f" — missing fonts: {', '.join(stats.missing_fonts)}. "
            f"Add them to Blender, then use '{font_matcher.MATCH_FONTS_LABEL}'."
        )
    for w in stats.warnings:
        print(f"[Porter] {w}")
    _state["status"] = msg
    print(f"[Porter] Push imported — {msg}")
    if stats.missing_fonts:
        _notify_missing_fonts(stats.missing_fonts)


def last_push_available() -> bool:
    return bool(_state.get("last_body"))


def rebuild_last_push(context) -> str:
    """Build the last push again with the PANEL's settings.

    The panel shows the values the last push came with (`_mirror_settings`),
    but editing them did nothing until Figma pushed again: every extrude or
    bevel you wanted to try meant switching apps and waiting for a full
    export. This rebuilds from the body kept in memory, with the panel as the
    only source of settings — the sender's are already in it, plus whatever
    the user changed — and always as a replace, because a rebuild that
    duplicates the port is not a rebuild. Returns the status line, or an
    error message starting with "Rebuild failed".
    """
    body = _state.get("last_body")
    if not body:
        return "Rebuild failed: nothing has been pushed yet."
    scene = context.scene
    settings = payload.SettingsOverlay(scene.ai2b_settings,
                                       {"replace_existing": True})
    try:
        doc, _overrides = payload.parse_payload(body)
        stats = build.build_document(doc, settings, context)
    except Exception as exc:
        traceback.print_exc()
        _state["status"] = f"Rebuild failed: {exc}"
        return _state["status"]
    msg = f"Rebuilt: {', '.join(stats.parents) if stats.parents else doc.name}"
    msg += stats.warning_summary()
    for w in stats.warnings:
        print(f"[Porter] {w}")
    _state["status"] = msg
    return msg


# How often the main thread looks at the queue. The POST only enqueues (it
# returns in 2,5 ms, measured), so this interval IS the dead wait before a push
# starts building: at half a second it was 250 ms on average, a quarter of the
# time a port takes (auditoria fase 2).
#
# So it goes fast right after activity and slow again once things go quiet.
# Idle, it behaves exactly like before; while you are porting, the push starts
# almost at once. The fast tick costs a get_nowait on an empty queue, which is
# microseconds, but it does keep Blender a little less idle — hence the
# stepping down instead of a flat 50 ms.
#
# NOT done, deliberately: having do_POST register a one-shot timer itself would
# take the wait to zero, but that calls bpy.app.timers from the server thread
# and it is NOT verified that this is safe in 5.2.
_POLL_FAST = 0.05
# Idle used to be half a second, and the FIRST push of a session always pays it
# in full because nothing woke the timer up before. Measured over two real
# ports: 400 and 450 ms of dead wait against a ~6 s port. At 0.15 the worst
# wait is 150 ms and the average 75, in exchange for 6.7 wake-ups per second
# while idle instead of 2, each one a get_nowait on an empty queue.
_POLL_IDLE = 0.15
_POLL_QUIET_TICKS = 60      # ~3 s of silence at the fast rate


def _process_queue():
    if _state["server"] is None:
        return None  # unregisters the timer
    if not _state["queue"].empty() and _render_running():
        return _POLL_IDLE  # stays queued; built when the render ends
    # ONE push per tick, not the whole queue: each build blocks the main
    # thread for seconds, and draining N of them in a row froze Blender for
    # N builds without a redraw in between. Returning between pushes costs one
    # fast tick (50 ms) and gives the UI its frame.
    #
    # And nothing here may raise past this point. `_import_payload` guards the
    # build; this guards the rest (the redraw, the queue itself), because an
    # exception escaping a timer callback unregisters it silently — the same
    # deaf-listener symptom 0.80.0 fixed for file loads, by another route.
    worked = False
    try:
        body = _state["queue"].get_nowait()
        worked = True
        with _window_context():
            _import_payload(body)
            _push_undo_step("Porter: import")
        _redraw_3d_views()
    except queue.Empty:
        pass
    except Exception:
        traceback.print_exc()
    if worked:
        _state["idle_ticks"] = 0
    else:
        _state["idle_ticks"] = _state.get("idle_ticks", 0) + 1
    return (_POLL_FAST if _state["idle_ticks"] < _POLL_QUIET_TICKS
            else _POLL_IDLE)


# Blender's "Allow Online Access" (Preferences > System). The Live Link never
# leaves the machine — it binds 127.0.0.1 and the design comes from a plugin
# running on the same computer — but the manifest declares the `network`
# permission, and extensions.blender.org requires every add-on that declares it
# to honour this preference: "If using network permission, the add-on is
# expected to check for bpy.app.online_access" (moderation guidelines, Violations
# in Code #7, where the reviewer greps for this exact name).
#
# Whether loopback is exempt is NOT documented anywhere, so the add-on obeys the
# strict reading. The cost is real and known: with online access off, a fresh
# install receives nothing until the user turns it on. That is why the panel
# says so in words instead of just looking broken, and why the wording names the
# preference the way Blender does.
_ONLINE_OFF = ("Blender's Allow Online Access is off, so the connection can't "
               "open. Turn it on in Preferences > System and Porter connects "
               "by itself.")

# How often _follow_online_access looks, in seconds.
_ONLINE_CHECK = 1.0


def online_access_allowed() -> bool:
    # Absent before 4.2, and 4.2 is now exactly the add-on's floor — so this
    # getattr stopped being belt and braces and became load-bearing: it is the
    # oldest supported build that first has the attribute, and anything the
    # manifest lets in below it would have none. Assume allowed rather than
    # lock the feature out for a reason nobody can see.
    return bool(getattr(bpy.app, "online_access", True))


def start(port: int) -> str:
    if is_running():
        return "Already listening"
    if not online_access_allowed():
        _state["error"] = _ONLINE_OFF
        return _state["error"]
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    except OSError as exc:
        _state["error"] = f"Could not open port {port}: {exc}"
        return _state["error"]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _state.update(
        server=server, thread=thread, port=port,
        status="", error="",  # panel shows the friendly default status
    )
    _state["idle_ticks"] = 0
    # persistent=True, and it is load-bearing: Blender removes every
    # non-persistent timer when a file is loaded, but it does NOT touch the
    # server thread. Without it, opening another .blend left the socket
    # accepting pushes — 200 OK, the plugin reports "ported" — with nobody
    # draining the queue, and only restarting Blender brought it back. The
    # drain has to outlive the file for the same reason the server does.
    #
    # And only if it is not already there: after stop() the old timer lives
    # until its next tick notices the server is gone, and a start() landing
    # before that tick (preferences toggled off and on) would register a second
    # drain over the same queue.
    if not bpy.app.timers.is_registered(_process_queue):
        bpy.app.timers.register(_process_queue, first_interval=_POLL_FAST,
                                persistent=True)
    return ""


def start_first_available(preferred_port: int = DEFAULT_PORT) -> str:
    """Try `preferred_port`, then fall back through the rest of PORT_RANGE.

    Before this existed, a taken port surfaced only as "Couldn't connect"
    with nothing more actionable than "see the add-on preferences" — and what
    was IN the preferences was just "Could not open port 8787: Address
    already in use", a real conflict (two Blender instances, or one that
    crashed and left its listener orphaned) that `start()` never tried to
    work around. The range already exists for exactly this (see PORT_RANGE
    above); walking it here does so silently, so the common case just works
    instead of asking the user to open preferences and pick a different port
    by hand.

    Only reports an error (and only then does the panel say "Couldn't
    connect") when EVERY port in the range is taken."""
    if is_running():
        return ""
    # Before the loop: no port was tried, so this must not be reported as
    # "ports in use". It was, and it sent the user looking for a Blender
    # still open when what was off was a preference (4.2, 22-12-2026).
    if not online_access_allowed():
        _state["error"] = _ONLINE_OFF
        return _state["error"]
    ports = list(PORT_RANGE)
    if preferred_port in ports:
        ports.remove(preferred_port)
        ports.insert(0, preferred_port)
    last_error = ""
    for port in ports:
        error = start(port)
        if not error:
            return ""
        last_error = error
    _state["error"] = (
        f"Couldn't open any port in {MIN_PORT}-{MAX_PORT}. Close other "
        "Blender windows or apps that might be using them, then turn this "
        f"connection off and on again. ({last_error})"
    )
    return _state["error"]


def _connection_enabled() -> bool:
    """Whether the user wants the connection on at all (add-on preferences —
    a real, persisted preference rather than session-only state, so turning
    it off actually stays off across restarts)."""
    try:
        from . import preferences
        return preferences.is_connection_enabled()
    except Exception:
        return True  # under the test harness, or preferences failed to load


def _autostart():
    """Start the listener without user action, once Blender has finished
    loading — unless the preference says not to. If the port is taken
    (another Blender instance, another app), or online access is off, fail
    quietly: the panel shows why. Turning the preference off and back on tries
    the ports again; online access is followed by _follow_online_access."""
    if is_running() or not _connection_enabled():
        return None
    error = start_first_available()
    if error:
        print(f"[Porter] Live Link auto-start: {error}")
    else:
        print(f"[Porter] {tech_status()}")
    return None  # one-shot timer


def _follow_online_access():
    """Timer: close the connection when Allow Online Access is turned off, and
    open it again when it comes back.

    It used to be read only when opening. Turned off later, the server went on
    listening and the panel went on saying "ready" (seen in 4.2, 24-12-2026);
    turned on later, nothing happened until the connection was switched off and
    on. This looks once a second because the setting is Blender's, not ours,
    so there is no update callback of ours to hang it from.

    It reopens only what the missing permission kept closed. A taken port has
    its own error, and retrying it every second would fight the other Blender
    for it."""
    try:
        allowed = online_access_allowed()
        changed = False
        if is_running() and not allowed:
            stop()
            _state["error"] = _ONLINE_OFF
            changed = True
        elif (allowed and not is_running() and _state["error"] == _ONLINE_OFF
                and _connection_enabled()):
            start_first_available()
            changed = True
        if changed:
            _redraw_3d_views(('VIEW_3D', 'PREFERENCES'))
    except Exception:
        traceback.print_exc()  # raising would unregister the timer for good
    return _ONLINE_CHECK


def stop():
    server = _state["server"]
    if server is None:
        return
    _state["server"] = None  # timer sees this and unregisters itself
    server.shutdown()
    server.server_close()
    _state["thread"] = None
    _state["status"] = ""


class AI2B_OT_show_connection_prefs(bpy.types.Operator):
    """Open the preferences where the connection lives — System if Allow
    Online Access is what's blocking it, this add-on's own otherwise"""

    bl_idname = "ai2b.show_connection_prefs"
    bl_label = "Open Preferences"

    def execute(self, context):
        bpy.ops.screen.userpref_show('INVOKE_DEFAULT')
        if not online_access_allowed():
            # Nothing in THIS add-on's preferences can fix this one — the
            # setting that can is Blender's own, two menus away.
            context.preferences.active_section = 'SYSTEM'
            return {'FINISHED'}
        context.preferences.active_section = 'ADDONS'
        # Filter + auto-expand so the on/off toggle is the first and only
        # thing visible — "see the add-on preferences" used to mean "go find
        # it yourself in an alphabetical list of forty add-ons".
        context.window_manager.addon_search = "Porter"
        try:
            bpy.ops.preferences.addon_expand(module=__package__)
        except Exception:
            pass
        return {'FINISHED'}


class AI2B_OT_rebuild_last_push(bpy.types.Operator):
    """Builds the last design sent from Figma again with these settings,
    replacing the previous one. No need to go back to Figma"""

    bl_idname = "ai2b.rebuild_last_push"
    bl_label = "Rebuild Last Port"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, _context):
        return last_push_available()

    def execute(self, context):
        msg = rebuild_last_push(context)
        if msg.startswith("Rebuild failed"):
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}
        self.report({'INFO'}, msg)
        _redraw_3d_views()
        return {'FINISHED'}


_classes = (AI2B_OT_show_connection_prefs, AI2B_OT_rebuild_last_push)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    # Auto-start: deferred one tick so registration finishes first
    try:
        # persistent for the same reason as the queue timer: `blender
        # file.blend` (or double-clicking one) loads the file AFTER add-on
        # registration, which would drop this one-shot before it ever fires
        # and leave the connection off with nothing saying why.
        bpy.app.timers.register(_autostart, first_interval=0.5,
                                persistent=True)
        bpy.app.timers.register(_follow_online_access,
                                first_interval=_ONLINE_CHECK, persistent=True)
    except Exception:
        pass  # background/CLI without timers: manual Start still works


def unregister():
    if bpy.app.timers.is_registered(_follow_online_access):
        bpy.app.timers.unregister(_follow_online_access)
    stop()
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
