#!/usr/bin/env python3
"""state_reliability_v6 — state-perception & action-reliability layer for Skydive Live (v6).

Stdlib-only, wire-compatible with the resident Swift ``skydive_axd`` daemon (newline JSON over a
Unix socket: ``ok/error/ms/rev/elements/static/url/title``).  Importing this module has no side
effects and touches no service, socket, file or environment secret; every external interaction is
through injected callables / duck-typed clients.

What this module provides (all pure or injectable, so it is unit-testable with fakes and recorded
state; real-UI specifics are listed in STATE_RELIABILITY_V6.md):

1. Event-driven state tracking (AXObserver layer)
   - ``classify_notification`` / ``decode_axd_event`` / ``decode_wait_event_response``: map the
     existing daemon ``watch`` / ``event_seq`` / ``wait_event`` protocol (and the proposed v0.2
     ``events[]`` payload) to typed ``EventRecord`` objects with state domains
     (focus/window/title/value/selection/layout/tree/geometry/scroll).
   - ``EventTracker``: turns raw notification bursts into coalesced ``EventBurst`` records and
     offers ``wait_change`` / ``wait_settle`` (quiet-period debounce) instead of fixed sleeps.
     ``FakeEventSource`` is the deterministic test double.
   - ``DomRefreshHooks``: debounced DOM refresh scheduler driven by AX events and post-action
     hooks, with a TTL cache and ``dom_summary`` compatible with the existing fast agent.
   - ``EXT_DOM_JS``: drop-in extension of the Safari JS state probe that adds scroll geometry.

2. Multi-window enumeration / active-window tracking
   - ``WindowInfo`` / ``parse_windows`` (tolerant of skydive_native, CGWindowList and extended
     axd shapes), ``select_main_window`` / ``active_window`` (Mars WindowPick ordering),
     ``WindowRegistry`` (opened/closed/moved/title/active diffs), ``window_for_point`` and
     ``detect_focus_after_input`` (focus-theft vs target-opened-window, after Mars Router+Focus).

3. Scroll position / state tracking
   - ``ScrollState`` + ``parse_scroll_state`` (DOM scroll geometry first, AX scroll-bar value
     second), anchor-text movement estimator (``estimate_anchor_movement``), ``ScrollTracker``
     with ``note_action`` / ``observe`` -> ``ScrollOutcome`` (moved / no_change / clamped_* /
     moved_opposite), ``scroll_delta_to_progress`` and ``validate_scroll_target`` (CGEvent scroll
     is posted at a screen point, so the target window must own that point and be frontmost).

4. Action rev validation / rollback transaction ledger
   - ``RevTracker`` + ``validate_rev`` + ``validate_action_binding`` + capture tokens
     (``r<rev>:<eid>`` / Mars-style ``c<capture>:<index>``) and daemon error decoding
     (``stale_action``/``stale_cache_miss``/``stale_role_mismatch``/``stale_text_mismatch``).
   - ``classify_reversibility`` + ``TransactionManager``: pre-action snapshot, duplicate guard,
     post-action state diff, Mars-style partial text landing, safe rollback (restore previous
     field value / restore previous selection / inverse scroll) and honest refusal when unsafe
     or when newer state conflicts.
   - ``TransactionLedger``: append-only JSONL with a SHA-256 hash chain; secret typing redacted.

5. Opt-in adapter
   - ``StateReliabilityAdapter`` (env ``SKYDIVE_STATE_V6=1``): wraps the fast agent loop without
     changing any running service.  Disabled by default; ``before_action`` returns an allow
     passthrough and nothing is written or called.

6. Recorded-ledger replay
   - ``replay_ledger_metrics`` / ``parse_dom_summary``: offline metrics from existing
     ``results/action_ledger.jsonl`` files (no UI, no service calls).

Ideas borrowed (read-only) from:
- OpenSkydive Mars (MIT, clone at pipeline/external_refs/openskydive_mars-crm-agent, commit
  fdc2122): snapshot-scoped capture tokens, stale list-item value tracking, partial text landing,
  window pick / new-window pick, focus restoration, AXScrollToVisible geometry.
- freefall (MIT, pin 67d3757, scratch/freefall_integ/freefall): scroll pixel/line mapping,
  frontmost read-back via lsappinfo, window-scoped input planning.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

VERSION = "6.0.0"

# ---------------------------------------------------------------------------------------------
# Protocol vocabulary (mirrors native/skydive_axd.swift + proposed v0.2 additions)
# ---------------------------------------------------------------------------------------------

#: Notifications registered by the current Swift daemon (keep in sync with startWatch()).
AX_NOTIFICATIONS: tuple[str, ...] = (
    "AXFocusedWindowChanged", "AXFocusedUIElementChanged", "AXWindowCreated",
    "AXTitleChanged", "AXValueChanged", "AXSelectedChildrenChanged",
    "AXLayoutChanged", "AXMoved", "AXResized", "AXMainWindowChanged",
)
#: Additional notifications worth registering in the v0.2 daemon (verify the Swift constant names
#: against the installed SDK before compiling).
AX_NOTIFICATIONS_V6_EXTRA: tuple[str, ...] = (
    "AXSelectedTextChanged", "AXRowCountChanged", "AXRowExpanded", "AXRowCollapsed",
    "AXWindowMoved", "AXWindowResized", "AXSheetCreated", "AXWindowMiniaturized",
    "AXWindowDeminiaturized",
)

#: Error strings the current daemon returns (native/skydive_axd.swift staleCheck + handlers).
AXD_ERRORS: tuple[str, ...] = (
    "stale_action", "stale_cache_miss", "stale_role_mismatch", "stale_text_mismatch",
    "stale element id", "no window/webarea", "pid required", "no field element",
    "not pressable", "menu item not found",
)

#: Commands the current daemon understands (for reference / capability probing).
AXD_LEGACY_COMMANDS: tuple[str, ...] = (
    "ping", "front", "activate", "dump", "url", "press", "focus", "setvalue", "wait_nav",
    "clickxy", "scroll", "menu", "watch", "event_seq", "wait_event", "quit",
)

#: Proposed v6 protocol additions; every one is optional and callers must degrade gracefully
#: when the running daemon replies ``{"ok": false, "error": "unknown cmd ..."}``.
AXD_EXTENSION_COMMANDS: dict[str, dict[str, Any]] = {
    "windows": {"req": {}, "resp": "front + windows[{window_id,pid,app,title,x,y,w,h,layer,"
                                    "onscreen,main,focused,z}]"},
    "drain_events": {"req": {"since": "int", "max": "int=64"},
                     "resp": "events[{seq,kind,pid,window_id,role,title,ts,burst}]"},
    "scroll_state": {"req": {"pid": "int"},
                     "resp": "areas[{role,orientation,value,min,max,value_percent,x,y,w,h,uid}]"},
    "getvalue": {"req": {"pid": "int", "id": "int", "rev": "int"},
                 "resp": "value,selected,checked,role,text,uid"},
    "element_info": {"req": {"pid": "int", "id": "int"},
                     "resp": "role,text,value,selected,checked,focused,enabled,uid,window_id"},
}

#: State domains a notification can dirty.
DOMAINS: tuple[str, ...] = ("focus", "window", "title", "value", "selection", "layout", "tree",
                            "geometry", "scroll")

_NORM_DOMAINS: dict[str, frozenset[str]] = {
    "focusedwindowchanged": frozenset({"focus", "window"}),
    "focuseduielementchanged": frozenset({"focus"}),
    "windowcreated": frozenset({"window", "tree"}),
    "windowmoved": frozenset({"window", "geometry"}),
    "windowresized": frozenset({"window", "geometry"}),
    "windowminiaturized": frozenset({"window"}),
    "windowdeminiaturized": frozenset({"window"}),
    "titlechanged": frozenset({"title", "tree"}),
    "valuechanged": frozenset({"value"}),
    "selectedchildrenchanged": frozenset({"selection"}),
    "selectedtextchanged": frozenset({"selection", "value"}),
    "layoutchanged": frozenset({"layout", "tree"}),
    "moved": frozenset({"geometry", "window"}),
    "resized": frozenset({"geometry", "window"}),
    "mainwindowchanged": frozenset({"focus", "window"}),
    "rowcountchanged": frozenset({"tree", "layout"}),
    "rowexpanded": frozenset({"tree", "layout"}),
    "rowcollapsed": frozenset({"tree", "layout"}),
    "sheetcreated": frozenset({"window", "tree"}),
    "scrollpositionchanged": frozenset({"scroll"}),
}

DOM_RELEVANT_DOMAINS: frozenset[str] = frozenset(
    {"value", "selection", "layout", "focus", "title", "tree"})
SCROLL_RELEVANT_DOMAINS: frozenset[str] = frozenset(
    {"scroll", "layout", "geometry", "window", "tree"})

FIELD_ROLES: frozenset[str] = frozenset(
    {"textfield", "searchfield", "textarea", "combobox", "securetextfield", "password"})
SELECTABLE_ROLES: frozenset[str] = frozenset(
    {"radio", "radiobutton", "checkbox", "check box", "tab", "menuitem", "menubutton", "option"})
LABEL_ROLES: frozenset[str] = frozenset({"button", "link", "menuitem"})

#: Labels whose click is treated as irreversible (order/submit/delete/send/...).
IRREVERSIBLE_LABEL_RE = re.compile(
    r"(place\s*order|checkout|check\s*out|pay\b|payment|purchase|buy\b|submit|confirm|delete|"
    r"remove|send\b|approve|reject|archive|trash|撤\s*销|下\s*单|提\s*交|支\s*付|购\s*买|删\s*除|"
    r"发\s*送|确\s*认|审\s*批)", re.I)

#: Python-side default matching the fast agent's duplicate guard.
DUPLICATE_BLOCKED_CODE = "duplicate_action_no_state_change"
DUPLICATE_HINT_TEMPLATE = (
    "Guard blocked {what}: you already did it and the screen state did not change. "
    "Do not repeat it; choose the next needed control or a different element.")

GENESIS_HASH = "0" * 64
_SECRET_KEY_RE = re.compile(r"(token|secret|password|passwd|api[_-]?key|authorization|cookie)",
                            re.I)


# ---------------------------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------------------------

def _as_int(v: Any, default: int = 0) -> int:
    try:
        if isinstance(v, bool):
            return int(v)
        return int(v)
    except Exception:
        return default


def _as_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      default=_json_default)


def _json_default(o: Any) -> Any:
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if hasattr(o, "to_dict"):
        return o.to_dict()
    return str(o)


def stable_hash(obj: Any, *, n: int = 16) -> str:
    """Deterministic short hash of a JSON-serializable object (stable across processes)."""
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()[:n]


def stable_token(obj: Any, *, n: int = 16) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()[:n]


def _norm_kind(kind: Any) -> str:
    k = str(kind or "").strip()
    if k.startswith("AX"):
        k = k[2:]
    if k.endswith("Notification"):
        k = k[: -len("Notification")]
    return k.lower()


def redact_mapping(obj: Any, *, max_depth: int = 6) -> Any:
    """Return a copy of ``obj`` with values under secret-looking keys replaced by '***'."""
    if max_depth <= 0:
        return obj
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if _SECRET_KEY_RE.search(ks):
                out[ks] = "***"
            else:
                out[ks] = redact_mapping(v, max_depth=max_depth - 1)
        return out
    if isinstance(obj, (list, tuple)):
        return [redact_mapping(v, max_depth=max_depth - 1) for v in obj]
    return obj


class _ManualClock:
    """Deterministic clock for tests (callable, seconds)."""

    def __init__(self, t: float = 1000.0):
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> float:
        self.t += float(seconds)
        return self.t


# ---------------------------------------------------------------------------------------------
# Snapshot-scoped capture tokens (borrowed from Mars CaptureToken.swift / capture-token.js)
# ---------------------------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"^([rc])(\d+):(\d+)$")


@dataclass(frozen=True)
class CaptureToken:
    """A snapshot-scoped element reference such as ``r7:4`` (rev 7, element 4) or ``c12:4``."""
    prefix: str
    capture: int
    index: int

    def format(self) -> str:
        return f"{self.prefix}{self.capture}:{self.index}"


def format_capture_token(rev_or_capture: int | str, index: int, *, prefix: str = "r") -> str:
    """Format a token.  ``r`` binds to the daemon's dump ``rev``; ``c`` to a per-pid capture id."""
    if isinstance(rev_or_capture, str) and rev_or_capture[:1] in ("r", "c") and ":" in rev_or_capture:
        return rev_or_capture
    s = str(rev_or_capture).strip()
    if s[:1] in ("r", "c"):
        p, s = s[0], s[1:]
    else:
        p = prefix if prefix in ("r", "c") else "r"
    return f"{p}{int(s)}:{int(index)}"


def parse_capture_token(raw: Any) -> CaptureToken | None:
    if isinstance(raw, CaptureToken):
        return raw
    if not isinstance(raw, str):
        return None
    m = _TOKEN_RE.match(raw.strip())
    if not m:
        return None
    return CaptureToken(prefix=m.group(1), capture=int(m.group(2)), index=int(m.group(3)))


def validate_capture_token(token: Any, *, current_rev: int | None = None,
                           current_capture: int | str | None = None) -> tuple[bool, str]:
    """Validate a capture token against the current snapshot identity.

    Returns ``(ok, code)`` where code is ``ok``, ``bad_token``, ``stale_rev``, ``stale_capture``
    or ``unverified`` (identity unknown).
    """
    tok = parse_capture_token(token)
    if tok is None:
        return False, "bad_token"
    if tok.prefix == "c":
        if current_capture is None:
            return True, "unverified"
        cur = str(current_capture)
        want = f"c{tok.capture}"
        # accept "c12" or numeric 12
        if cur == want or cur == str(tok.capture):
            return True, "ok"
        return False, "stale_capture"
    if current_rev is None:
        return True, "unverified"
    if int(current_rev) != tok.capture:
        return False, "stale_rev"
    return True, "ok"


# ---------------------------------------------------------------------------------------------
# Multi-window enumeration / active-window tracking
# ---------------------------------------------------------------------------------------------

@dataclass
class WindowInfo:
    """One top-level window in CGWindowList order (lower ``z`` = closer to the front)."""
    window_id: int = 0
    pid: int = 0
    app: str = ""
    title: str = ""
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0
    layer: int = 0
    onscreen: bool = True
    main: bool = False
    focused: bool = False
    z: int = 0

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @property
    def center(self) -> tuple[float, float]:
        return (self.cx, self.cy)

    @property
    def usable(self) -> bool:
        return self.w >= 2.0 and self.h >= 2.0

    @property
    def is_standard(self) -> bool:
        return self.layer == 0 and self.w >= 50.0 and self.h >= 50.0

    def contains(self, px: float, py: float, pad: float = 0.0) -> bool:
        return (self.x - pad) <= px <= (self.x + self.w + pad) and \
               (self.y - pad) <= py <= (self.y + self.h + pad)

    def to_dict(self) -> dict[str, Any]:
        return {"window_id": self.window_id, "pid": self.pid, "app": self.app, "title": self.title,
                "x": round(self.x, 1), "y": round(self.y, 1), "w": round(self.w, 1),
                "h": round(self.h, 1), "layer": self.layer, "onscreen": bool(self.onscreen),
                "main": bool(self.main), "focused": bool(self.focused), "z": int(self.z)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], *, z: int | None = None) -> "WindowInfo":
        """Tolerant of skydive_native ({id,owner,name,pid,layer,x,y,w,h}), raw CGWindowList
        (kCGWindow* keys with nested kCGWindowBounds) and the proposed axd ``windows`` shape."""
        b = d.get("kCGWindowBounds") if isinstance(d.get("kCGWindowBounds"), Mapping) else None
        if b is None and isinstance(d.get("bounds"), Mapping):
            b = d["bounds"]

        def _get(*keys: str, default: Any = None) -> Any:
            for k in keys:
                if k in d and d[k] is not None:
                    return d[k]
            return default

        wid = _as_int(_get("window_id", "id", "number", "kCGWindowNumber", default=0))
        x = _as_float(_get("x", "X", default=0.0))
        y = _as_float(_get("y", "Y", default=0.0))
        w = _as_float(_get("w", "width", "Width", default=0.0))
        h = _as_float(_get("h", "height", "Height", default=0.0))
        if b is not None:
            x = _as_float(b.get("X", b.get("x", x)))
            y = _as_float(b.get("Y", b.get("y", y)))
            w = _as_float(b.get("Width", b.get("width", b.get("w", w))))
            h = _as_float(b.get("Height", b.get("height", b.get("h", h))))
        onscreen_raw = _get("onscreen", "is_onscreen", "kCGWindowIsOnscreen", default=None)
        onscreen = True if onscreen_raw is None else bool(onscreen_raw)
        return cls(
            window_id=wid,
            pid=_as_int(_get("pid", "kCGWindowOwnerPID", "owner_pid", default=0)),
            app=str(_get("app", "owner", "kCGWindowOwnerName", "owner_name", default="") or ""),
            title=str(_get("title", "name", "kCGWindowName", default="") or ""),
            x=x, y=y, w=w, h=h,
            layer=_as_int(_get("layer", "kCGWindowLayer", default=0)),
            onscreen=onscreen,
            main=bool(_get("main", "is_main", default=False)),
            focused=bool(_get("focused", "is_focused", default=False)),
            z=_as_int(_get("z", default=0)) if z is None else int(z),
        )


def parse_windows(raw: Any, *, front_pid: int | None = None) -> list[WindowInfo]:
    """Parse a window list from any supported provider shape into front-to-back ``WindowInfo``.

    ``front_pid`` is accepted for signature symmetry with providers but does not reorder windows;
    CGWindowList / skydive_native already return them front-to-back.
    """
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        if isinstance(raw.get("windows"), (list, tuple)):
            raw = raw["windows"]
        elif "ok" in raw and "windows" not in raw:
            return []
        else:
            raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[WindowInfo] = []
    for i, item in enumerate(raw):
        if isinstance(item, WindowInfo):
            item = item.to_dict()
        if not isinstance(item, Mapping):
            continue
        wi = WindowInfo.from_dict(item, z=i)
        if wi.window_id == 0 and wi.pid == 0 and wi.w <= 0:
            continue
        if wi.window_id == 0:
            wi.window_id = -(i + 1)  # synthetic id for diffing windows without a CG id
        out.append(wi)
    # Re-index z from list order (CGWindowList order is authoritative).
    for i, wi in enumerate(out):
        wi.z = i
    return out


def _is_panel(w: WindowInfo) -> bool:
    return w.layer > 0 and w.onscreen and w.w > 180.0 and w.h > 60.0


def _is_new_window(w: WindowInfo) -> bool:
    return w.onscreen and ((w.layer == 0 and w.w > 120.0 and w.h > 80.0) or _is_panel(w))


def select_main_window(candidates: Sequence[WindowInfo], *, ax_main_id: int | None = None,
                       ax_focused_id: int | None = None,
                       screen_width: float | None = None) -> WindowInfo | None:
    """Pick the app's active/main window from its candidates.

    Order (after Mars ``WindowPick.main``): explicit AX focused window, AX main window if on
    screen, first on-screen window in list order, AX main even off-screen, largest titled window,
    largest window not spanning the whole screen (untitled), largest window.
    """
    cands = [w for w in candidates if w.usable]
    if not cands:
        return None

    def _by_id(wid: int | None) -> WindowInfo | None:
        if wid is None:
            return None
        for w in cands:
            if w.window_id == wid:
                return w
        return None

    if ax_focused_id is not None:
        w = _by_id(ax_focused_id)
        if w is not None:
            return w
    if ax_main_id is not None:
        w = _by_id(ax_main_id)
        if w is not None and w.onscreen:
            return w
    on = sorted((w for w in cands if w.onscreen), key=lambda w: w.z)
    if on:
        return on[0]
    if ax_main_id is not None:
        w = _by_id(ax_main_id)
        if w is not None:
            return w
    titled = [w for w in cands if w.title.strip()]
    if titled:
        return max(titled, key=lambda w: (w.area, -w.z))
    if screen_width:
        not_full = [w for w in cands if int(round(w.w)) != int(round(screen_width))]
        if not_full:
            return max(not_full, key=lambda w: (w.area, -w.z))
    return max(cands, key=lambda w: (w.area, -w.z))


def active_window(windows: Sequence[WindowInfo], front_pid: int | None, *,
                  ax_main_id: int | None = None, ax_focused_id: int | None = None,
                  screen_width: float | None = None) -> WindowInfo | None:
    """The frontmost application's active window (None if the front app lists no window)."""
    if not windows:
        return None
    if front_pid is None:
        return None
    cands = [w for w in windows if int(w.pid) == int(front_pid)]
    if not cands:
        return None
    return select_main_window(cands, ax_main_id=ax_main_id, ax_focused_id=ax_focused_id,
                              screen_width=screen_width)


def window_for_point(windows: Sequence[WindowInfo], x: float, y: float, *,
                     layer0_only: bool = False, min_size: float = 2.0) -> WindowInfo | None:
    """Frontmost window containing the screen point (by z order)."""
    hits = [w for w in windows
            if w.onscreen and w.w >= min_size and w.h >= min_size and w.contains(x, y)
            and (not layer0_only or w.layer == 0)]
    if not hits:
        return None
    return min(hits, key=lambda w: w.z)


@dataclass
class WindowTransition:
    seq: int = 0
    ts: float = 0.0
    opened: list[WindowInfo] = field(default_factory=list)
    closed: list[WindowInfo] = field(default_factory=list)
    title_changed: list[dict[str, Any]] = field(default_factory=list)
    geometry_changed: list[dict[str, Any]] = field(default_factory=list)
    active_before: WindowInfo | None = None
    active_after: WindowInfo | None = None
    front_pid_before: int | None = None
    front_pid_after: int | None = None
    n_windows: int = 0
    n_onscreen: int = 0

    @property
    def active_changed(self) -> bool:
        a, b = self.active_before, self.active_after
        if a is None and b is None:
            return False
        if a is None or b is None:
            return True
        return a.window_id != b.window_id or a.pid != b.pid or a.title != b.title

    @property
    def front_changed(self) -> bool:
        return self.front_pid_before != self.front_pid_after

    def new_window_for(self, pid: int) -> WindowInfo | None:
        """The largest/widest new window opened by ``pid`` this transition (front-most first)."""
        cands = [w for w in self.opened if int(w.pid) == int(pid) and _is_new_window(w)]
        if not cands:
            return None
        return min(cands, key=lambda w: w.z)

    def new_panels_for(self, pid: int) -> list[WindowInfo]:
        return [w for w in self.opened if int(w.pid) == int(pid) and _is_panel(w)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq, "ts": round(self.ts, 3), "n_windows": self.n_windows,
            "n_onscreen": self.n_onscreen,
            "opened": [w.to_dict() for w in self.opened[:8]],
            "closed": [w.to_dict() for w in self.closed[:8]],
            "title_changed": self.title_changed[:8], "geometry_changed": self.geometry_changed[:8],
            "active_before": self.active_before.to_dict() if self.active_before else None,
            "active_after": self.active_after.to_dict() if self.active_after else None,
            "active_changed": self.active_changed, "front_changed": self.front_changed,
            "front_pid_before": self.front_pid_before, "front_pid_after": self.front_pid_after,
        }


class WindowRegistry:
    """Tracks the window list and active window across observations (thread-safe)."""

    def __init__(self, *, max_history: int = 32, geometry_eps: float = 2.0,
                 clock: Callable[[], float] = time.monotonic):
        self._lock = threading.RLock()
        self._clock = clock
        self._geometry_eps = float(geometry_eps)
        self._windows: list[WindowInfo] = []
        self._front_pid: int | None = None
        self._active: WindowInfo | None = None
        self._seq = 0
        self._history: deque[WindowTransition] = deque(maxlen=max_history)

    def snapshot_state(self) -> list[WindowInfo]:
        with self._lock:
            return [WindowInfo(**w.to_dict()) for w in self._windows]

    def update(self, raw_windows: Any, *, front_pid: int | None = None,
               ax_main_id: int | None = None, ax_focused_id: int | None = None,
               screen_width: float | None = None, ts: float | None = None) -> WindowTransition:
        new = parse_windows(raw_windows)
        with self._lock:
            prev = self._windows
            prev_by_id = {w.window_id: w for w in prev}
            new_by_id = {w.window_id: w for w in new}
            front_before = self._front_pid
            front_after = front_pid if front_pid is not None else self._front_pid
            act_before = self._active
            act_after = None
            if front_after is not None:
                act_after = active_window(new, front_after, ax_main_id=ax_main_id,
                                          ax_focused_id=ax_focused_id, screen_width=screen_width)
            elif new:
                act_after = select_main_window(new, ax_main_id=ax_main_id,
                                               ax_focused_id=ax_focused_id,
                                               screen_width=screen_width)
            opened = [w for wid, w in new_by_id.items() if wid not in prev_by_id]
            closed = [w for wid, w in prev_by_id.items() if wid not in new_by_id]
            title_changed: list[dict[str, Any]] = []
            geom_changed: list[dict[str, Any]] = []
            for wid, w in new_by_id.items():
                old = prev_by_id.get(wid)
                if old is None:
                    continue
                if old.title != w.title:
                    title_changed.append({"window_id": wid, "before": old.title, "after": w.title})
                if (abs(old.x - w.x) > self._geometry_eps or abs(old.y - w.y) > self._geometry_eps
                        or abs(old.w - w.w) > self._geometry_eps
                        or abs(old.h - w.h) > self._geometry_eps):
                    geom_changed.append({"window_id": wid,
                                         "before": [round(old.x, 1), round(old.y, 1),
                                                    round(old.w, 1), round(old.h, 1)],
                                         "after": [round(w.x, 1), round(w.y, 1),
                                                   round(w.w, 1), round(w.h, 1)]})
            self._seq += 1
            tr = WindowTransition(
                seq=self._seq, ts=float(ts if ts is not None else time.time()),
                opened=opened, closed=closed, title_changed=title_changed,
                geometry_changed=geom_changed, active_before=act_before, active_after=act_after,
                front_pid_before=front_before, front_pid_after=front_after,
                n_windows=len(new), n_onscreen=sum(1 for w in new if w.onscreen))
            self._windows = new
            self._front_pid = front_after
            self._active = act_after
            self._history.append(tr)
            return tr

    def windows(self) -> list[WindowInfo]:
        with self._lock:
            return list(self._windows)

    def active(self) -> WindowInfo | None:
        with self._lock:
            return self._active

    def front_pid(self) -> int | None:
        with self._lock:
            return self._front_pid

    def by_pid(self, pid: int) -> list[WindowInfo]:
        with self._lock:
            return [w for w in self._windows if int(w.pid) == int(pid)]

    def find(self, window_id: int) -> WindowInfo | None:
        with self._lock:
            for w in self._windows:
                if w.window_id == int(window_id):
                    return w
            return None

    def window_for_point(self, x: float, y: float, *, layer0_only: bool = False) -> WindowInfo | None:
        with self._lock:
            return window_for_point(self._windows, x, y, layer0_only=layer0_only)

    def transitions(self) -> list[WindowTransition]:
        with self._lock:
            return list(self._history)

    def as_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"front_pid": self._front_pid,
                    "active": self._active.to_dict() if self._active else None,
                    "windows": [w.to_dict() for w in self._windows]}

    def reset(self) -> None:
        with self._lock:
            self._windows = []
            self._front_pid = None
            self._active = None
            self._history.clear()


@dataclass
class FocusVerdict:
    code: str
    detail: str = ""
    opened_ids: list[int] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.code in ("ok", "target_opened_window")

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "ok": self.ok, "detail": self.detail,
                "opened_ids": list(self.opened_ids)}


def detect_focus_after_input(prev_front_pid: int | None, target_pid: int,
                             now_front_pid: int | None, before_windows: Sequence[WindowInfo],
                             after_windows: Sequence[WindowInfo]) -> FocusVerdict:
    """Decide whether input to ``target_pid`` kept/lost focus (after Mars Router+Focus).

    A target app that legitimately opened a new window/sheet/panel (and is now front) is fine.
    Another app stealing the front, or the target never becoming front, is reported.
    """
    before_ids = {w.window_id for w in before_windows}
    opened_for_target = [w for w in after_windows
                         if w.window_id not in before_ids and int(w.pid) == int(target_pid)
                         and _is_new_window(w)]
    if now_front_pid is not None and int(now_front_pid) == int(target_pid):
        return FocusVerdict("ok", "target_is_front")
    if opened_for_target:
        return FocusVerdict("target_opened_window",
                            "target opened a new window/sheet/panel that took the front",
                            [w.window_id for w in opened_for_target])
    if now_front_pid is None:
        return FocusVerdict("unknown", "frontmost application could not be read")
    if prev_front_pid is not None and int(prev_front_pid) == int(target_pid):
        return FocusVerdict("front_stolen",
                            f"another app (pid {now_front_pid}) took the front after input")
    return FocusVerdict("front_not_target",
                        f"target pid {target_pid} is not front (front pid {now_front_pid})")


@dataclass
class ScrollTargetCheck:
    ok: bool
    code: str
    reason: str = ""
    window: WindowInfo | None = None
    point: tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "code": self.code, "reason": self.reason,
                "point": [round(self.point[0], 1), round(self.point[1], 1)],
                "window": self.window.to_dict() if self.window else None}


def validate_scroll_target(x: float, y: float, *, target_pid: int,
                           front_pid: int | None,
                           windows: Sequence[WindowInfo],
                           allow_background: bool = False) -> ScrollTargetCheck:
    """Validate a CGEvent scroll at screen point ``(x, y)`` for ``target_pid``.

    The axd ``scroll`` command posts a scroll-wheel CGEvent at a screen point; macOS routes it to
    the window under the pointer.  A page-level scroll can therefore land on another app's window
    when focus changed, or miss the target when the default point is outside the target window.
    Checks, in order: target visible at point -> point not covered by another app's window ->
    target app frontmost (unless ``allow_background``).
    """
    pt = (float(x), float(y))
    if target_pid is None:
        return ScrollTargetCheck(False, "target_hidden", "target pid unknown", None, pt)
    target_windows = [w for w in windows if int(w.pid) == int(target_pid) and w.onscreen]
    if not target_windows:
        return ScrollTargetCheck(False, "target_hidden", "target app has no on-screen window", None, pt)
    containing = [w for w in target_windows if w.contains(x, y)]
    if not containing:
        return ScrollTargetCheck(False, "point_outside_target",
                                 "scroll point is outside all target windows", None, pt)
    target_win = min(containing, key=lambda w: w.z)
    top = window_for_point(windows, x, y)
    if top is not None and int(top.pid) != int(target_pid):
        return ScrollTargetCheck(False, "point_occluded",
                                 f"scroll point is covered by {top.app or 'another app'} "
                                 f"(pid {top.pid}, window {top.window_id})", target_win, pt)
    if not allow_background and front_pid is not None and int(front_pid) != int(target_pid):
        return ScrollTargetCheck(False, "foreground_mismatch",
                                 f"front app pid {front_pid} != target pid {target_pid}; bring "
                                 "target to front before scrolling", target_win, pt)
    return ScrollTargetCheck(True, "ok", "", target_win, pt)


# ---------------------------------------------------------------------------------------------
# AXObserver / event-driven state tracking
# ---------------------------------------------------------------------------------------------

def classify_notification(kind: Any) -> frozenset[str]:
    """Map an AX notification name to state domains.  Unknown real notifications dirty ``tree``."""
    n = _norm_kind(kind)
    if not n or n in ("watch_start", "none", "ping", "start"):
        return frozenset()
    return _NORM_DOMAINS.get(n, frozenset({"tree"}))


@dataclass(frozen=True)
class EventRecord:
    seq: int
    kind: str
    pid: int | None = None
    ts: float = 0.0
    burst: int = 1
    synthetic: bool = False

    @property
    def normalized(self) -> str:
        return _norm_kind(self.kind)

    @property
    def domains(self) -> frozenset[str]:
        if self.synthetic:
            return frozenset()
        return classify_notification(self.kind)

    def to_dict(self) -> dict[str, Any]:
        return {"seq": int(self.seq), "kind": str(self.kind), "pid": self.pid,
                "ts": round(float(self.ts), 3), "burst": int(self.burst),
                "synthetic": bool(self.synthetic), "domains": sorted(self.domains)}


@dataclass
class EventBurst:
    first_seq: int
    last_seq: int
    first_ts: float
    last_ts: float
    kinds: tuple[str, ...]
    count: int
    domains: frozenset[str]

    @property
    def duration_ms(self) -> float:
        return max(0.0, (self.last_ts - self.first_ts) * 1000.0)

    @property
    def last_kind(self) -> str:
        return self.kinds[-1] if self.kinds else ""

    def to_dict(self) -> dict[str, Any]:
        return {"first_seq": self.first_seq, "last_seq": self.last_seq,
                "duration_ms": round(self.duration_ms, 2), "kinds": list(self.kinds),
                "count": self.count, "domains": sorted(self.domains)}

    @classmethod
    def from_records(cls, records: Sequence[EventRecord]) -> "EventBurst | None":
        if not records:
            return None
        kinds: list[str] = []
        doms: set[str] = set()
        for r in records:
            if r.kind not in kinds and len(kinds) < 8:
                kinds.append(r.kind)
            doms.update(r.domains)
        ts = [float(r.ts) for r in records if r.ts]
        return cls(first_seq=records[0].seq, last_seq=records[-1].seq,
                   first_ts=(min(ts) if ts else 0.0), last_ts=(max(ts) if ts else 0.0),
                   kinds=tuple(kinds), count=len(records), domains=frozenset(doms))


@dataclass
class SettleResult:
    changed: bool
    quiet: bool
    timed_out: bool
    events: tuple[EventRecord, ...] = ()
    burst: EventBurst | None = None
    waited_ms: float = 0.0

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(e.kind for e in self.events))

    @property
    def last_kind(self) -> str:
        return self.events[-1].kind if self.events else ""

    @property
    def domains(self) -> frozenset[str]:
        out: set[str] = set()
        for e in self.events:
            out.update(e.domains)
        return frozenset(out)

    def to_dict(self) -> dict[str, Any]:
        return {"changed": self.changed, "quiet": self.quiet, "timed_out": self.timed_out,
                "waited_ms": round(self.waited_ms, 2), "kinds": list(self.kinds),
                "n_events": len(self.events), "domains": sorted(self.domains),
                "burst": self.burst.to_dict() if self.burst else None,
                "events": [e.to_dict() for e in self.events[:16]]}


def decode_axd_event(event: Any, *, pid: int | None = None,
                     ts: float | None = None) -> EventRecord | None:
    """Decode one event from the legacy ``wait_event`` reply or the proposed ``events[]`` list."""
    if isinstance(event, EventRecord):
        return event
    if isinstance(event, str):
        kind, seq = event, 0
    elif isinstance(event, Mapping):
        kind = (event.get("kind") or event.get("notification") or event.get("last")
                or event.get("type") or "")
        seq = _as_int(event.get("seq", 0))
        pid = event.get("pid", pid)
        ts_v = event.get("ts", ts)
        ts = _as_float(ts_v, 0.0) if ts_v is not None else (ts or 0.0)
        burst = _as_int(event.get("burst", event.get("burst_count", 1)), 1) or 1
        synthetic = bool(event.get("synthetic", False)) or \
            _norm_kind(kind) in ("", "watch_start", "none")
        return EventRecord(seq=seq, kind=str(kind), pid=(int(pid) if pid is not None else None),
                           ts=ts, burst=burst, synthetic=synthetic)
    else:
        return None
    if not kind:
        return None
    synthetic = _norm_kind(kind) in ("watch_start", "none")
    return EventRecord(seq=int(seq), kind=str(kind), pid=pid,
                       ts=float(ts or 0.0), burst=1, synthetic=synthetic)


def decode_wait_event_response(resp: Any, since_seq: int = 0) -> list[EventRecord]:
    """Decode a ``wait_event`` / ``drain_events`` response into ordered, de-duplicated records.

    Handles both the current daemon reply ``{ok, seq, last, changed, ms}`` (one coalesced
    notification per reply) and the proposed reply carrying an ``events`` list.
    """
    if not isinstance(resp, Mapping) or resp.get("ok") is False:
        return []
    out: list[EventRecord] = []
    evs = resp.get("events")
    if isinstance(evs, (list, tuple)) and evs:
        for e in evs:
            rec = decode_axd_event(e, pid=resp.get("pid"), ts=resp.get("ts"))
            if rec is not None and rec.seq > int(since_seq):
                out.append(rec)
    else:
        seq = resp.get("seq")
        last = resp.get("last")
        changed = resp.get("changed")
        if seq is not None and int(seq) > int(since_seq) and (changed is None or changed):
            kind = str(last or "")
            rec = EventRecord(seq=int(seq), kind=kind, pid=resp.get("pid"),
                              ts=_as_float(resp.get("ts"), 0.0),
                              synthetic=(_norm_kind(kind) in ("", "watch_start", "none")))
            out.append(rec)
    seen: set[int] = set()
    uniq: list[EventRecord] = []
    for r in sorted(out, key=lambda r: r.seq):
        if r.seq in seen:
            continue
        seen.add(r.seq)
        uniq.append(r)
    return uniq


class FakeEventSource:
    """In-memory event source with the axd ``watch``/``event_seq``/``wait_event`` API."""

    def __init__(self, pid: int = 0):
        self._cond = threading.Condition()
        self._seq = 0
        self._last = ""
        self._pid = int(pid or 0)
        self._events: deque[EventRecord] = deque(maxlen=512)
        self.watch_calls: list[int] = []

    def watch(self, pid: int) -> dict[str, Any]:
        with self._cond:
            self._pid = int(pid)
            self.watch_calls.append(self._pid)
            self._seq += 1
            self._last = "watch_start"
            self._events.append(EventRecord(seq=self._seq, kind="watch_start", pid=self._pid,
                                            ts=time.time(), synthetic=True))
            self._cond.notify_all()
            return {"ok": True, "pid": self._pid, "seq": self._seq}

    def emit(self, kind: str, *, pid: int | None = None, ts: float | None = None,
             burst: int = 1) -> EventRecord:
        with self._cond:
            self._seq += 1
            rec = EventRecord(seq=self._seq, kind=str(kind),
                              pid=int(pid) if pid is not None else self._pid,
                              ts=float(ts) if ts is not None else time.time(), burst=int(burst))
            self._events.append(rec)
            self._last = rec.kind
            self._cond.notify_all()
            return rec

    def event_seq(self) -> dict[str, Any]:
        with self._cond:
            return {"ok": True, "seq": self._seq, "last": self._last,
                    "watching_pid": self._pid}

    def wait_event(self, since: int, timeout_ms: int = 100) -> dict[str, Any]:
        t0 = time.monotonic()
        deadline = t0 + max(0, int(timeout_ms)) / 1000.0
        with self._cond:
            while self._seq <= int(since):
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._cond.wait(rem)
            new = [e.to_dict() for e in self._events if e.seq > int(since)]
            return {"ok": True, "seq": self._seq, "last": self._last,
                    "changed": self._seq > int(since),
                    "ms": round((time.monotonic() - t0) * 1000.0, 2), "events": new}

    @property
    def seq(self) -> int:
        with self._cond:
            return self._seq

    def close(self) -> None:
        return None


class EventTracker:
    """Consumes AX notification events; coalesces bursts; supports quiet-period settle waits.

    Event-driven alternative to fixed sleeps after an action: ``wait_settle`` returns once the
    burst of AX notifications has been quiet for ``quiet_ms`` (or the deadline expires), and the
    ``EventBurst`` carries the domains that changed so DOM/scroll/rev layers can refresh only
    what is stale.
    """

    def __init__(self, source: Any, *, pid: int | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 coalesce_ms: float = 80.0, max_bursts: int = 64):
        self.source = source
        self.pid = int(pid) if pid is not None else None
        self._clock = clock
        # Wait deadlines / quiet periods always use real monotonic time (a frozen or injected
        # clock must never hang wait_change/wait_settle); ``clock`` only times burst coalescing.
        self._mono = time.monotonic
        self._coalesce_ms = float(coalesce_ms)
        self._lock = threading.RLock()
        self._last_seq = 0
        self._epoch = 0
        self._dirty: set[str] = set()
        self._open: dict[str, Any] | None = None
        self._bursts: deque[EventBurst] = deque(maxlen=max_bursts)
        self._listeners: list[Callable[[EventRecord, frozenset[str]], None]] = []
        self.stats = {"polls": 0, "events": 0, "synthetic": 0, "bursts": 0}

    # -- setup ---------------------------------------------------------------------------
    def start(self, pid: int | None = None) -> dict[str, Any]:
        if pid is not None:
            self.pid = int(pid)
        watched = False
        if self.pid is not None and hasattr(self.source, "watch"):
            try:
                w = self.source.watch(self.pid)
                watched = bool(w.get("ok", True)) if isinstance(w, Mapping) else True
            except Exception:
                watched = False
        base = {}
        try:
            base = self.source.event_seq() or {}
        except Exception:
            base = {}
        with self._lock:
            self._last_seq = _as_int(base.get("seq", 0))
            self._open = None
            self._dirty.clear()
        return {"ok": True, "watched": watched, "seq": self._last_seq,
                "watching_pid": base.get("watching_pid", self.pid)}

    def add_listener(self, fn: Callable[[EventRecord, frozenset[str]], None]) -> None:
        with self._lock:
            if fn not in self._listeners:
                self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[EventRecord, frozenset[str]], None]) -> None:
        with self._lock:
            if fn in self._listeners:
                self._listeners.remove(fn)

    @property
    def last_seq(self) -> int:
        with self._lock:
            return self._last_seq

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    @property
    def dirty(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._dirty)

    def consume_dirty(self) -> frozenset[str]:
        with self._lock:
            d = frozenset(self._dirty)
            self._dirty.clear()
            return d

    # -- ingestion -----------------------------------------------------------------------
    def _accept(self, rec: EventRecord) -> None:
        now = self._clock()
        doms = rec.domains
        with self._lock:
            self._epoch += 1
            self._dirty.update(doms)
            self.stats["events"] += 1
            op = self._open
            if op is not None and (now - op["last_clock"]) * 1000.0 <= self._coalesce_ms:
                op["last_seq"] = rec.seq
                op["last_ts"] = rec.ts or now
                op["last_clock"] = now
                op["count"] += 1
                if rec.kind not in op["kinds"] and len(op["kinds"]) < 8:
                    op["kinds"].append(rec.kind)
                op["domains"].update(doms)
                op["records"].append(rec)
            else:
                if op is not None:
                    self._close_open_locked()
                self._open = {"first_seq": rec.seq, "last_seq": rec.seq,
                              "first_ts": rec.ts or now, "last_ts": rec.ts or now,
                              "first_clock": now, "last_clock": now,
                              "kinds": [rec.kind], "count": 1,
                              "domains": set(doms), "records": [rec]}
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(rec, doms)
            except Exception:
                pass

    def _close_open_locked(self) -> EventBurst | None:
        op = self._open
        if op is None:
            return None
        b = EventBurst(first_seq=op["first_seq"], last_seq=op["last_seq"],
                       first_ts=op["first_ts"], last_ts=op["last_ts"],
                       kinds=tuple(op["kinds"]), count=op["count"],
                       domains=frozenset(op["domains"]))
        self._bursts.append(b)
        self._open = None
        self.stats["bursts"] += 1
        return b

    def flush_burst(self) -> EventBurst | None:
        with self._lock:
            return self._close_open_locked()

    def poll(self, timeout_ms: int = 0) -> EventRecord | None:
        """Wait up to ``timeout_ms`` for a new notification; return the last real one or None."""
        with self._lock:
            since = self._last_seq
            self.stats["polls"] += 1
        try:
            resp = self.source.wait_event(since, timeout_ms=int(max(0, timeout_ms)))
        except Exception:
            return None
        return self._ingest_response(resp, since)

    def _ingest_response(self, resp: Any, since: int) -> EventRecord | None:
        if not isinstance(resp, Mapping) or resp.get("ok") is False:
            return None
        recs = decode_wait_event_response(resp, since)
        if not recs:
            return None
        accepted: list[EventRecord] = []
        with self._lock:
            for rec in recs:
                self._last_seq = max(self._last_seq, rec.seq)
                if rec.synthetic or not rec.domains:
                    self.stats["synthetic"] += 1
                    continue
                accepted.append(rec)
        for rec in accepted:
            self._accept(rec)
        return accepted[-1] if accepted else None

    def drain(self, *, timeout_ms: int = 0, max_events: int = 64) -> list[EventRecord]:
        """Collect all currently queued (or arriving within ``timeout_ms``) real events."""
        out: list[EventRecord] = []
        first = self.poll(timeout_ms=timeout_ms)
        if first is not None:
            out.append(first)
        while len(out) < max_events:
            rec = self.poll(timeout_ms=0)
            if rec is None:
                break
            out.append(rec)
        return out

    # -- waiting -------------------------------------------------------------------------
    def wait_change(self, timeout_ms: int = 300, *,
                    domains: Iterable[str] | None = None) -> EventRecord | None:
        """Wait for a real event (optionally intersecting ``domains``); None on timeout."""
        want = frozenset(domains) if domains is not None else None
        deadline = self._mono() + max(0.0, float(timeout_ms)) / 1000.0
        while True:
            remaining = deadline - self._mono()
            rec = self.poll(timeout_ms=int(max(0.0, remaining * 1000.0)))
            if rec is not None and (want is None or bool(rec.domains & want)):
                return rec
            if self._mono() >= deadline:
                return None

    def wait_settle(self, timeout_ms: int = 600, quiet_ms: int = 60, *,
                    domains: Iterable[str] | None = None) -> SettleResult:
        """Wait for matching events and then until they have been quiet for ``quiet_ms``."""
        t0 = self._mono()
        want = frozenset(domains) if domains is not None else None
        deadline = t0 + max(0.0, float(timeout_ms)) / 1000.0
        events: list[EventRecord] = []

        def _match(rec: EventRecord | None) -> bool:
            return rec is not None and (want is None or bool(rec.domains & want))

        # Phase 1: first matching event.
        first = None
        while self._mono() < deadline:
            rem_ms = int(max(0.0, (deadline - self._mono()) * 1000.0))
            rec = self.poll(timeout_ms=rem_ms)
            if _match(rec):
                first = rec
                break
            if self._mono() >= deadline:
                break
        if first is None:
            self.flush_burst()
            return SettleResult(changed=False, quiet=False, timed_out=True, events=(),
                                burst=None, waited_ms=(self._mono() - t0) * 1000.0)
        events.append(first)
        last_match = self._mono()
        quiet = False
        timed_out = False
        while True:
            now = self._mono()
            if now - last_match >= self._quiet_s(quiet_ms):
                quiet = True
                break
            rem = deadline - now
            if rem <= 0:
                timed_out = True
                break
            step_ms = min(rem * 1000.0, max(1.0, float(quiet_ms)))
            rec = self.poll(timeout_ms=int(step_ms))
            if rec is None:
                if self._mono() - last_match >= self._quiet_s(quiet_ms):
                    quiet = True
                    break
                continue
            if _match(rec):
                events.append(rec)
                last_match = self._mono()
            elif self._mono() - last_match >= self._quiet_s(quiet_ms):
                quiet = True
                break
        self.flush_burst()
        burst = EventBurst.from_records(events)
        return SettleResult(changed=True, quiet=quiet, timed_out=(timed_out and not quiet),
                            events=tuple(events), burst=burst,
                            waited_ms=(self._mono() - t0) * 1000.0)

    @staticmethod
    def _quiet_s(quiet_ms: int) -> float:
        return max(0.0, float(quiet_ms)) / 1000.0

    def recent_bursts(self) -> list[EventBurst]:
        with self._lock:
            out = list(self._bursts)
            if self._open is not None:
                op = self._open
                out.append(EventBurst(first_seq=op["first_seq"], last_seq=op["last_seq"],
                                      first_ts=op["first_ts"], last_ts=op["last_ts"],
                                      kinds=tuple(op["kinds"]), count=op["count"],
                                      domains=frozenset(op["domains"])))
            return out

    def reset(self, seq: int | None = None) -> None:
        with self._lock:
            self._open = None
            self._dirty.clear()
            if seq is not None:
                self._last_seq = int(seq)


# ---------------------------------------------------------------------------------------------
# DOM state: normalization, diff, refresh hooks, and the extended Safari probe
# ---------------------------------------------------------------------------------------------

#: Drop-in replacement for ``perception_fusion.PerceptionSources._DOM_JS`` /
#: ``real_mac_live_agent_fast._DOM_STATE_JS``.  Same fields as the current probe (so
#: ``dom_summary`` stays byte-identical) plus ``scroll`` (window scroll position, document and
#: viewport heights) and ``scrollables`` (top 4 candidate scroll containers).  Password values
#: stay redacted as ``***``.
EXT_DOM_JS = r"""JSON.stringify({url:location.href,title:document.title,ready:document.readyState,
active:(document.activeElement&&{tag:document.activeElement.tagName,id:document.activeElement.id||'',value:(document.activeElement.type==='password'?'***':(document.activeElement.value||'')).slice(0,60)}),
pressed:[...document.querySelectorAll('[aria-pressed="true"],[aria-selected="true"],[aria-checked="true"],option:checked')].map(e=>(e.innerText||e.textContent||e.id||'').trim().slice(0,30)).filter(Boolean).slice(0,6),
inputs:[...document.querySelectorAll('input,textarea,select')].map(e=>({id:e.id||e.name||e.type,type:e.type||e.tagName.toLowerCase(),value:(e.type==='password'?'***':(e.value||'')).slice(0,50),checked:!!e.checked,disabled:!!e.disabled})).slice(0,8),
dialogs:[...document.querySelectorAll('[role="dialog"],[role="alertdialog"],dialog[open]')].map(e=>(e.innerText||'').trim().slice(0,80)).filter(Boolean).slice(0,2),
scroll:{x:(window.scrollX||0),y:(window.scrollY||0),scrollHeight:Math.max((document.documentElement&&document.documentElement.scrollHeight)||0,(document.body&&document.body.scrollHeight)||0),clientHeight:(window.innerHeight||document.documentElement.clientHeight||0),innerWidth:(window.innerWidth||0)},
scrollables:[...document.querySelectorAll('[data-skydive-scroll],main,[role="main"],.scroll,.scrollable,.overflow-auto,.overflow-y-auto')].filter(e=>e.scrollHeight>e.clientHeight+2).slice(0,4).map(e=>({id:(e.id||e.className||'').toString().slice(0,40),y:e.scrollTop,x:e.scrollLeft,scrollHeight:e.scrollHeight,clientHeight:e.clientHeight})),
text:((document.body&&document.body.innerText)||'').replace(/\s+/g,' ').slice(0,400)})"""


def normalize_dom(d: Any) -> dict[str, Any]:
    """Normalize a DOM probe dict (current or extended) into a stable shape."""
    if not isinstance(d, Mapping) or not d:
        return {}
    if d.get("ok") is False and not any(k in d for k in ("pressed", "inputs", "dialogs", "text", "url")):
        return {}
    if not any(k in d for k in ("pressed", "inputs", "dialogs", "text", "dom_text", "url",
                                "title", "active", "scroll", "scrollY", "scrollTop")):
        return {}
    inputs: list[dict[str, Any]] = []
    for it in (d.get("inputs") or [])[:12]:
        if not isinstance(it, Mapping):
            continue
        v = it.get("value")
        inputs.append({
            "id": str(it.get("id") or it.get("name") or it.get("type") or "input"),
            "type": str(it.get("type") or ""),
            "value": "" if v is None else str(v),
            "checked": bool(it.get("checked")),
            "disabled": bool(it.get("disabled")),
        })
    active = d.get("active") if isinstance(d.get("active"), Mapping) else {}
    scroll = d.get("scroll") if isinstance(d.get("scroll"), Mapping) else None
    scrollables: list[dict[str, Any]] = []
    for it in (d.get("scrollables") or [])[:6]:
        if isinstance(it, Mapping) and all(k in it for k in ("y", "scrollHeight", "clientHeight")):
            scrollables.append({
                "id": str(it.get("id") or ""), "x": _as_float(it.get("x"), 0.0),
                "y": _as_float(it.get("y"), 0.0),
                "scrollHeight": _as_float(it.get("scrollHeight"), 0.0),
                "clientHeight": _as_float(it.get("clientHeight"), 0.0)})
    return {
        "ok": bool(d.get("ok", True)),
        "url": str(d.get("url") or ""),
        "title": str(d.get("title") or ""),
        "ready": str(d.get("ready") or ""),
        "pressed": [str(x) for x in (d.get("pressed") or [])][:8],
        "inputs": inputs,
        "dialogs": [str(x) for x in (d.get("dialogs") or [])][:4],
        "active": {"tag": str(active.get("tag") or ""), "id": str(active.get("id") or ""),
                   "value": str(active.get("value") or "")},
        "text": str(d.get("text") or d.get("dom_text") or "")[:400],
        "scroll": (dict(scroll) if scroll is not None else None),
        "scrollables": scrollables,
    }


def dom_summary(d: Any) -> str:
    """Same compact summary format as ``real_mac_live_agent_fast.dom_summary`` (byte-compatible)."""
    if not isinstance(d, Mapping) or not d:
        return ""
    parts: list[str] = []
    if d.get("pressed"):
        parts.append("selected=[" + ", ".join(str(x) for x in d["pressed"]) + "]")
    if d.get("dialogs"):
        parts.append("dialog=[" + " | ".join(str(x)[:60] for x in d["dialogs"]) + "]")
    if d.get("inputs"):
        vals: list[str] = []
        for it in d["inputs"][:6]:
            if not isinstance(it, Mapping):
                continue
            v = str(it.get("value") if it.get("value") is not None else "")
            extra = ("*" if it.get("checked") else "") + ("(disabled)" if it.get("disabled") else "")
            vals.append(f"{it.get('id', 'input')}={v!r}{extra}")
        if vals:
            parts.append("inputs=[" + ", ".join(vals) + "]")
    act = d.get("active") or {}
    if isinstance(act, Mapping) and act.get("id") and act.get("tag") not in (None, "BODY"):
        parts.append(f"focus={act.get('tag', '')}#{act.get('id', '')}")
    return "; ".join(parts)[:240]


def dom_state_hash(d: Any) -> str:
    """Stable hash of the DOM state that matters for change detection (scroll excluded)."""
    n = normalize_dom(d)
    if not n:
        return ""
    return stable_hash({"url": n["url"], "pressed": n["pressed"], "inputs": n["inputs"],
                        "dialogs": n["dialogs"], "active": n["active"], "text": n["text"]})


def diff_dom(prev: Any, now: Any) -> dict[str, Any]:
    """Field-level diff between two DOM states (before -> after)."""
    pn, nn = normalize_dom(prev or {}), normalize_dom(now or {})
    if not pn and not nn:
        return {"changed": False, "initial": False}
    if not pn:
        return {"changed": True, "initial": True, "url_changed": bool(nn["url"]),
                "title_changed": bool(nn["title"]),
                "pressed_added": list(nn["pressed"]), "pressed_removed": [],
                "inputs_changed": [], "dialogs_changed": bool(nn["dialogs"]),
                "active_changed": False, "text_changed": bool(nn["text"]),
                "scroll_changed": nn["scroll"] is not None}
    if not nn:
        # DOM became unavailable/empty (e.g. different tab or provider gap): report the loss.
        return {"changed": True, "initial": False, "cleared": True,
                "url_changed": bool(pn["url"]), "title_changed": bool(pn["title"]),
                "pressed_added": [], "pressed_removed": list(pn["pressed"]),
                "inputs_changed": [], "dialogs_changed": bool(pn["dialogs"]),
                "active_changed": False, "text_changed": bool(pn["text"]),
                "scroll_changed": pn["scroll"] is not None}
    pressed_added = [x for x in nn["pressed"] if x not in pn["pressed"]]
    pressed_removed = [x for x in pn["pressed"] if x not in nn["pressed"]]
    p_in = {i["id"]: i for i in pn["inputs"]}
    n_in = {i["id"]: i for i in nn["inputs"]}
    inputs_changed: list[dict[str, Any]] = []
    for k in list(dict.fromkeys([*p_in.keys(), *n_in.keys()]))[:12]:
        a, b = p_in.get(k), n_in.get(k)
        va = (a or {}).get("value", "")
        vb = (b or {}).get("value", "")
        ca = bool((a or {}).get("checked", False))
        cb = bool((b or {}).get("checked", False))
        if va != vb or ca != cb or (a is None) != (b is None):
            inputs_changed.append({"id": k, "before": {"value": va, "checked": ca},
                                   "after": {"value": vb, "checked": cb}})
    if len(inputs_changed) > 8:
        inputs_changed = inputs_changed[:8]
    active_changed = pn["active"] != nn["active"]
    text_changed = pn["text"] != nn["text"]
    ps, ns = pn["scroll"] or {}, nn["scroll"] or {}
    scroll_changed = ps != ns
    changed = bool(pn["url"] != nn["url"] or pn["title"] != nn["title"] or pressed_added
                   or pressed_removed or inputs_changed or pn["dialogs"] != nn["dialogs"]
                   or active_changed or text_changed or scroll_changed)
    return {
        "changed": changed,
        "initial": False,
        "url_changed": pn["url"] != nn["url"],
        "title_changed": pn["title"] != nn["title"],
        "pressed_added": pressed_added,
        "pressed_removed": pressed_removed,
        "inputs_changed": inputs_changed,
        "dialogs_changed": pn["dialogs"] != nn["dialogs"],
        "active_changed": active_changed,
        "active_before": pn["active"] if active_changed else None,
        "active_after": nn["active"] if active_changed else None,
        "text_changed": text_changed,
        "scroll_changed": scroll_changed,
        "scroll_before": ps if scroll_changed else None,
        "scroll_after": ns if scroll_changed else None,
    }


_INPUT_TOK_RE = re.compile(
    r"([A-Za-z0-9_\-]+)=('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")((?:\*|\(disabled\))*)")
_FOCUS_RE = re.compile(r"focus=([A-Za-z0-9_]+)#([^;]*)")


def parse_dom_summary(summary: Any) -> dict[str, Any]:
    """Parse the compact ``dom_summary`` string logged in ``action_ledger.jsonl``.

    Returns ``{selected: [str], inputs: {id: {value, checked, disabled}}, dialog: [str],
    focus: {tag, id} | None}``.  Values that contain ``]`` may truncate; tolerant by design.
    """
    s = str(summary or "")
    out: dict[str, Any] = {"selected": [], "inputs": {}, "dialog": [], "focus": None}
    if not s:
        return out
    m = re.search(r"selected=\[(.*?)\](?=; |$)", s)
    if m and m.group(1).strip():
        out["selected"] = [x.strip() for x in m.group(1).split(", ") if x.strip()]
    m = re.search(r"dialog=\[(.*?)\](?=; |$)", s)
    if m and m.group(1).strip():
        out["dialog"] = [x.strip() for x in m.group(1).split(" | ") if x.strip()]
    m = re.search(r"inputs=\[(.*?)\](?=; |$)", s)
    if m:
        for tm in _INPUT_TOK_RE.finditer(m.group(1)):
            name, raw_val, flags = tm.group(1), tm.group(2), tm.group(3) or ""
            try:
                val = ast.literal_eval(raw_val)
            except Exception:
                val = raw_val.strip("'\"")
            out["inputs"][name] = {"value": str(val), "checked": "*" in flags,
                                   "disabled": "(disabled)" in flags}
    fm = _FOCUS_RE.search(s)
    if fm:
        out["focus"] = {"tag": fm.group(1), "id": fm.group(2).strip()}
    return out


@dataclass
class DomSnapshot:
    data: dict[str, Any]
    fetched_at: float
    fetched_wall: float
    generation: int = 0
    ok: bool = True
    error: str | None = None
    source: str = "provider"

    def age_ms(self, now: float | None = None) -> float:
        n = time.monotonic() if now is None else float(now)
        return max(0.0, (n - self.fetched_at) * 1000.0)

    def is_fresh(self, ttl_ms: float, now: float | None = None) -> bool:
        return bool(self.ok) and self.age_ms(now) <= float(ttl_ms)

    def is_stale(self, stale_ms: float, now: float | None = None) -> bool:
        return self.age_ms(now) > float(stale_ms)

    def summary(self) -> str:
        return dom_summary(self.data) if self.ok else ""

    def state_hash(self) -> str:
        return dom_state_hash(self.data) if self.ok else ""

    def to_dict(self, *, now: float | None = None) -> dict[str, Any]:
        return {"ok": self.ok, "source": self.source, "generation": self.generation,
                "age_ms": round(self.age_ms(now), 1), "error": self.error,
                "summary": self.summary(), "state_hash": self.state_hash()}


class DomRefreshHooks:
    """Coalesced, event-driven DOM refresh scheduler with TTL cache.

    Providers are optional callables returning the Safari DOM dict (``safari_dom_state`` or
    ``perception_fusion``'s snapshot).  The provider is never invoked at construction; callers
    drive it with ``run_due`` / ``refresh_now`` / ``refresh_async`` and ``get``.  ``on_ax_event``
    marks the DOM dirty only for relevant notification domains and debounces to
    ``min_interval_ms``; ``after_action`` requests a forced refresh (post-action verification).
    """

    def __init__(self, provider: Callable[[], Mapping[str, Any] | None] | None = None, *,
                 min_interval_ms: float = 120.0, ttl_ms: float = 4000.0,
                 stale_ms: float = 15000.0, event_domains: Iterable[str] = DOM_RELEVANT_DOMAINS,
                 clock: Callable[[], float] = time.monotonic,
                 wall_clock: Callable[[], float] = time.time):
        self._provider = provider
        self._min_interval_ms = float(min_interval_ms)
        self._ttl_ms = float(ttl_ms)
        self._stale_ms = float(stale_ms)
        self._event_domains = frozenset(event_domains)
        self._clock = clock
        self._wall_clock = wall_clock
        self._lock = threading.RLock()
        self._refresh_lock = threading.Lock()
        self._cache: DomSnapshot | None = None
        self._due_at: float | None = None
        self._due_force = False
        self._last_attempt: float | None = None
        self._generation = 0
        self._thread: threading.Thread | None = None
        self.stats: dict[str, Any] = {
            "events_seen": 0, "requests": 0, "debounced": 0, "refreshes": 0,
            "errors": 0, "async_refreshes": 0, "last_event_kind": None,
            "last_event_domains": [],
        }

    # -- hooks ---------------------------------------------------------------------------
    def on_ax_event(self, record: Any, _domains: Any = None, *,
                    now: float | None = None) -> bool:
        """AXObserver event hook: mark DOM due when the event dirties DOM-relevant state.

        Accepts an ``EventRecord``, a notification name, or a mapping; the optional second
        positional argument lets it be registered directly as an ``EventTracker`` listener
        (called as ``listener(record, domains)``).
        """
        if isinstance(record, EventRecord):
            kind, doms = record.kind, record.domains
        elif isinstance(record, str):
            kind, doms = record, classify_notification(record)
        elif isinstance(record, Mapping):
            kind = str(record.get("kind") or record.get("last") or "")
            doms = classify_notification(kind)
        else:
            return False
        if _domains:
            try:
                doms = frozenset(doms) | frozenset(_domains)
            except TypeError:
                pass
        with self._lock:
            self.stats["events_seen"] += 1
            self.stats["last_event_kind"] = kind
            self.stats["last_event_domains"] = sorted(doms)
        if doms & self._event_domains:
            return self.request_refresh(now=now)
        return False

    #: Alias used by wiring code.
    on_event = on_ax_event

    def request_refresh(self, *, now: float | None = None, force: bool = False) -> bool:
        """Mark the DOM due (debounced unless ``force``).  Returns True if it was accepted."""
        t = self._clock() if now is None else float(now)
        with self._lock:
            self.stats["requests"] += 1
            if self._provider is None:
                return False
            if force:
                self._due_at = t
                self._due_force = True
                return True
            last = self._last_attempt
            if last is not None and (t - last) * 1000.0 < self._min_interval_ms:
                self.stats["debounced"] += 1
                return False
            if self._due_at is not None and t < self._due_at:
                self.stats["debounced"] += 1
                return False
            self._due_at = t
            return True

    def after_action(self, action_kind: str = "", *, now: float | None = None) -> bool:
        """Post-action hook: a fresh DOM read is wanted after any mutating action."""
        if str(action_kind).lower() in ("wait", "done", "noop", ""):
            return False
        return self.request_refresh(now=now, force=True)

    def wire(self, tracker: EventTracker) -> "DomRefreshHooks":
        tracker.add_listener(self.on_ax_event)
        return self

    # -- execution -----------------------------------------------------------------------
    def _invoke_provider(self) -> tuple[dict[str, Any] | None, str | None]:
        if self._provider is None:
            return None, "no_provider"
        try:
            raw = self._provider()
        except Exception as e:  # noqa: BLE001 - provider failures must never crash the loop
            return None, f"{type(e).__name__}: {e}"[:200]
        if raw is None:
            return None, "empty"
        if not isinstance(raw, Mapping):
            return None, "provider_not_mapping"
        if raw.get("ok") is False:
            return None, str(raw.get("error") or "provider_error")[:200]
        if not any(k in raw for k in ("pressed", "inputs", "dialogs", "text", "url")):
            return None, "provider_empty_dom"
        return dict(raw), None

    def run_due(self, *, now: float | None = None, force: bool = False) -> DomSnapshot | None:
        """Run the provider if a refresh is due (or ``force``); returns the new snapshot or None."""
        with self._lock:
            if self._provider is None:
                return None
            t = self._clock() if now is None else float(now)
            if not force:
                has_due = self._due_at is not None or self._due_force
                if not has_due or (self._due_at is not None and t < self._due_at):
                    return None
                last = self._last_attempt
                if last is not None and (t - last) * 1000.0 < self._min_interval_ms \
                        and not self._due_force:
                    return None
            self._due_at = None
            self._due_force = False
        with self._refresh_lock:
            raw, err = self._invoke_provider()
            with self._lock:
                self._last_attempt = self._clock()
                self._generation += 1
                if raw is not None and err is None:
                    snap = DomSnapshot(data=raw, fetched_at=self._last_attempt,
                                       fetched_wall=self._wall_clock(),
                                       generation=self._generation, ok=True, error=None)
                    self._cache = snap
                    self.stats["refreshes"] += 1
                    return snap
                self.stats["errors"] += 1
                prev = self._cache
                if prev is not None and prev.ok:
                    # Keep the last good data, note the error without pretending it is fresh.
                    self._cache = DomSnapshot(data=prev.data, fetched_at=prev.fetched_at,
                                              fetched_wall=prev.fetched_wall,
                                              generation=prev.generation, ok=True,
                                              error=err or "provider_error",
                                              source="stale-after-error")
                else:
                    self._cache = DomSnapshot(data={}, fetched_at=self._last_attempt,
                                              fetched_wall=self._wall_clock(),
                                              generation=self._generation, ok=False,
                                              error=err or "provider_error")
                return self._cache

    def refresh_now(self) -> DomSnapshot | None:
        return self.run_due(force=True)

    def refresh_async(self) -> bool:
        """Start a forced refresh on a daemon thread (one in flight at a time)."""
        with self._lock:
            if self._provider is None:
                return False
            th = self._thread
            if th is not None and th.is_alive():
                return False
            self.stats["async_refreshes"] += 1

            def _run() -> None:
                try:
                    self.run_due(force=True)
                except Exception:
                    pass

            th = threading.Thread(target=_run, daemon=True, name="srv6-dom-refresh")
            self._thread = th
            th.start()
            return True

    def get(self, block_ms: float = 0.0, *, now: float | None = None) -> DomSnapshot | None:
        if block_ms and block_ms > 0:
            with self._lock:
                th = self._thread
            if th is not None and th.is_alive():
                th.join(timeout=float(block_ms) / 1000.0)
        with self._lock:
            return self._cache

    def fresh_data(self, ttl_ms: float | None = None, *, now: float | None = None) -> dict[str, Any]:
        snap = self.get(0, now=now)
        ttl = self._ttl_ms if ttl_ms is None else float(ttl_ms)
        if snap is not None and snap.ok and snap.age_ms(now) <= ttl:
            return dict(snap.data)
        return {}

    def summary(self, block_ms: float = 0.0, *, now: float | None = None) -> str:
        snap = self.get(block_ms, now=now)
        return snap.summary() if snap is not None else ""

    def age_ms(self, now: float | None = None) -> float | None:
        snap = self.get(0, now=now)
        return None if snap is None else snap.age_ms(now)

    def is_stale(self, now: float | None = None) -> bool:
        snap = self.get(0, now=now)
        return True if snap is None else (not snap.ok) or snap.age_ms(now) > self._stale_ms

    def cache(self) -> DomSnapshot | None:
        with self._lock:
            return self._cache

    def stats_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.stats)

    def reset(self) -> None:
        with self._lock:
            self._cache = None
            self._due_at = None
            self._due_force = False
            self._last_attempt = None
            self._generation = 0


# ---------------------------------------------------------------------------------------------
# Unified state snapshot + diff
# ---------------------------------------------------------------------------------------------

@dataclass
class ElementRef:
    """Normalized interactive element (from an AX dump item, fusion dict or SoM Element)."""
    id: int
    role: str = ""
    text: str = ""
    uid: str = ""
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0
    focused: bool = False
    enabled: bool = True
    selected: bool = False
    checked: bool = False
    value: str = ""
    desc: str = ""
    source: str = ""
    axd_id: int | None = None

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @property
    def role_norm(self) -> str:
        return self.role.lower().replace("ax", "", 1 if self.role.lower().startswith("ax") else 0)

    @property
    def is_field(self) -> bool:
        return self.role_norm in FIELD_ROLES

    @property
    def is_selectable(self) -> bool:
        return self.role_norm in SELECTABLE_ROLES

    @property
    def binding(self) -> dict[str, Any]:
        return {"uid": self.uid, "role": self.role, "text": self.text, "id": self.id}

    def anchor_key(self) -> tuple[Any, ...]:
        return (self.role_norm, round(self.x), round(self.y))

    def state_tuple(self) -> tuple[Any, ...]:
        return (self.role_norm, self.text, bool(self.focused), bool(self.enabled),
                bool(self.selected), bool(self.checked), self.value)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "axd_id": self.axd_id, "role": self.role, "text": self.text,
                "uid": self.uid, "x": round(self.x, 1), "y": round(self.y, 1),
                "w": round(self.w, 1), "h": round(self.h, 1), "focused": bool(self.focused),
                "enabled": bool(self.enabled), "selected": bool(self.selected),
                "checked": bool(self.checked), "value": self.value, "desc": self.desc,
                "source": self.source}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ElementRef":
        return to_element_ref(d)


def make_element_uid(role: str, text: str, x: float, y: float, ident: str = "") -> str:
    """Matches the Swift daemon's uid rule (AXIdentifier when present, else role|text|x|y)."""
    if ident:
        return str(ident)
    return f"{role}|{text}|{int(x)}|{int(y)}"


def to_element_ref(item: Any) -> ElementRef:
    """Coerce a fusion dict, AX dump item, SoM ``Element`` or ``ElementRef`` into ``ElementRef``.

    Fusion dicts keep both the sequential ``id`` and the AX daemon ``axd_id``; like
    ``real_mac_live_agent_fast._fused_elements`` the daemon id is the actionable id for AX
    elements, while OCR/fusion-only elements get ``id`` as-is (callers treat ids consistently
    within one snapshot).
    """
    if isinstance(item, ElementRef):
        return item
    if isinstance(item, Mapping):
        role = str(item.get("role") or "")
        text = str(item.get("text") or "")
        x = _as_float(item.get("x"), 0.0)
        y = _as_float(item.get("y"), 0.0)
        source = str(item.get("source") or "")
        axd_id = item.get("axd_id")
        if axd_id is None and item.get("is_axd"):
            axd_id = item.get("id")
        is_ax = axd_id is not None or source.lower() in ("ax", "axd", "ax_front")
        eid = _as_int(axd_id if axd_id is not None else item.get("id", 0))
        uid = str(item.get("uid") or make_element_uid(role, text, x, y,
                                                      str(item.get("ident") or "")))
        return ElementRef(
            id=eid, role=role, text=text, uid=uid, x=x, y=y,
            w=_as_float(item.get("w"), 0.0), h=_as_float(item.get("h"), 0.0),
            focused=bool(item.get("focused", False)),
            enabled=bool(item.get("enabled", True)),
            selected=bool(item.get("selected", False)),
            checked=bool(item.get("checked", False)),
            value=str(item.get("value") or ""), desc=str(item.get("desc") or ""),
            source=source or ("ax" if is_ax else "ocr"),
            axd_id=_as_int(axd_id) if axd_id is not None else (eid if is_ax else None))
    # object form (som.Element / fast-agent Element / dataclass)
    g = lambda k, d=None: getattr(item, k, d)  # noqa: E731
    role = str(g("role", "") or "")
    text = str(g("text", "") or "")
    x = _as_float(g("x", 0.0), 0.0)
    y = _as_float(g("y", 0.0), 0.0)
    source = str(g("source", "") or "")
    eid = _as_int(g("id", 0))
    is_axd = bool(g("is_axd", False)) or source.lower() in ("ax", "axd", "ax_front")
    uid = str(g("uid", "") or make_element_uid(role, text, x, y, str(g("ident", "") or "")))
    axd_id_raw = g("axd_id", None)
    axd_id = _as_int(axd_id_raw) if axd_id_raw is not None else (eid if is_axd else None)
    return ElementRef(
        id=eid, role=role, text=text, uid=uid, x=x, y=y,
        w=_as_float(g("w", 0.0), 0.0), h=_as_float(g("h", 0.0), 0.0),
        focused=bool(g("focused", False)), enabled=bool(g("enabled", True)),
        selected=bool(g("selected", False)), checked=bool(g("checked", False)),
        value=str(g("value", "") or ""), desc=str(g("desc", "") or ""),
        source=source or ("ax" if is_axd else "ocr"), axd_id=axd_id)


def _obs_dom_state(obs: Mapping[str, Any], dom: Any) -> dict[str, Any]:
    """Extract a DOM state dict from a fusion obs, fast-agent obs, or raw DOM probe."""
    if dom is not None:
        return normalize_dom(dom)
    if isinstance(obs.get("dom_state"), Mapping):
        return normalize_dom(obs["dom_state"])
    st = obs.get("state")
    if isinstance(st, Mapping) and any(k in st for k in ("pressed", "inputs", "dialogs", "active")):
        raw = {"ok": True, "url": obs.get("url") or "", "title": obs.get("title") or "",
               "pressed": st.get("pressed") or [], "inputs": st.get("inputs") or [],
               "dialogs": st.get("dialogs") or [], "active": st.get("active") or {},
               "text": st.get("dom_text") or st.get("text") or "",
               "scroll": st.get("scroll")}
        n = normalize_dom(raw)
        # fusion may report source=None and empty dom when DOM was not used
        if not n.get("pressed") and not n.get("inputs") and not n.get("dialogs") \
                and not n.get("text") and not n.get("scroll") and st.get("source") is None:
            return {}
        return n
    if isinstance(obs.get("dom"), Mapping):
        d = obs["dom"]
        if any(k in d for k in ("pressed", "inputs", "dialogs", "active", "text")):
            return normalize_dom(d)
    return {}


@dataclass
class StateSnapshot:
    """One fused observation of the target: AX elements + rev, URL/title, DOM, window, scroll."""
    pid: int | None = None
    ts: float = 0.0
    rev: int | None = None
    capture_id: str | None = None
    url: str = ""
    title: str = ""
    app: str = ""
    elements: tuple[ElementRef, ...] = ()
    texts: tuple[str, ...] = ()
    dom: dict[str, Any] = field(default_factory=dict)
    window: WindowInfo | None = None
    scroll: Any = None                     # ScrollState | None (typed loosely to avoid forward ref)
    front_pid: int | None = None
    source: str = ""
    state_hash: str = ""

    def __post_init__(self) -> None:
        self.elements = tuple(to_element_ref(e) for e in (self.elements or ()))
        self.texts = tuple(str(t) for t in (self.texts or ()) if str(t).strip())
        self.dom = normalize_dom(self.dom) if self.dom else {}
        if self.window is not None and isinstance(self.window, Mapping):
            self.window = WindowInfo.from_dict(self.window)
        if self.scroll is not None and isinstance(self.scroll, Mapping):
            self.scroll = parse_scroll_state({"scroll": dict(self.scroll)}) or self.scroll
        if self.scroll is None and self.dom:
            self.scroll = parse_scroll_state(self.dom)
        if not self.state_hash:
            self.state_hash = self.compute_hash()

    # -- indexes -------------------------------------------------------------------------
    @property
    def by_id(self) -> dict[int, ElementRef]:
        out: dict[int, ElementRef] = {}
        for e in self.elements:
            out.setdefault(e.id, e)
        return out

    @property
    def by_uid(self) -> dict[str, ElementRef]:
        out: dict[str, ElementRef] = {}
        for e in self.elements:
            out.setdefault(e.uid, e)
        return out

    def element(self, eid: Any) -> ElementRef | None:
        try:
            return self.by_id.get(int(eid))
        except Exception:
            return None

    def elements_by_text(self, text: str, *, limit: int = 4) -> list[ElementRef]:
        tl = str(text or "").strip().lower()
        return [e for e in self.elements if e.text.strip().lower() == tl][:limit]

    def focused_field(self) -> ElementRef | None:
        for e in self.elements:
            if e.focused and e.is_field:
                return e
        for e in self.elements:
            if e.focused:
                return e
        return None

    @property
    def pressed(self) -> list[str]:
        return list(self.dom.get("pressed") or [])

    @property
    def selected_labels(self) -> list[str]:
        labels = [str(x) for x in self.pressed]
        for e in self.elements:
            if (e.selected or e.checked) and e.text and e.text not in labels:
                labels.append(e.text)
        return labels

    def sig_payload(self) -> dict[str, Any]:
        els = sorted((e.uid, e.state_tuple(), e.id) for e in self.elements)
        els = [x[1] for x in els]
        sc = None
        if self.scroll is not None and getattr(self.scroll, "y", None) is not None:
            sc = (round(float(self.scroll.y), 1), getattr(self.scroll, "at_top", False),
                  getattr(self.scroll, "at_bottom", False))
        elif self.scroll is not None and getattr(self.scroll, "progress", None) is not None:
            sc = (round(float(self.scroll.progress), 3), getattr(self.scroll, "at_top", False),
                  getattr(self.scroll, "at_bottom", False))
        return {
            "url": self.url,
            "title": self.title,
            "els": els,
            "texts": list(self.texts[:20]),
            "dom": ({"pressed": self.dom.get("pressed"), "inputs": self.dom.get("inputs"),
                     "dialogs": self.dom.get("dialogs"), "active": self.dom.get("active")}
                    if self.dom else None),
            "scroll": sc,
            "window": (self.window.window_id if self.window else None),
        }

    def compute_hash(self) -> str:
        return stable_hash(self.sig_payload())

    def with_hash(self) -> "StateSnapshot":
        self.state_hash = self.compute_hash()
        return self

    def to_dict(self, *, compact: bool = True) -> dict[str, Any]:
        max_el = 40 if compact else 500
        return {
            "pid": self.pid, "ts": round(float(self.ts), 3), "rev": self.rev,
            "capture_id": self.capture_id, "url": self.url[:300], "title": self.title[:160],
            "app": self.app, "state_hash": self.state_hash,
            "n_elements": len(self.elements),
            "elements": [e.to_dict() for e in self.elements[:max_el]],
            "texts": list(self.texts[:20]),
            "dom": {k: self.dom.get(k) for k in
                    ("pressed", "inputs", "dialogs", "active") if self.dom} if self.dom else {},
            "window": self.window.to_dict() if self.window else None,
            "scroll": (self.scroll.to_dict() if hasattr(self.scroll, "to_dict") else self.scroll),
            "front_pid": self.front_pid, "source": self.source,
        }

    @classmethod
    def from_observation(cls, obs: Any = None, *, pid: int | None = None,
                         elements: Sequence[Any] | None = None,
                         texts: Sequence[Any] | None = None, dom: Any = None,
                         window: Any = None, scroll: Any = None,
                         front_pid: int | None = None, ts: float | None = None,
                         source: str = "observation") -> "StateSnapshot":
        """Build from a perception_fusion obs, fast-agent obs/StateSnapshot, or explicit parts."""
        if isinstance(obs, StateSnapshot):
            el = [to_element_ref(e) for e in (elements if elements is not None else obs.elements)]
            tx = list(texts) if texts is not None else list(obs.texts)
            dm = dom if dom is not None else obs.dom
            wn = window if window is not None else obs.window
            sc = scroll if scroll is not None else obs.scroll
            return cls(pid=obs.pid if pid is None else pid, ts=obs.ts if ts is None else ts,
                       rev=obs.rev, capture_id=obs.capture_id, url=obs.url, title=obs.title,
                       app=obs.app, elements=tuple(el), texts=tuple(tx), dom=dm or {},
                       window=wn, scroll=sc,
                       front_pid=obs.front_pid if front_pid is None else front_pid,
                       source=source or obs.source)
        o: Mapping[str, Any] = obs if isinstance(obs, Mapping) else {}
        meta = o.get("ax_meta") if isinstance(o.get("ax_meta"), Mapping) else {}
        if elements is None:
            elements = o.get("elements") or []
        if texts is None:
            texts = o.get("texts") or o.get("static") or []
        url = str(o.get("url") or meta.get("url") or "")
        title = str(o.get("title") or meta.get("title") or "")
        rev_v = o.get("rev") if o.get("rev") is not None else meta.get("rev")
        rev = _as_int(rev_v) if rev_v is not None else None
        cap = o.get("capture_id") if o.get("capture_id") is not None else meta.get("capture_id")
        app = str(o.get("app") or "")
        front_v = front_pid
        if front_v is None:
            fa = o.get("front_app") if isinstance(o.get("front_app"), Mapping) else {}
            front_v = fa.get("pid") if fa.get("pid") is not None else o.get("front_pid")
        pid_v = pid if pid is not None else (o.get("target_pid") if o.get("target_pid") is not None
                                             else o.get("pid"))
        dom_state = _obs_dom_state(o, dom)
        win: WindowInfo | None = None
        if isinstance(window, WindowInfo):
            win = window
        elif isinstance(window, Mapping):
            win = WindowInfo.from_dict(window)
        elif isinstance(o.get("window"), Mapping):
            win = WindowInfo.from_dict(o["window"])
        sc = scroll
        if sc is None:
            sc = parse_scroll_state(dom_state) if dom_state else None
        if sc is None and elements:
            sc = parse_scroll_state(None, elements=elements)
        if isinstance(sc, Mapping) and "progress" not in sc and "y" in sc:
            sc = parse_scroll_state({"scroll": dict(sc)})
        return cls(
            pid=_as_int(pid_v) if pid_v is not None else None,
            ts=float(ts if ts is not None else (_as_float(o.get("ts"), time.time()) or time.time())),
            rev=rev, capture_id=(str(cap) if cap is not None else None),
            url=url, title=title, app=app,
            elements=tuple(to_element_ref(e) for e in elements),
            texts=tuple(str(t) for t in texts),
            dom=dom_state, window=win, scroll=sc,
            front_pid=_as_int(front_v) if front_v is not None else None,
            source=source)


@dataclass
class StateDelta:
    changed: bool = False
    url_changed: bool = False
    title_changed: bool = False
    rev_changed: bool = False
    elements_changed: bool = False
    elements_added: list[dict[str, Any]] = field(default_factory=list)
    elements_removed: list[dict[str, Any]] = field(default_factory=list)
    elements_modified: list[dict[str, Any]] = field(default_factory=list)
    texts_changed: bool = False
    texts_added: list[str] = field(default_factory=list)
    texts_removed: list[str] = field(default_factory=list)
    dom: dict[str, Any] = field(default_factory=dict)
    scroll_changed: bool = False
    scroll_before: Any = None
    scroll_after: Any = None
    window_changed: bool = False
    pre_hash: str = ""
    post_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        sc = lambda s: (s.to_dict() if hasattr(s, "to_dict") else s)  # noqa: E731
        return {
            "changed": self.changed, "url_changed": self.url_changed,
            "title_changed": self.title_changed, "rev_changed": self.rev_changed,
            "elements_changed": self.elements_changed,
            "elements_added": self.elements_added[:8],
            "elements_removed": self.elements_removed[:8],
            "elements_modified": self.elements_modified[:8],
            "texts_changed": self.texts_changed,
            "texts_added": self.texts_added[:6], "texts_removed": self.texts_removed[:6],
            "dom": self.dom, "scroll_changed": self.scroll_changed,
            "scroll_before": sc(self.scroll_before), "scroll_after": sc(self.scroll_after),
            "window_changed": self.window_changed,
            "pre_hash": self.pre_hash, "post_hash": self.post_hash,
        }


def diff_snapshots(prev: StateSnapshot | None, now: StateSnapshot | None, *,
                   max_items: int = 8) -> StateDelta:
    """Compare two state snapshots.  ``rev`` is excluded from ``changed`` (it bumps on every dump).

    Elements are matched primarily by uid; to report in-place text/value changes (Mars
    ``StaleItem`` idea) they are also matched by coarse anchor (role + rounded x/y).
    """
    if prev is None or now is None:
        return StateDelta(changed=prev is not now,
                          pre_hash=prev.state_hash if prev else "",
                          post_hash=now.state_hash if now else "")
    d = StateDelta(rev_changed=(prev.rev != now.rev),
                   url_changed=prev.url != now.url, title_changed=prev.title != now.title,
                   pre_hash=prev.state_hash, post_hash=now.state_hash)
    p_uid = prev.by_uid
    n_uid = now.by_uid
    added = [e for u, e in n_uid.items() if u not in p_uid]
    removed = [e for u, e in p_uid.items() if u not in n_uid]
    p_anchor: dict[tuple[Any, ...], ElementRef] = {}
    for e in prev.elements:
        p_anchor.setdefault(e.anchor_key(), e)
    modified: list[dict[str, Any]] = []
    for e in now.elements:
        old = p_uid.get(e.uid)
        if old is None:
            old = p_anchor.get(e.anchor_key())
        if old is None:
            continue
        if old.state_tuple() == e.state_tuple():
            continue
        changes: dict[str, list[Any]] = {}
        if old.role_norm != e.role_norm:
            changes["role"] = [old.role, e.role]
        if old.text != e.text:
            changes["text"] = [old.text, e.text]
        if old.value != e.value:
            changes["value"] = [old.value, e.value]
        if bool(old.selected) != bool(e.selected):
            changes["selected"] = [old.selected, e.selected]
        if bool(old.checked) != bool(e.checked):
            changes["checked"] = [old.checked, e.checked]
        if bool(old.focused) != bool(e.focused):
            changes["focused"] = [old.focused, e.focused]
        if bool(old.enabled) != bool(e.enabled):
            changes["enabled"] = [old.enabled, e.enabled]
        if changes:
            modified.append({"uid": e.uid, "id_before": old.id, "id_after": e.id,
                             "changes": changes})
    d.elements_added = [e.to_dict() for e in added[:max_items]]
    d.elements_removed = [e.to_dict() for e in removed[:max_items]]
    d.elements_modified = modified[:max_items]
    d.elements_changed = bool(added or removed or modified)
    d.texts_added = [t for t in now.texts if t not in prev.texts][:max_items]
    d.texts_removed = [t for t in prev.texts if t not in now.texts][:max_items]
    d.texts_changed = bool(d.texts_added or d.texts_removed)
    d.dom = diff_dom(prev.dom, now.dom)
    ps, ns = prev.scroll, now.scroll
    if ps is None and ns is None:
        d.scroll_changed = False
    elif ps is None or ns is None:
        d.scroll_changed = True
    else:
        py, ny = getattr(ps, "y", None), getattr(ns, "y", None)
        if py is not None and ny is not None:
            d.scroll_changed = abs(float(ny) - float(py)) >= 0.5
        else:
            pp, np_ = getattr(ps, "progress", None), getattr(ns, "progress", None)
            d.scroll_changed = (pp is not None and np_ is not None
                                and abs(float(np_) - float(pp)) >= 0.002)
    if d.scroll_changed:
        d.scroll_before, d.scroll_after = ps, ns
    pw, nw = prev.window, now.window
    if pw is None and nw is None:
        d.window_changed = False
    elif pw is None or nw is None:
        d.window_changed = True
    else:
        d.window_changed = (pw.window_id != nw.window_id or pw.title != nw.title
                            or abs(pw.x - nw.x) > 2 or abs(pw.y - nw.y) > 2
                            or abs(pw.w - nw.w) > 2 or abs(pw.h - nw.h) > 2)
    d.changed = bool(d.url_changed or d.title_changed or d.elements_changed or d.texts_changed
                     or d.dom.get("changed") or d.scroll_changed or d.window_changed)
    return d


# ---------------------------------------------------------------------------------------------
# Scroll position / state tracking
# ---------------------------------------------------------------------------------------------

#: dy sign convention (matches axd `scroll` -> CGEvent wheel1 and the fast agent prompt):
#: negative dy scrolls DOWN (viewport moves down the page, scrollTop increases); positive dy = UP.
SCROLL_AT_EDGE_EPS_PX = 4.0


@dataclass
class ScrollState:
    y: float | None = None              # scrollTop in CSS px (None when only a fraction is known)
    x: float | None = None
    scroll_height: float | None = None
    client_height: float | None = None
    progress: float | None = None       # 0.0 top .. 1.0 bottom
    at_top: bool = False
    at_bottom: bool = False
    source: str = "dom"                 # dom | dom-container | ax
    container: str = ""
    ts: float = 0.0

    @property
    def max_y(self) -> float | None:
        if self.y is None or self.scroll_height is None or self.client_height is None:
            return None
        return max(0.0, float(self.scroll_height) - float(self.client_height))

    @property
    def has_pixels(self) -> bool:
        return self.y is not None

    def to_dict(self) -> dict[str, Any]:
        return {"y": (round(self.y, 1) if self.y is not None else None),
                "x": (round(self.x, 1) if self.x is not None else None),
                "scroll_height": (round(self.scroll_height, 1) if self.scroll_height is not None else None),
                "client_height": (round(self.client_height, 1) if self.client_height is not None else None),
                "progress": (round(self.progress, 4) if self.progress is not None else None),
                "at_top": bool(self.at_top), "at_bottom": bool(self.at_bottom),
                "source": self.source, "container": self.container, "ts": round(self.ts, 3)}


def _first_num(m: Mapping[str, Any], *names: str) -> float | None:
    for n in names:
        if n in m and m[n] is not None and not isinstance(m[n], bool):
            try:
                return float(m[n])
            except Exception:
                continue
    return None


def _state_from_pixels(y: float, x: float | None, sh: float | None, ch: float | None,
                       *, source: str, container: str, ts: float) -> ScrollState:
    yv = float(y)
    at_top = yv <= SCROLL_AT_EDGE_EPS_PX
    if sh is not None and ch is not None:
        max_y = max(0.0, float(sh) - float(ch))
        yv = _clamp(yv, 0.0, max_y)
        at_top = yv <= SCROLL_AT_EDGE_EPS_PX
        at_bottom = max_y <= SCROLL_AT_EDGE_EPS_PX or yv >= max_y - SCROLL_AT_EDGE_EPS_PX
        progress = (yv / max_y) if max_y > 0 else 0.0
    else:
        at_bottom = False
        progress = None
    return ScrollState(y=yv, x=x, scroll_height=sh, client_height=ch, progress=progress,
                       at_top=at_top, at_bottom=at_bottom, source=source,
                       container=container, ts=ts)


def parse_scroll_state(dom: Any = None, *, ax_scroll: Mapping[str, Any] | None = None,
                       elements: Sequence[Any] | None = None,
                       now: float | None = None) -> ScrollState | None:
    """Extract scroll state: DOM geometry first, container fallback, then AX scroll-bar value.

    ``dom`` may be a raw Safari probe (``{scroll:{x,y,scrollHeight,clientHeight}, scrollables:[...]}``)
    or an already-normalized DOM dict.  ``ax_scroll`` is the proposed daemon shape
    ``{orientation, value, min, max}`` (or ``{value_percent}``).  ``elements`` may carry a
    ``scrollbar`` element with a numeric value (0..1 or 0..100).
    """
    ts = float(time.time() if now is None else now)
    if isinstance(dom, Mapping) and dom:
        n = normalize_dom(dom)
        sc = n.get("scroll") if isinstance(n.get("scroll"), Mapping) else None
        if sc is None and _first_num(dom, "scrollY", "scrollTop") is not None:
            sc = {"y": _first_num(dom, "scrollY", "scrollTop"),
                  "x": _first_num(dom, "scrollX", "scrollLeft"),
                  "scrollHeight": _first_num(dom, "scrollHeight", "scroll_height"),
                  "clientHeight": _first_num(dom, "clientHeight", "innerHeight")}
        if sc is not None:
            y = _first_num(sc, "y", "scrollY", "scrollTop", "top")
            x = _first_num(sc, "x", "scrollX", "scrollLeft", "left")
            sh = _first_num(sc, "scrollHeight", "scroll_height", "sh")
            ch = _first_num(sc, "clientHeight", "client_height", "ch", "innerHeight")
            if y is not None and sh is not None and ch is not None and sh - ch > SCROLL_AT_EDGE_EPS_PX:
                return _state_from_pixels(y, x, sh, ch, source="dom", container="", ts=ts)
            # Page itself does not scroll: look at containers when the page has no range.
            scrollables = n.get("scrollables") or []
            best = None
            for it in scrollables:
                try:
                    sy = float(it.get("y", 0.0))
                    ssh = float(it.get("scrollHeight", 0.0))
                    sch = float(it.get("clientHeight", 0.0))
                except Exception:
                    continue
                if ssh - sch > SCROLL_AT_EDGE_EPS_PX:
                    if best is None or (ssh - sch) > (best[1] - best[2]):
                        best = (sy, ssh, sch, str(it.get("id") or ""), it.get("x"))
            if best is not None:
                bx = _as_float(best[4], 0.0) if best[4] is not None else None
                return _state_from_pixels(best[0], bx, best[1], best[2],
                                          source="dom-container", container=best[3], ts=ts)
            if y is not None:
                # Non-scrollable page: report the observed position honestly.
                return _state_from_pixels(y, x, sh, ch, source="dom", container="", ts=ts)
    if ax_scroll:
        m = ax_scroll
        pct = _first_num(m, "value_percent", "percent", "pct")
        if pct is not None:
            progress = _clamp(pct / 100.0, 0.0, 1.0)
        else:
            v = _first_num(m, "value")
            mn = _first_num(m, "min")
            mx = _first_num(m, "max")
            if v is None:
                return None
            if mn is not None and mx is not None and mx > mn:
                progress = _clamp((v - mn) / (mx - mn), 0.0, 1.0)
            elif 0.0 <= v <= 1.0:
                progress = v
            elif 0.0 <= v <= 100.0:
                progress = v / 100.0
            else:
                return None
        sh = _first_num(m, "scrollHeight", "scroll_height")
        ch = _first_num(m, "clientHeight", "client_height")
        max_y = (max(0.0, sh - ch) if (sh is not None and ch is not None) else None)
        y = (progress * max_y if max_y is not None else None)
        return ScrollState(y=y, x=None, scroll_height=sh, client_height=ch, progress=progress,
                           at_top=progress <= 0.01, at_bottom=progress >= 0.99,
                           source="ax", container=str(m.get("container") or ""), ts=ts)
    if elements:
        for item in elements:
            e = to_element_ref(item)
            if e.role_norm not in ("scrollbar", "valueindicator"):
                continue
            try:
                v = float(str(e.value).strip().rstrip("%"))
            except Exception:
                continue
            if 0.0 <= v <= 1.0:
                progress = v
            elif 0.0 <= v <= 100.0:
                progress = v / 100.0
            else:
                continue
            return ScrollState(y=None, x=None, progress=progress, at_top=progress <= 0.01,
                               at_bottom=progress >= 0.99, source="ax",
                               container=e.uid or e.text, ts=ts)
    return None


def scroll_delta_to_progress(state: ScrollState | None, target: float) -> float | None:
    """CGEvent-sign ``dy`` needed to move from ``state`` to ``target`` progress (0=top, 1=bottom)."""
    if state is None or state.y is None or state.scroll_height is None or state.client_height is None:
        return None
    max_y = max(0.0, float(state.scroll_height) - float(state.client_height))
    t = _clamp(float(target), 0.0, 1.0)
    wanted_y = t * max_y
    delta_y = wanted_y - float(state.y)          # positive = scrollTop grows = scroll down
    return -delta_y


def scroll_delta_to_bottom(state: ScrollState | None) -> float | None:
    return scroll_delta_to_progress(state, 1.0)


def scroll_delta_to_top(state: ScrollState | None) -> float | None:
    return scroll_delta_to_progress(state, 0.0)


def scroll_point_for(action: Mapping[str, Any] | None = None, window: WindowInfo | None = None,
                     *, screen_wh: tuple[float, float] | None = None) -> tuple[float, float]:
    """Resolve the screen point a scroll action will be posted at (matches fast-agent defaults)."""
    a = action or {}
    x, y = a.get("x"), a.get("y")
    if x is not None and y is not None:
        return float(x), float(y)
    if window is not None and window.usable:
        return float(window.cx), float(window.cy)
    if screen_wh:
        return float(screen_wh[0]) * 0.5, float(screen_wh[1]) * 0.5
    return 1280.0, 720.0


@dataclass
class AnchorScrollEstimate:
    moved: bool = False
    direction: str = "unknown"          # "down" | "up" | "same" | "unknown"
    delta_anchors: int | None = None
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    confidence: float = 0.0
    basis: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {"moved": self.moved, "direction": self.direction,
                "delta_anchors": self.delta_anchors, "added": list(self.added),
                "removed": list(self.removed), "confidence": round(self.confidence, 2),
                "basis": self.basis}


def estimate_anchor_movement(prev_texts: Sequence[str], now_texts: Sequence[str], *,
                             dy_hint: float | None = None) -> AnchorScrollEstimate:
    """Heuristic scroll-direction estimate from visible text anchors (no DOM/AX scroll value).

    If the same text is now higher in the list (rank decreased), new content entered at the
    bottom -> the page scrolled DOWN (``dy < 0``).  Honest limits: repeated/identical blocks,
    sticky headers and very short lists can hide or invert the signal; the confidence says so.
    """
    def _anchors(xs: Sequence[str]) -> list[str]:
        out: list[str] = []
        for x in xs:
            t = " ".join(str(x or "").split())[:60].strip().lower()
            if t and t not in out:
                out.append(t)
            if len(out) >= 24:
                break
        return out

    prev, now = _anchors(prev_texts), _anchors(now_texts)
    pset, nset = set(prev), set(now)
    added = [t for t in now if t not in pset]
    removed = [t for t in prev if t not in nset]
    common = [t for t in now if t in pset]
    if not prev and not now:
        return AnchorScrollEstimate(False, "unknown", None, (), (), 0.0, "empty")
    if prev == now:
        return AnchorScrollEstimate(False, "same", 0, (), (), 0.35, "unchanged")
    if not common:
        # Nothing overlaps: content changed wholesale, direction unknowable from text alone.
        return AnchorScrollEstimate(True, "unknown", None, tuple(added[:6]), tuple(removed[:6]),
                                    0.25, "content_changed")
    shifts: list[int] = []
    for t in common:
        shifts.append(now.index(t) - prev.index(t))
    avg_shift = sum(shifts) / len(shifts)
    if avg_shift <= -0.5:
        direction = "down"
    elif avg_shift >= 0.5:
        direction = "up"
    else:
        direction = "unknown" if (added or removed) else "same"
    moved = direction in ("down", "up") or bool(added or removed)
    if direction in ("down", "up"):
        conf = 0.55 if (len(common) >= 2 and (added or removed)) else 0.4
    elif direction == "unknown":
        conf = 0.25
    else:
        conf = 0.3
    return AnchorScrollEstimate(moved, direction, int(round(avg_shift)) if common else None,
                                tuple(added[:6]), tuple(removed[:6]), conf, "anchor_shift")


@dataclass
class ScrollIntent:
    dy: float
    x: float | None = None
    y: float | None = None
    ts: float = 0.0
    key: str = "default"

    @property
    def direction(self) -> str:
        if self.dy < 0:
            return "down"
        if self.dy > 0:
            return "up"
        return "same"

    def to_dict(self) -> dict[str, Any]:
        return {"dy": round(float(self.dy), 1), "x": self.x, "y": self.y,
                "ts": round(float(self.ts), 3), "direction": self.direction}


@dataclass
class ScrollOutcome:
    code: str = "unverified"            # moved | no_change | clamped_top | clamped_bottom |
                                        # moved_opposite | moved_heuristic | observed | unverified
    moved: bool = False
    intended: str = "same"
    observed: str | None = None
    dy_px: float | None = None
    progress_before: float | None = None
    progress_after: float | None = None
    at_edge: str | None = None          # "top" | "bottom" | None
    source: str = "anchor"             # dom | dom-container | ax | anchor | none
    confidence: float = 0.0
    anchor: AnchorScrollEstimate | None = None
    hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "moved": self.moved, "intended": self.intended,
                "observed": self.observed,
                "dy_px": (round(self.dy_px, 1) if self.dy_px is not None else None),
                "progress_before": self.progress_before, "progress_after": self.progress_after,
                "at_edge": self.at_edge, "source": self.source,
                "confidence": round(self.confidence, 2),
                "anchor": self.anchor.to_dict() if self.anchor else None, "hint": self.hint}


class ScrollTracker:
    """Tracks scroll position per key (page/window) and judges whether a scroll action moved."""

    def __init__(self, *, edge_eps_px: float = SCROLL_AT_EDGE_EPS_PX, max_history: int = 32,
                 clock: Callable[[], float] = time.monotonic):
        self._lock = threading.RLock()
        self._edge_eps = float(edge_eps_px)
        self._clock = clock
        self._states: dict[str, ScrollState] = {}
        self._texts: dict[str, tuple[str, ...]] = {}
        self._pending: dict[str, ScrollIntent] = {}
        self._outcomes: dict[str, ScrollOutcome] = {}
        self._last_delta: dict[str, dict[str, Any]] = {}
        self._cumulative: dict[str, float] = {}
        self._history: deque[dict[str, Any]] = deque(maxlen=max_history)

    def state(self, key: str = "default") -> ScrollState | None:
        with self._lock:
            return self._states.get(key)

    def pending(self, key: str = "default") -> ScrollIntent | None:
        with self._lock:
            return self._pending.get(key)

    def last_outcome(self, key: str = "default") -> ScrollOutcome | None:
        with self._lock:
            return self._outcomes.get(key)

    def last_delta(self, key: str = "default") -> dict[str, Any] | None:
        with self._lock:
            d = self._last_delta.get(key)
            return dict(d) if d else None

    def cumulative_y(self, key: str = "default") -> float:
        with self._lock:
            return float(self._cumulative.get(key, 0.0))

    def history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history)

    def note_action(self, dy: float, *, x: float | None = None, y: float | None = None,
                    now: float | None = None, key: str = "default") -> ScrollIntent:
        """Record a scroll action about to be (or just) executed; combines consecutive scrolls."""
        t = float(self._clock() if now is None else now)
        with self._lock:
            prev = self._pending.get(key)
            if prev is not None:
                prev.dy += float(dy)
                if x is not None:
                    prev.x = x
                if y is not None:
                    prev.y = y
                prev.ts = t
                return prev
            it = ScrollIntent(dy=float(dy), x=x, y=y, ts=t, key=key)
            self._pending[key] = it
            return it

    def cancel_pending(self, key: str = "default") -> None:
        with self._lock:
            self._pending.pop(key, None)

    def observe(self, snapshot_or_scroll: Any = None, *, texts: Sequence[str] | None = None,
                dom: Any = None, key: str = "default", now: float | None = None) -> ScrollOutcome | None:
        """Ingest a new observation; resolves a pending scroll intent into a ``ScrollOutcome``."""
        t = float(self._clock() if now is None else now)
        state: ScrollState | None = None
        tx: Sequence[str] | None = texts
        if isinstance(snapshot_or_scroll, StateSnapshot):
            state = snapshot_or_scroll.scroll or parse_scroll_state(snapshot_or_scroll.dom, now=t)
            if tx is None:
                tx = snapshot_or_scroll.texts
            dom = snapshot_or_scroll.dom if dom is None else dom
        elif isinstance(snapshot_or_scroll, ScrollState):
            state = snapshot_or_scroll
        elif isinstance(snapshot_or_scroll, Mapping):
            state = parse_scroll_state(snapshot_or_scroll, now=t)
        if state is None and dom is not None:
            state = parse_scroll_state(dom, now=t)
        if state is None and tx is not None:
            state = None
        with self._lock:
            prev_state = self._states.get(key)
            prev_texts = self._texts.get(key, ())
            now_texts = tuple(str(x) for x in (tx if tx is not None else prev_texts))
            if state is not None:
                self._states[key] = state
            self._texts[key] = now_texts
            intent = self._pending.pop(key, None)
            # informational delta even without a pending intent
            if prev_state is not None and state is not None and prev_state.y is not None \
                    and state.y is not None:
                self._last_delta[key] = {"dy_px": float(state.y) - float(prev_state.y),
                                         "source": state.source}
            elif now_texts != prev_texts:
                self._last_delta[key] = {"dy_px": None, "source": "anchor",
                                         "texts_changed": True}
            if intent is None:
                return None
            outcome = self._resolve(prev_state, state, prev_texts, now_texts, intent, t)
            self._outcomes[key] = outcome
            if outcome.dy_px is not None:
                self._cumulative[key] = self._cumulative.get(key, 0.0) + float(outcome.dy_px)
            self._history.append({"ts": round(t, 3), "key": key, "intent": intent.to_dict(),
                                  "outcome": outcome.to_dict()})
            return outcome

    def _resolve(self, prev: ScrollState | None, now: ScrollState | None,
                 prev_texts: tuple[str, ...], now_texts: tuple[str, ...],
                 intent: ScrollIntent, t: float) -> ScrollOutcome:
        intended = intent.direction
        pb = (prev.progress if prev else None)
        pa = (now.progress if now else None)
        # --- exact position path (DOM or AX pixels) ---
        if prev is not None and now is not None and prev.y is not None and now.y is not None:
            delta = float(now.y) - float(prev.y)
            observed = "down" if delta > self._edge_eps else ("up" if delta < -self._edge_eps else "same")
            at_edge = None
            hint = ""
            if observed == "same":
                if intended == "down" and (now.at_bottom or prev.at_bottom):
                    code, at_edge = "clamped_bottom", "bottom"
                    hint = ("Scroll down had no effect: the page is already at the bottom. "
                            "Do not repeat the same scroll; look for other controls.")
                elif intended == "up" and (now.at_top or prev.at_top):
                    code, at_edge = "clamped_top", "top"
                    hint = ("Scroll up had no effect: the page is already at the top. "
                            "Do not repeat the same scroll.")
                else:
                    code = "no_change"
                    hint = ("Scroll produced no movement (non-scrollable area or wrong target "
                            "point). Do not repeat the same scroll blindly.")
            elif observed == intended:
                code = "moved"
            else:
                code = "moved_opposite"
                hint = ("Scroll moved opposite to the requested direction (dy sign or target "
                        "window wrong); re-observe before scrolling again.")
            return ScrollOutcome(code=code, moved=(observed in ("down", "up") and observed == intended),
                                 intended=intended, observed=observed, dy_px=delta,
                                 progress_before=pb, progress_after=pa, at_edge=at_edge,
                                 source=("dom-container" if now.source == "dom-container" else "dom"),
                                 confidence=1.0, anchor=None, hint=hint)
        # --- progress-only path (AX scroll bar) ---
        if prev is not None and now is not None and prev.progress is not None and now.progress is not None \
                and prev.y is None and now.y is None:
            dp = float(now.progress) - float(prev.progress)
            observed = "down" if dp > 0.002 else ("up" if dp < -0.002 else "same")
            at_edge = None
            hint = ""
            if observed == "same":
                if intended == "down" and (now.at_bottom or prev.at_bottom):
                    code, at_edge = "clamped_bottom", "bottom"
                    hint = "Scroll down had no effect: already at the bottom."
                elif intended == "up" and (now.at_top or prev.at_top):
                    code, at_edge = "clamped_top", "top"
                    hint = "Scroll up had no effect: already at the top."
                else:
                    code = "no_change"
                    hint = "Scroll bar value did not change; do not repeat the same scroll blindly."
            elif observed == intended:
                code = "moved"
            else:
                code = "moved_opposite"
                hint = "Scroll moved opposite to the requested direction; re-observe."
            return ScrollOutcome(code=code, moved=(observed == intended), intended=intended,
                                 observed=observed, dy_px=None, progress_before=pb,
                                 progress_after=pa, at_edge=at_edge, source="ax",
                                 confidence=0.85, anchor=None, hint=hint)
        # --- anchor-text heuristic path ---
        est = estimate_anchor_movement(prev_texts, now_texts, dy_hint=intent.dy)
        at_edge = None
        hint = ""
        if est.direction == intended and est.direction in ("up", "down"):
            code, observed = "moved", est.direction
        elif est.direction == "same" or not est.moved:
            observed = "same"
            if now is not None and intended == "down" and now.at_bottom:
                code, at_edge = "clamped_bottom", "bottom"
                hint = "Scroll down had no effect: at the bottom edge."
            elif now is not None and intended == "up" and now.at_top:
                code, at_edge = "clamped_top", "top"
                hint = "Scroll up had no effect: at the top edge."
            else:
                code = "no_change"
                hint = ("Visible text did not change after scroll (edge, non-scrollable area, or "
                        "wrong target). Do not repeat the same scroll blindly.")
        elif est.direction in ("up", "down"):
            code, observed = "moved_opposite", est.direction
            hint = ("Visible text moved opposite to the requested direction; check the dy sign "
                    "and the scroll target before repeating.")
        elif est.moved:
            code, observed = "moved_heuristic", "unknown"
            hint = ""
        else:
            code, observed = "unverified", None
            hint = ""
        return ScrollOutcome(code=code, moved=(code in ("moved", "moved_heuristic")),
                             intended=intended, observed=observed, dy_px=None,
                             progress_before=pb, progress_after=pa, at_edge=at_edge,
                             source="anchor", confidence=est.confidence, anchor=est, hint=hint)

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._states.clear(); self._texts.clear(); self._pending.clear()
                self._outcomes.clear(); self._last_delta.clear(); self._cumulative.clear()
                self._history.clear()
            else:
                for d in (self._states, self._texts, self._pending, self._outcomes,
                          self._last_delta, self._cumulative):
                    d.pop(key, None)


# ---------------------------------------------------------------------------------------------
# Rev validation, daemon error decoding, action<->state binding
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RevCheck:
    ok: bool
    code: str                 # ok | rev_unchecked | rev_unverified | stale_rev
    expected: int | None = None
    current: int | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "code": self.code, "expected": self.expected,
                "current": self.current, "detail": self.detail}


def validate_rev(expected_rev: Any, current_rev: Any) -> RevCheck:
    """Compare the rev an action was planned against with the daemon's current dump rev.

    Mirrors ``staleCheck`` in native/skydive_axd.swift: a mismatching rev is rejected as
    ``stale_action`` before the cached element is touched.  ``expected=None`` means the caller
    does not bind to a rev (legacy behaviour: daemon skips the check).
    """
    exp = _as_int(expected_rev) if expected_rev is not None else None
    cur = _as_int(current_rev) if current_rev is not None else None
    if exp is None:
        return RevCheck(True, "rev_unchecked", None, cur)
    if cur is None:
        return RevCheck(True, "rev_unverified", exp, None,
                        "current rev unknown; daemon remains the authority")
    if exp == cur:
        return RevCheck(True, "ok", exp, cur)
    return RevCheck(False, "stale_rev", exp, cur,
                    f"stale action rev {exp}: current rev is {cur}; re-observe and retry")


@dataclass
class StaleError:
    code: str
    message: str = ""
    current_rev: int | None = None
    request_rev: int | None = None
    expected: str = ""
    actual: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    retry_hint: str = ""

    @property
    def retryable(self) -> bool:
        return self.code in ("stale_rev", "stale_cache_miss", "stale_element_id",
                             "stale_role_mismatch", "stale_text_mismatch", "stale_value_mismatch")

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "current_rev": self.current_rev,
                "request_rev": self.request_rev, "expected": self.expected,
                "actual": self.actual, "retryable": self.retryable,
                "retry_hint": self.retry_hint}


_RETRY_HINTS: dict[str, str] = {
    "stale_rev": "The screen dump changed since the action was planned. Re-observe and retry "
                 "with the fresh rev/id.",
    "stale_cache_miss": "The element cache was replaced by a newer dump. Re-observe and pick a "
                        "current id.",
    "stale_role_mismatch": "The element at this id changed role since the dump. Re-observe.",
    "stale_text_mismatch": "The element at this id changed text since the dump (list re-sorted or "
                           "renamed). Re-observe and use the new id.",
    "stale_element_id": "The element is no longer in the current dump. Re-observe.",
    "stale_value_mismatch": "The element's value changed since the dump. Re-observe.",
}


def decode_daemon_error(resp: Any) -> StaleError | None:
    """Map a skydive_axd error reply to a typed ``StaleError`` (None when ok)."""
    if not isinstance(resp, Mapping) or resp.get("ok"):
        return None
    err = str(resp.get("error") or "")
    raw = dict(resp)
    if err == "stale_action":
        cur = _as_int(resp.get("rev")) if resp.get("rev") is not None else None
        req = _as_int(resp.get("req_rev")) if resp.get("req_rev") is not None else None
        return StaleError("stale_rev", err, current_rev=cur, request_rev=req, raw=raw,
                          retry_hint=_RETRY_HINTS["stale_rev"])
    if err == "stale_cache_miss":
        return StaleError("stale_cache_miss", err, raw=raw,
                          retry_hint=_RETRY_HINTS["stale_cache_miss"])
    if err == "stale_role_mismatch":
        return StaleError("stale_role_mismatch", err, expected=str(resp.get("expected") or ""),
                          actual=str(resp.get("actual") or ""), raw=raw,
                          retry_hint=_RETRY_HINTS["stale_role_mismatch"])
    if err == "stale_text_mismatch":
        return StaleError("stale_text_mismatch", err, expected=str(resp.get("expected") or ""),
                          actual=str(resp.get("actual") or ""), raw=raw,
                          retry_hint=_RETRY_HINTS["stale_text_mismatch"])
    if "stale element id" in err or err == "stale_element_id":
        return StaleError("stale_element_id", err, raw=raw,
                          retry_hint=_RETRY_HINTS["stale_element_id"])
    return StaleError("daemon_error", err, raw=raw)


class RevTracker:
    """Tracks daemon dump revs per pid and models the daemon's global-rev invalidation.

    ``skydive_axd.swift`` keeps a single global ``gDumpRev`` (incremented by every ``dump`` of
    any pid) plus one global element cache.  A dump for pid B therefore invalidates a rev taken
    for pid A (safe but causes cross-client retries).  ``RevTracker`` records that as a
    ``cross_invalidations`` event; the proposed v0.2 protocol adds per-pid capture ids.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._global_rev: int | None = None
        self._last_pid: int | None = None
        self._snapshots: dict[int, dict[str, Any]] = {}
        self.cross_invalidations = 0
        self.restarts = 0

    @property
    def global_rev(self) -> int | None:
        with self._lock:
            return self._global_rev

    @property
    def last_pid(self) -> int | None:
        with self._lock:
            return self._last_pid

    def update_from_dump(self, pid: int, dump: Any, *, ts: float | None = None) -> dict[str, Any]:
        """Record a ``dump`` response; returns a small summary or {} when the dump is unusable."""
        if not isinstance(dump, Mapping) or not dump.get("ok") or dump.get("rev") is None:
            return {}
        pid_i = int(pid)
        rev = _as_int(dump.get("rev"))
        elements = tuple(to_element_ref(e) for e in (dump.get("elements") or [])
                         if isinstance(e, Mapping))
        snap = {
            "pid": pid_i, "rev": rev, "ts": float(ts if ts is not None else time.time()),
            "capture_id": (str(dump.get("capture_id")) if dump.get("capture_id") is not None else None),
            "url": str(dump.get("url") or ""), "title": str(dump.get("title") or ""),
            "app": str(dump.get("app") or ""), "elements": elements,
            "scroll": dump.get("scroll") if isinstance(dump.get("scroll"), Mapping) else None,
            "truncated": bool(dump.get("truncated", False)),
        }
        with self._lock:
            prev_rev = self._global_rev
            if prev_rev is not None and rev < prev_rev:
                self.restarts += 1
            elif (prev_rev is not None and rev > prev_rev and self._last_pid is not None
                  and pid_i != self._last_pid):
                self.cross_invalidations += 1
            self._snapshots[pid_i] = snap
            self._global_rev = rev
            self._last_pid = pid_i
        return {"pid": pid_i, "rev": rev, "prev_rev": prev_rev, "capture_id": snap["capture_id"],
                "url": snap["url"], "title": snap["title"], "n_elements": len(elements)}

    def observe_response(self, resp: Any) -> StaleError | None:
        """Inspect an action reply: update the known rev from daemon errors; return StaleError."""
        err = decode_daemon_error(resp)
        if err is not None and err.current_rev is not None:
            with self._lock:
                cur = self._global_rev
                self._global_rev = err.current_rev if cur is None else max(cur, err.current_rev)
        return err

    def current_rev(self) -> int | None:
        with self._lock:
            return self._global_rev

    def snapshot(self, pid: int) -> dict[str, Any] | None:
        with self._lock:
            return self._snapshots.get(int(pid))

    def elements(self, pid: int) -> tuple[ElementRef, ...]:
        snap = self.snapshot(pid)
        return tuple(snap["elements"]) if snap else ()

    def state_snapshot(self, pid: int) -> StateSnapshot | None:
        """Build a ``StateSnapshot`` from the last raw dump recorded for ``pid``."""
        snap = self.snapshot(pid)
        if not snap:
            return None
        return StateSnapshot(
            pid=int(pid), ts=snap["ts"], rev=snap["rev"], capture_id=snap["capture_id"],
            url=snap["url"], title=snap["title"], app=snap["app"],
            elements=snap["elements"], source="axd_dump")

    def is_stale(self, expected_rev: Any) -> bool:
        return not validate_rev(expected_rev, self.current_rev()).ok

    def reset(self) -> None:
        with self._lock:
            self._global_rev = None
            self._last_pid = None
            self._snapshots.clear()
            self.cross_invalidations = 0
            self.restarts = 0


@dataclass
class ActionCheck:
    ok: bool
    code: str = "ok"
    decision: str = "allow"        # allow | retry | reject
    reasons: list[str] = field(default_factory=list)
    retry_hint: str = ""
    target: ElementRef | None = None
    stale: StaleError | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "code": self.code, "decision": self.decision,
                "reasons": list(self.reasons), "retry_hint": self.retry_hint,
                "target": self.target.to_dict() if self.target else None,
                "stale": self.stale.to_dict() if self.stale else None,
                "warnings": list(self.warnings)}


def _check_current_binding(target: ElementRef, current_elements: Sequence[Any]) -> ActionCheck | None:
    """Compare the planned target with a fresher element list (Mars StaleItem analogue).

    Matches by uid first (identity), then by element id (the daemon's cache slot), then by
    coarse anchor (role + rounded position) so an in-place text/value change is reported as
    ``stale_text_mismatch``/``stale_value_mismatch`` rather than as a missing element.
    """
    cur_list = [to_element_ref(e) for e in current_elements]
    by_uid = {e.uid: e for e in cur_list}
    cur = by_uid.get(target.uid)
    if cur is None:
        cur = next((e for e in cur_list if e.id == target.id), None)
    if cur is None:
        cur = next((e for e in cur_list if e.anchor_key() == target.anchor_key()), None)
    if cur is None:
        return ActionCheck(False, "stale_element_missing", "retry",
                           ["element is no longer in the current screen"],
                           "The element is no longer on screen. Re-observe and choose a current id.",
                           target=target,
                           stale=StaleError("stale_cache_miss", "target uid missing in fresh dump",
                                            retry_hint=_RETRY_HINTS["stale_cache_miss"]))
    if cur.role_norm != target.role_norm:
        return ActionCheck(False, "stale_role_mismatch", "retry",
                           [f"role changed {target.role_norm} -> {cur.role_norm}"],
                           _RETRY_HINTS["stale_role_mismatch"], target=target,
                           stale=StaleError("stale_role_mismatch", "role mismatch",
                                            expected=target.role_norm, actual=cur.role_norm,
                                            retry_hint=_RETRY_HINTS["stale_role_mismatch"]))
    if cur.text != target.text:
        return ActionCheck(False, "stale_text_mismatch", "retry",
                           [f"text changed {target.text!r} -> {cur.text!r}"],
                           _RETRY_HINTS["stale_text_mismatch"], target=target,
                           stale=StaleError("stale_text_mismatch", "text mismatch",
                                            expected=target.text, actual=cur.text,
                                            retry_hint=_RETRY_HINTS["stale_text_mismatch"]))
    if target.value and cur.value and cur.value != target.value:
        return ActionCheck(False, "stale_value_mismatch", "retry",
                           [f"value changed {target.value!r} -> {cur.value!r}"],
                           _RETRY_HINTS["stale_value_mismatch"], target=target,
                           stale=StaleError("stale_value_mismatch", "value mismatch",
                                            expected=target.value, actual=cur.value,
                                            retry_hint=_RETRY_HINTS["stale_value_mismatch"]))
    return None


def validate_action_binding(action: Mapping[str, Any] | ActionSpec, snapshot: StateSnapshot, *,
                            pid: int | None = None, current_rev: int | None = None,
                            current_elements: Sequence[Any] | None = None,
                            current_snapshot: StateSnapshot | None = None,
                            check_rev: bool = True) -> ActionCheck:
    """Validate that an action still refers to the state it was planned against.

    Checks, in order: action shape -> rev freshness (click/type/menu) -> element existence/role/
    text/value binding (against ``current_elements``/``current_snapshot`` when supplied) ->
    enabled state.  Coordinates-only clicks are allowed but flagged unbound.  Scroll has no rev
    binding (the daemon scroll command ignores rev), but its point is validated separately with
    ``validate_scroll_target``.
    """
    raw = action.to_dict() if isinstance(action, ActionSpec) else dict(action or {})
    kind = str(raw.get("action") if raw.get("action") is not None else raw.get("kind") or "").lower()
    kind = {"setvalue": "type", "press": "click", "axpress": "click", "clickxy": "click"}.get(kind, kind)
    if kind not in ("click", "type", "key", "scroll", "menu", "wait", "done"):
        return ActionCheck(False, "unknown_action", "reject", [f"unknown action {kind!r}"],
                           "Reply with one valid JSON action.")
    cur_rev = current_rev if current_rev is not None else (
        current_snapshot.rev if current_snapshot is not None else None)
    # 1) rev binding (scroll/key do not carry a daemon rev check)
    if check_rev and kind in ("click", "type", "menu"):
        rc = validate_rev(snapshot.rev, cur_rev)
        if not rc.ok:
            st = StaleError("stale_rev", rc.detail, current_rev=rc.current,
                            request_rev=rc.expected, retry_hint=rc.detail)
            return ActionCheck(False, "stale_rev", "retry", [rc.detail], rc.detail, stale=st)
    # 2) target element binding
    target: ElementRef | None = None
    eid_raw = raw.get("id")
    if eid_raw is None and kind == "click":
        x, y = raw.get("x"), raw.get("y")
        if x is None or y is None or (float(x) == 0 and float(y) == 0):
            return ActionCheck(False, "invalid_coords", "reject", ["coordinate click missing x/y"],
                               "Choose an element id from the current Screen list.")
        return ActionCheck(True, "coord_click", "allow", warnings=["coordinate_click_unbound"])
    if eid_raw is not None:
        try:
            eid = int(eid_raw)
        except Exception:
            return ActionCheck(False, "invalid_element_id", "reject", [f"bad id {eid_raw!r}"],
                               f"Invalid id {eid_raw}; choose an id from the current Screen list.")
        target = snapshot.element(eid)
        if target is None:
            return ActionCheck(False, "invalid_element_id", "reject",
                               [f"id {eid} is not in the current element list"],
                               f"Invalid id {eid}; choose an id from the current Screen list.")
    elif kind == "type":
        ff = snapshot.focused_field()
        target = ff if (ff is not None and ff.is_field) else None
    warnings: list[str] = []
    if kind in ("click", "type") and target is not None:
        if not target.enabled:
            return ActionCheck(False, "target_disabled", "reject",
                               [f"element {target.id} ({target.text!r}) is disabled"],
                               "That control is disabled; choose an enabled element.", target=target)
        fresh: Sequence[Any] | None = current_elements
        if fresh is None and current_snapshot is not None:
            fresh = current_snapshot.elements
        if fresh is not None:
            bad = _check_current_binding(target, fresh)
            if bad is not None:
                return bad
    elif kind == "type" and target is None:
        warnings.append("no_focused_field_in_snapshot")
    elif kind == "key" and not str(raw.get("key") or "").strip():
        return ActionCheck(False, "missing_key", "reject", ["key action without key"],
                           'Reply {"action":"key","key":"enter|cmd+a|escape|tab"}.')
    elif kind == "menu" and not str(raw.get("text") or "").strip():
        return ActionCheck(False, "missing_menu_text", "reject", ["menu action without text"],
                           'Reply {"action":"menu","text":"<menu item>"}.')
    return ActionCheck(True, "ok", "allow", target=target, warnings=warnings)


def validate_click_point(x: float, y: float, *, target_pid: int, front_pid: int | None,
                         windows: Sequence[WindowInfo], allow_background: bool = False) -> ScrollTargetCheck:
    """Geometry check for coordinate (non-AX-element) clicks: same rules as scroll targeting."""
    return validate_scroll_target(x, y, target_pid=target_pid, front_pid=front_pid,
                                  windows=windows, allow_background=allow_background)


# ---------------------------------------------------------------------------------------------
# Action spec, pre/post snapshots, partial landing, reversibility
# ---------------------------------------------------------------------------------------------

@dataclass
class ActionSpec:
    kind: str = "unknown"
    pid: int | None = None
    eid: int | None = None
    target_text: str = ""
    target_role: str = ""
    target_uid: str = ""
    x: float | None = None
    y: float | None = None
    text: str = ""
    key: str = ""
    dy: float | None = None
    menu_text: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any] | "ActionSpec", *,
                 pid: int | None = None, target: ElementRef | None = None) -> "ActionSpec":
        if isinstance(raw, ActionSpec):
            return raw
        r = dict(raw or {})
        kind = str(r.get("action") if r.get("action") is not None else r.get("kind") or "").lower()
        kind = {"setvalue": "type", "press": "click", "axpress": "click", "clickxy": "click"}.get(kind, kind)
        eid = r.get("id") if r.get("id") is not None else r.get("element_id")
        if isinstance(eid, list) and eid:
            eid = eid[0]
        if isinstance(eid, str) and re.fullmatch(r"-?\d+", eid.strip()):
            eid = int(eid.strip())
        eid_i = _as_int(eid) if isinstance(eid, (int, float)) else None
        t = target
        if t is None and eid_i is not None and r.get("_target") is not None:
            t = to_element_ref(r["_target"])
        return cls(
            kind=kind, pid=pid, eid=eid_i,
            target_text=(t.text if t else str(r.get("target_text") or "")),
            target_role=(t.role_norm if t else str(r.get("target_role") or "").lower()),
            target_uid=(t.uid if t else str(r.get("target_uid") or "")),
            x=(_as_float(r.get("x")) if r.get("x") is not None else None),
            y=(_as_float(r.get("y")) if r.get("y") is not None else None),
            text=str(r.get("text") or ""), key=str(r.get("key") or "").lower(),
            dy=(_as_float(r.get("dy"), -600.0) if kind == "scroll" else None),
            menu_text=str(r.get("text") or "") if kind == "menu" else "",
            raw=r)

    def to_dict(self, *, redact: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind, "pid": self.pid, "eid": self.eid,
                             "target_text": self.target_text, "target_role": self.target_role,
                             "target_uid": self.target_uid, "x": self.x, "y": self.y,
                             "text": ("***" if redact and self.kind == "type" else self.text),
                             "key": self.key, "dy": self.dy, "menu_text": self.menu_text}
        return d

    def signature(self) -> dict[str, Any]:
        """Stable identity for duplicate detection (ignores rev/element numbering)."""
        if self.kind == "click":
            if self.eid is not None:
                return {"kind": "click", "text": self.target_text.strip().lower(),
                        "role": self.target_role, "uid": self.target_uid}
            return {"kind": "click_xy", "x": round(self.x or 0.0, 0), "y": round(self.y or 0.0, 0)}
        if self.kind == "scroll":
            return {"kind": "scroll", "dy": round(float(self.dy or 0.0), 1),
                    "x": round(self.x or 0.0, 0), "y": round(self.y or 0.0, 0)}
        if self.kind == "type":
            return {"kind": "type", "text": self.text, "uid": self.target_uid}
        if self.kind == "key":
            return {"kind": "key", "key": self.key}
        if self.kind == "menu":
            return {"kind": "menu", "text": self.menu_text}
        return {"kind": self.kind}

    def signature_key(self) -> str:
        return stable_hash(self.signature(), n=16)

    def duplicate_key(self) -> str:
        """Looser key matching the existing fast-agent guard (click: text+role; key: key)."""
        if self.kind == "click" and self.target_text:
            return f"click|{self.target_role}|{self.target_text.strip().lower()}"
        if self.kind == "click":
            return f"clickxy|{round(self.x or 0)}|{round(self.y or 0)}"
        if self.kind == "key":
            return f"key|{self.key}"
        if self.kind == "type":
            return f"type|{self.target_uid or self.eid}|{self.text[:40]}"
        if self.kind == "scroll":
            return f"scroll|{round(float(self.dy or 0))}"
        return self.signature_key()


@dataclass
class PreActionSnapshot:
    pid: int | None = None
    ts: float = 0.0
    rev: int | None = None
    capture_id: str | None = None
    url: str = ""
    title: str = ""
    state_hash: str = ""
    elements_hash: str = ""
    dom_hash: str = ""
    target: ElementRef | None = None
    window: WindowInfo | None = None
    scroll: Any = None
    focused_uid: str = ""
    pre_value: str | None = None
    pre_value_known: bool = False
    pre_value_source: str = ""
    pre_value_truncated: bool = False
    pre_selected: list[str] = field(default_factory=list)
    pre_selected_uid: str = ""
    pre_selected_id: int | None = None
    pre_selected_text: str = ""
    target_checked: bool | None = None
    is_secret_field: bool = False
    snapshot: StateSnapshot | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid, "ts": round(float(self.ts), 3), "rev": self.rev,
            "capture_id": self.capture_id, "url": self.url[:300], "title": self.title[:160],
            "state_hash": self.state_hash, "elements_hash": self.elements_hash,
            "dom_hash": self.dom_hash,
            "target": self.target.to_dict() if self.target else None,
            "window": self.window.to_dict() if self.window else None,
            "scroll": (self.scroll.to_dict() if hasattr(self.scroll, "to_dict") else self.scroll),
            "focused_uid": self.focused_uid,
            "pre_value": ("***" if self.is_secret_field else self.pre_value),
            "pre_value_known": self.pre_value_known, "pre_value_source": self.pre_value_source,
            "pre_value_truncated": self.pre_value_truncated,
            "pre_selected": list(self.pre_selected[:8]),
            "pre_selected_uid": self.pre_selected_uid,
            "pre_selected_id": self.pre_selected_id,
            "pre_selected_text": self.pre_selected_text,
            "target_checked": self.target_checked,
            "is_secret_field": self.is_secret_field,
        }


def _is_secret_target(target: ElementRef | None, dom: Mapping[str, Any], text: str = "") -> bool:
    if target is not None and target.role_norm in ("securetextfield", "password"):
        return True
    if target is not None and target.desc and "password" in target.desc.lower():
        return True
    if dom:
        active = dom.get("active") or {}
        if str(active.get("tag") or "").upper() == "INPUT" and str(active.get("value") or "") == "***":
            return True
        for it in dom.get("inputs") or []:
            if str(it.get("type") or "").lower() == "password":
                if target is None or str(it.get("id") or "").lower() in (
                        target.text.lower(), str(target.id), target.uid.lower()):
                    return True
    if re.search(r"password|passwd|密码", str(text or ""), re.I) and target is not None \
            and target.is_field:
        return True
    return False


def _dom_input_for_target(target: ElementRef | None, dom: Mapping[str, Any]) -> dict[str, Any] | None:
    """Best-effort match between an AX field and a DOM input record."""
    if not dom:
        return None
    inputs = dom.get("inputs") or []
    if not inputs:
        return None
    active = dom.get("active") or {}
    aid = str(active.get("id") or "").strip().lower()
    if aid:
        for it in inputs:
            if str(it.get("id") or "").strip().lower() == aid:
                return it
    if target is not None:
        tl = (target.text or "").strip().lower()
        uid = (target.uid or "").lower()
        for it in inputs:
            iid = str(it.get("id") or "").strip().lower()
            if iid and (iid == tl or iid == str(target.id) or iid in uid):
                return it
    if str(active.get("tag") or "").upper() in ("INPUT", "TEXTAREA", "SELECT"):
        if len(inputs) == 1:
            return inputs[0]
    return None


def _post_target_checked(post: "PostActionSnapshot | None", target_uid: str,
                         target_text: str) -> bool | None:
    if post is None or post.snapshot is None:
        return None
    snap = post.snapshot
    e = snap.by_uid.get(target_uid)
    pressed = [str(x).strip().lower() for x in snap.pressed]
    if e is not None and (e.checked or e.selected):
        return True
    if target_text and target_text.strip().lower() in pressed:
        return True
    if e is not None:
        for it in snap.dom.get("inputs") or []:
            if str(it.get("id") or "").strip().lower() == (e.text or "").strip().lower():
                return bool(it.get("checked"))
        if not pressed and not snap.dom.get("inputs"):
            return None
        if e.checked is False and (snap.dom.get("inputs") or pressed):
            return False
    return None


def capture_pre_action(action: ActionSpec, snapshot: StateSnapshot, *,
                       pid: int | None = None, ts: float | None = None) -> PreActionSnapshot:
    """Capture the pre-action binding + everything safe rollback needs from the current state."""
    target = snapshot.element(action.eid) if action.eid is not None else None
    if target is None and action.kind == "type":
        ff = snapshot.focused_field()
        target = ff if (ff is not None and ff.is_field) else None
    dom = snapshot.dom or {}
    focused = snapshot.focused_field()
    secret = _is_secret_target(target, dom, action.text if action.kind == "type" else "")
    pre_value: str | None = None
    pre_value_known = False
    pre_value_source = ""
    pre_value_truncated = False
    if action.kind == "type" and not secret:
        inp = _dom_input_for_target(target, dom)
        if inp is not None and inp.get("value") != "***":
            pre_value = str(inp.get("value") if inp.get("value") is not None else "")
            pre_value_known = True
            pre_value_source = "dom"
            pre_value_truncated = len(pre_value) >= 50   # JS slice(0,50)
        elif target is not None and target.value:
            pre_value = target.value
            pre_value_known = True
            pre_value_source = "ax"
            pre_value_truncated = len(pre_value) >= 80   # Swift prefix(80)
    # prior selection (radio/tab group or checkbox state)
    pressed = [str(x) for x in snapshot.pressed]
    pre_selected = snapshot.selected_labels
    pre_selected_uid, pre_selected_id, pre_selected_text = "", None, ""
    target_checked: bool | None = None
    role = action.target_role or (target.role_norm if target else "")
    tgt_text = (target.text if target else action.target_text) or ""
    tgt_uid = (target.uid if target else action.target_uid) or ""
    if action.kind == "click" and role in SELECTABLE_ROLES:
        # checkbox state
        if role in ("checkbox", "check box"):
            inp = _dom_input_for_target(target, dom)
            if target is not None and target.checked:
                target_checked = True
            elif tgt_text and tgt_text.strip().lower() in [x.strip().lower() for x in pressed]:
                target_checked = True
            elif inp is not None:
                target_checked = bool(inp.get("checked"))
            elif snap_has_checkbox_state(snapshot, target):
                target_checked = False
        # prior selection in the same group
        cands: list[ElementRef] = []
        for lab in pressed:
            ll = lab.strip().lower()
            for e in snapshot.elements:
                if e.uid == tgt_uid:
                    continue
                if e.text.strip().lower() == ll and (e.role_norm == role or not e.role_norm):
                    cands.append(e)
        for e in snapshot.elements:
            if e.uid != tgt_uid and (e.selected or e.checked) and e.role_norm == role:
                cands.append(e)
        if cands:
            c = cands[0]
            pre_selected_uid, pre_selected_id, pre_selected_text = c.uid, c.id, c.text
    return PreActionSnapshot(
        pid=pid if pid is not None else snapshot.pid,
        ts=float(ts if ts is not None else time.time()), rev=snapshot.rev,
        capture_id=snapshot.capture_id, url=snapshot.url, title=snapshot.title,
        state_hash=snapshot.state_hash,
        elements_hash=stable_hash([e.state_tuple() for e in snapshot.elements], n=16),
        dom_hash=dom_state_hash(dom) if dom else "",
        target=target, window=snapshot.window, scroll=snapshot.scroll,
        focused_uid=(focused.uid if focused else ""),
        pre_value=pre_value, pre_value_known=pre_value_known,
        pre_value_source=pre_value_source, pre_value_truncated=pre_value_truncated,
        pre_selected=list(pre_selected[:8]), pre_selected_uid=pre_selected_uid,
        pre_selected_id=pre_selected_id, pre_selected_text=pre_selected_text,
        target_checked=target_checked, is_secret_field=secret, snapshot=snapshot)


def snap_has_checkbox_state(snapshot: StateSnapshot, target: ElementRef | None) -> bool:
    """True when the snapshot gives an explicit unchecked signal for a checkbox element."""
    if target is None:
        return False
    for it in snapshot.dom.get("inputs") or []:
        if str(it.get("type") or "").lower() == "checkbox" and \
                str(it.get("id") or "").strip().lower() in (target.text.strip().lower(), str(target.id)):
            return True
    return bool(target.enabled) and "checked" in (target.desc or "").lower()


@dataclass(frozen=True)
class PartialLanding:
    """Typing readback outcome (borrowed from Mars PartialLanding.swift)."""
    outcome: str            # complete | unchanged | send_suffix | corrupted
    suffix: str = ""
    inserted: str = ""

    @property
    def ok(self) -> bool:
        return self.outcome in ("complete", "send_suffix")

    def to_dict(self) -> dict[str, Any]:
        return {"outcome": self.outcome, "suffix": self.suffix[:80],
                "inserted": self.inserted[:80]}


def evaluate_partial_landing(before: str, after: str, wanted: str) -> PartialLanding:
    """Classify what landed in a field after typing ``wanted`` (never resend text that landed).

    Handles both replacement writes (axd ``setvalue``: ``before="Bob", after="Ad", wanted="Ada"``
    -> ``send_suffix "a"``) and insertion/paste at a cursor (Mars PartialLanding semantics:
    ``before="Hello ", after="Hello Ad"`` -> ``send_suffix "a"``; cursor-in-middle where all
    wanted lines appear in ``after`` -> ``complete``).  Anything else landed partially or
    corrupted and must not be resent blindly.
    """
    before = "" if before is None else str(before)
    after = "" if after is None else str(after)
    wanted = "" if wanted is None else str(wanted)
    if wanted == "":
        return PartialLanding("complete")
    if after == before:
        return PartialLanding("unchanged")

    def _norm(s: str) -> str:
        return s.replace("\r\n", "\n").replace("\r", "\n")

    nw, na, nb = _norm(wanted), _norm(after), _norm(before)
    if after == wanted or na == nw:
        return PartialLanding("complete", inserted=after)
    # Replacement-mode partial write: only a prefix of the wanted text landed in the field.
    if na and nw.startswith(na) and not (nb and na.startswith(nb)):
        suffix = nw[len(na):]
        return PartialLanding("complete" if not suffix else "send_suffix", suffix=suffix,
                              inserted=after)
    # Insertion/paste into existing content.
    inserted = ""
    if before and after.startswith(before):
        inserted = after[len(before):]
    elif before == "":
        inserted = after
    else:
        # Cursor in the middle: every non-empty line of the wanted text appears in `after`.
        lines = [ln for ln in wanted.splitlines() if ln.strip()]
        if lines and all(ln in after for ln in lines):
            return PartialLanding("complete", inserted=after)
        return PartialLanding("corrupted", inserted=after)
    ni = _norm(inserted)
    if inserted == wanted or ni == nw:
        return PartialLanding("complete", inserted=inserted)
    if ni and nw.startswith(ni):
        suffix = nw[len(ni):]
        return PartialLanding("complete" if not suffix else "send_suffix", suffix=suffix,
                              inserted=inserted)
    lines = [ln for ln in nw.split("\n") if ln.strip()]
    if lines and all(ln in ni for ln in lines):
        return PartialLanding("complete", inserted=inserted)
    return PartialLanding("corrupted", inserted=inserted)


@dataclass
class PostActionSnapshot:
    ts: float = 0.0
    rev: int | None = None
    capture_id: str | None = None
    url: str = ""
    title: str = ""
    state_hash: str = ""
    elements_hash: str = ""
    dom_hash: str = ""
    window: WindowInfo | None = None
    scroll: Any = None
    changed: bool = False
    delta: dict[str, Any] = field(default_factory=dict)
    landing: PartialLanding | None = None
    snapshot: StateSnapshot | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": round(float(self.ts), 3), "rev": self.rev, "capture_id": self.capture_id,
            "url": self.url[:300], "title": self.title[:160], "state_hash": self.state_hash,
            "elements_hash": self.elements_hash, "dom_hash": self.dom_hash,
            "window": self.window.to_dict() if self.window else None,
            "scroll": (self.scroll.to_dict() if hasattr(self.scroll, "to_dict") else self.scroll),
            "changed": bool(self.changed), "delta": self.delta,
            "landing": self.landing.to_dict() if self.landing else None,
        }


def build_post_snapshot(action: ActionSpec, pre: PreActionSnapshot, post: StateSnapshot, *,
                        ts: float | None = None) -> PostActionSnapshot:
    """Build the post-action snapshot, state delta and (for type) partial-landing verdict."""
    delta = diff_snapshots(pre.snapshot, post)
    landing: PartialLanding | None = None
    if action.kind == "type" and pre.pre_value_known and not pre.is_secret_field:
        # read back the field's value after the action (DOM input first, then AX value)
        after_val: str | None = None
        inp = _dom_input_for_target(pre.target, post.dom or {})
        if inp is not None and inp.get("value") != "***":
            after_val = str(inp.get("value") if inp.get("value") is not None else "")
        elif pre.target is not None:
            e2 = post.by_uid.get(pre.target.uid) or post.element(pre.target.id)
            if e2 is not None and e2.value:
                after_val = e2.value
        if after_val is not None and pre.pre_value is not None:
            landing = evaluate_partial_landing(pre.pre_value, after_val, action.text)
    return PostActionSnapshot(
        ts=float(ts if ts is not None else post.ts or time.time()), rev=post.rev,
        capture_id=post.capture_id, url=post.url, title=post.title,
        state_hash=post.state_hash,
        elements_hash=stable_hash([e.state_tuple() for e in post.elements], n=16),
        dom_hash=dom_state_hash(post.dom) if post.dom else "",
        window=post.window, scroll=post.scroll, changed=bool(delta.changed),
        delta=delta.to_dict(), landing=landing, snapshot=post)


@dataclass
class Reversibility:
    cls: str = "irreversible"      # reversible | compensating | irreversible | not_needed
    strategy: str = "none"         # restore_value | restore_selection | inverse_scroll | none
    params: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    safe: bool = False
    hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"cls": self.cls, "strategy": self.strategy, "params": redact_mapping(self.params),
                "reason": self.reason, "safe": self.safe, "hint": self.hint}


def classify_reversibility(action: ActionSpec, pre: PreActionSnapshot,
                           post: PostActionSnapshot | None = None) -> Reversibility:
    """Classify whether an executed action can be safely undone, and with which strategy.

    Only three undo strategies are ever automatic:
    - ``restore_value``: type over a field whose exact previous value was captured (DOM/AX),
      not truncated, not a secret field, and the page did not navigate.
    - ``restore_selection``: click on a radio/tab whose previously selected sibling is known, or
      a checkbox whose previous checked state is known (clicking it again reverts the toggle).
    - ``inverse_scroll``: scroll -> opposite dy (clamped by the page edges on execution).
    Anything else is ``compensating`` (manual/assisted undo) or ``irreversible`` (submits,
    orders, deletes, sends, navigations, menu picks, enter).
    """
    kind = action.kind
    if kind in ("wait", "done"):
        return Reversibility("not_needed", "none", {}, "no_side_effect")
    url_changed = bool(post is not None and post.url and pre.url and post.url != pre.url)
    if url_changed and kind in ("click", "type", "key", "menu"):
        return Reversibility("irreversible", "none", {}, "url_changed",
                             hint="Page navigated; undoing would need browser Back and may not "
                                  "restore form state.")
    target = pre.target
    role = (action.target_role or (target.role_norm if target else "")).lower()
    text = (target.text if target else action.target_text) or ""
    if kind == "scroll":
        dy = float(action.dy if action.dy is not None else 0.0)
        if dy == 0:
            return Reversibility("not_needed", "none", {}, "zero_scroll")
        return Reversibility("reversible", "inverse_scroll",
                             {"dy": -dy, "x": action.x, "y": action.y},
                             "scroll_inverse", safe=True)
    if kind == "type":
        if pre.is_secret_field:
            return Reversibility("irreversible", "none", {}, "secret_field_redacted",
                                 hint="Password/secret fields are never snapshotted; restore "
                                      "manually if needed.")
        if target is not None and not target.is_field:
            return Reversibility("irreversible", "none", {}, "target_not_a_field")
        if pre.pre_value_known and pre.pre_value is not None and not pre.pre_value_truncated:
            if action.text == pre.pre_value:
                return Reversibility("not_needed", "none", {}, "value_unchanged")
            return Reversibility("reversible", "restore_value",
                                 {"eid": (target.id if target else action.eid),
                                  "uid": (target.uid if target else action.target_uid),
                                  "prev": pre.pre_value},
                                 "previous_value_snapshot", safe=True)
        if pre.pre_value_known and pre.pre_value_truncated:
            return Reversibility("compensating", "none", {}, "previous_value_truncated",
                                 hint="Previous field value exceeded the snapshot cap (50/80 "
                                      "chars); restore manually.")
        return Reversibility("compensating", "none", {}, "previous_value_unknown",
                             hint="Previous field value was not visible; use manual undo "
                                  "(cmd+z / cmd+a) if the field must be restored.")
    if kind == "click":
        if role in LABEL_ROLES and IRREVERSIBLE_LABEL_RE.search(text):
            return Reversibility("irreversible", "none", {}, "irreversible_label",
                                 hint=f"'{text[:40]}' looks irreversible (submit/order/delete/send).")
        if role == "link":
            return Reversibility("irreversible", "none", {}, "navigation_link")
        if role in ("menuitem", "menubutton", "popupbutton"):
            return Reversibility("irreversible", "none", {}, "menu_choice")
        if role in ("checkbox", "check box"):
            if pre.target_checked is None:
                return Reversibility("compensating", "none", {}, "checkbox_prev_state_unknown")
            post_checked = _post_target_checked(post, action.target_uid or (target.uid if target else ""),
                                                text)
            if post is not None and post_checked is not None and post_checked == pre.target_checked:
                return Reversibility("not_needed", "none", {}, "toggle_unchanged")
            return Reversibility("reversible", "restore_selection",
                                 {"eid": (target.id if target else action.eid),
                                  "uid": (target.uid if target else action.target_uid),
                                  "text": text, "mode": "toggle"},
                                 "checkbox_toggle_revert", safe=True)
        if role in ("radio", "radiobutton", "tab") or role in SELECTABLE_ROLES:
            if pre.pre_selected_uid and pre.pre_selected_uid != (target.uid if target else ""):
                return Reversibility("reversible", "restore_selection",
                                     {"eid": pre.pre_selected_id, "uid": pre.pre_selected_uid,
                                      "text": pre.pre_selected_text, "mode": "radio"},
                                     "previous_selection_snapshot", safe=True)
            if text and text.strip().lower() in [x.strip().lower() for x in pre.pre_selected]:
                return Reversibility("not_needed", "none", {}, "already_selected")
            return Reversibility("compensating", "none", {}, "no_previous_selection_known",
                                 hint="Which sibling was selected before is unknown; re-select "
                                      "manually if needed.")
        return Reversibility("irreversible", "none", {}, "button_side_effect")
    if kind == "key":
        if action.key == "escape":
            return Reversibility("compensating", "none", {}, "escape_may_close_dialog")
        if action.key in ("enter", "return"):
            return Reversibility("irreversible", "none", {}, "enter_submits")
        if action.key in ("tab", "cmd+a", "cmd+c", "cmd+v"):
            return Reversibility("compensating", "none", {}, f"key_{action.key.replace('+', '_')}")
        return Reversibility("irreversible", "none", {}, "key_effect")
    if kind == "menu":
        return Reversibility("irreversible", "none", {}, "menu_action")
    return Reversibility("irreversible", "none", {}, "unknown_action")


# ---------------------------------------------------------------------------------------------
# Transaction ledger (hash-chained JSONL), duplicate guard, transaction manager, rollback
# ---------------------------------------------------------------------------------------------

class DuplicateGuard:
    """Blocks an immediate repeat of the last click/key when the UI state did not change.

    Mirrors the fast-agent guard (``last_click_guard`` + ``duplicate_blocks < 2``) but keyed on a
    stable state hash instead of a salted ``hash(str(ui_sig))``; also blocks a click whose target
    the DOM already reports as selected (``dom_already_selected``).
    """

    def __init__(self, *, max_blocks: int = 2, window_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        self.max_blocks = int(max_blocks)
        self.window_s = float(window_s)
        self._clock = clock
        self._lock = threading.RLock()
        self._last: dict[str, Any] | None = None
        self._blocks = 0

    @property
    def blocks(self) -> int:
        with self._lock:
            return self._blocks

    def reset(self) -> None:
        with self._lock:
            self._last = None
            self._blocks = 0

    def check(self, action: ActionSpec, pre_state_hash: str, *, dom_selected: bool = False,
              now: float | None = None) -> dict[str, Any]:
        t = self._clock() if now is None else float(now)
        with self._lock:
            if action.kind not in ("click", "key"):
                return {"duplicate": False, "dom_already_selected": False, "blocks": self._blocks}
            if self._blocks >= self.max_blocks:
                return {"duplicate": False, "dom_already_selected": False, "blocks": self._blocks,
                        "blocks_exhausted": True}
            if action.kind == "click" and dom_selected:
                self._blocks += 1
                return {"duplicate": True, "dom_already_selected": True,
                        "blocks": self._blocks, "reason": "target_already_selected"}
            last = self._last
            if last is not None and (t - float(last.get("ts", 0.0))) <= self.window_s:
                same_target = (last.get("kind") == action.kind
                               and last.get("dup_key") == action.duplicate_key())
                if same_target and last.get("state_hash") == pre_state_hash:
                    self._blocks += 1
                    return {"duplicate": True, "dom_already_selected": False,
                            "blocks": self._blocks, "reason": "same_action_same_state"}
        return {"duplicate": False, "dom_already_selected": False, "blocks": self._blocks}

    def note_committed(self, action: ActionSpec, post_state_hash: str, *,
                       now: float | None = None) -> None:
        t = self._clock() if now is None else float(now)
        with self._lock:
            if action.kind in ("click", "key"):
                self._last = {"kind": action.kind, "dup_key": action.duplicate_key(),
                              "state_hash": post_state_hash, "ts": t,
                              "text": action.target_text, "role": action.target_role}
            self._blocks = 0


@dataclass
class ActionTxn:
    txn_id: str = ""
    seq: int = 0
    ts: float = 0.0
    pid: int | None = None
    action: ActionSpec = field(default_factory=ActionSpec)
    pre: PreActionSnapshot = field(default_factory=PreActionSnapshot)
    post: PostActionSnapshot | None = None
    exec: dict[str, Any] = field(default_factory=dict)
    decisions: dict[str, Any] = field(default_factory=dict)
    outcome: str = "prepared"
    reversibility: Reversibility = field(default_factory=Reversibility)
    rollback: dict[str, Any] | None = None
    idempotency_key: str = ""
    block_code: str = ""
    hints: list[str] = field(default_factory=list)
    prev_hash: str = ""
    entry_hash: str = ""
    ledger_error: str = ""

    def payload(self) -> dict[str, Any]:
        redact = bool(self.pre.is_secret_field)
        return {
            "txn_id": self.txn_id, "pid": self.pid, "ts": round(float(self.ts), 3),
            "action": self.action.to_dict(redact=redact),
            "pre": self.pre.to_dict(),
            "post": self.post.to_dict() if self.post else None,
            "exec": redact_mapping(self.exec),
            "decisions": redact_mapping(self.decisions),
            "outcome": self.outcome, "reversibility": self.reversibility.to_dict(),
            "rollback": redact_mapping(self.rollback) if self.rollback else None,
            "idempotency_key": self.idempotency_key, "block_code": self.block_code,
            "hints": [h[:240] for h in self.hints[:6]],
        }

    def to_dict(self) -> dict[str, Any]:
        return self.payload()


def _compute_entry_hash(entry: Mapping[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "entry_hash"}
    return hashlib.sha256(
        (str(body.get("prev_hash", "")) + "\n" + _canonical_json(body)).encode("utf-8")
    ).hexdigest()


def verify_chain(entries: Sequence[Mapping[str, Any]], *,
                 genesis: str = GENESIS_HASH) -> tuple[bool, list[str]]:
    """Verify a transaction-ledger hash chain.  Returns ``(ok, problems)``."""
    problems: list[str] = []
    prev = genesis
    last_seq: int | None = None
    for i, e in enumerate(entries):
        if not isinstance(e, Mapping):
            problems.append(f"entry {i}: not an object")
            continue
        if e.get("prev_hash") != prev:
            problems.append(f"seq {e.get('seq')}: prev_hash mismatch")
        if last_seq is not None and _as_int(e.get("seq"), -1) != last_seq + 1:
            problems.append(f"seq {e.get('seq')}: non-contiguous seq after {last_seq}")
        last_seq = _as_int(e.get("seq"), -1)
        want = _compute_entry_hash(e)
        if e.get("entry_hash") != want:
            problems.append(f"seq {e.get('seq')}: entry_hash mismatch")
        prev = str(e.get("entry_hash") or "")
        if len(problems) >= 8:
            break
    return (not problems), problems


def read_ledger(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read a JSONL transaction ledger; invalid JSON lines are skipped and reported in ``_bad``."""
    out: list[dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if isinstance(d, dict):
                    out.append(d)
    except FileNotFoundError:
        return []
    return out


class TransactionLedger:
    """Append-only, SHA-256 hash-chained JSONL ledger of action transactions and rollbacks."""

    def __init__(self, path: str | os.PathLike[str] | None = None, *, fsync: bool = False,
                 strict: bool = True):
        self.path = None
        if path is not None:
            from pathlib import Path
            self.path = Path(path)
        self._fsync = bool(fsync)
        self._lock = threading.RLock()
        self._entries: list[dict[str, Any]] = []
        self._seq = 0
        self._last_hash = GENESIS_HASH
        self.load_error = ""
        if self.path is not None and self.path.exists() and self.path.stat().st_size > 0:
            existing = read_ledger(self.path)
            ok, problems = verify_chain(existing)
            if ok and existing:
                self._entries = existing
                self._seq = _as_int(existing[-1].get("seq"), len(existing))
                self._last_hash = str(existing[-1].get("entry_hash") or GENESIS_HASH)
            else:
                self.load_error = "; ".join(problems[:3]) or "empty/corrupt ledger"
                if strict:
                    raise ValueError(f"existing ledger chain invalid: {self.load_error}")

    @property
    def tail_hash(self) -> str:
        with self._lock:
            return self._last_hash

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._entries)

    def append(self, kind: str, payload: Mapping[str, Any], *, ts: float | None = None) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            entry: dict[str, Any] = {"seq": self._seq,
                                     "ts": round(float(ts if ts is not None else time.time()), 3),
                                     "kind": str(kind), "prev_hash": self._last_hash,
                                     "payload": dict(payload)}
            entry["entry_hash"] = _compute_entry_hash(entry)
            self._last_hash = entry["entry_hash"]
            self._entries.append(entry)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(_canonical_json(entry) + "\n")
                    f.flush()
                    if self._fsync:
                        try:
                            os.fsync(f.fileno())
                        except OSError:
                            pass
            return entry

    def append_txn(self, txn: ActionTxn, *, ts: float | None = None) -> dict[str, Any]:
        entry = self.append("txn", txn.payload(), ts=ts)
        txn.seq, txn.prev_hash, txn.entry_hash = entry["seq"], entry["prev_hash"], entry["entry_hash"]
        return entry

    def append_rollback(self, txn: ActionTxn, payload: Mapping[str, Any], *,
                        ts: float | None = None) -> dict[str, Any]:
        body = {"txn_id": txn.txn_id, "pid": txn.pid, **dict(payload)}
        entry = self.append("rollback", body, ts=ts)
        return entry

    def verify(self) -> tuple[bool, list[str]]:
        with self._lock:
            return verify_chain(self._entries)


@dataclass
class PreparedTxn:
    txn: ActionTxn | None = None
    decision: str = "allow"        # allow | retry | reject | block
    code: str = "ok"
    hints: list[str] = field(default_factory=list)
    target: ElementRef | None = None
    stale: StaleError | None = None
    active: bool = True
    duplicate: bool = False
    dom_already_selected: bool = False
    scroll_target: ScrollTargetCheck | None = None

    @property
    def ok(self) -> bool:
        return self.decision == "allow"

    def to_dict(self) -> dict[str, Any]:
        return {"decision": self.decision, "code": self.code, "ok": self.ok,
                "hints": list(self.hints), "active": self.active, "duplicate": self.duplicate,
                "dom_already_selected": self.dom_already_selected,
                "target": self.target.to_dict() if self.target else None,
                "stale": self.stale.to_dict() if self.stale else None,
                "scroll_target": self.scroll_target.to_dict() if self.scroll_target else None,
                "txn_id": (self.txn.txn_id if self.txn else ""),
                "outcome": (self.txn.outcome if self.txn else "")}


@dataclass
class ActionOutcome:
    txn_id: str = ""
    outcome: str = "skipped"       # committed|partial|noop|failed|blocked|disabled|...
    decision: str = "allow"
    code: str = "ok"
    exec_ok: bool | None = None
    changed: bool = False
    delta: dict[str, Any] = field(default_factory=dict)
    hints: list[str] = field(default_factory=list)
    duplicate: bool = False
    duplicate_blocked: bool = False
    dom_already_selected: bool = False
    no_visible_change: bool = False
    scroll: ScrollOutcome | None = None
    landing: PartialLanding | None = None
    reversibility: Reversibility | None = None
    stale: StaleError | None = None
    settle: SettleResult | None = None
    post_observed: bool = True
    ledger_seq: int | None = None
    entry_hash: str = ""
    ledger_error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"txn_id": self.txn_id, "outcome": self.outcome, "decision": self.decision,
                "code": self.code, "exec_ok": self.exec_ok, "changed": self.changed,
                "delta": self.delta, "hints": list(self.hints), "duplicate": self.duplicate,
                "duplicate_blocked": self.duplicate_blocked,
                "dom_already_selected": self.dom_already_selected,
                "no_visible_change": self.no_visible_change,
                "scroll": self.scroll.to_dict() if self.scroll else None,
                "landing": self.landing.to_dict() if self.landing else None,
                "reversibility": self.reversibility.to_dict() if self.reversibility else None,
                "stale": self.stale.to_dict() if self.stale else None,
                "settle": self.settle.to_dict() if self.settle else None,
                "post_observed": self.post_observed,
                "ledger_seq": self.ledger_seq, "entry_hash": self.entry_hash,
                "ledger_error": self.ledger_error}


@dataclass
class RollbackResult:
    txn_id: str = ""
    status: str = "rollback_refused"   # rolled_back|rollback_failed|rollback_refused|
                                       # rollback_unsafe|already_rolled_back|not_found|not_needed
    code: str = ""
    called: bool = False
    operation: dict[str, Any] | None = None
    response: dict[str, Any] | None = None
    detail: str = ""
    hints: list[str] = field(default_factory=list)
    ledger_seq: int | None = None
    entry_hash: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("rolled_back", "not_needed")

    def to_dict(self) -> dict[str, Any]:
        return {"txn_id": self.txn_id, "status": self.status, "ok": self.ok, "code": self.code,
                "called": self.called,
                "operation": redact_mapping(self.operation) if self.operation else None,
                "response": redact_mapping(self.response) if self.response else None,
                "detail": self.detail, "hints": list(self.hints),
                "ledger_seq": self.ledger_seq, "entry_hash": self.entry_hash}


def _duplicate_what(action: ActionSpec, target: ElementRef | None) -> str:
    if action.kind == "click" and (target is not None or action.target_text):
        tx = target.text if target is not None else action.target_text
        return f"click on '{tx}'"
    if action.kind == "key":
        return f"key {action.key}"
    return f"{action.kind}"


class TransactionManager:
    """Validates actions against state, records transactions, and performs safe rollbacks."""

    def __init__(self, ledger: TransactionLedger | None = None, *,
                 duplicate_guard: DuplicateGuard | None = None,
                 duplicate_max_blocks: int = 2, duplicate_window_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        self.ledger = ledger if ledger is not None else TransactionLedger(None)
        self._clock = clock
        self.guard = duplicate_guard or DuplicateGuard(max_blocks=duplicate_max_blocks,
                                                       window_s=duplicate_window_s, clock=clock)
        self._lock = threading.RLock()
        self._txns: dict[str, ActionTxn] = {}
        self._order: list[str] = []

    # -- helpers -------------------------------------------------------------------------
    def _next_txn_id(self, pid: int | None, action: ActionSpec, state_hash: str,
                     rev: int | None) -> str:
        h = stable_hash([pid, action.signature_key(), state_hash, rev], n=8)
        with self._lock:
            n = len(self._order) + 1
        return f"t{n}-{h}"

    def _append_txn(self, txn: ActionTxn) -> str:
        try:
            entry = self.ledger.append_txn(txn)
            return ""
        except Exception as e:  # noqa: BLE001 - ledger trouble must not crash the action loop
            txn.ledger_error = f"{type(e).__name__}: {e}"[:160]
            return txn.ledger_error

    def _store(self, txn: ActionTxn) -> None:
        with self._lock:
            self._txns[txn.txn_id] = txn
            self._order.append(txn.txn_id)

    def get(self, txn_id: str) -> ActionTxn | None:
        with self._lock:
            return self._txns.get(txn_id)

    def txns(self) -> list[ActionTxn]:
        with self._lock:
            return [self._txns[i] for i in self._order if i in self._txns]

    def last_txn(self, pid: int | None = None) -> ActionTxn | None:
        with self._lock:
            for i in reversed(self._order):
                t = self._txns.get(i)
                if t is not None and (pid is None or t.pid == pid):
                    return t
            return None

    # -- prepare -------------------------------------------------------------------------
    def prepare(self, raw_action: Mapping[str, Any] | ActionSpec, snapshot: StateSnapshot, *,
                pid: int | None = None, current_rev: int | None = None,
                current_elements: Sequence[Any] | None = None,
                current_snapshot: StateSnapshot | None = None,
                windows: Sequence[WindowInfo] | None = None,
                front_pid: int | None = None,
                screen_wh: tuple[float, float] | None = None,
                scroll_point: tuple[float, float] | None = None,
                allow_background_scroll: bool = False,
                dom_selected: bool | None = None, check_rev: bool = True,
                now: float | None = None) -> PreparedTxn:
        """Validate an action against ``snapshot`` and build a transaction (not yet executed)."""
        wall = float(time.time() if now is None else now)
        raw = raw_action.to_dict() if isinstance(raw_action, ActionSpec) else dict(raw_action or {})
        eid_raw = raw.get("id") if raw.get("id") is not None else raw.get("element_id")
        target0 = None
        try:
            if eid_raw is not None:
                target0 = snapshot.element(int(eid_raw))
        except Exception:
            target0 = None
        action = ActionSpec.from_raw(raw, pid=pid if pid is not None else snapshot.pid, target=target0)
        if action.kind == "type" and action.eid is None:
            action.eid = None
        check = validate_action_binding(raw, snapshot, pid=pid, current_rev=current_rev,
                                        current_elements=current_elements,
                                        current_snapshot=current_snapshot, check_rev=check_rev)
        if not check.ok:
            pre = capture_pre_action(action, snapshot, pid=pid, ts=wall)
            txn = ActionTxn(txn_id=self._next_txn_id(pre.pid, action, snapshot.state_hash, snapshot.rev),
                            ts=wall, pid=pre.pid, action=action, pre=pre, outcome="blocked",
                            decisions={"check": check.to_dict()},
                            reversibility=classify_reversibility(action, pre, None),
                            block_code=check.code,
                            hints=[check.retry_hint] if check.retry_hint else [])
            self._store(txn)
            self._append_txn(txn)
            return PreparedTxn(txn=txn, decision=check.decision, code=check.code,
                               hints=list(txn.hints), target=check.target, stale=check.stale,
                               active=True)
        target = check.target
        target = target or (snapshot.element(action.eid) if action.eid is not None else None)
        if target is not None:
            action.target_text = target.text
            action.target_role = target.role_norm
            action.target_uid = target.uid

        # geometry checks for point-targeted actions (scroll, coordinate click)
        scroll_target: ScrollTargetCheck | None = None
        geo_decision = ""
        geo_code = ""
        geo_hint = ""
        win_list = list(windows) if windows is not None else None
        if win_list is not None and action.kind == "scroll":
            win_for_pt = snapshot.window
            pt = scroll_point
            if pt is None:
                pt = scroll_point_for(raw, win_for_pt, screen_wh=screen_wh)
            if win_list:
                scroll_target = validate_scroll_target(
                    pt[0], pt[1], target_pid=int(pid if pid is not None else (snapshot.pid or 0)),
                    front_pid=front_pid, windows=win_list,
                    allow_background=allow_background_scroll)
                if not scroll_target.ok:
                    geo_code = scroll_target.code
                    geo_hint = scroll_target.reason
                    geo_decision = "retry" if geo_code == "foreground_mismatch" else "block"
        elif win_list is not None and action.kind == "click" and action.eid is None \
                and action.x is not None and action.y is not None:
            scroll_target = validate_click_point(
                action.x, action.y,
                target_pid=int(pid if pid is not None else (snapshot.pid or 0)),
                front_pid=front_pid, windows=win_list,
                allow_background=allow_background_scroll)
            if not scroll_target.ok:
                geo_code = scroll_target.code
                geo_hint = scroll_target.reason
                geo_decision = "retry" if geo_code == "foreground_mismatch" else "block"
        if geo_decision:
            pre = capture_pre_action(action, snapshot, pid=pid, ts=wall)
            txn = ActionTxn(txn_id=self._next_txn_id(pre.pid, action, snapshot.state_hash, snapshot.rev),
                            ts=wall, pid=pre.pid, action=action, pre=pre, outcome="blocked",
                            decisions={"check": check.to_dict(),
                                       "scroll_target": scroll_target.to_dict() if scroll_target else None},
                            reversibility=classify_reversibility(action, pre, None),
                            block_code=geo_code, hints=[geo_hint] if geo_hint else [])
            self._store(txn)
            self._append_txn(txn)
            return PreparedTxn(txn=txn, decision=geo_decision, code=geo_code,
                               hints=list(txn.hints), target=target, active=True,
                               scroll_target=scroll_target)

        # duplicate guard
        if dom_selected is None:
            ttext = (target.text if target is not None else action.target_text).strip().lower()
            dom_selected = bool(action.kind == "click" and ttext
                                and ttext in [str(x).strip().lower() for x in snapshot.pressed])
        dup = self.guard.check(action, snapshot.state_hash, dom_selected=bool(dom_selected))
        if dup.get("duplicate"):
            pre = capture_pre_action(action, snapshot, pid=pid, ts=wall)
            what = _duplicate_what(action, target)
            hint = DUPLICATE_HINT_TEMPLATE.format(what=what)
            txn = ActionTxn(txn_id=self._next_txn_id(pre.pid, action, snapshot.state_hash, snapshot.rev),
                            ts=wall, pid=pre.pid, action=action, pre=pre, outcome="blocked",
                            decisions={"check": check.to_dict(), "duplicate": dup},
                            reversibility=classify_reversibility(action, pre, None),
                            block_code=DUPLICATE_BLOCKED_CODE, hints=[hint])
            self._store(txn)
            self._append_txn(txn)
            return PreparedTxn(txn=txn, decision="block", code=DUPLICATE_BLOCKED_CODE,
                               hints=[hint], target=target, active=True, duplicate=True,
                               dom_already_selected=bool(dup.get("dom_already_selected")))

        pre = capture_pre_action(action, snapshot, pid=pid, ts=wall)
        rev = classify_reversibility(action, pre, None)
        txn = ActionTxn(
            txn_id=self._next_txn_id(pre.pid, action, snapshot.state_hash, snapshot.rev),
            ts=wall, pid=pre.pid, action=action, pre=pre, outcome="prepared",
            decisions={"check": check.to_dict(),
                       "scroll_target": scroll_target.to_dict() if scroll_target else None,
                       "duplicate": dup,
                       "dom_selected": bool(dom_selected),
                       "geo_checked": bool(scroll_target is not None)},
            reversibility=rev,
            idempotency_key=stable_hash([action.signature_key(), snapshot.state_hash], n=16))
        self._store(txn)
        return PreparedTxn(txn=txn, decision="allow", code="ok", hints=[], target=target,
                           active=True, scroll_target=scroll_target)

    # -- after action --------------------------------------------------------------------
    def after_action(self, prepared: PreparedTxn | ActionTxn, exec_result: Any = None, *,
                     post_snapshot: StateSnapshot | None = None,
                     post_obs: Any = None, extra_hints: Sequence[str] | None = None,
                     hint_override: Sequence[str] | None = None,
                     post_kwargs: Mapping[str, Any] | None = None,
                     now: float | None = None) -> ActionOutcome:
        """Finalize a prepared transaction against the post-action state; ledger it."""
        txn = prepared.txn if isinstance(prepared, PreparedTxn) else prepared
        prep = prepared if isinstance(prepared, PreparedTxn) else None
        if txn is None:
            return ActionOutcome(outcome="skipped", code="no_txn", hints=list(extra_hints or []))
        if txn.outcome == "blocked":
            hints = list(txn.hints)
            if extra_hints:
                hints.extend(extra_hints)
            return ActionOutcome(txn_id=txn.txn_id, outcome="blocked",
                                 decision=(prep.decision if prep else "block"),
                                 code=txn.block_code, hints=hints,
                                 duplicate=bool(prep.duplicate if prep else False),
                                 duplicate_blocked=(txn.block_code == DUPLICATE_BLOCKED_CODE),
                                 dom_already_selected=bool(prep.dom_already_selected if prep else False),
                                 reversibility=txn.reversibility,
                                 ledger_seq=txn.seq or None, entry_hash=txn.entry_hash)
        action = txn.action
        wall = float(time.time() if now is None else now)

        ex: dict[str, Any] = {}
        if isinstance(exec_result, Mapping):
            ex = dict(exec_result)
        elif exec_result is not None:
            ex = {"detail": str(exec_result)}
        exec_ok = bool(ex.get("ok", ex.get("executed", True))) if exec_result is not None else True
        if "ok" not in ex and exec_result is not None:
            ex["ok"] = exec_ok
        txn.exec = ex

        if post_snapshot is None:
            if post_obs is not None:
                post_snapshot = StateSnapshot.from_observation(post_obs, pid=txn.pid,
                                                                 **(dict(post_kwargs or {})))
            else:
                post_snapshot = txn.pre.snapshot if txn.pre.snapshot is not None else StateSnapshot(
                    pid=txn.pid, rev=txn.pre.rev, url=txn.pre.url, title=txn.pre.title,
                    state_hash=txn.pre.state_hash)
        post = build_post_snapshot(action, txn.pre, post_snapshot, ts=wall)
        txn.post = post
        txn.reversibility = classify_reversibility(action, txn.pre, post)

        hints: list[str] = []
        if not exec_ok:
            txn.outcome = "failed"
            hints.append("Action execution failed.")
            # an execution failure leaves the duplicate guard untouched
        else:
            delta_changed = bool(post.changed)
            landing = post.landing
            outcome = "committed"
            no_visible_change = False
            if action.kind == "type" and landing is not None:
                if landing.outcome == "complete":
                    outcome = "committed"
                    delta_changed = True
                elif landing.outcome == "send_suffix":
                    outcome = "partial"
                    delta_changed = True
                    hints.append(f"Only part of the text landed; send the remaining suffix "
                                 f"{landing.suffix[:80]!r} without retyping.")
                elif landing.outcome == "unchanged":
                    outcome = "noop"
                    no_visible_change = True
                    hints.append("Typed text did not land in the field; re-observe before "
                                 "typing again.")
                else:  # corrupted
                    outcome = "committed"
                    delta_changed = True
                    hints.append("Typed text landed in an unexpected form (partial/corrupted); "
                                 "inspect the field before typing again.")
            elif delta_changed:
                outcome = "committed"
            else:
                outcome = "noop"
                no_visible_change = True
            txn.outcome = outcome
            if no_visible_change and not (action.kind == "type" and landing is not None):
                what = _duplicate_what(action, txn.pre.target)
                hints.append(f"No visible state change after {what}. Do not repeat it; choose "
                             "the next needed control or a different element.")
            if hint_override is not None:
                # a domain-specific layer (e.g. ScrollTracker) owns the hint text
                hints = [h for h in hints if "No visible state change" not in h]
                hints.extend(hint_override)
            self.guard.note_committed(action, post.state_hash, now=self._clock())
        if extra_hints:
            hints.extend(extra_hints)
        txn.hints = list(dict.fromkeys(hints))[:6]
        txn.decisions = {**txn.decisions,
                         "changed": bool(post.changed),
                         "delta_brief": {"url_changed": post.delta.get("url_changed"),
                                         "elements_changed": post.delta.get("elements_changed"),
                                         "texts_changed": post.delta.get("texts_changed"),
                                         "dom_changed": (post.delta.get("dom") or {}).get("changed"),
                                         "scroll_changed": post.delta.get("scroll_changed")}}
        err = self._append_txn(txn)
        return ActionOutcome(
            txn_id=txn.txn_id, outcome=txn.outcome, decision="allow", code="ok",
            exec_ok=exec_ok, changed=bool(post.changed) or (action.kind == "type" and
                                                             post.landing is not None and
                                                             post.landing.outcome in ("complete", "send_suffix")),
            delta=post.delta, hints=list(txn.hints), duplicate=False, duplicate_blocked=False,
            dom_already_selected=False, no_visible_change=(txn.outcome == "noop"),
            landing=post.landing, reversibility=txn.reversibility, ledger_seq=txn.seq or None,
            entry_hash=txn.entry_hash, ledger_error=err)

    # -- rollback ------------------------------------------------------------------------
    def rollback(self, txn_or_id: str | ActionTxn, executor: Any, current_snapshot: StateSnapshot | None,
                 *, force: bool = False, windows: Sequence[WindowInfo] | None = None,
                 front_pid: int | None = None, now: float | None = None) -> RollbackResult:
        """Undo a committed transaction when it is provably safe; otherwise refuse honestly."""
        txn = txn_or_id if isinstance(txn_or_id, ActionTxn) else self.get(str(txn_or_id))
        wall = float(time.time() if now is None else now)
        if txn is None:
            return RollbackResult(txn_id=str(txn_or_id), status="not_found", code="txn_not_found",
                                  detail="no transaction with this id")
        if txn.outcome == "rolled_back":
            return RollbackResult(txn_id=txn.txn_id, status="already_rolled_back",
                                  code="already_rolled_back", called=False,
                                  detail="transaction was already rolled back",
                                  ledger_seq=txn.seq or None, entry_hash=txn.entry_hash)
        rev = txn.reversibility
        if rev.cls == "not_needed":
            return RollbackResult(txn_id=txn.txn_id, status="not_needed", code=rev.reason,
                                  called=False, detail="nothing to undo")
        if not rev.safe or rev.strategy == "none":
            return RollbackResult(txn_id=txn.txn_id, status="rollback_unsafe", code=rev.reason,
                                  called=False, detail="action is not safely reversible",
                                  hints=[rev.hint] if rev.hint else [])
        if txn.post is None:
            return RollbackResult(txn_id=txn.txn_id, status="rollback_refused",
                                  code="no_post_snapshot", called=False,
                                  detail="transaction has no post-action state to compare against")
        if current_snapshot is None:
            if not force:
                return RollbackResult(txn_id=txn.txn_id, status="rollback_refused",
                                      code="current_state_missing", called=False,
                                      detail="current state is required to verify rollback safety")
            current_snapshot = txn.post.snapshot or StateSnapshot(pid=txn.pid,
                                                                  state_hash=txn.post.state_hash)
        if not force and current_snapshot.state_hash != txn.post.state_hash:
            return RollbackResult(txn_id=txn.txn_id, status="rollback_refused",
                                  code="conflict_state_changed", called=False,
                                  detail=("state changed after the action (newer edits or "
                                          "another actor); refusing to overwrite"),
                                  hints=["Re-observe; undo manually if still needed."])
        pid = txn.pid
        op: dict[str, Any] = {}
        resp: Any = None
        try:
            if rev.strategy == "restore_value":
                uid, eid = str(rev.params.get("uid") or ""), rev.params.get("eid")
                e = current_snapshot.by_uid.get(uid) or current_snapshot.element(eid)
                if e is None:
                    return RollbackResult(txn_id=txn.txn_id, status="rollback_refused",
                                          code="target_missing", called=False,
                                          detail="field to restore is not in the current state")
                if not e.is_field:
                    return RollbackResult(txn_id=txn.txn_id, status="rollback_refused",
                                          code="target_not_field", called=False,
                                          detail=f"element {e.id} is no longer a text field")
                prev = rev.params.get("prev")
                op = {"op": "setvalue", "pid": pid, "eid": e.id, "uid": e.uid,
                      "text": prev, "rev": current_snapshot.rev}
                resp = executor.setvalue(pid, prev, eid=e.id, rev=current_snapshot.rev)
            elif rev.strategy == "restore_selection":
                uid, eid = str(rev.params.get("uid") or ""), rev.params.get("eid")
                e = current_snapshot.by_uid.get(uid) or current_snapshot.element(eid)
                if e is None and rev.params.get("text"):
                    cands = current_snapshot.elements_by_text(str(rev.params["text"]))
                    e = cands[0] if cands else None
                if e is None:
                    return RollbackResult(txn_id=txn.txn_id, status="rollback_refused",
                                          code="target_missing", called=False,
                                          detail="element to re-select is not in the current state")
                op = {"op": "press", "pid": pid, "eid": e.id, "uid": e.uid,
                      "text": e.text, "rev": current_snapshot.rev}
                resp = executor.press(pid, e.id, rev=current_snapshot.rev)
            elif rev.strategy == "inverse_scroll":
                dy = float(rev.params.get("dy") or 0.0)
                x, y = rev.params.get("x"), rev.params.get("y")
                if x is None or y is None:
                    win = current_snapshot.window or txn.pre.window
                    if win is not None and win.usable:
                        x, y = win.cx, win.cy
                    else:
                        return RollbackResult(txn_id=txn.txn_id, status="rollback_refused",
                                              code="scroll_point_unknown", called=False,
                                              detail="no scroll point/window to invert")
                if windows is not None and windows:
                    chk = validate_scroll_target(float(x), float(y),
                                                 target_pid=int(pid or 0), front_pid=front_pid,
                                                 windows=windows)
                    if not chk.ok:
                        return RollbackResult(txn_id=txn.txn_id, status="rollback_refused",
                                              code=chk.code, called=False, detail=chk.reason)
                op = {"op": "scroll", "pid": pid, "x": float(x), "y": float(y), "dy": dy}
                resp = executor.scroll(pid, float(x), float(y), dy)
            else:
                return RollbackResult(txn_id=txn.txn_id, status="rollback_unsafe",
                                      code="unknown_strategy", called=False,
                                      detail=f"unknown strategy {rev.strategy!r}")
        except Exception as e:  # noqa: BLE001
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"[:160]}
        resp_d = dict(resp) if isinstance(resp, Mapping) else {"ok": True, "raw": resp}
        ok = bool(resp_d.get("ok", True))
        err = decode_daemon_error(resp_d) if not ok else None
        rb = {"status": "rolled_back" if ok else "rollback_failed", "op": op,
              "response": resp_d, "error": err.to_dict() if err else None, "ts": round(wall, 3)}
        txn.rollback = rb
        txn.outcome = "rolled_back" if ok else "rollback_failed"
        ent = None
        try:
            ent = self.ledger.append_rollback(txn, rb, ts=wall)
        except Exception as e:  # noqa: BLE001
            txn.ledger_error = f"{type(e).__name__}: {e}"[:160]
        if ok:
            return RollbackResult(txn_id=txn.txn_id, status="rolled_back", code="ok", called=True,
                                  operation=op, response=resp_d,
                                  detail="undo executed and acknowledged by executor",
                                  hints=[], ledger_seq=(ent["seq"] if ent else None),
                                  entry_hash=(ent["entry_hash"] if ent else txn.entry_hash))
        hints = [err.retry_hint] if err and err.retry_hint else []
        raw_err = str(resp_d.get("error") or "").strip()
        if err is not None and err.code != "daemon_error":
            code = err.code
        elif raw_err:
            code = raw_err[:60]
        else:
            code = "executor_not_ok"
        return RollbackResult(txn_id=txn.txn_id, status="rollback_failed",
                              code=code, called=True,
                              operation=op, response=resp_d,
                              detail=raw_err or "executor rejected undo",
                              hints=hints, ledger_seq=(ent["seq"] if ent else None),
                              entry_hash=(ent["entry_hash"] if ent else ""))

    def rollback_last(self, executor: Any, current_snapshot: StateSnapshot | None, *,
                      pid: int | None = None, force: bool = False,
                      windows: Sequence[WindowInfo] | None = None,
                      front_pid: int | None = None, now: float | None = None) -> RollbackResult:
        """Roll back the most recent committed, safely reversible transaction for ``pid``."""
        with self._lock:
            cands = [self._txns[i] for i in reversed(self._order) if i in self._txns]
        for t in cands:
            if pid is not None and t.pid != pid:
                continue
            if t.outcome in ("committed", "noop", "partial") and t.reversibility.safe:
                return self.rollback(t, executor, current_snapshot, force=force,
                                     windows=windows, front_pid=front_pid, now=now)
        return RollbackResult(status="not_found", code="no_reversible_txn",
                              detail="no committed reversible transaction to roll back")


# -- rollback executors (duck-typed) ---------------------------------------------------------

class RecordingExecutor:
    """Fake rollback executor for offline tests: records ops, optional scripted failure."""

    def __init__(self, *, fail_on: str | None = None, fail_times: int = 0):
        self.ops: list[dict[str, Any]] = []
        self._fail_on = fail_on
        self._fail_left = int(fail_times) if fail_on else 0

    def _rec(self, op: str, **kw: Any) -> dict[str, Any]:
        self.ops.append({"op": op, **kw})
        if self._fail_on == op and self._fail_left > 0:
            self._fail_left -= 1
            return {"ok": False, "error": "scripted_failure", "ms": 0.1}
        return {"ok": True, "ms": 0.1}

    def press(self, pid: int, eid: int, rev: int | None = None, **kw: Any) -> dict[str, Any]:
        return self._rec("press", pid=pid, eid=eid, rev=rev, **kw)

    def setvalue(self, pid: int, text: str, eid: int | None = None,
                 rev: int | None = None, **kw: Any) -> dict[str, Any]:
        return self._rec("setvalue", pid=pid, eid=eid, text=text, rev=rev, **kw)

    def scroll(self, pid: int, x: float, y: float, dy: float, **kw: Any) -> dict[str, Any]:
        return self._rec("scroll", pid=pid, x=x, y=y, dy=dy, **kw)


class AxdRollbackExecutor:
    """Rollback executor over a duck-typed ``skydive_axd`` client (no import of axd here)."""

    def __init__(self, client: Any):
        self.client = client

    def press(self, pid: int, eid: int, rev: int | None = None, **kw: Any) -> dict[str, Any]:
        return self.client.press(pid, eid, rev=rev)

    def setvalue(self, pid: int, text: str, eid: int | None = None,
                 rev: int | None = None, **kw: Any) -> dict[str, Any]:
        return self.client.setvalue(pid, text, eid=eid, rev=rev)

    def scroll(self, pid: int, x: float, y: float, dy: float, **kw: Any) -> dict[str, Any]:
        return self.client.scroll(pid, x, y, dy)


# ---------------------------------------------------------------------------------------------
# Recorded-ledger replay / offline metrics
# ---------------------------------------------------------------------------------------------

def default_ledger_paths(pipeline_dir: str | os.PathLike[str] | None = None) -> list[str]:
    """Existing fast-agent ``action_ledger.jsonl`` files (read-only inputs for replay)."""
    from pathlib import Path
    base = Path(pipeline_dir) if pipeline_dir is not None else Path(__file__).resolve().parent
    patterns = (
        "results/action_ledger.jsonl",
        "blind_final/runs/**/results/action_ledger.jsonl",
        "results/**/action_ledger.jsonl",
    )
    out: set[str] = set()
    for pat in patterns:
        for f in base.glob(pat):
            try:
                if f.is_file():
                    out.add(str(f.resolve()))
            except OSError:
                continue
    return sorted(out)


def split_ledger_runs(rows: Iterable[Mapping[str, Any]], *, gap_s: float = 30.0) -> list[list[dict[str, Any]]]:
    """Split ledger rows into runs (combined ledgers mix tasks; new run on task/step/time gap)."""
    runs: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    prev: Mapping[str, Any] | None = None
    for r in rows:
        if not isinstance(r, Mapping):
            continue
        new = False
        if prev is None:
            new = True
        elif r.get("task") != prev.get("task"):
            new = True
        elif _as_int(r.get("step"), 0) <= _as_int(prev.get("step"), 0):
            new = True
        elif _as_float(r.get("ts"), 0.0) - _as_float(prev.get("ts"), 0.0) > gap_s:
            new = True
        if new:
            if cur:
                runs.append(cur)
            cur = [dict(r)]
        else:
            cur.append(dict(r))
        prev = r
    if cur:
        runs.append(cur)
    return runs


def _rate(num: int, den: int) -> float:
    return round(float(num) / float(den), 4) if den else 0.0


def replay_ledger_metrics(paths: Sequence[str | os.PathLike[str]] | None = None, *,
                          max_paths: int | None = None,
                          include_combined: bool = False) -> dict[str, Any]:
    """Compute the measurable state-reliability facts from recorded ledger files.

    Works on rows written by the existing fast agent: ``{ts, task, step, action, target_text,
    exec, rev, pre_sig_hash, dom, step_ms}``.  No UI, no daemon, no network.  By default the
    combined ``results/action_ledger.jsonl`` is skipped when per-run ledgers exist (it mixes
    runs from different tasks, so its consecutive pairs are only approximate).
    """
    if paths is None:
        paths = default_ledger_paths()
        if not include_combined and len(paths) > 1:
            from pathlib import Path
            combined = str((Path(__file__).resolve().parent / "results"
                            / "action_ledger.jsonl").resolve())
            per = [p for p in paths if p != combined]
            if per:
                paths = per
    paths = list(paths)[:max_paths] if max_paths else list(paths)
    actions: dict[str, int] = {}
    revs: set[int] = set()
    trans_total = 0
    trans_rev_same: dict[str, int] = {}
    trans_rev_inc: dict[str, int] = {}
    trans_rev_dec: dict[str, int] = {}
    scroll = {"rows": 0, "runs_with_scroll": 0, "consecutive_pairs": 0, "same_dy_pairs": 0,
              "same_sig_pairs": 0, "same_dom_pairs": 0, "same_rev_pairs": 0, "longest_run": 0,
              "same_sig_by_task": {}}
    duplicates = {"same_target_consecutive": 0, "same_target_same_sig": 0, "by_task": {}}
    types = {"rows": 0, "with_dom": 0, "with_inputs_in_dom": 0, "with_nonempty_input_values": 0}
    rows_total = 0
    dom_nonempty = 0
    rev_missing = 0
    files = 0
    runs = 0
    rev_min: int | None = None
    rev_max: int | None = None
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8") as f:
                raw_rows = [json.loads(ln) for ln in f if ln.strip()]
        except (OSError, ValueError):
            continue
        files += 1
        for run in split_ledger_runs([r for r in raw_rows if isinstance(r, dict)]):
            runs += 1
            run_scrolls = 0
            cur_scroll_streak = 0
            for r in run:
                rows_total += 1
                act = (r.get("action") or {}) if isinstance(r.get("action"), dict) else {}
                kind = str(act.get("action") or "?")
                actions[kind] = actions.get(kind, 0) + 1
                if r.get("dom"):
                    dom_nonempty += 1
                if r.get("rev") is None:
                    rev_missing += 1
                else:
                    rv = _as_int(r.get("rev"))
                    revs.add(rv)
                    rev_min = rv if rev_min is None else min(rev_min, rv)
                    rev_max = rv if rev_max is None else max(rev_max, rv)
                if kind == "scroll":
                    scroll["rows"] += 1
                    run_scrolls += 1
                    cur_scroll_streak += 1
                    scroll["longest_run"] = max(scroll["longest_run"], cur_scroll_streak)
                else:
                    cur_scroll_streak = 0
                if kind == "type":
                    types["rows"] += 1
                    dom_s = str(r.get("dom") or "")
                    if dom_s:
                        types["with_dom"] += 1
                        parsed = parse_dom_summary(dom_s)
                        if parsed["inputs"]:
                            types["with_inputs_in_dom"] += 1
                            if any(str(v.get("value") or "") != "" for v in parsed["inputs"].values()):
                                types["with_nonempty_input_values"] += 1
            if run_scrolls:
                scroll["runs_with_scroll"] += 1
            for a, b in zip(run, run[1:]):
                aa = a.get("action") if isinstance(a.get("action"), dict) else {}
                ba = b.get("action") if isinstance(b.get("action"), dict) else {}
                ak, bk = str(aa.get("action") or "?"), str(ba.get("action") or "?")
                trans_total += 1
                ra, rb = a.get("rev"), b.get("rev")
                if ra is not None and rb is not None:
                    if _as_int(rb) > _as_int(ra):
                        trans_rev_inc[ak] = trans_rev_inc.get(ak, 0) + 1
                    elif _as_int(rb) < _as_int(ra):
                        trans_rev_dec[ak] = trans_rev_dec.get(ak, 0) + 1
                    else:
                        trans_rev_same[ak] = trans_rev_same.get(ak, 0) + 1
                if ak == "scroll" and bk == "scroll":
                    scroll["consecutive_pairs"] += 1
                    same_dy = aa.get("dy") == ba.get("dy") if not isinstance(ba.get("dy"), (int, float)) \
                        else _as_float(aa.get("dy")) == _as_float(ba.get("dy"))
                    same_sig = a.get("pre_sig_hash") == b.get("pre_sig_hash")
                    same_dom = a.get("dom") == b.get("dom")
                    same_rev = ra == rb
                    scroll["same_dy_pairs"] += int(bool(same_dy))
                    scroll["same_sig_pairs"] += int(bool(same_sig))
                    scroll["same_dom_pairs"] += int(bool(same_dom))
                    scroll["same_rev_pairs"] += int(bool(same_rev))
                    if same_sig:
                        t = str(a.get("task") or "?")
                        scroll["same_sig_by_task"][t] = scroll["same_sig_by_task"].get(t, 0) + 1
                if ak == "click" and bk == "click" and a.get("target_text") is not None \
                        and a.get("target_text") == b.get("target_text"):
                    duplicates["same_target_consecutive"] += 1
                    if a.get("pre_sig_hash") == b.get("pre_sig_hash"):
                        duplicates["same_target_same_sig"] += 1
                        t = str(a.get("task") or "?")
                        duplicates["by_task"][t] = duplicates["by_task"].get(t, 0) + 1
    scroll["same_sig_rate"] = _rate(scroll["same_sig_pairs"], scroll["consecutive_pairs"])
    scroll["same_sig_by_task"] = dict(sorted(scroll["same_sig_by_task"].items(),
                                             key=lambda kv: -kv[1])[:10])
    duplicates["by_task"] = dict(sorted(duplicates["by_task"].items(), key=lambda kv: -kv[1])[:10])
    types["prev_value_evidence_rate"] = _rate(types["with_nonempty_input_values"], types["rows"])
    return {
        "ok": True, "files": files, "runs": runs, "rows": rows_total,
        "actions": dict(sorted(actions.items(), key=lambda kv: -kv[1])),
        "dom_nonempty": dom_nonempty, "dom_nonempty_rate": _rate(dom_nonempty, rows_total),
        "rev_missing": rev_missing,
        "rev": {"unique": len(revs), "min": rev_min, "max": rev_max},
        "transitions": {"total": trans_total, "rev_same": trans_rev_same,
                        "rev_increased": trans_rev_inc, "rev_decreased": trans_rev_dec},
        "scroll": scroll, "duplicates": duplicates, "types": types,
    }


# ---------------------------------------------------------------------------------------------
# Proposed axd v0.2 request builders (for the future Swift daemon; safe to send only if supported)
# ---------------------------------------------------------------------------------------------

def axd_windows_request() -> dict[str, Any]:
    return {"cmd": "windows"}


def axd_drain_events_request(since: int = 0, max_events: int = 64) -> dict[str, Any]:
    return {"cmd": "drain_events", "since": int(since), "max": int(max_events)}


def axd_scroll_state_request(pid: int) -> dict[str, Any]:
    return {"cmd": "scroll_state", "pid": int(pid)}


def axd_getvalue_request(pid: int, eid: int, rev: int | None = None) -> dict[str, Any]:
    req: dict[str, Any] = {"cmd": "getvalue", "pid": int(pid), "id": int(eid)}
    if rev is not None:
        req["rev"] = int(rev)
    return req


# ---------------------------------------------------------------------------------------------
# Opt-in adapter (wraps the fast-agent loop; disabled by default; no side effects on import)
# ---------------------------------------------------------------------------------------------

class StateReliabilityAdapter:
    """Opt-in integration layer for the fast live agent (env ``SKYDIVE_STATE_V6=1``).

    Disabled by default: every method returns a passthrough and nothing is called or written.
    When enabled, providers/clients are injected (or built by ``from_client`` / ``from_env``);
    the adapter never spawns daemons, never edits services and only calls the callables it is
    given.  Typical wiring inside ``run_task``::

        adapter = StateReliabilityAdapter.from_client(axd.client(), dom_provider=..., ...)
        snap = adapter.observe(pid=safari_pid, obs=fob, elements=els, texts=texts)
        prep = adapter.before_action(act, pid=safari_pid, snapshot=snap)
        if not prep.ok: pending_hints += prep.hints; continue
        ... execute ...
        out = adapter.after_action(prep, exec_result, post_obs=next_fob, ...)
        pending_hints += out.hints
    """

    ENV_FLAG = "SKYDIVE_STATE_V6"

    def __init__(self, *, axd: Any = None,
                 dom_provider: Callable[[], Mapping[str, Any] | None] | None = None,
                 windows_provider: Callable[[], Any] | None = None,
                 front_provider: Callable[[], Any] | None = None,
                 enabled: bool | None = None, ledger_path: Any = "auto",
                 pid: int | None = None, clock: Callable[[], float] | None = None,
                 wall_clock: Callable[[], float] | None = None,
                 event_source: Any = None, event_tracker: EventTracker | None = None,
                 dom_hooks: DomRefreshHooks | None = None,
                 window_registry: WindowRegistry | None = None,
                 rev_tracker: RevTracker | None = None,
                 scroll_tracker: ScrollTracker | None = None,
                 txn_manager: TransactionManager | None = None,
                 settle_timeout_ms: int = 0, settle_quiet_ms: int = 60,
                 duplicate_max_blocks: int = 2, allow_background_scroll: bool = False,
                 dom_ttl_ms: float = 4000.0, dom_stale_ms: float = 15000.0):
        if enabled is None:
            enabled = os.environ.get(self.ENV_FLAG, "").strip().lower() in ("1", "true", "on", "yes")
        self.enabled = bool(enabled)
        self.axd = axd
        self.pid = int(pid) if pid is not None else None
        self._clock = clock or time.monotonic
        self._wall = wall_clock or time.time
        self._windows_provider = windows_provider
        self._front_provider = front_provider
        self._allow_background_scroll = bool(allow_background_scroll)
        self._settle_timeout_ms = int(settle_timeout_ms)
        self._settle_quiet_ms = int(settle_quiet_ms)
        self._dom_ttl_ms = float(dom_ttl_ms)
        self._dom_stale_ms = float(dom_stale_ms)
        self._lock = threading.RLock()
        self.ledger_error = ""
        if dom_hooks is not None:
            self._dom_hooks: DomRefreshHooks | None = dom_hooks
        elif dom_provider is not None:
            self._dom_hooks = DomRefreshHooks(dom_provider, ttl_ms=self._dom_ttl_ms,
                                              stale_ms=self._dom_stale_ms, clock=self._clock,
                                              wall_clock=self._wall)
        else:
            self._dom_hooks = None
        src = event_source if event_source is not None else (
            axd if (axd is not None and hasattr(axd, "wait_event") and hasattr(axd, "event_seq"))
            else None)
        self._event_tracker = event_tracker if event_tracker is not None else (
            EventTracker(src, clock=self._clock) if src is not None else None)
        self._window_registry = window_registry or WindowRegistry(clock=self._clock)
        self._rev_tracker = rev_tracker or RevTracker()
        self._scroll_tracker = scroll_tracker or ScrollTracker(clock=self._clock)
        if txn_manager is not None:
            self._txn_manager = txn_manager
        else:
            ledger: TransactionLedger | None = None
            if ledger_path == "auto":
                if self.enabled:
                    from pathlib import Path
                    path = Path(__file__).resolve().parent / "results" / "state_ledger_v6.jsonl"
                    try:
                        ledger = TransactionLedger(path)
                    except ValueError as e:
                        self.ledger_error = str(e)[:160]
                        ledger = TransactionLedger(None)
                else:
                    ledger = TransactionLedger(None)
            elif ledger_path is not None:
                try:
                    ledger = TransactionLedger(ledger_path)
                except ValueError as e:
                    self.ledger_error = str(e)[:160]
                    ledger = TransactionLedger(None)
            else:
                ledger = TransactionLedger(None)
            self._txn_manager = TransactionManager(ledger, duplicate_max_blocks=duplicate_max_blocks,
                                                   clock=self._clock)
        self._last_snapshot: dict[int, StateSnapshot] = {}
        self._last_prepared: dict[int, PreparedTxn] = {}
        self._last_outcome: dict[int, ActionOutcome] = {}
        self._last_scroll_outcome: dict[int, ScrollOutcome | None] = {}
        self.stats: dict[str, int] = {"observes": 0, "prepares": 0, "allows": 0, "blocks": 0,
                                     "after_actions": 0, "rollbacks": 0, "settles": 0}

    # -- constructors --------------------------------------------------------------------
    @classmethod
    def from_client(cls, axd_client: Any, **kw: Any) -> "StateReliabilityAdapter":
        kw.setdefault("axd", axd_client)
        kw.setdefault("enabled", True)
        if kw.get("front_provider") is None and axd_client is not None \
                and hasattr(axd_client, "front"):
            kw["front_provider"] = lambda: axd_client.front()
        return cls(**kw)

    @classmethod
    def from_env(cls, **kw: Any) -> "StateReliabilityAdapter":
        """Build providers from the existing pipeline modules (called only by explicit opt-in)."""
        axd_client = None
        windows_provider = None
        dom_provider = None
        front_provider = None
        try:
            from skydive_pipeline import axd as _axd  # local import; no call until used
            axd_client = _axd.client()
            front_provider = lambda: axd_client.front()
        except Exception:
            axd_client = None
        try:
            from skydive_pipeline import native as _native
            windows_provider = _native.list_windows
        except Exception:
            windows_provider = None
        try:
            import real_mac_live_agent_fast as _fast
            dom_provider = _fast.safari_dom_state
        except Exception:
            dom_provider = None
        kw.setdefault("axd", axd_client)
        kw.setdefault("windows_provider", windows_provider)
        kw.setdefault("dom_provider", dom_provider)
        kw.setdefault("front_provider", front_provider)
        kw.setdefault("enabled", True)
        return cls(**kw)

    # -- helpers -------------------------------------------------------------------------
    def _resolve_front(self, front_pid: int | None) -> int | None:
        if front_pid is not None:
            return int(front_pid)
        try:
            if self._front_provider is not None:
                r = self._front_provider()
                if isinstance(r, Mapping):
                    v = r.get("pid")
                    if v is not None and int(v) > 0:
                        return int(v)
                elif isinstance(r, (int, float)) and int(r) > 0:
                    return int(r)
                elif isinstance(r, str) and r.strip().isdigit():
                    return int(r.strip())
        except Exception:
            pass
        try:
            if self.axd is not None and hasattr(self.axd, "front"):
                r = self.axd.front()
                if isinstance(r, Mapping) and r.get("pid") is not None:
                    return int(r.get("pid"))
        except Exception:
            pass
        return None

    def _fresh_dom(self) -> Any:
        if self._dom_hooks is None:
            return None
        snap = self._dom_hooks.get()
        if snap is not None and snap.ok and snap.age_ms(self._clock()) <= self._dom_ttl_ms:
            return dict(snap.data)
        return None

    def _pid(self, pid: int | None) -> int:
        if pid is not None:
            return int(pid)
        if self.pid is not None:
            return int(self.pid)
        with self._lock:
            if self._last_snapshot:
                return next(reversed(self._last_snapshot))
        return 0

    # -- hooks ---------------------------------------------------------------------------
    def on_ax_event(self, record: Any, _domains: Any = None, *,
                    now: float | None = None) -> bool:
        if not self.enabled or self._dom_hooks is None:
            return False
        return self._dom_hooks.on_ax_event(record, _domains, now=self._clock())

    def settle(self, *, pid: int | None = None, timeout_ms: int = 300, quiet_ms: int = 60,
               refresh_dom: bool = False) -> SettleResult:
        """Wait for the AX notification burst to go quiet; optionally refresh DOM and return it."""
        if not self.enabled or self._event_tracker is None:
            return SettleResult(changed=False, quiet=False, timed_out=True, waited_ms=0.0)
        sr = self._event_tracker.wait_settle(timeout_ms=int(timeout_ms), quiet_ms=int(quiet_ms))
        self.stats["settles"] += 1
        dirty = self._event_tracker.consume_dirty()
        if self._dom_hooks is not None and sr.changed:
            for ev in sr.events:
                self._dom_hooks.on_ax_event(ev, now=self._clock())
            if refresh_dom and (dirty & DOM_RELEVANT_DOMAINS):
                try:
                    self._dom_hooks.refresh_now()
                except Exception:
                    pass
        with self._lock:
            self._last_settle = sr
        return sr

    def drain_events(self, *, timeout_ms: int = 0) -> list[EventRecord]:
        if not self.enabled or self._event_tracker is None:
            return []
        return self._event_tracker.drain(timeout_ms=timeout_ms)

    # -- main loop hooks -----------------------------------------------------------------
    def observe(self, *, pid: int | None = None, obs: Any = None,
                elements: Sequence[Any] | None = None,
                texts: Sequence[Any] | None = None, dom: Any = None,
                windows: Any = None, front_pid: int | None = None,
                ax_main_id: int | None = None, ax_focused_id: int | None = None,
                update_windows: bool = True,
                scroll: Any = None) -> StateSnapshot:
        """Integrate one perception (fusion obs / fast obs / explicit parts) into the state model."""
        pid_eff = self._pid(pid)
        if not self.enabled:
            return StateSnapshot.from_observation(obs, pid=pid_eff or None, elements=elements,
                                                  texts=texts, dom=dom, source="disabled")
        self.stats["observes"] += 1
        win_raw = windows
        if win_raw is None and update_windows and self._windows_provider is not None:
            try:
                win_raw = self._windows_provider()
            except Exception:
                win_raw = None
        front_eff = self._resolve_front(front_pid)
        if win_raw is not None:
            self._window_registry.update(win_raw, front_pid=front_eff, ax_main_id=ax_main_id,
                                         ax_focused_id=ax_focused_id)
        if front_eff is None:
            front_eff = self._window_registry.front_pid()
        active = self._window_registry.active()
        dom_eff = dom if dom is not None else self._fresh_dom()
        # rev / snapshot tracking from an observation carrying ax_meta.rev
        if isinstance(obs, Mapping):
            meta = obs.get("ax_meta") if isinstance(obs.get("ax_meta"), Mapping) else {}
            rev_v = obs.get("rev") if obs.get("rev") is not None else meta.get("rev")
            if rev_v is not None and pid_eff:
                els = elements if elements is not None else obs.get("elements")
                synth = {"ok": True, "rev": rev_v, "elements": els or [],
                         "url": obs.get("url") or meta.get("url") or "",
                         "title": obs.get("title") or meta.get("title") or "",
                         "capture_id": (obs.get("capture_id") if obs.get("capture_id") is not None
                                        else meta.get("capture_id"))}
                try:
                    self._rev_tracker.update_from_dump(pid_eff, synth)
                except Exception:
                    pass
        snapshot = StateSnapshot.from_observation(obs, pid=pid_eff or None, elements=elements,
                                                  texts=texts, dom=dom_eff, window=active,
                                                  scroll=scroll, front_pid=front_eff,
                                                  source="adapter")
        if self._scroll_tracker is not None:
            so = self._scroll_tracker.observe(snapshot, key=str(pid_eff), now=self._clock())
            with self._lock:
                self._last_scroll_outcome[pid_eff] = so
        with self._lock:
            self._last_snapshot[pid_eff] = snapshot
        return snapshot

    def before_action(self, raw_action: Mapping[str, Any] | ActionSpec, *,
                      pid: int | None = None, snapshot: StateSnapshot | None = None,
                      obs: Any = None, elements: Sequence[Any] | None = None,
                      texts: Sequence[Any] | None = None, dom: Any = None,
                      windows: Any = None, front_pid: int | None = None,
                      ax_main_id: int | None = None, ax_focused_id: int | None = None,
                      current_rev: int | None = None,
                      scroll_point: tuple[float, float] | None = None,
                      allow_background_scroll: bool | None = None,
                      dom_selected: bool | None = None,
                      check_rev: bool = True) -> PreparedTxn:
        """Validate + prepare a transaction; call ``after_action`` once execution finishes."""
        if not self.enabled:
            return PreparedTxn(decision="allow", code="disabled", active=False)
        pid_eff = self._pid(pid)
        if snapshot is None:
            snapshot = self.observe(pid=pid_eff, obs=obs, elements=elements, texts=texts,
                                    dom=dom, windows=windows, front_pid=front_pid,
                                    ax_main_id=ax_main_id, ax_focused_id=ax_focused_id)
        elif windows is not None:
            front_eff = self._resolve_front(front_pid)
            self._window_registry.update(windows, front_pid=front_eff, ax_main_id=ax_main_id,
                                         ax_focused_id=ax_focused_id)
        cur_rev = current_rev
        if cur_rev is None:
            cur_rev = self._rev_tracker.current_rev()
        if cur_rev is None:
            cur_rev = snapshot.rev
        win_list = self._window_registry.windows() or None
        front_eff = self._window_registry.front_pid()
        if front_eff is None:
            front_eff = self._resolve_front(front_pid)
        allow_bg = self._allow_background_scroll if allow_background_scroll is None \
            else bool(allow_background_scroll)
        self.stats["prepares"] += 1
        prep = self._txn_manager.prepare(
            raw_action, snapshot, pid=pid_eff or None, current_rev=cur_rev,
            windows=win_list, front_pid=front_eff, scroll_point=scroll_point,
            allow_background_scroll=allow_bg, dom_selected=dom_selected, check_rev=check_rev)
        if prep.decision == "allow":
            self.stats["allows"] += 1
            if prep.txn is not None and prep.txn.action.kind == "scroll" \
                    and self._scroll_tracker is not None:
                a = prep.txn.action
                pt = scroll_point or scroll_point_for(a.raw, snapshot.window)
                self._scroll_tracker.note_action(
                    a.dy if a.dy is not None else -600.0, x=pt[0], y=pt[1],
                    now=self._clock(), key=str(pid_eff))
        else:
            self.stats["blocks"] += 1
        with self._lock:
            self._last_prepared[pid_eff] = prep
        return prep

    def after_action(self, prepared: PreparedTxn | ActionTxn, exec_result: Any = None, *,
                     post_obs: Any = None, post_snapshot: StateSnapshot | None = None,
                     pid: int | None = None, elements: Sequence[Any] | None = None,
                     texts: Sequence[Any] | None = None, dom: Any = None,
                     windows: Any = None, front_pid: int | None = None,
                     settle_ms: int | None = None, quiet_ms: int | None = None,
                     extra_hints: Sequence[str] | None = None) -> ActionOutcome:
        """Finalize an executed action: settle events, diff state, update guard/scroll, ledger."""
        if not self.enabled:
            return ActionOutcome(outcome="disabled", code="disabled", decision="allow")
        if isinstance(prepared, PreparedTxn) and not prepared.active:
            return ActionOutcome(outcome="skipped", code="passthrough", decision="allow")
        txn = prepared.txn if isinstance(prepared, PreparedTxn) else prepared
        if txn is None:
            return ActionOutcome(outcome="skipped", code="no_txn", decision="allow")
        pid_eff = self._pid(pid if pid is not None else txn.pid)
        self.stats["after_actions"] += 1
        if txn.outcome == "blocked":
            return self._txn_manager.after_action(prepared, exec_result,
                                                  extra_hints=extra_hints)
        ex_d: dict[str, Any] = dict(exec_result) if isinstance(exec_result, Mapping) else {}
        exec_ok = bool(ex_d.get("ok", ex_d.get("executed", True))) if exec_result is not None else True

        # 1) optional AX-event settle + DOM refresh driven by events
        sr: SettleResult | None = None
        s_ms = self._settle_timeout_ms if settle_ms is None else int(settle_ms)
        if s_ms > 0 and self._event_tracker is not None:
            sr = self._event_tracker.wait_settle(
                timeout_ms=s_ms, quiet_ms=(self._settle_quiet_ms if quiet_ms is None else int(quiet_ms)))
            self.stats["settles"] += 1
            dirty = self._event_tracker.consume_dirty()
            if self._dom_hooks is not None:
                for ev in sr.events:
                    self._dom_hooks.on_ax_event(ev, now=self._clock())
                if sr.changed and (dirty & DOM_RELEVANT_DOMAINS) and dom is None:
                    try:
                        self._dom_hooks.refresh_now()
                    except Exception:
                        pass
        if dom is None:
            dom = self._fresh_dom()

        # 2) build post snapshot
        if isinstance(post_obs, Mapping) and pid_eff:
            meta = post_obs.get("ax_meta") if isinstance(post_obs.get("ax_meta"), Mapping) else {}
            rev_v = post_obs.get("rev") if post_obs.get("rev") is not None else meta.get("rev")
            if rev_v is not None:
                try:
                    self._rev_tracker.update_from_dump(pid_eff, {
                        "ok": True, "rev": rev_v,
                        "elements": elements if elements is not None else post_obs.get("elements") or [],
                        "url": post_obs.get("url") or meta.get("url") or "",
                        "title": post_obs.get("title") or meta.get("title") or "",
                        "capture_id": (post_obs.get("capture_id")
                                       if post_obs.get("capture_id") is not None
                                       else meta.get("capture_id"))})
                except Exception:
                    pass
        post_given = (post_snapshot is not None or post_obs is not None or elements is not None
                      or texts is not None or dom is not None)
        front_eff = self._resolve_front(front_pid)
        if windows is not None:
            self._window_registry.update(windows, front_pid=front_eff)
        if front_eff is None:
            front_eff = self._window_registry.front_pid()
        if post_snapshot is not None:
            post = post_snapshot
            if post.pid is None:
                post.pid = pid_eff or None
        elif post_given:
            post = StateSnapshot.from_observation(post_obs, pid=pid_eff or None, elements=elements,
                                                  texts=texts, dom=dom,
                                                  window=self._window_registry.active(),
                                                  front_pid=front_eff, source="adapter_post")
        else:
            post = txn.pre.snapshot if txn.pre.snapshot is not None else StateSnapshot(
                pid=pid_eff or None, rev=txn.pre.rev, url=txn.pre.url, title=txn.pre.title,
                state_hash=txn.pre.state_hash)

        # 3) scroll resolution (pending intent -> outcome)
        so: ScrollOutcome | None = None
        hint_override: list[str] | None = None
        if txn.action.kind == "scroll" and self._scroll_tracker is not None:
            if not exec_ok:
                self._scroll_tracker.cancel_pending(str(pid_eff))
            else:
                so = self._scroll_tracker.observe(post, key=str(pid_eff), now=self._clock())
                if so is not None and so.hint:
                    hint_override = [so.hint]
        outcome = self._txn_manager.after_action(prepared, exec_result, post_snapshot=post,
                                                 extra_hints=extra_hints,
                                                 hint_override=hint_override)
        outcome.scroll = so
        outcome.settle = sr
        if not post_given:
            outcome.post_observed = False
            if exec_ok:
                outcome.outcome = "executed_unobserved"
                outcome.code = "no_post_state"
                outcome.hints = [h for h in outcome.hints if "No visible state change" not in h]
                outcome.no_visible_change = False
            outcome.changed = bool(so.moved) if so is not None else False
        # 4) next DOM refresh is due (only when enabled)
        if self._dom_hooks is not None and exec_ok and txn.action.kind not in ("wait", "done"):
            self._dom_hooks.after_action(txn.action.kind, now=self._clock())
        with self._lock:
            self._last_outcome[pid_eff] = outcome
            if post_given:
                self._last_snapshot[pid_eff] = post
            if so is not None:
                self._last_scroll_outcome[pid_eff] = so
        return outcome

    # -- rollback ------------------------------------------------------------------------
    def rollback(self, txn_or_id: str | ActionTxn, executor: Any, *,
                 current_snapshot: StateSnapshot | None = None, current_obs: Any = None,
                 pid: int | None = None, force: bool = False, windows: Any = None,
                 front_pid: int | None = None) -> RollbackResult:
        if not self.enabled:
            return RollbackResult(status="rollback_refused", code="disabled",
                                  detail="adapter disabled")
        self.stats["rollbacks"] += 1
        cur = current_snapshot
        if cur is None and current_obs is not None:
            cur = self.observe(pid=pid, obs=current_obs, windows=windows, front_pid=front_pid)
        if cur is None:
            cur = self._last_snapshot.get(self._pid(pid))
        win_list = parse_windows(windows) if windows is not None else (
            self._window_registry.windows() or None)
        front_eff = self._window_registry.front_pid()
        if front_eff is None:
            front_eff = self._resolve_front(front_pid)
        return self._txn_manager.rollback(txn_or_id, executor, cur, force=force,
                                          windows=win_list, front_pid=front_eff)

    def rollback_last(self, executor: Any, *, pid: int | None = None,
                      current_snapshot: StateSnapshot | None = None,
                      current_obs: Any = None, force: bool = False,
                      windows: Any = None, front_pid: int | None = None) -> RollbackResult:
        if not self.enabled:
            return RollbackResult(status="rollback_refused", code="disabled",
                                  detail="adapter disabled")
        pid_eff = self._pid(pid) or None
        t = self._txn_manager.last_txn(pid_eff)
        if t is None:
            return RollbackResult(status="not_found", code="no_txn", detail="no transaction")
        return self.rollback(t.txn_id, executor, current_snapshot=current_snapshot,
                             current_obs=current_obs, pid=pid, force=force, windows=windows,
                             front_pid=front_pid)

    # -- introspection -------------------------------------------------------------------
    def last_snapshot(self, pid: int | None = None) -> StateSnapshot | None:
        with self._lock:
            return self._last_snapshot.get(self._pid(pid))

    def last_prepared(self, pid: int | None = None) -> PreparedTxn | None:
        with self._lock:
            return self._last_prepared.get(self._pid(pid))

    def last_outcome(self, pid: int | None = None) -> ActionOutcome | None:
        with self._lock:
            return self._last_outcome.get(self._pid(pid))

    def last_scroll_outcome(self, pid: int | None = None) -> ScrollOutcome | None:
        with self._lock:
            return self._last_scroll_outcome.get(self._pid(pid))

    @property
    def ledger(self) -> TransactionLedger:
        return self._txn_manager.ledger

    @property
    def window_registry(self) -> WindowRegistry:
        return self._window_registry

    @property
    def rev_tracker(self) -> RevTracker:
        return self._rev_tracker

    @property
    def scroll_tracker(self) -> ScrollTracker:
        return self._scroll_tracker

    @property
    def event_tracker(self) -> EventTracker | None:
        return self._event_tracker

    @property
    def dom_hooks(self) -> DomRefreshHooks | None:
        return self._dom_hooks

    @property
    def txn_manager(self) -> TransactionManager:
        return self._txn_manager

    def stats_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {**self.stats,
                    "dom": (self._dom_hooks.stats_snapshot() if self._dom_hooks else None),
                    "events_epoch": (self._event_tracker.epoch if self._event_tracker else 0),
                    "windows": len(self._window_registry.windows()),
                    "ledger_entries": len(self._txn_manager.ledger),
                    "ledger_error": self.ledger_error or self._txn_manager.ledger.load_error}


__all__ = [
    "VERSION", "AX_NOTIFICATIONS", "AX_NOTIFICATIONS_V6_EXTRA", "AXD_ERRORS",
    "AXD_LEGACY_COMMANDS", "AXD_EXTENSION_COMMANDS", "DOM_RELEVANT_DOMAINS",
    "SCROLL_RELEVANT_DOMAINS", "FIELD_ROLES", "SELECTABLE_ROLES", "LABEL_ROLES",
    "IRREVERSIBLE_LABEL_RE", "DUPLICATE_BLOCKED_CODE", "DUPLICATE_HINT_TEMPLATE",
    "GENESIS_HASH", "EXT_DOM_JS", "SCROLL_AT_EDGE_EPS_PX",
    "stable_hash", "stable_token", "redact_mapping", "classify_notification",
    "CaptureToken", "format_capture_token", "parse_capture_token", "validate_capture_token",
    # windows
    "WindowInfo", "parse_windows", "select_main_window", "active_window", "window_for_point",
    "WindowTransition", "WindowRegistry", "FocusVerdict", "detect_focus_after_input",
    "ScrollTargetCheck", "validate_scroll_target", "validate_click_point",
    # events / dom
    "EventRecord", "EventBurst", "SettleResult", "decode_axd_event",
    "decode_wait_event_response", "FakeEventSource", "EventTracker",
    "normalize_dom", "dom_summary", "dom_state_hash", "diff_dom", "parse_dom_summary",
    "DomSnapshot", "DomRefreshHooks",
    # state snapshot
    "ElementRef", "make_element_uid", "to_element_ref", "StateSnapshot", "StateDelta",
    "diff_snapshots",
    # scroll
    "ScrollState", "parse_scroll_state", "scroll_delta_to_progress", "scroll_delta_to_bottom",
    "scroll_delta_to_top", "scroll_point_for", "AnchorScrollEstimate",
    "estimate_anchor_movement", "ScrollIntent", "ScrollOutcome", "ScrollTracker",
    # rev / binding
    "RevCheck", "validate_rev", "StaleError", "decode_daemon_error", "RevTracker",
    "ActionCheck", "validate_action_binding",
    # transactions / rollback
    "ActionSpec", "PreActionSnapshot", "capture_pre_action", "PostActionSnapshot",
    "build_post_snapshot", "PartialLanding", "evaluate_partial_landing", "Reversibility",
    "classify_reversibility", "DuplicateGuard", "ActionTxn", "TransactionLedger",
    "verify_chain", "read_ledger", "PreparedTxn", "ActionOutcome", "RollbackResult",
    "TransactionManager", "RecordingExecutor", "AxdRollbackExecutor",
    # replay / protocol / adapter
    "default_ledger_paths", "split_ledger_runs", "replay_ledger_metrics",
    "axd_windows_request", "axd_drain_events_request", "axd_scroll_state_request",
    "axd_getvalue_request", "StateReliabilityAdapter",
]
