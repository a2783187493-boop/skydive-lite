#!/usr/bin/env python3
"""Skydive Live — low-latency continuous perception fusion router.

Fuses the existing live perception services into ONE compact observation + event stream:

  1. SCStream frame change gate   (live_stream_server :8898 /frame.jpg + /status; peek wait_change)
  2. OCR text/boxes               (perception daemon skydive-peek Vision OCR, fast + accurate tiers)
  3. Safari AX / DOM snapshot     (skydive_axd unix socket dump + Safari Apple-Events JS DOM)
  4. Async VLM semantic state     (video_semantic_daemon :18094; local Holo :18100 / Basalt fallback)

Design goals
------------
* Fast path (<100 ms budget): change gate -> cached observation on an unchanged screen
  (~gate only, typically 3-8 ms); on change, AX (structured) and OCR-fast run in parallel with
  hard per-source budgets.  AX is authoritative for interactive roles; OCR fills visual/text gaps.
* Escalation tiers (never on the silent fast path): accurate OCR when the fast tier is sparse or
  low-quality, front-app AX when the target window is sparse and focus has diverged, DOM sync when
  requested, async VLM semantic refresh (coalesced trigger) + optional local Holo grounding when
  structured perception is sparse / stale / conflicting / structure-stagnant.
* Confidence / conflict scoring, per-source freshness + stale detection, structured-change
  detection, event-driven change signals, latency budgets and p50/p90/p95 metrics per source.
* Graceful degradation: every remote/daemon call has a hard deadline; down services are reported
  in `sources.*.error` and `degraded` instead of raising.

Public API (importable)
-----------------------
    cfg = FusionConfig()
    router = PerceptionRouter(cfg)                 # live services by default
    obs = router.observe()                         # cache-hit fast path when screen unchanged
    obs = router.observe(force=True, target_pid=safari_pid)
    obs = router.observe(target_pid=safari_pid, allow_dom="sync", allow_holo=True, target="Place Order")
    text = obs_to_prompt_text(obs, max_elements=14)  # compact prompt for the text controller
    ev = router.wait_for_change(timeout_ms=1500)   # event-driven; peek wait_change + poll fallback
    events = router.drain_events(); m = router.metrics()
    router.start_dom_async()                       # optional background DOM warm-up

OpenAPI-ish HTTP server (optional, off unless --serve / PerceptionFusionServer):
    GET /health | /observe?fresh=1&pid=...&target_pid=...&dom=auto|sync|off&ocr=1&holo=1
    GET /events (SSE) | /events?once=1 | /metrics ; POST /trigger

CLI:
    python3 perception_fusion.py --once [--fresh] [--pid PID] [--dom sync|auto|off] [--prompt]
    python3 perception_fusion.py --watch --seconds 10
    python3 perception_fusion.py --serve --port 18102
    python3 perception_fusion.py --metrics

Benchmark/tests live in perception_fusion_test.py.

Integration notes for real_mac_live_agent_fast.py (do not edit here; see bottom constant
`INTEGRATION_NOTES` for the concrete patch plan).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass, field, asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
SCRATCH_DIR = Path(os.environ.get("SKYDIVE_SCRATCH", str(PIPELINE_DIR.parent)))
SERVICE_VERSION = "1.0"

try:  # optional, present in pipeline/.venv
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None
try:
    from PIL import Image as _Image
except Exception:  # pragma: no cover
    _Image = None


# =====================================================================================
# Config
# =====================================================================================
@dataclass
class FusionConfig:
    # --- service endpoints -----------------------------------------------------------
    stream_url: str = "http://127.0.0.1:8898"
    semantic_url: str = "http://127.0.0.1:18094"
    holo_url: str = "http://127.0.0.1:18100"
    axd_sock: str = "/tmp/skydive_axd.sock"
    peek_sock: str | None = None           # None -> skydive_peek client default / env
    # --- geometry (logical points; resolved once from native_info if None) -------------
    logical_w: float | None = None
    logical_h: float | None = None
    # --- change gate (mirrors video_semantic_daemon gate) ----------------------------
    gate_threshold: float = 4.5
    gate_width: int = 48
    gate_height: int = 27
    gate_diff_level: int = 14
    # --- latency budgets (ms) ---------------------------------------------------------
    fast_budget_ms: float = 100.0
    gate_budget_ms: float = 45.0
    front_budget_ms: float = 32.0
    semantic_budget_ms: float = 45.0
    ax_budget_ms: float = 70.0
    ax_slow_budget_ms: float = 280.0       # escalation dump (front app on sparse/focus divergence)
    ocr_fast_budget_ms: float = 85.0
    ocr_full_budget_ms: float = 650.0
    dom_budget_ms: float = 380.0
    holo_budget_ms: float = 2600.0
    trigger_budget_ms: float = 45.0
    holo_health_budget_ms: float = 40.0
    # --- cache / freshness / staleness (ms) ------------------------------------------
    cache_ttl_ms: float = 1200.0
    escalation_cache_ttl_ms: float = 250.0
    frame_fresh_ms: float = 400.0
    frame_stale_ms: float = 1200.0
    ax_fresh_ms: float = 2500.0
    ax_stale_ms: float = 5000.0
    ocr_fresh_ms: float = 2500.0
    ocr_stale_ms: float = 5000.0
    dom_ttl_ms: float = 4000.0             # async DOM cache reuse
    dom_fresh_ms: float = 8000.0
    dom_stale_ms: float = 15000.0
    semantic_fresh_ms: float = 10000.0
    semantic_soft_ms: float = 18000.0
    semantic_stale_ms: float = 30000.0
    semantic_trigger_cooldown_ms: float = 1500.0
    semantic_trigger_min_age_ms: float = 1800.0
    holo_health_ttl_ms: float = 5000.0
    # --- AX / OCR / DOM knobs ----------------------------------------------------------
    ax_min_y: float = 0.0
    ax_max_interactive: int = 14
    ax_max_static: int = 10
    ax_max_nodes: int = 900
    ax_page_only: bool = True
    ocr_maxdim: int = 1280
    ocr_lang: str = "en-US,zh-Hans"
    ocr_min_conf: float = 0.35
    ocr_fast_min_conf: float = 0.20
    ocr_minh: float = 0.004
    max_elements: int = 24
    # --- fusion thresholds --------------------------------------------------------------
    min_elements: int = 2
    min_texts: int = 2
    min_ax_elements: int = 1
    low_quality_fast_ocr_conf: float = 0.55
    min_ax_ocr_overlap: float = 0.20
    conflict_threshold: float = 0.35
    stagnant_change_limit: int = 2
    dom_auto: bool = True
    include_front_ax: bool = True
    # --- HTTP server -------------------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 18102

    def to_dict(self) -> dict:
        return asdict(self)


# =====================================================================================
# Small utilities
# =====================================================================================
def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _r(x, n: int = 2):
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return None
        return round(v, n)
    except Exception:
        return None


def percentile(xs, q: float):
    """Linear-interpolated percentile (same convention as numpy.percentile)."""
    if not xs:
        return None
    s = sorted(float(x) for x in xs)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * (float(q) / 100.0)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] + (s[hi] - s[lo]) * frac


def _clean_text(t, limit: int = 64) -> str:
    t = re.sub(r"\s+", " ", str(t or "").strip())
    t = t.replace('"', "'")
    return t[:limit]


_WORD_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")


def _tokens(texts) -> set:
    joined = " ".join(str(t or "") for t in texts).lower()
    out = set()
    for m in _WORD_RE.findall(joined):
        if len(m) >= 2 or "\u4e00" <= m <= "\u9fff":
            out.add(m)
    return out


def is_status_text(t) -> bool:
    st = str(t or "")
    tl = st.lower()
    return (any(ch.isdigit() for ch in st) or ":" in st or "：" in st
            or any(k in tl for k in ("error", "success", "failed", "complete", "done", "order", "result")))


_APP_ALIASES = {
    "notes": {"notes", "备忘录"},
    "calculator": {"calculator", "计算器"},
    "finder": {"finder", "访达"},
    "safari": {"safari", "safari浏览器", "safari technology preview"},
    "google chrome": {"google chrome", "chrome", "谷歌浏览器"},
    "system settings": {"system settings", "system preferences", "系统设置", "系统偏好设置"},
    "textedit": {"textedit", "文本编辑"},
    "preview": {"preview", "预览"},
    "calendar": {"calendar", "日历"},
    "reminders": {"reminders", "提醒事项"},
    "terminal": {"terminal", "终端"},
    "mail": {"mail", "邮件"},
    "messages": {"messages", "信息"},
    "photos": {"photos", "照片"},
    "maps": {"maps", "地图"},
    "clock": {"clock", "时钟"},
    "weather": {"weather", "天气"},
    "activity monitor": {"activity monitor", "活动监视器"},
    "music": {"music", "音乐"},
    "obsidian": {"obsidian"},
    "notion": {"notion"},
    "claude": {"claude"},
    "visual studio code": {"visual studio code", "code"},
    "microsoft word": {"microsoft word", "word"},
    "microsoft excel": {"microsoft excel", "excel"},
    "keynote": {"keynote"},
    "pages": {"pages"},
    "numbers": {"numbers"},
}


def _norm_app(name) -> str:
    s = str(name or "").strip().lower()
    s = re.sub(r"[\s_\-]+", " ", s).strip()
    s = re.sub(r"\s*(app|应用)$", "", s).strip()
    return s


def app_names_compatible(a, b) -> bool:
    x, y = _norm_app(a), _norm_app(b)
    if not x or not y:
        return True
    if x in y or y in x:
        return True
    for names in _APP_ALIASES.values():
        ns = {_norm_app(n) for n in names}
        if x in ns and y in ns:
            return True
    return False


def _norm_url(u) -> str:
    s = str(u or "").strip()
    if not s:
        return ""
    s = s.split("#", 1)[0]
    s = re.sub(r"/+$", "", s)
    return s.lower()


# =====================================================================================
# Latency / metric trackers
# =====================================================================================
class LatencyTracker:
    def __init__(self, budget_ms: float | None = None, max_samples: int = 600):
        self.budget_ms = budget_ms
        self.samples: deque[float] = deque(maxlen=max_samples)
        self.count = 0
        self.errors = 0
        self.timeouts = 0
        self.over_budget = 0
        self.last_ms: float | None = None
        self.total_ms = 0.0

    def add(self, ms, *, ok: bool = True, timeout: bool = False):
        try:
            v = float(ms)
        except Exception:
            v = 0.0
        self.count += 1
        self.last_ms = v
        self.total_ms += v
        self.samples.append(v)
        if not ok:
            self.errors += 1
        if timeout:
            self.timeouts += 1
        if self.budget_ms is not None and v > self.budget_ms:
            self.over_budget += 1

    def stats(self) -> dict:
        xs = list(self.samples)
        return {
            "count": self.count,
            "samples": len(xs),
            "p50": _r(percentile(xs, 50)),
            "p90": _r(percentile(xs, 90)),
            "p95": _r(percentile(xs, 95)),
            "p99": _r(percentile(xs, 99)),
            "min": _r(min(xs)) if xs else None,
            "max": _r(max(xs)) if xs else None,
            "mean": _r(sum(xs) / len(xs)) if xs else None,
            "last": _r(self.last_ms),
            "errors": self.errors,
            "timeouts": self.timeouts,
            "over_budget": self.over_budget,
            "budget_ms": self.budget_ms,
        }


# =====================================================================================
# Change gate scorer (pure, unit-testable)
# =====================================================================================
class ChangeGateScorer:
    """48x27 grayscale diff gate, same math as video_semantic_daemon gate_loop."""

    def __init__(self, threshold: float = 4.5, level: int = 14):
        self.threshold = float(threshold)
        self.level = float(level)
        self._prev = None
        self._lock = threading.Lock()

    @staticmethod
    def gray_from_jpeg(img_bytes: bytes, width: int = 48, height: int = 27):
        if _Image is None or _np is None:
            return None
        im = _Image.open(io.BytesIO(img_bytes)).convert("L").resize((width, height), _Image.BILINEAR)
        return _np.asarray(im, dtype=_np.float32)

    def score_gray(self, gray) -> dict:
        """Score one gray frame against the previous one; updates state."""
        with self._lock:
            prev = self._prev
            baseline = prev is None
            changed = False
            mean_abs = 0.0
            changed_ratio = 0.0
            score = 0.0
            if prev is not None and gray is not None:
                diff = _np.abs(gray - prev)
                mean_abs = float(diff.mean())
                changed_ratio = float((diff > self.level).mean())
                score = mean_abs + changed_ratio * 12.0
                changed = bool(score >= self.threshold)
            if gray is not None:
                self._prev = gray
            return {
                "change_score": round(float(score), 3),
                "changed": changed,
                "baseline": bool(baseline),
                "mean_abs": round(mean_abs, 3),
                "changed_ratio": round(changed_ratio, 4),
                "threshold": self.threshold,
            }

    def reset(self):
        with self._lock:
            self._prev = None


# =====================================================================================
# Live source adapters (all calls are bounded; none raise to the router)
# =====================================================================================
class LiveSources:
    """Real adapters over the existing local services.  Injected fakes are used in tests."""

    def __init__(self, cfg: FusionConfig):
        self.cfg = cfg
        self._gate_lock = threading.Lock()
        self._gate = ChangeGateScorer(cfg.gate_threshold, cfg.gate_diff_level)
        self._peek = None
        self._peek_lock = threading.Lock()
        self._peek_failed = False
        self._screen_cache = None
        self._safari_cache = {"ts": 0.0, "pid": None}
        self._native_lock = threading.Lock()

    # ---------------- HTTP helpers -----------------------------------------------------
    @staticmethod
    def _http_get(url: str, timeout: float) -> bytes:
        req = urllib.request.Request(url, headers={"Cache-Control": "no-store"})
        with urllib.request.urlopen(req, timeout=max(0.05, float(timeout))) as r:
            return r.read()

    @staticmethod
    def _http_post(url: str, timeout: float, body: bytes = b"") -> bytes:
        req = urllib.request.Request(url, data=body or b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=max(0.05, float(timeout))) as r:
            return r.read()

    # ---------------- screen logical size ----------------------------------------------
    def screen_size(self):
        if self._screen_cache is not None:
            return self._screen_cache
        w = os.environ.get("SKYDIVE_LOGICAL_W")
        h = os.environ.get("SKYDIVE_LOGICAL_H")
        if w and h:
            try:
                self._screen_cache = (float(w), float(h))
                return self._screen_cache
            except Exception:
                pass
        try:
            with self._native_lock:
                src = str(PIPELINE_DIR / "src")
                if src not in sys.path:
                    sys.path.insert(0, src)
                from skydive_pipeline import native as _native
                info = _native.native_info() or {}
                ww, hh = float(info.get("width") or 0), float(info.get("height") or 0)
                if ww > 0 and hh > 0:
                    self._screen_cache = (ww, hh)
                    return self._screen_cache
        except Exception:
            pass
        self._screen_cache = (2560.0, 1440.0)
        return self._screen_cache

    def safari_pid(self):
        now = time.time()
        if now - float(self._safari_cache.get("ts") or 0.0) < 2.0:
            return self._safari_cache.get("pid")
        pid = None
        try:
            p = subprocess.run(["pgrep", "-x", "Safari"], capture_output=True, text=True, timeout=0.4)
            out = (p.stdout or "").strip().split()
            if out:
                pid = int(out[0])
        except Exception:
            pid = None
        self._safari_cache = {"ts": now, "pid": pid}
        return pid

    # ---------------- gate: :8898 /frame.jpg + /status ---------------------------------
    def gate_snapshot(self) -> dict:
        t0 = time.perf_counter()
        cfg = self.cfg
        base = cfg.stream_url.rstrip("/")
        tmo = max(0.08, cfg.gate_budget_ms / 1000.0 + 0.05)
        got = {"frame": None, "status": None, "frame_err": None, "status_err": None}

        def _one(key: str, url: str):
            t = time.perf_counter()
            try:
                got[key] = self._http_get(url, tmo)
                got[key + "_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
            except Exception as e:  # noqa: BLE001
                got[key + "_err"] = f"{type(e).__name__}: {e}"[:200]

        th1 = threading.Thread(target=_one, args=("frame", base + "/frame.jpg"), daemon=True)
        th2 = threading.Thread(target=_one, args=("status", base + "/status"), daemon=True)
        th1.start()
        th2.start()
        th1.join(max(0.03, tmo + 0.02))
        th2.join(max(0.03, tmo + 0.02))
        t_fetch = time.perf_counter()

        frame = got.get("frame")
        status = None
        if got.get("status"):
            try:
                status = json.loads(got["status"].decode("utf-8", "ignore"))
                if not isinstance(status, dict):
                    status = None
            except Exception:
                status = None

        frame_ok = frame is not None
        status_ok = status is not None
        info = {"change_score": 0.0, "changed": False, "baseline": True,
                "mean_abs": 0.0, "changed_ratio": 0.0}
        gray_err = None
        if frame_ok:
            try:
                gray = ChangeGateScorer.gray_from_jpeg(frame, cfg.gate_width, cfg.gate_height)
                if gray is not None:
                    info = self._gate.score_gray(gray)
                else:  # PIL/numpy unavailable: exact-byte fallback
                    with self._gate_lock:
                        prev = getattr(self, "_bytes_prev", None)
                        info = {"change_score": float(cfg.gate_threshold if (prev is not None and prev != frame) else 0.0),
                                "changed": bool(prev is not None and prev != frame), "baseline": prev is None,
                                "mean_abs": 0.0, "changed_ratio": 0.0}
                        self._bytes_prev = frame
            except Exception as e:  # noqa: BLE001
                gray_err = f"{type(e).__name__}: {e}"[:160]
        t_decode = time.perf_counter()

        st = status or {}
        frame_age_ms = st.get("frame_age_ms")
        try:
            frame_age_ms = float(frame_age_ms) if frame_age_ms is not None else None
        except Exception:
            frame_age_ms = None
        return {
            "ok": bool(frame_ok and (status is None or bool(st.get("ok", True)))),
            "frame_ok": bool(frame_ok),
            "status_ok": bool(status_ok),
            "changed": bool(info.get("changed")),
            "baseline": bool(info.get("baseline")),
            "change_score": _r(info.get("change_score"), 3),
            "mean_abs": _r(info.get("mean_abs"), 3),
            "changed_ratio": _r(info.get("changed_ratio"), 4),
            "threshold": cfg.gate_threshold,
            "seq": st.get("seq"),
            "daemon_gen": st.get("daemon_gen"),
            "frame_age_ms": _r(frame_age_ms),
            "stream_running": bool(st.get("stream_running", False)),
            "fps": _r(st.get("fps")),
            "width": st.get("width"),
            "height": st.get("height"),
            "bytes": len(frame) if frame else 0,
            "fetch_ms": _r((t_fetch - t0) * 1000.0),
            "decode_ms": _r((t_decode - t_fetch) * 1000.0),
            "ms": _r((time.perf_counter() - t0) * 1000.0),
            "error": got.get("frame_err") or gray_err or (got.get("status_err") if not status_ok else None),
            "status_error": got.get("status_err"),
        }

    def frame_bytes(self):
        try:
            return self._http_get(self.cfg.stream_url.rstrip("/") + "/frame.jpg", 1.0)
        except Exception:
            return None

    # ---------------- front app (lsappinfo, ~15 ms) ------------------------------------
    def front_app(self) -> dict:
        t0 = time.perf_counter()
        try:
            asn = subprocess.run(["lsappinfo", "front"], capture_output=True, text=True, timeout=0.25).stdout.strip()
            name = ""
            pid = 0
            if asn:
                out = subprocess.run(["lsappinfo", "info", "-only", "name,pid", asn],
                                     capture_output=True, text=True, timeout=0.25).stdout or ""
                m = re.search(r'"([^"]+)"', out)
                name = m.group(1) if m else ""
                pm = re.search(r"pid\s*=\s*(\d+)", out)
                pid = int(pm.group(1)) if pm else 0
            if name:
                return {"ok": True, "name": name, "pid": pid, "ms": _r((time.perf_counter() - t0) * 1000.0)}
        except Exception:
            pass
        # fallback: axd front
        try:
            r = self._axd_request({"cmd": "front"}, max(0.2, self.cfg.front_budget_ms / 1000.0))
            if r.get("ok") and r.get("name"):
                return {"ok": True, "name": str(r.get("name")), "pid": int(r.get("pid") or 0),
                        "ms": _r((time.perf_counter() - t0) * 1000.0), "fallback": "axd"}
        except Exception:
            pass
        return {"ok": False, "name": "", "pid": 0, "error": "front_app_unavailable",
                "ms": _r((time.perf_counter() - t0) * 1000.0)}

    # ---------------- AX daemon (fresh unix socket per request) ------------------------
    def _axd_request(self, payload: dict, timeout_s: float) -> dict:
        t0 = time.perf_counter()
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(max(0.05, float(timeout_s)))
            s.connect(self.cfg.axd_sock)
            line = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            s.sendall(line)
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = s.recv(1 << 20)
                if not chunk:
                    raise ConnectionError("axd closed")
                buf += chunk
                if len(buf) > 32 * 1024 * 1024:
                    raise ValueError("axd response too large")
            r = json.loads(buf.decode("utf-8", "ignore"))
            if isinstance(r, dict):
                r.setdefault("wall_ms", round((time.perf_counter() - t0) * 1000.0, 2))
            return r
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200],
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
        finally:
            try:
                s.close()
            except Exception:
                pass

    def ax_dump(self, pid: int) -> dict:
        cfg = self.cfg
        lh = cfg.logical_h or (self.screen_size()[1] if cfg.logical_h is None else cfg.logical_h)
        max_y = float(lh) - 6.0 if lh else 100000.0
        tmo = max(cfg.ax_budget_ms, cfg.ax_slow_budget_ms) / 1000.0 + 0.12
        r = self._axd_request({
            "cmd": "dump", "pid": int(pid),
            "max_interactive": int(cfg.ax_max_interactive), "max_static": int(cfg.ax_max_static),
            "min_y": float(cfg.ax_min_y), "max_y": max_y,
            "max_nodes": int(cfg.ax_max_nodes), "page_only": bool(cfg.ax_page_only),
        }, tmo)
        r["pid"] = int(pid)
        r["ms"] = r.get("wall_ms")
        return r

    # ---------------- OCR (skydive-peek Vision) ----------------------------------------
    def _get_peek(self):
        with self._peek_lock:
            if self._peek is not None:
                return self._peek
            try:
                if str(SCRATCH_DIR / "perception_daemon") not in sys.path:
                    sys.path.insert(0, str(SCRATCH_DIR / "perception_daemon"))
                from client import PeekClient
                kwargs = {"autostart": False, "timeout": 5.0}
                if self.cfg.peek_sock:
                    kwargs["sock_path"] = self.cfg.peek_sock
                self._peek = PeekClient(**kwargs)
                return self._peek
            except Exception:
                return None

    def ocr(self, fast: bool = True) -> dict:
        t0 = time.perf_counter()
        pc = self._get_peek()
        if pc is None:
            return {"ok": False, "error": "peek_client_unavailable", "items": [],
                    "ms": _r((time.perf_counter() - t0) * 1000.0)}
        cfg = self.cfg
        tmo = (cfg.ocr_fast_budget_ms if fast else cfg.ocr_full_budget_ms) / 1000.0 + 0.1
        try:
            r = pc.ocr(from_stream=True, maxdim=cfg.ocr_maxdim, lang=cfg.ocr_lang,
                       minh=cfg.ocr_minh, fast=bool(fast), timeout=tmo)
            if not isinstance(r, dict):
                r = {"ok": False, "error": "bad_ocr_response"}
            r["ms"] = _r((time.perf_counter() - t0) * 1000.0)
            return r
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200], "items": [],
                    "ms": _r((time.perf_counter() - t0) * 1000.0)}

    # ---------------- Safari DOM via Apple Events JS ------------------------------------
    _DOM_JS = r"""JSON.stringify({url:location.href,title:document.title,ready:document.readyState,
active:(document.activeElement&&{tag:document.activeElement.tagName,id:document.activeElement.id||'',value:(document.activeElement.type==='password'?'***':(document.activeElement.value||'')).slice(0,60)}),
pressed:[...document.querySelectorAll('[aria-pressed="true"],[aria-selected="true"],[aria-checked="true"],option:checked')].map(e=>(e.innerText||e.textContent||e.id||'').trim().slice(0,30)).filter(Boolean).slice(0,6),
inputs:[...document.querySelectorAll('input,textarea,select')].map(e=>({id:e.id||e.name||e.type,type:e.type||e.tagName.toLowerCase(),value:(e.type==='password'?'***':(e.value||'')).slice(0,50),checked:!!e.checked,disabled:!!e.disabled})).slice(0,8),
dialogs:[...document.querySelectorAll('[role="dialog"],[role="alertdialog"],dialog[open]')].map(e=>(e.innerText||'').trim().slice(0,80)).filter(Boolean).slice(0,2),
text:((document.body&&document.body.innerText)||'').replace(/\s+/g,' ').slice(0,400)})"""

    def dom_snapshot(self) -> dict:
        t0 = time.perf_counter()
        tmo = max(0.1, self.cfg.dom_budget_ms / 1000.0)
        try:
            cmd = ["osascript", "-e",
                   f'tell application "Safari" to do JavaScript {json.dumps(self._DOM_JS)} in current tab of front window']
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=tmo)
            raw = (p.stdout or "").strip()
            ms = _r((time.perf_counter() - t0) * 1000.0)
            if p.returncode != 0 or not raw or not raw.startswith("{"):
                err = (p.stderr or raw or f"rc={p.returncode}").strip()[:180]
                return {"ok": False, "error": err, "ms": ms}
            d = json.loads(raw)
            if not isinstance(d, dict):
                return {"ok": False, "error": "dom_not_object", "ms": ms}
            d["ok"] = True
            d["ms"] = ms
            return d
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:180],
                    "ms": _r((time.perf_counter() - t0) * 1000.0)}

    # ---------------- semantic daemon :18094 --------------------------------------------
    def semantic_state(self) -> dict:
        t0 = time.perf_counter()
        try:
            raw = self._http_get(self.cfg.semantic_url.rstrip("/") + "/state", 0.35)
            d = json.loads(raw.decode("utf-8", "ignore"))
            if not isinstance(d, dict):
                raise ValueError("bad state json")
            last = d.get("last") if isinstance(d.get("last"), dict) else None
            age_ms = None
            if last:
                if last.get("age_s") is not None:
                    try:
                        age_ms = float(last["age_s"]) * 1000.0
                    except Exception:
                        age_ms = None
                if age_ms is None and last.get("ts"):
                    age_ms = max(0.0, (time.time() - float(last["ts"])) * 1000.0)
            return {
                "ok": True, "available": True, "ms": _r((time.perf_counter() - t0) * 1000.0),
                "processed": d.get("processed"), "change_events": d.get("change_events"),
                "frames_seen": d.get("frames_seen"), "last_error": d.get("last_error"),
                "gate_ms_p50": d.get("gate_ms_p50"), "vlm_ms_p50": d.get("vlm_ms_p50"),
                "last": last, "last_ts": (last or {}).get("ts"), "age_ms": _r(age_ms),
                "app": (last or {}).get("app", ""), "state": (last or {}).get("state", ""),
                "progress": (last or {}).get("progress", ""), "backend": (last or {}).get("backend"),
                "vlm_ms": (last or {}).get("ms"), "ttft_ms": (last or {}).get("ttft_ms"),
                "change_score": (last or {}).get("change_score"),
            }
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "available": False, "error": f"{type(e).__name__}: {e}"[:200],
                    "last": None, "age_ms": None, "ms": _r((time.perf_counter() - t0) * 1000.0)}

    def semantic_trigger(self) -> dict:
        t0 = time.perf_counter()
        try:
            raw = self._http_post(self.cfg.semantic_url.rstrip("/") + "/trigger", 0.35)
            d = json.loads(raw.decode("utf-8", "ignore")) if raw else {}
            return {"ok": bool(d.get("ok", True)), "triggered": bool(d.get("triggered", True)),
                    "ms": _r((time.perf_counter() - t0) * 1000.0), "raw": d}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200],
                    "ms": _r((time.perf_counter() - t0) * 1000.0)}

    # ---------------- local Holo :18100 / direct VLM fallback --------------------------
    def holo_health(self) -> dict:
        t0 = time.perf_counter()
        try:
            raw = self._http_get(self.cfg.holo_url.rstrip("/") + "/health", 0.12)
            d = json.loads(raw.decode("utf-8", "ignore"))
            return {"ok": bool(d.get("model_ready")), "model_ready": bool(d.get("model_ready")),
                    "ms": _r((time.perf_counter() - t0) * 1000.0), "raw": d}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "model_ready": False, "error": f"{type(e).__name__}: {e}"[:160],
                    "ms": _r((time.perf_counter() - t0) * 1000.0)}

    def holo_ground(self, target: str, img_bytes: bytes | None = None) -> dict:
        t0 = time.perf_counter()
        h = self.holo_health()
        if not h.get("ok"):
            return {"ok": False, "error": "holo_unavailable", "ms": _r((time.perf_counter() - t0) * 1000.0)}
        import base64
        img = img_bytes if img_bytes is not None else self.frame_bytes()
        if not img:
            return {"ok": False, "error": "no_frame", "ms": _r((time.perf_counter() - t0) * 1000.0)}
        try:
            b64 = base64.b64encode(img).decode()
            mime = "image/png" if img[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
            prompt = f"Locate the UI element for: {target}\nReturn JSON x,y in 0-1000 normalized coords."
            payload = {
                "model": os.environ.get("SKYDIVE_HOLO_MODEL", str(SCRATCH_DIR / "models" / "holo-3.1-0.8b-4bit")),
                "temperature": 0.0, "max_tokens": 32,
                "messages": [
                    {"role": "system", "content": (
                        "You are Holo, a GUI grounding agent for computer-use automation. Given a screenshot and an "
                        "instruction, locate the exact UI element to click. Return ONLY a JSON object {\"x\": int, "
                        "\"y\": int} where x and y are integers in [0, 1000] normalized to the image.")},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + b64}},
                        {"type": "text", "text": prompt}]},
                ],
            }
            req = urllib.request.Request(self.cfg.holo_url.rstrip("/") + "/v1/chat/completions",
                                         data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
            tmo = max(0.5, self.cfg.holo_budget_ms / 1000.0)
            with urllib.request.urlopen(req, timeout=tmo) as r:
                d = json.loads(r.read().decode("utf-8", "ignore"))
            content = str(((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            x = y = None
            found = None
            try:
                src = str(PIPELINE_DIR / "src")
                if src not in sys.path:
                    sys.path.insert(0, src)
                from skydive_pipeline import vision_client as _vc
                xy = _vc.parse_xy(content)
                if xy:
                    x, y, found = float(xy[0]), float(xy[1]), xy[2]
            except Exception:
                m = re.search(r'"x"\s*:\s*(-?\d+(?:\.\d+)?)\s*,\s*"y"\s*:\s*(-?\d+(?:\.\d+)?)', content)
                if m:
                    x, y = float(m.group(1)), float(m.group(2))
            ok = x is not None and y is not None
            return {"ok": ok, "x": _r(x), "y": _r(y), "found": found, "raw": content[:160],
                    "backend": f"holo:{urllib.parse.urlparse(self.cfg.holo_url).port or 18100}",
                    "ms": _r((time.perf_counter() - t0) * 1000.0),
                    "error": None if ok else "unparseable_xy"}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200],
                    "ms": _r((time.perf_counter() - t0) * 1000.0)}

    def vlm_semantic(self, img_bytes: bytes | None = None, timeout_s: float = 10.0, backend: str = "auto") -> dict:
        """Direct (blocking) VLM semantic call via shared vision_client; opt-in slow fallback."""
        t0 = time.perf_counter()
        try:
            src = str(PIPELINE_DIR / "src")
            if src not in sys.path:
                sys.path.insert(0, src)
            from skydive_pipeline import vision_client as _vc
            img = img_bytes if img_bytes is not None else self.frame_bytes()
            if not img:
                return {"ok": False, "error": "no_frame", "ms": _r((time.perf_counter() - t0) * 1000.0)}
            r = _vc.semantic_state(img, backend, timeout=timeout_s)
            r = dict(r or {})
            r.setdefault("ms", _r((time.perf_counter() - t0) * 1000.0))
            return r
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200],
                    "ms": _r((time.perf_counter() - t0) * 1000.0)}

    # ---------------- event-driven change signal via peek wait_change -------------------
    def wait_change(self, timeout_ms: int = 1000, since_gen=None) -> dict:
        t0 = time.perf_counter()
        pc = self._get_peek()
        if pc is None:
            return {"ok": False, "error": "peek_client_unavailable",
                    "ms": _r((time.perf_counter() - t0) * 1000.0)}
        try:
            kw = {"timeout_ms": int(max(10, timeout_ms))}
            if since_gen is not None:
                kw["since_gen"] = int(since_gen)
            r = pc.wait_change(**kw)
            if isinstance(r, dict):
                r = dict(r)
                r["ms"] = _r((time.perf_counter() - t0) * 1000.0)
                return r
            return {"ok": False, "error": "bad_wait_change_response"}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200],
                    "ms": _r((time.perf_counter() - t0) * 1000.0)}


# =====================================================================================
# Normalization / fusion pure helpers
# =====================================================================================
_INTERACTIVE_ROLES = {
    "button", "checkbox", "radiobutton", "textfield", "textarea", "searchfield",
    "popupbutton", "combobox", "menuitem", "link", "tab", "slider", "switch", "toggle", "menubaritem",
}
_ROLE_MAP = {
    "AXButton": "button", "AXCheckBox": "checkbox", "AXRadioButton": "radiobutton",
    "AXTextField": "textfield", "AXTextArea": "textarea", "AXSearchField": "searchfield",
    "AXPopUpButton": "popupbutton", "AXComboBox": "combobox", "AXMenuItem": "menuitem",
    "AXMenuBarItem": "menubaritem", "AXLink": "link", "AXTabGroup": "tab",
    "AXStaticText": "text", "AXHeading": "heading", "AXSlider": "slider", "AXSwitch": "switch",
    "AXToggle": "toggle", "AXRow": "row", "AXCell": "cell", "AXImage": "image",
}


def _map_role(raw) -> str:
    r = str(raw or "").strip()
    if r in _ROLE_MAP:
        return _ROLE_MAP[r]
    if r.startswith("AX") and len(r) > 2:
        r = r[2:]
    return r.lower() or "element"


def normalize_ax(dump: dict, *, logical_w: float, logical_h: float) -> tuple[list[dict], list[str]]:
    """AX dump -> compact element dicts (carrying axd_id for press()) + static texts."""
    els: list[dict] = []
    statics: list[str] = []
    if not isinstance(dump, dict) or not dump.get("ok"):
        return els, statics
    pid = dump.get("pid")
    for it in dump.get("elements") or []:
        if not isinstance(it, dict):
            continue
        role = _map_role(it.get("role"))
        text = _clean_text(it.get("text") or it.get("title") or it.get("desc") or "", 72)
        value = _clean_text(it.get("value") or "", 48) if it.get("value") not in (None, "") else ""
        if not text and not value:
            continue
        try:
            x, y = float(it.get("x") or 0.0), float(it.get("y") or 0.0)
            w, h = float(it.get("w") or 0.0), float(it.get("h") or 0.0)
        except Exception:
            continue
        if w <= 0 and h <= 0:
            continue
        checked = bool(it.get("checked")) or (str(it.get("value") or "") == "1" and role in ("checkbox", "radiobutton", "switch", "toggle"))
        enabled = bool(it.get("enabled", True))
        els.append({
            "id": 0, "role": role, "text": text, "x": _r(x), "y": _r(y), "w": _r(w), "h": _r(h),
            "source": "ax", "conf": 0.95 if enabled else 0.85,
            "interactive": role in _INTERACTIVE_ROLES, "focused": bool(it.get("focused")),
            "selected": bool(it.get("selected")), "checked": checked, "value": value,
            "enabled": enabled, "desc": _clean_text(it.get("desc") or "", 60),
            "axd_id": it.get("id"), "axd_pid": pid, "ref": f"axd:{pid}:{it.get('id')}",
        })
    for t in dump.get("static") or []:
        tt = _clean_text(t, 90)
        if tt:
            statics.append(tt)
    return els, statics


def normalize_ocr(raw: dict, *, logical_w: float, logical_h: float, min_conf: float,
                  source: str = "ocr", max_items: int = 80) -> tuple[list[dict], dict]:
    els: list[dict] = []
    confs: list[float] = []
    meta = {"n_raw": 0, "n_kept": 0, "mean_conf": 0.0, "stream_gen": None, "frame_age_ms": None, "source_used": None}
    if not isinstance(raw, dict) or not raw.get("ok"):
        return els, meta
    items = raw.get("items") or []
    meta["n_raw"] = len(items)
    meta["stream_gen"] = raw.get("stream_gen")
    meta["frame_age_ms"] = _r(raw.get("frame_age_ms"))
    meta["source_used"] = raw.get("source_used")
    for it in items:
        if not isinstance(it, dict):
            continue
        text = _clean_text(it.get("text") or "", 64)
        try:
            conf = float(it.get("conf", 0.0))
        except Exception:
            conf = 0.0
        if not text or conf < float(min_conf):
            continue
        try:
            x = float(it.get("x", 0.0)) * logical_w
            y = float(it.get("y", 0.0)) * logical_h
            w = float(it.get("w", 0.0)) * logical_w
            h = float(it.get("h", 0.0)) * logical_h
        except Exception:
            continue
        if w < 2 or h < 2:
            continue
        confs.append(conf)
        els.append({
            "id": 0, "role": "text", "text": text, "x": _r(x), "y": _r(y), "w": _r(w), "h": _r(h),
            "source": source, "conf": _r(conf, 3), "interactive": False, "focused": False,
            "selected": False, "checked": False, "value": "", "enabled": True, "desc": "",
            "axd_id": None, "axd_pid": None, "ref": "",
        })
    meta["n_kept"] = len(els)
    meta["mean_conf"] = _r(sum(confs) / len(confs), 3) if confs else 0.0
    return els[:max_items], meta


def _box_iou(a: dict, b: dict) -> float:
    ax1, ay1 = a["x"], a["y"]
    ax2, ay2 = a["x"] + a["w"], a["y"] + a["h"]
    bx1, by1 = b["x"], b["y"]
    bx2, by2 = b["x"] + b["w"], b["y"] + b["h"]
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(1.0, a["w"] * a["h"]) + max(1.0, b["w"] * b["h"]) - inter
    return inter / ua


def _contains_box(outer: dict, inner: dict, pad: float = 4.0) -> bool:
    cx, cy = inner["x"] + inner["w"] / 2.0, inner["y"] + inner["h"] / 2.0
    return (outer["x"] - pad <= cx <= outer["x"] + outer["w"] + pad
            and outer["y"] - pad <= cy <= outer["y"] + outer["h"] + pad)


def merge_elements(ax_els: list[dict], ocr_els: list[dict], *, max_n: int = 24) -> tuple[list[dict], dict]:
    """AX authoritative for interactive controls; OCR fills visual/text gaps (dedup overlaps)."""
    kept: list[dict] = [dict(e) for e in ax_els]
    dropped = 0
    for o in ocr_els:
        dup = False
        if ax_els:
            for a in ax_els:
                if _box_iou(o, a) > 0.5 or (_contains_box(a, o) and (o["w"] * o["h"]) <= (a["w"] * a["h"]) * 1.3):
                    dup = True
                    break
        if dup:
            dropped += 1
            continue
        kept.append(dict(o))
    def _reading_key(e):
        return (round(float(e.get("y") or 0.0) / 24.0), float(e.get("x") or 0.0))
    kept.sort(key=_reading_key)
    if len(kept) > max_n:
        kept = sorted(kept, key=lambda e: (bool(e.get("interactive")), float(e.get("conf") or 0.0)), reverse=True)[:max_n]
        kept.sort(key=_reading_key)
    for i, e in enumerate(kept, start=1):
        e["id"] = i
    counts = {"ax_in": len(ax_els), "ocr_in": len(ocr_els), "fused": len(kept), "ocr_deduped": dropped}
    return kept, counts


def text_overlap_score(ax_texts: list[str], ocr_texts: list[str]):
    a = _tokens(ax_texts)
    b = _tokens(ocr_texts)
    if not a or not b:
        return None
    return len(a & b) / max(1, min(len(a), len(b)))


def _dialog_mentioned(els: list[dict], texts: list[str]) -> bool:
    blob = " ".join([str(e.get("role", "")) + " " + str(e.get("text", "")) for e in els[:40]] + [str(t) for t in texts[:30]]).lower()
    return any(k in blob for k in ("dialog", "modal", "alert", "sheet", "confirm", "对话框", "弹窗", "提示框"))


def _coverage(fused: list[dict], texts: list[str], *, url: str, dom_used: bool) -> float:
    n_inter = sum(1 for e in fused if e.get("interactive"))
    n_el = len(fused)
    interact_cov = min(1.0, n_inter / 5.0)
    other_cov = min(1.0, max(0, n_el - n_inter) / 5.0)
    text_cov = min(1.0, len(texts) / 6.0)
    bonus = (0.08 if url else 0.0) + (0.05 if dom_used else 0.0)
    cov = 0.45 * interact_cov + 0.20 * other_cov + 0.27 * text_cov + bonus
    return _r(min(1.0, max(0.0, cov)), 3)


def _ax_conf(n: int) -> float:
    if n <= 0:
        return 0.0
    return 0.93 * (0.35 + 0.13 * min(n, 5))


def _ocr_conf(n: int, mean_conf: float, fast: bool, ax_present: bool) -> float:
    if n <= 0:
        return 0.0
    q = min(1.0, max(0.25, (float(mean_conf) - 0.2) / 0.6))
    base = 0.62 if fast else 0.88
    cnt = min(1.0, 0.30 + 0.10 * min(n, 7))
    c = base * cnt * q
    return c * (0.80 if ax_present else 1.0)


def compute_confidence(*, ax_n: int, ocr_n: int, ocr_mean_conf: float, ocr_is_fast: bool,
                       dom_bonus: float, semantic_fresh: bool, sparse: bool,
                       conflict_score: float, stale_any: bool, degraded: bool) -> float:
    ax_c = _ax_conf(ax_n)
    ocr_c = _ocr_conf(ocr_n, ocr_mean_conf, ocr_is_fast, ax_present=ax_n > 0)
    structured = 1.0 - (1.0 - ax_c) * (1.0 - ocr_c)
    sem_c = 0.45 if semantic_fresh else 0.0
    base = max(structured, sem_c if sparse else 0.0)
    penalty = 0.28 * float(conflict_score) + (0.20 if stale_any else 0.0) + (0.15 if degraded else 0.0)
    return _r(min(0.99, max(0.02, base + float(dom_bonus) - penalty)), 3)


# =====================================================================================
# DOM helpers
# =====================================================================================
def dom_summary_text(d: dict) -> str:
    if not d:
        return ""
    parts = []
    if d.get("pressed"):
        parts.append("selected=[" + ", ".join(str(x) for x in d["pressed"][:6]) + "]")
    if d.get("dialogs"):
        parts.append("dialog=[" + " | ".join(str(x)[:60] for x in d["dialogs"][:2]) + "]")
    if d.get("inputs"):
        vals = []
        for it in d["inputs"][:6]:
            if not isinstance(it, dict):
                continue
            v = str(it.get("value") or "")
            extra = ("*" if it.get("checked") else "") + ("(disabled)" if it.get("disabled") else "")
            vals.append(f"{it.get('id', 'input')}={v!r}{extra}")
        if vals:
            parts.append("inputs=[" + ", ".join(vals) + "]")
    act = d.get("active") or {}
    if act.get("id") and act.get("tag") not in (None, "BODY"):
        parts.append(f"focus={act.get('tag', '')}#{act.get('id', '')}")
    return "; ".join(parts)[:240]


# =====================================================================================
# Router
# =====================================================================================
class _Pending:
    """Run a source callable on a daemon thread with a hard deadline (no late blocking).

    Latency is measured at completion (t_done - t0), not at collection time, so calls that ran
    concurrently with a slower source report their true own latency.
    """
    __slots__ = ("name", "budget_ms", "t0", "_fn", "_thread", "result", "error", "done", "_t_done")

    def __init__(self, name: str, fn, budget_ms: float):
        self.name = name
        self.budget_ms = float(budget_ms)
        self.t0 = time.perf_counter()
        self._fn = fn
        self.result = None
        self.error = None
        self.done = False
        self._t_done = None
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"pf-{name}")
        self._thread.start()

    def _run(self):
        try:
            self.result = self._fn()
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"[:240]
        finally:
            self._t_done = time.perf_counter()
            self.done = True

    def wait(self) -> dict:
        left = self.budget_ms / 1000.0 - (time.perf_counter() - self.t0)
        if left > 0:
            self._thread.join(left)
        if self.done and self._t_done is not None:
            elapsed = (self._t_done - self.t0) * 1000.0
            if self.error:
                return {"ok": False, "error": self.error, "timeout": False, "client_ms": _r(elapsed)}
            r = self.result if isinstance(self.result, dict) else {"ok": True, "value": self.result}
            r = dict(r)
            r.setdefault("ok", True)
            r["client_ms"] = _r(elapsed)
            r.setdefault("timeout", False)
            return r
        elapsed = (time.perf_counter() - self.t0) * 1000.0
        return {"ok": False, "error": f"budget_timeout>{self.budget_ms:.0f}ms", "timeout": True,
                "client_ms": _r(elapsed)}


def _budgeted(name: str, fn, budget_ms: float) -> dict:
    return _Pending(name, fn, budget_ms).wait()


class PerceptionRouter:
    """Unified perception router: fuse gate + AX + DOM + OCR + async VLM semantic state."""

    def __init__(self, cfg: FusionConfig | None = None, sources=None):
        self.cfg = cfg or FusionConfig()
        self.sources = sources if sources is not None else LiveSources(self.cfg)
        self._obs_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self.logical_resolve_ms: float | None = None
        self._logical: tuple[float, float] | None = None
        if self.cfg.logical_w and self.cfg.logical_h:
            self._logical = (float(self.cfg.logical_w), float(self.cfg.logical_h))
        # observation state
        self._obs_count = 0
        self._last_obs: dict | None = None
        self._last_obs_mono = 0.0
        self._last_sig: str | None = None
        self._last_route: str | None = None
        self._last_gen = None
        self._pending_change = False
        self._struct_stagnant = 0
        self._prev_conflict = False
        self._prev_stale = False
        self._prev_degraded = False
        self._prev_semantic_key = None
        # dom cache: {"ok", "data", "ts_epoch", "mono", "ms", "error"}
        self._dom_cache: dict | None = None
        self._dom_thread: threading.Thread | None = None
        self._dom_last_attempt = 0.0
        # semantic trigger / holo caches
        self._last_semantic_trigger = 0.0
        self._holo_health_cache = {"mono": 0.0, "data": None}
        # events
        self._events: deque[dict] = deque(maxlen=1000)
        self._event_seq = 0
        # metrics
        f = self.cfg
        self.trackers = {
            "total": LatencyTracker(f.fast_budget_ms),
            "cache_hit": LatencyTracker(f.fast_budget_ms),
            "refresh": LatencyTracker(f.fast_budget_ms),
            "gate": LatencyTracker(f.gate_budget_ms),
            "front": LatencyTracker(f.front_budget_ms),
            "ax": LatencyTracker(f.ax_budget_ms),
            "ax_front": LatencyTracker(f.ax_slow_budget_ms),
            "ocr_fast": LatencyTracker(f.ocr_fast_budget_ms),
            "ocr_full": LatencyTracker(f.ocr_full_budget_ms),
            "dom": LatencyTracker(f.dom_budget_ms),
            "semantic": LatencyTracker(f.semantic_budget_ms),
            "semantic_trigger": LatencyTracker(f.trigger_budget_ms),
            "holo": LatencyTracker(f.holo_budget_ms),
            "wait_change": LatencyTracker(None),
        }
        self._started_mono = time.perf_counter()
        self._counters = Counter()
        self._route_counts = Counter()
        self._conflict_flags = Counter()
        self._escalation_reasons = Counter()
        self._stale_sources = Counter()
        self._source_errors = Counter()
        self._cache_miss_reasons = Counter()

    # ------------------------------------------------------------------ logical size
    def _ensure_logical(self) -> tuple[float, float]:
        if self._logical is not None:
            return self._logical
        w = h = None
        t0 = time.perf_counter()
        try:
            res = _budgeted("screen_size", self.sources.screen_size, 500.0)
            if res.get("ok") and isinstance(res.get("value"), (tuple, list)) and len(res["value"]) >= 2:
                w, h = float(res["value"][0]), float(res["value"][1])
        except Exception:
            pass
        self.logical_resolve_ms = _r((time.perf_counter() - t0) * 1000.0)
        if not (w and h and w > 0 and h > 0):
            w, h = 2560.0, 1440.0
        self._logical = (w, h)
        self.cfg.logical_w, self.cfg.logical_h = w, h
        return self._logical

    # ------------------------------------------------------------------ events
    def _emit(self, etype: str, **payload) -> dict:
        with self._state_lock:
            self._event_seq += 1
            ev = {"seq": self._event_seq, "type": etype, "t": round(time.time(), 4),
                  "mono_ms": _r(_now_ms(), 1)}
            ev.update(payload)
            self._events.append(ev)
            return ev

    def drain_events(self, max_n: int = 200) -> list[dict]:
        with self._state_lock:
            out = []
            while self._events and len(out) < max_n:
                out.append(self._events.popleft())
            return out

    def peek_events(self) -> list[dict]:
        with self._state_lock:
            return list(self._events)

    # ------------------------------------------------------------------ DOM cache / async refresh
    def _dom_age_ms(self, now_mono: float | None = None) -> float | None:
        c = self._dom_cache
        if not c:
            return None
        now = _now_ms() if now_mono is None else now_mono
        return max(0.0, now - float(c.get("mono") or 0.0))

    def start_dom_async(self) -> bool:
        """Kick a background DOM snapshot if none is running and cache is stale."""
        with self._state_lock:
            th = self._dom_thread
            if th is not None and th.is_alive():
                return False
            now_mono = _now_ms()
            c = self._dom_cache
            if c and c.get("ok") and (now_mono - float(c.get("mono") or 0.0)) <= self.cfg.dom_ttl_ms:
                return False
            if now_mono - float(self._dom_last_attempt) < 400.0:
                return False
            self._dom_last_attempt = now_mono

        def _run():
            res = self.sources.dom_snapshot()
            now_mono2 = _now_ms()
            res = dict(res or {})
            with self._state_lock:
                if res.get("ok"):
                    data = {k: v for k, v in res.items() if k not in ("client_ms",)}
                    self._dom_cache = {"ok": True, "data": data, "ts_epoch": time.time(),
                                       "mono": now_mono2, "ms": res.get("ms", res.get("client_ms")), "error": None}
                else:
                    if self._dom_cache is None or not self._dom_cache.get("ok"):
                        self._dom_cache = {"ok": False, "data": {}, "ts_epoch": time.time(),
                                           "mono": now_mono2, "ms": res.get("ms", res.get("client_ms")),
                                           "error": res.get("error")}
                    else:
                        self._dom_cache["last_error"] = res.get("error")
                        self._dom_cache["last_attempt_mono"] = now_mono2

        th = threading.Thread(target=_run, daemon=True, name="pf-dom-async")
        with self._state_lock:
            self._dom_thread = th
        th.start()
        return True

    # ------------------------------------------------------------------ wait_change
    def wait_for_change(self, timeout_ms: int = 1000, *, prefer_peek: bool = True,
                        poll_ms: float = 45.0) -> dict:
        """Event-driven change signal: peek long-poll first, gate polling fallback."""
        t0 = time.perf_counter()
        timeout_ms = max(10, int(timeout_ms))
        if prefer_peek and hasattr(self.sources, "wait_change"):
            since = self._last_gen
            res = _budgeted("wait_change", lambda: self.sources.wait_change(timeout_ms=timeout_ms, since_gen=since),
                            timeout_ms + 250.0)
            ms = (time.perf_counter() - t0) * 1000.0
            self.trackers["wait_change"].add(ms, ok=bool(res.get("ok")), timeout=bool(res.get("timeout")))
            if res.get("ok") and not res.get("error"):
                if res.get("gen") is not None:
                    self._last_gen = res.get("gen")
                if res.get("changed"):
                    self._pending_change = True
                    ev = self._emit("frame_change", source="peek_wait_change",
                                    bbox_logical=res.get("bbox_logical"),
                                    frame_age_ms=res.get("frame_age_ms"),
                                    gen=res.get("gen"), latency_ms=_r(ms))
                    return {"ok": True, "changed": True, "timed_out": False, "source": "peek",
                            "ms": _r(ms), "event": ev}
                return {"ok": True, "changed": False, "timed_out": True, "source": "peek", "ms": _r(ms)}
            # peek unavailable -> poll fallback
            peek_err = res.get("error")
        else:
            peek_err = None

        deadline = t0 + timeout_ms / 1000.0
        last_gate = None
        while time.perf_counter() < deadline:
            g = _budgeted("gate", self.sources.gate_snapshot, self.cfg.gate_budget_ms)
            ms = (time.perf_counter() - t0) * 1000.0
            self.trackers["gate"].add(g.get("client_ms", ms), ok=bool(g.get("ok") and g.get("frame_ok")),
                                      timeout=bool(g.get("timeout")))
            last_gate = g
            if g.get("ok") and g.get("frame_ok"):
                self._last_gen = g.get("daemon_gen", self._last_gen)
                if g.get("changed"):
                    self._pending_change = True
                    ev = self._emit("frame_change", source="poll_gate", change_score=g.get("change_score"),
                                    seq=g.get("seq"), daemon_gen=g.get("daemon_gen"),
                                    frame_age_ms=g.get("frame_age_ms"), latency_ms=_r(ms))
                    return {"ok": True, "changed": True, "timed_out": False, "source": "poll",
                            "ms": _r(ms), "event": ev, "gate": g}
            left = deadline - time.perf_counter()
            if left <= 0:
                break
            time.sleep(min(poll_ms / 1000.0, left))
        return {"ok": True, "changed": False, "timed_out": True, "source": "poll",
                "ms": _r((time.perf_counter() - t0) * 1000.0), "peek_error": peek_err,
                "gate": last_gate}

    # ------------------------------------------------------------------ observe
    def observe(self, *, force: bool = False, target_pid=None, allow_ocr: bool = True,
                allow_dom: str | bool = "auto", allow_slow_ocr: bool = True,
                allow_front_ax: bool = True, allow_visual_trigger: bool = True,
                allow_holo: bool = False, target: str | None = None) -> dict:
        """Produce one compact fused observation.

        force=True bypasses the change-gate cache.  target_pid is the primary app/window
        (e.g. Safari pid for the fast web agent); when omitted the frontmost app is used.
        allow_dom: "auto" (cached + async refresh), "sync"/True (blocking snapshot), "off"/False.
        """
        with self._obs_lock:
            t0 = time.perf_counter()
            cfg = self.cfg
            lw, lh = self._ensure_logical()
            now_epoch = time.time()
            force = bool(force)

            # ---- 1) change gate (cheap; ~3-8 ms warm) --------------------------------
            gate = _budgeted("gate", self.sources.gate_snapshot, cfg.gate_budget_ms)
            gate_ms = float(gate.get("client_ms") or gate.get("ms") or 0.0)
            self.trackers["gate"].add(gate_ms, ok=bool(gate.get("ok") and gate.get("frame_ok")),
                                      timeout=bool(gate.get("timeout")))
            self._counters["gate_checks"] += 1
            gate_ok = bool(gate.get("ok") and gate.get("frame_ok"))
            changed = bool(gate.get("changed"))
            if gate_ok and gate.get("daemon_gen") is not None:
                self._last_gen = gate.get("daemon_gen")
            if changed:
                self._counters["gate_change_events"] += 1

            # ---- 2) cache-hit fast path ------------------------------------------------
            miss_reason = "force" if force else None
            cache_obs = None
            if (not force) and (not self._pending_change) and gate_ok and (not changed) and self._last_obs:
                cache_obs, reject_reason = self._try_cache_hit(gate, gate_ms, t0, now_epoch)
                if cache_obs is not None:
                    return cache_obs
                miss_reason = reject_reason or "cache_reject"
            elif not force:
                if self._pending_change:
                    miss_reason = "pending_change"
                elif not gate_ok:
                    miss_reason = "gate_unavailable"
                elif changed:
                    miss_reason = "changed"
                elif not self._last_obs:
                    miss_reason = "no_last_obs"
                else:
                    miss_reason = "cache_skip"
            if miss_reason:
                self._cache_miss_reasons[miss_reason] += 1
            self._counters["cache_misses"] += 1

            # ---- 3) full observe: launch concurrent fast sources -----------------------
            t_full = time.perf_counter()
            p_sem = _Pending("semantic", self.sources.semantic_state, cfg.semantic_budget_ms)
            p_front = _Pending("front", self.sources.front_app, cfg.front_budget_ms)
            p_ocr = _Pending("ocr_fast", lambda: self.sources.ocr(fast=True), cfg.ocr_fast_budget_ms) if allow_ocr else None
            dom_sync = allow_dom is True or (isinstance(allow_dom, str) and allow_dom.lower() in ("sync", "1", "true", "yes"))
            dom_off = allow_dom is False or (isinstance(allow_dom, str) and allow_dom.lower() in ("off", "0", "false", "no", "none"))
            p_dom = _Pending("dom", self.sources.dom_snapshot, cfg.dom_budget_ms) if dom_sync else None

            p_ax = None
            if target_pid:
                pid_attempt = int(target_pid)
                p_ax = _Pending("ax", lambda pid=pid_attempt: self.sources.ax_dump(pid), cfg.ax_budget_ms)

            front_res = p_front.wait()
            front_name = str(front_res.get("name") or "") if front_res.get("ok") else ""
            front_pid = int(front_res.get("pid") or 0) if front_res.get("ok") else 0

            pid_used = int(target_pid) if target_pid else (front_pid or None)
            if p_ax is None and pid_used:
                p_ax = _Pending("ax", lambda pid=pid_used: self.sources.ax_dump(pid), cfg.ax_budget_ms)

            ax_res = p_ax.wait() if p_ax is not None else {"ok": False, "error": "no_target_pid", "skipped": True, "client_ms": 0.0}
            ocr_res = p_ocr.wait() if p_ocr is not None else {"ok": False, "error": "ocr_disabled", "skipped": True, "client_ms": 0.0}
            sem_res = p_sem.wait()
            dom_sync_res = p_dom.wait() if p_dom is not None else None

            # ---- 4) bookkeeping for fast-tier calls ------------------------------------
            lat = {
                "gate": _r(gate_ms), "front": _r(front_res.get("client_ms")),
                "ax": _r(ax_res.get("client_ms")) if p_ax is not None else None,
                "ax_client_ms": _r(ax_res.get("client_ms")),
                "ocr_fast": _r(ocr_res.get("client_ms")) if p_ocr is not None else None,
                "ocr_full": None, "dom": None, "semantic": _r(sem_res.get("client_ms")),
                "trigger": None, "holo": None, "ax_front": None,
            }
            self.trackers["front"].add(front_res.get("client_ms", 0.0), ok=bool(front_res.get("ok")),
                                       timeout=bool(front_res.get("timeout")))
            sem_ok = bool(sem_res.get("ok") and sem_res.get("available", sem_res.get("ok")))
            self.trackers["semantic"].add(sem_res.get("client_ms", 0.0), ok=sem_ok,
                                          timeout=bool(sem_res.get("timeout")))
            ax_attempted = p_ax is not None
            ax_transport_ok = bool(ax_res.get("ok")) and not ax_res.get("timeout") and not ax_res.get("skipped")
            if ax_attempted:
                self.trackers["ax"].add(ax_res.get("client_ms", 0.0), ok=ax_transport_ok,
                                        timeout=bool(ax_res.get("timeout")))
            ocr_attempted = p_ocr is not None
            ocr_fast_ok = bool(ocr_res.get("ok")) and not ocr_res.get("timeout") and not ocr_res.get("skipped")
            if ocr_attempted:
                self.trackers["ocr_fast"].add(ocr_res.get("client_ms", 0.0), ok=ocr_fast_ok,
                                              timeout=bool(ocr_res.get("timeout")))

            # ---- 5) DOM (sync or cache+async) ------------------------------------------
            dom_used = False
            dom_block = {"ok": False, "used": False, "source": "none", "age_ms": None,
                         "url": "", "title": "", "state": {}, "error": None}
            dom_data = {}
            if p_dom is not None and dom_sync_res is not None:
                lat["dom"] = _r(dom_sync_res.get("client_ms"))
                self.trackers["dom"].add(dom_sync_res.get("client_ms", 0.0), ok=bool(dom_sync_res.get("ok")),
                                         timeout=bool(dom_sync_res.get("timeout")))
                if dom_sync_res.get("ok"):
                    data = {k: v for k, v in dom_sync_res.items() if k not in ("client_ms",)}
                    self._dom_cache = {"ok": True, "data": data, "ts_epoch": time.time(),
                                       "mono": _now_ms(), "ms": dom_sync_res.get("client_ms", dom_sync_res.get("ms")), "error": None}
                    dom_data = dict(data)
                    dom_used = True
                    dom_block = {"ok": True, "used": True, "source": "sync", "age_ms": 0.0,
                                 "url": dom_data.get("url", ""), "title": dom_data.get("title", ""),
                                 "state": _dom_state(dom_data), "error": None}
                else:
                    self._dom_cache = {"ok": False, "data": {}, "ts_epoch": time.time(), "mono": _now_ms(),
                                       "ms": dom_sync_res.get("client_ms"), "error": dom_sync_res.get("error"),
                                       "last_error": dom_sync_res.get("error")}
                    dom_block = {"ok": False, "used": False, "source": "sync", "age_ms": None,
                                 "url": "", "title": "", "state": {}, "error": dom_sync_res.get("error")}
            elif (not dom_off) and (cfg.dom_auto or allow_dom not in (False, "off")):
                c = self._dom_cache
                age = self._dom_age_ms()
                if c and c.get("ok") and age is not None and age <= cfg.dom_ttl_ms:
                    dom_data = dict(c.get("data") or {})
                    dom_used = True
                    dom_block = {"ok": True, "used": True, "source": "cache", "age_ms": _r(age),
                                 "url": dom_data.get("url", ""), "title": dom_data.get("title", ""),
                                 "state": _dom_state(dom_data), "error": None}
                else:
                    safari_known = bool(self._safari_pid_cached()) or ("safari" in front_name.lower())
                    if safari_known:
                        self.start_dom_async()
                        dom_block["source"] = "pending"
            elif dom_off:
                dom_block["source"] = "off"

            if dom_block["used"] is False and dom_data:
                dom_block.update({"ok": True, "used": True, "url": dom_data.get("url", ""),
                                  "title": dom_data.get("title", ""),
                                  "state": _dom_state(dom_data), "age_ms": _r(self._dom_age_ms())})

            # ---- 6) normalize fast results ---------------------------------------------
            ax_els, ax_statics = normalize_ax(ax_res, logical_w=lw, logical_h=lh)
            ax_ok = bool(ax_res.get("ok")) and not ax_res.get("timeout") and not ax_res.get("skipped")
            ax_app = str(ax_res.get("app") or "") if ax_ok else ""
            ax_url = str(ax_res.get("url") or "") if ax_ok else ""
            ax_title = str(ax_res.get("title") or "") if ax_ok else ""

            ocr_is_fast = True
            ocr_source = "ocr_fast"
            ocr_ok = ocr_fast_ok
            ocr_els, ocr_meta = normalize_ocr(ocr_res, logical_w=lw, logical_h=lh,
                                              min_conf=cfg.ocr_fast_min_conf, source="ocr_fast",
                                              max_items=cfg.max_elements * 2)
            ocr_texts_all = [e["text"] for e in ocr_els]
            ocr_upgraded = False

            # ---- 7) tier-2: accurate OCR when AX missing/sparse and fast OCR weak ------
            ax_good = bool(ax_ok and (len(ax_els) >= max(cfg.min_ax_elements, cfg.min_elements)
                                      or (len(ax_els) >= 1 and len(ax_statics) >= 1)))
            fast_ocr_good = ocr_ok and ocr_meta["n_kept"] >= 3 and float(ocr_meta["mean_conf"] or 0.0) >= cfg.low_quality_fast_ocr_conf
            if allow_ocr and allow_slow_ocr and (not ax_good) and (not fast_ocr_good):
                full_res = _budgeted("ocr_full", lambda: self.sources.ocr(fast=False), cfg.ocr_full_budget_ms)
                lat["ocr_full"] = _r(full_res.get("client_ms"))
                self.trackers["ocr_full"].add(full_res.get("client_ms", 0.0),
                                              ok=bool(full_res.get("ok")),
                                              timeout=bool(full_res.get("timeout")))
                if full_res.get("ok") and not full_res.get("timeout"):
                    ocr_is_fast = False
                    ocr_source = "ocr"
                    ocr_ok = True
                    ocr_res_full = full_res
                    ocr_els, ocr_meta = normalize_ocr(full_res, logical_w=lw, logical_h=lh,
                                                      min_conf=cfg.ocr_min_conf, source="ocr",
                                                      max_items=cfg.max_elements * 2)
                    ocr_texts_all = [e["text"] for e in ocr_els]
                    ocr_upgraded = True
                    self._counters["ocr_upgrades"] += 1
                    ocr_to_item_meta = {"stream_gen": full_res.get("stream_gen"),
                                        "frame_age_ms": _r(full_res.get("frame_age_ms")),
                                        "source_used": full_res.get("source_used")}
                    ocr_meta.update(ocr_to_item_meta)
                else:
                    # keep fast result if any; record upgrade error
                    if not ocr_res.get("ok"):
                        ocr_ok = False

            # ---- 8) tier-2: front-app AX on sparse/focus divergence --------------------
            front_ax_used = False
            front_ax_els: list[dict] = []
            front_ax_statics: list[str] = []
            front_ax_res = None
            focus_divergent = bool(target_pid and front_pid and int(front_pid) != int(target_pid))
            ax_has_elements = bool(ax_els)
            if (allow_front_ax and cfg.include_front_ax and focus_divergent and front_pid
                    and (not ax_has_elements or len(ax_els) < cfg.min_elements)):
                fa = _budgeted("ax_front", lambda: self.sources.ax_dump(int(front_pid)), cfg.ax_slow_budget_ms)
                front_ax_res = fa
                lat["ax_front"] = _r(fa.get("client_ms"))
                self.trackers["ax_front"].add(fa.get("client_ms", 0.0),
                                              ok=bool(fa.get("ok") and not fa.get("timeout")),
                                              timeout=bool(fa.get("timeout")))
                if fa.get("ok") and not fa.get("timeout"):
                    fe, fs = normalize_ax(fa, logical_w=lw, logical_h=lh)
                    for e in fe:
                        e["source"] = "ax_front"
                    front_ax_els, front_ax_statics = fe, fs
                    front_ax_used = bool(fe)

            # ---- 9) fuse elements + texts ---------------------------------------------
            ax_all = ax_els + front_ax_els
            fused, merge_counts = merge_elements(ax_all, ocr_els, max_n=cfg.max_elements)
            texts: list[str] = []
            seen_t = set()
            for t in (ax_statics + front_ax_statics):
                tl = str(t).strip().lower()
                if tl and tl not in seen_t:
                    seen_t.add(tl)
                    texts.append(str(t).strip())
            labels = {str(e.get("text") or "").strip().lower() for e in fused}
            for t in ocr_texts_all:
                tl = str(t).strip().lower()
                if tl and tl not in seen_t and tl not in labels:
                    seen_t.add(tl)
                    texts.append(str(t).strip())
            texts = texts[:30]

            ax_el_count = sum(1 for e in fused if e.get("source") == "ax")
            ax_front_count = sum(1 for e in fused if e.get("source") == "ax_front")
            ocr_fused_count = sum(1 for e in fused if e.get("source") in ("ocr", "ocr_fast"))
            n_inter = sum(1 for e in fused if e.get("interactive"))

            url = ax_url or (dom_data.get("url", "") if dom_used else "")
            title = ax_title or (dom_data.get("title", "") if dom_used else "")
            app_name = ax_app or (front_name if (pid_used and front_pid == pid_used) else "")

            # OCR / AX quality & texts for comparison
            ax_texts_for_overlap = [e["text"] for e in ax_all if e.get("text")] + ax_statics[:10]
            ocr_texts_for_overlap = [e["text"] for e in ocr_els]
            mean_conf = float(ocr_meta.get("mean_conf") or 0.0)
            n_ocr = int(ocr_meta.get("n_kept") or 0)
            ocr_used = bool(ocr_els) and (ocr_fused_count > 0 or n_ocr > 0)
            ocr_good = ocr_ok and n_ocr >= 2 and mean_conf >= (cfg.ocr_min_conf if not ocr_is_fast else cfg.low_quality_fast_ocr_conf)

            # ---- 10) semantic normalization --------------------------------------------
            sem = _normalize_semantic(sem_res, cfg, now_epoch)
            sem_fresh = bool(sem["fresh"])
            sem_stale = bool(sem["stale"])

            # ---- 11) structure signature & stagnation --------------------------------
            dom_state = _dom_state(dom_data) if dom_used else {}
            sig_payload = {
                "url": _norm_url(url),
                "els": [(e.get("role"), e.get("text"), bool(e.get("checked")), bool(e.get("selected")),
                         bool(e.get("focused")), str(e.get("value") or "")) for e in fused],
                "texts": texts[:20],
                "dom": {"pressed": dom_state.get("pressed"), "inputs": dom_state.get("inputs"),
                        "dialogs": dom_state.get("dialogs")} if dom_used else None,
            }
            sig = hashlib.sha1(json.dumps(sig_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
            prev_sig = self._last_sig
            struct_changed = bool(prev_sig is not None and sig != prev_sig)
            if prev_sig is not None:
                if sig != prev_sig:
                    self._struct_stagnant = 0
                elif changed:
                    self._struct_stagnant += 1
            if not changed and prev_sig is None:
                self._struct_stagnant = 0

            # ---- 12) sparse / low quality ---------------------------------------------
            sparse = bool(len(fused) < cfg.min_elements and len(texts) < cfg.min_texts)
            if ax_good or front_ax_used:
                low_quality = False
            elif ocr_is_fast:
                # fast Vision tier is noisy: weak if few items or low mean confidence
                low_quality = bool((not ocr_ok) or n_ocr < 3 or mean_conf < cfg.low_quality_fast_ocr_conf)
            else:
                # accurate OCR tier already paid for: weak only if it still produced nearly nothing
                low_quality = bool(n_ocr < 2 and (not ocr_ok or mean_conf < 0.45))

            # ---- 13) conflict scoring --------------------------------------------------
            conflict = _compute_conflict(
                cfg, ax_url=ax_url, dom_url=(dom_data.get("url", "") if dom_used else ""),
                ax_texts=ax_texts_for_overlap, ocr_texts=ocr_texts_for_overlap,
                ocr_is_fast=ocr_is_fast, ax_ok=ax_ok, ocr_ok=ocr_ok,
                ax_els=ax_all, texts=texts, dom_state=dom_state, dom_used=dom_used,
                sem=sem, front_name=front_name, focus_divergent=focus_divergent,
                stagnant=self._struct_stagnant,
            )
            conflict_score = conflict["score"]
            conflict_active = conflict["active"]

            # ---- 14) staleness ----------------------------------------------------------
            frame_age = gate.get("frame_age_ms")
            frame_fresh = bool(gate_ok and (frame_age is None or float(frame_age) <= cfg.frame_fresh_ms))
            stale_sources = []
            if not gate_ok or (frame_age is not None and float(frame_age) > cfg.frame_stale_ms):
                stale_sources.append("frame")
            ax_stale = bool(ax_attempted and (not ax_transport_ok or not ax_ok))
            if ax_stale:
                stale_sources.append("ax")
            ocr_stale = bool(ocr_attempted and (not ocr_ok))
            if ocr_stale:
                stale_sources.append("ocr")
            dom_stale = bool(dom_used and dom_block.get("age_ms") is not None and float(dom_block["age_ms"]) > cfg.dom_stale_ms)
            if dom_stale:
                stale_sources.append("dom")
            fresh_struct = bool((ax_ok and len(ax_els) >= cfg.min_ax_elements) or ocr_ok)
            stale_any = bool((not fresh_struct) or (not frame_fresh) or dom_stale)
            stale_block = {"any": stale_any, "sources": stale_sources,
                           "semantic_stale": sem_stale,
                           "ages_ms": {"frame": frame_age, "ax": 0 if ax_ok else None,
                                       "ocr": 0 if ocr_ok else None,
                                       "dom": dom_block.get("age_ms"),
                                       "semantic": sem.get("age_ms")},
                           "thresholds_ms": {"frame_fresh": cfg.frame_fresh_ms, "frame_stale": cfg.frame_stale_ms,
                                             "ax_stale": cfg.ax_stale_ms, "ocr_stale": cfg.ocr_stale_ms,
                                             "dom_stale": cfg.dom_stale_ms, "semantic_fresh": cfg.semantic_fresh_ms,
                                             "semantic_stale": cfg.semantic_stale_ms}}

            # ---- 15) coverage / confidence / degradation --------------------------------
            coverage = _coverage(fused, texts, url=url, dom_used=dom_used)
            dom_bonus = 0.0
            if dom_used:
                if ax_url and dom_data.get("url") and _norm_url(ax_url) != _norm_url(dom_data.get("url", "")):
                    dom_bonus = -0.10
                else:
                    dom_bonus = 0.05
            degraded = bool((not gate_ok) or (ax_attempted and not ax_transport_ok and ocr_attempted and not ocr_ok))
            confidence = compute_confidence(
                ax_n=len(ax_all), ocr_n=n_ocr, ocr_mean_conf=mean_conf, ocr_is_fast=ocr_is_fast,
                dom_bonus=dom_bonus, semantic_fresh=sem_fresh, sparse=sparse,
                conflict_score=conflict_score, stale_any=stale_any, degraded=degraded,
            )

            # ---- 16) escalation reasons + async visual fallback -----------------------=
            reasons = []
            if sparse:
                reasons.append("sparse")
            if low_quality:
                reasons.append("low_quality")
            if conflict_active:
                reasons.append("conflict")
            if self._struct_stagnant >= cfg.stagnant_change_limit:
                reasons.append("structure_stagnant")
            if fresh_struct is False and (ax_attempted or ocr_attempted):
                reasons.append("structured_stale")
            if degraded and (not ax_transport_ok) and (not ocr_ok):
                reasons.append("structured_down")
            escalation_active = bool(reasons)
            escalation = {"active": escalation_active, "reasons": reasons, "triggered": False,
                          "deduped": False, "trigger_ms": None, "holo_available": None,
                          "holo": None, "semantic_fresh": sem_fresh}
            holo_block = None
            if escalation_active:
                for rsn in reasons:
                    self._escalation_reasons[rsn] += 1
                if allow_visual_trigger and sem_res.get("available", sem_res.get("ok")) and sem_ok:
                    sem_age = sem.get("age_ms")
                    need_trigger = (not sem_fresh) or (sem_age is not None and float(sem_age) > cfg.semantic_trigger_min_age_ms)
                    now_mono = _now_ms()
                    if need_trigger:
                        if (now_mono - self._last_semantic_trigger) >= cfg.semantic_trigger_cooldown_ms:
                            self._last_semantic_trigger = now_mono
                            tr = _budgeted("semantic_trigger", self.sources.semantic_trigger, cfg.trigger_budget_ms)
                            lat["trigger"] = _r(tr.get("client_ms"))
                            self.trackers["semantic_trigger"].add(tr.get("client_ms", 0.0), ok=bool(tr.get("ok")),
                                                                  timeout=bool(tr.get("timeout")))
                            escalation["triggered"] = bool(tr.get("ok") and tr.get("triggered", True))
                            escalation["trigger_ms"] = _r(tr.get("client_ms"))
                            if escalation["triggered"]:
                                self._counters["semantic_triggers"] += 1
                            else:
                                escalation["trigger_error"] = tr.get("error")
                        else:
                            escalation["deduped"] = True
                    else:
                        escalation["deduped"] = True
                # Holo availability (cached health probe; never auto-starts the server)
                hh = self._holo_health(probe_budget=cfg.holo_health_budget_ms, allow_probe=True)
                escalation["holo_available"] = bool(hh.get("ok"))
                if hh.get("ok"):
                    holo_block = {"ok": True, "model_ready": True, "ms": hh.get("ms")}
                else:
                    holo_block = {"ok": False, "model_ready": False, "error": hh.get("error", "unavailable")}
                if allow_holo and target and hh.get("ok"):
                    t_holo = time.perf_counter()
                    hg = _budgeted("holo_ground",
                                   lambda: self.sources.holo_ground(target, self.sources.frame_bytes()),
                                   cfg.holo_budget_ms)
                    hms = (time.perf_counter() - t_holo) * 1000.0
                    lat["holo"] = _r(hg.get("client_ms", hms))
                    self.trackers["holo"].add(hg.get("client_ms", hms), ok=bool(hg.get("ok")),
                                              timeout=bool(hg.get("timeout")))
                    escalation["holo"] = {k: hg.get(k) for k in ("ok", "x", "y", "found", "ms", "backend", "error")}
                    holo_block.update({"ok": bool(hg.get("ok")), "x": hg.get("x"), "y": hg.get("y"),
                                       "found": hg.get("found"), "ms": hg.get("client_ms"),
                                       "error": hg.get("error")})
                elif allow_holo and target and not hh.get("ok"):
                    escalation["holo"] = {"ok": False, "error": "holo_unavailable"}
                if escalation["triggered"]:
                    self._counters["visual_escalations"] += 1

            # ---- 17) route / ok --------------------------------------------------------
            dom_has_content = bool(dom_used and (dom_state.get("pressed") or dom_state.get("inputs")
                                                 or dom_state.get("dialogs") or dom_state.get("text")))
            if fused:
                if ax_el_count and ocr_used:
                    route = "ax+ocr"
                elif ax_el_count:
                    route = "ax"
                elif ax_front_count:
                    route = "ax_front+ocr" if ocr_used else "ax_front"
                elif front_ax_used:
                    route = "ax_front"
                else:
                    route = "ocr" if not ocr_is_fast else "ocr_fast"
            elif texts:
                route = "text_only"
            elif dom_has_content:
                route = "dom_only"
            elif sem_fresh:
                route = "visual_only"
            else:
                route = "empty"
            holo_ok = bool(escalation.get("holo") and escalation["holo"].get("ok"))
            visual_available = bool(sem_fresh or holo_ok)
            if route == "empty" and visual_available:
                route = "visual_only"
            ok = bool(fused or texts or dom_has_content or sem_fresh or holo_ok)

            # ---- 18) source blocks & obs assembly --------------------------------------
            ts_epoch = time.time()
            frame_stale_ms = (frame_age is not None and float(frame_age) > cfg.frame_stale_ms) or not gate_ok
            sem_age_ms = sem.get("age_ms")
            sem_fresh2 = bool(sem.get("available") and sem_age_ms is not None and float(sem_age_ms) <= cfg.semantic_fresh_ms)
            sem_stale2 = bool((not sem.get("available")) or sem_age_ms is None or float(sem_age_ms) > cfg.semantic_stale_ms)
            sources_block = {
                "frame": {
                    "ok": gate_ok, "frame_ok": bool(gate.get("frame_ok")), "status_ok": bool(gate.get("status_ok")),
                    "changed": changed, "baseline": bool(gate.get("baseline")),
                    "change_score": gate.get("change_score"), "threshold": cfg.gate_threshold,
                    "seq": gate.get("seq"), "daemon_gen": gate.get("daemon_gen"),
                    "frame_age_ms": frame_age, "stream_running": gate.get("stream_running"),
                    "fps": gate.get("fps"), "width": gate.get("width"), "height": gate.get("height"),
                    "ms": _r(gate_ms), "ts": ts_epoch, "age_ms": frame_age,
                    "fresh": frame_fresh, "stale": bool(frame_stale_ms),
                    "timeout": bool(gate.get("timeout")), "error": gate.get("error"),
                },
                "front": {
                    "ok": bool(front_res.get("ok")), "name": front_name, "pid": front_pid,
                    "ms": _r(front_res.get("client_ms")), "ts": ts_epoch,
                    "error": front_res.get("error") if not front_res.get("ok") else None,
                },
                "ax": {
                    "attempted": ax_attempted, "ok": ax_ok, "pid": pid_used if ax_attempted else None,
                    "app": ax_app, "url": ax_url, "title": ax_title,
                    "n_elements": len(ax_els), "n_static": len(ax_statics),
                    "rev": ax_res.get("rev") if ax_ok else None,
                    "server_ms": _r(ax_res.get("ms")) if ax_ok else None,
                    "ms": _r(ax_res.get("client_ms")) if ax_attempted else None,
                    "ts": ts_epoch, "age_ms": 0 if ax_ok else None,
                    "fresh": ax_ok, "stale": bool(ax_stale),
                    "timeout": bool(ax_res.get("timeout")), "skipped": bool(ax_res.get("skipped")),
                    "error": None if ax_ok else (ax_res.get("error") or "ax_not_ok"),
                },
                "dom": {
                    "used": dom_used, "source": dom_block.get("source"),
                    "ok": bool(dom_used or (self._dom_cache or {}).get("ok")),
                    "url": dom_block.get("url", ""), "title": dom_block.get("title", ""),
                    "state": dom_state, "n_inputs": len(dom_state.get("inputs") or []),
                    "n_pressed": len(dom_state.get("pressed") or []),
                    "n_dialogs": len(dom_state.get("dialogs") or []),
                    "ms": lat.get("dom"), "age_ms": dom_block.get("age_ms"),
                    "fresh": bool(dom_used and dom_block.get("age_ms") is not None and float(dom_block["age_ms"]) <= cfg.dom_fresh_ms),
                    "stale": dom_stale,
                    "error": dom_block.get("error") or ((self._dom_cache or {}).get("error") if dom_used else None),
                    "ts": ts_epoch,
                },
                "ocr": {
                    "attempted": ocr_attempted, "ok": bool(ocr_ok), "fast": bool(ocr_is_fast),
                    "used_for_full": bool(ocr_upgraded),
                    "n_items": n_ocr, "n_raw": int(ocr_meta.get("n_raw") or 0),
                    "mean_conf": _r(mean_conf, 3),
                    "stream_gen": ocr_meta.get("stream_gen"),
                    "frame_age_ms": ocr_meta.get("frame_age_ms"),
                    "source_used": ocr_meta.get("source_used"),
                    "ms": lat.get("ocr_full") if ocr_upgraded else lat.get("ocr_fast"),
                    "ts": ts_epoch, "age_ms": 0 if ocr_ok else None,
                    "fresh": bool(ocr_ok), "stale": bool(ocr_stale),
                    "timeout": bool(ocr_res.get("timeout")) if not ocr_upgraded else False,
                    "skipped": bool(ocr_res.get("skipped")) and not ocr_upgraded,
                    "error": None if ocr_ok else (ocr_res.get("error") or "ocr_not_ok"),
                },
                "semantic": {
                    "available": bool(sem.get("available")), "ok": sem_ok,
                    "app": sem.get("app"), "state": sem.get("state"), "progress": sem.get("progress"),
                    "backend": sem.get("backend"), "age_ms": sem_age_ms,
                    "fresh": sem_fresh2, "stale": sem_stale2,
                    "soft": bool(not sem_fresh2 and not sem_stale2),
                    "vlm_ms": sem.get("vlm_ms"), "ttft_ms": sem.get("ttft_ms"),
                    "processed": sem.get("processed"), "change_events": sem.get("change_events"),
                    "last_ts": sem.get("last_ts"),
                    "ms": lat.get("semantic"), "timeout": bool(sem_res.get("timeout")),
                    "error": sem_res.get("error") if not sem.get("available") else None,
                    "ts": ts_epoch,
                },
            }
            if front_ax_res is not None:
                sources_block["ax_front"] = {
                    "ok": bool(front_ax_res.get("ok") and not front_ax_res.get("timeout")),
                    "pid": int(front_pid), "app": front_ax_res.get("app") if front_ax_res.get("ok") else "",
                    "n_elements": len(front_ax_els), "used": front_ax_used,
                    "ms": lat.get("ax_front"), "timeout": bool(front_ax_res.get("timeout")),
                    "error": None if front_ax_res.get("ok") else (front_ax_res.get("error") or "ax_front_not_ok"),
                    "ts": ts_epoch,
                }
            if holo_block is not None:
                sources_block["holo"] = holo_block

            total_ms = (time.perf_counter() - t0) * 1000.0
            over_sources = []
            per_budget = {"gate": cfg.gate_budget_ms, "front": cfg.front_budget_ms,
                          "ax": cfg.ax_budget_ms, "ax_front": cfg.ax_slow_budget_ms,
                          "ocr_fast": cfg.ocr_fast_budget_ms, "ocr_full": cfg.ocr_full_budget_ms,
                          "dom": cfg.dom_budget_ms, "semantic": cfg.semantic_budget_ms,
                          "trigger": cfg.trigger_budget_ms, "holo": cfg.holo_budget_ms}
            for k, b in per_budget.items():
                v = lat.get(k)
                timed_out = bool({
                    "gate": gate.get("timeout"), "front": front_res.get("timeout"),
                    "ax": ax_res.get("timeout"), "ax_front": (front_ax_res or {}).get("timeout"),
                    "ocr_fast": ocr_res.get("timeout"), "ocr_full": None,
                    "dom": (dom_sync_res or {}).get("timeout"),
                    "semantic": sem_res.get("timeout"), "trigger": False,
                    "holo": (escalation.get("holo") or {}).get("timeout"),
                }.get(k))
                if (v is not None and float(v) > float(b) + 0.5) or timed_out:
                    over_sources.append(k)
            slow_tier = bool(ocr_upgraded or front_ax_used or (p_dom is not None) or escalation.get("holo") is not None)
            tier = "slow" if (slow_tier or total_ms > cfg.fast_budget_ms) else "fast"
            latency_class = "fast" if total_ms <= cfg.fast_budget_ms else "slow"

            self._obs_count += 1
            self._counters["observations"] += 1
            self._counters["refreshes"] += 1
            self._route_counts[route] += 1
            if conflict_active:
                self._counters["conflict_observations"] += 1
                for fl in conflict["flags"]:
                    self._conflict_flags[fl] += 1
            if stale_any:
                self._counters["stale_observations"] += 1
                for s in stale_sources:
                    self._stale_sources[s] += 1
            if degraded:
                self._counters["degraded_observations"] += 1
            if escalation_active:
                self._counters["escalations"] += 1
            if sem_fresh2:
                self._counters["semantic_fresh"] += 1
            for k in ("frame", "front", "ax", "dom", "ocr", "semantic", "holo"):
                sb = sources_block.get(k) or {}
                err = sb.get("error")
                if err and not sb.get("skipped"):
                    self._source_errors[k] += 1

            # ---- 19) events (edge-triggered) --------------------------------------------
            emitted: list[dict] = []
            if changed:
                emitted.append(self._emit("frame_change", source="gate", change_score=gate.get("change_score"),
                                          seq=gate.get("seq"), daemon_gen=gate.get("daemon_gen"),
                                          frame_age_ms=frame_age, latency_ms=_r(total_ms)))
            if prev_sig is not None and struct_changed:
                prev_texts = set(self._last_obs.get("_text_tokens") or []) if self._last_obs else set()
                cur_tokens = {e.get("text") for e in fused if e.get("text")} | set(texts)
                emitted.append(self._emit("structure_change", hash=sig, prev_hash=prev_sig,
                                          added=sorted(cur_tokens - prev_texts)[:8],
                                          removed=sorted(prev_texts - cur_tokens)[:8],
                                          n_elements=len(fused), n_interactive=n_inter, n_texts=len(texts),
                                          url=url))
            if conflict_active and not self._prev_conflict:
                emitted.append(self._emit("conflict_start", score=conflict_score, flags=conflict["flags"],
                                          detail=conflict["detail"]))
            elif (not conflict_active) and self._prev_conflict:
                emitted.append(self._emit("conflict_end", score=conflict_score))
            if stale_any and not self._prev_stale:
                emitted.append(self._emit("stale_start", sources=stale_sources))
            elif (not stale_any) and self._prev_stale:
                emitted.append(self._emit("stale_end"))
            if degraded and not self._prev_degraded:
                emitted.append(self._emit("degraded_start", errors={k: (sources_block[k] or {}).get("error")
                                                                     for k in ("frame", "ax", "ocr")}))
            elif (not degraded) and self._prev_degraded:
                emitted.append(self._emit("degraded_end"))
            sem_key = (sem.get("processed"), sem.get("last_ts"))
            if sem.get("available") and sem_key != (None, None) and sem_key != self._prev_semantic_key:
                emitted.append(self._emit("semantic_update", app=sem.get("app"), state=sem.get("state"),
                                          progress=sem.get("progress"), age_ms=sem_age_ms,
                                          backend=sem.get("backend"), processed=sem.get("processed")))
            if escalation.get("triggered"):
                emitted.append(self._emit("visual_trigger", reasons=reasons, ok=True, ms=escalation.get("trigger_ms")))
            elif escalation["active"] and escalation.get("deduped"):
                emitted.append(self._emit("visual_trigger_deduped", reasons=reasons))

            self._prev_conflict = conflict_active
            self._prev_stale = stale_any
            self._prev_degraded = degraded
            if sem.get("available") and sem_key != (None, None):
                self._prev_semantic_key = sem_key
            self._last_sig = sig
            self._last_route = route
            self._pending_change = False

            latency_ms = {"total": _r(total_ms)}
            latency_ms.update({k: (None if v is None else _r(v)) for k, v in lat.items() if k != "ax_client_ms"})
            freshness_ms = {"frame": frame_age, "ax": 0 if ax_ok else None, "ocr": 0 if ocr_ok else None,
                            "dom": dom_block.get("age_ms"), "semantic": sem_age_ms}

            obs = {
                "ok": ok, "service": "perception_fusion", "version": SERVICE_VERSION,
                "seq": self._obs_count, "ts": round(ts_epoch, 4),
                "changed": changed, "forced": force, "baseline": bool(gate.get("baseline")),
                "change_score": gate.get("change_score"), "threshold": cfg.gate_threshold,
                "route": route, "tier": tier, "latency_class": latency_class,
                "degraded": degraded, "sparse": sparse, "low_quality": low_quality,
                "latency_ms": latency_ms,
                "budget": {"fast_ms": cfg.fast_budget_ms, "exceeded": bool(total_ms > cfg.fast_budget_ms),
                           "over_sources": over_sources, "per_source_ms": per_budget},
                "confidence": confidence, "coverage": coverage,
                "conflict": conflict, "stale": stale_block,
                "escalation": escalation,
                "visual": {"available": visual_available, "semantic_fresh": sem_fresh2,
                           "semantic": {"app": sem.get("app"), "state": sem.get("state"),
                                        "progress": sem.get("progress"), "age_ms": sem_age_ms,
                                        "backend": sem.get("backend"), "fresh": sem_fresh2, "stale": sem_stale2},
                           "holo": escalation.get("holo")},
                "cache": {"hit": False, "age_ms": 0.0, "ttl_ms": cfg.cache_ttl_ms,
                          "miss_reason": miss_reason},
                "elements": fused, "texts": texts,
                "n_elements": len(fused), "n_interactive": n_inter, "n_texts": len(texts),
                "counts": {"ax": ax_el_count, "ax_front": ax_front_count, "ocr": ocr_fused_count,
                           "ocr_items": n_ocr, "ocr_deduped": merge_counts.get("ocr_deduped", 0),
                           "ax_static": len(ax_statics)},
                "url": url, "title": title, "app": app_name,
                "front_app": {"name": front_name, "pid": front_pid},
                "target_pid": pid_used, "focus_divergent": focus_divergent,
                "ax_meta": {"app": ax_app, "url": ax_url, "title": ax_title, "rev": ax_res.get("rev") if ax_ok else None,
                            "truncated": ax_res.get("truncated") if ax_ok else None},
                "state": {
                    "pressed": dom_state.get("pressed") or [],
                    "inputs": dom_state.get("inputs") or [],
                    "dialogs": dom_state.get("dialogs") or [],
                    "active": dom_state.get("active") or {},
                    "dom_text": dom_state.get("text") or "",
                    "source": "dom" if dom_used else None,
                    "dom_age_ms": dom_block.get("age_ms"),
                },
                "dom": {"used": dom_used, "source": dom_block.get("source"),
                        "url": dom_block.get("url", ""), "title": dom_block.get("title", ""),
                        "age_ms": dom_block.get("age_ms")},
                "semantic": {"available": bool(sem.get("available")), "fresh": sem_fresh2, "stale": sem_stale2,
                             "soft": bool(not sem_fresh2 and not sem_stale2), "age_ms": sem_age_ms,
                             "app": sem.get("app"), "state": sem.get("state"), "progress": sem.get("progress"),
                             "backend": sem.get("backend"), "vlm_ms": sem.get("vlm_ms")},
                "sources": sources_block,
                "freshness_ms": freshness_ms,
                "budgets_ms": per_budget,
                "events": [{"seq": e["seq"], "type": e["type"]} for e in emitted],
                "metrics_seq": self._obs_count,
                "_sig": sig,
                "_text_tokens": sorted({e.get("text") for e in fused if e.get("text")} | set(texts))[:60],
            }
            self._last_obs = obs
            self._last_obs_mono = time.perf_counter()

            # metrics
            self.trackers["total"].add(total_ms, ok=ok, timeout=bool(total_ms > cfg.fast_budget_ms))
            self.trackers["refresh"].add(total_ms, ok=ok, timeout=bool(total_ms > cfg.fast_budget_ms))
            return obs

    def _cache_age_ms(self, now_mono: float | None = None) -> float:
        now = time.perf_counter() if now_mono is None else now_mono
        return max(0.0, (now - self._last_obs_mono) * 1000.0)

    def _try_cache_hit(self, gate: dict, gate_ms: float, t0: float, now_epoch: float):
        """Return (obs, None) with refreshed ages if cache is still valid, else (None, reason)."""
        cfg = self.cfg
        last = self._last_obs
        if not last:
            return None, "no_last_obs"
        age = self._cache_age_ms()
        ttl = cfg.escalation_cache_ttl_ms if (last.get("escalation") or {}).get("active") else cfg.cache_ttl_ms
        if last.get("degraded") or not last.get("ok"):
            ttl = min(ttl, cfg.escalation_cache_ttl_ms)
        if age > ttl:
            return None, "ttl_expired"
        if last.get("stale", {}).get("any"):
            return None, "stale"
        obs = copy.deepcopy(last)
        # recompute per-source ages / freshness; refuse hit if structured stale crossed
        srcs = obs.get("sources") or {}
        stale_now = []
        for k, stale_key in (("ax", "ax_stale_ms"), ("ocr", "ocr_stale_ms"), ("dom", "dom_stale_ms")):
            s = srcs.get(k)
            if not s or s.get("skipped"):
                continue
            ts = s.get("ts")
            if s.get("ok") and ts:
                a = max(0.0, (now_epoch - float(ts)) * 1000.0)
                s["age_ms"] = _r(a)
                obs["freshness_ms"][k] = s["age_ms"]
                obs["stale"]["ages_ms"][k] = s["age_ms"]
                if a > getattr(cfg, stale_key):
                    s["stale"] = True
                    stale_now.append(k)
        # DOM cache age also advances while serving from cache
        dom_s = srcs.get("dom")
        if dom_s and dom_s.get("used"):
            da = self._dom_age_ms()
            if da is not None:
                dom_s["age_ms"] = _r(da)
                dom_s["fresh"] = bool(da <= cfg.dom_fresh_ms)
                dom_s["stale"] = bool(da > cfg.dom_stale_ms)
                obs["dom"]["age_ms"] = dom_s["age_ms"]
                obs["state"]["dom_age_ms"] = dom_s["age_ms"]
                obs["freshness_ms"]["dom"] = dom_s["age_ms"]
                obs["stale"]["ages_ms"]["dom"] = dom_s["age_ms"]
                if da > cfg.dom_stale_ms and "dom" not in stale_now:
                    stale_now.append("dom")
        sem = srcs.get("semantic")
        if sem and sem.get("available"):
            a = sem.get("age_ms")
            if a is not None:
                a = float(a) + age
                sem["age_ms"] = _r(a)
                sem["fresh"] = bool(a <= cfg.semantic_fresh_ms)
                sem["soft"] = bool((not sem["fresh"]) and a <= cfg.semantic_stale_ms)
                sem["stale"] = bool(a > cfg.semantic_stale_ms)
                obs["semantic"].update({"age_ms": sem["age_ms"], "fresh": sem["fresh"],
                                        "soft": sem["soft"], "stale": sem["stale"]})
                if isinstance(obs.get("visual"), dict) and isinstance(obs["visual"].get("semantic"), dict):
                    obs["visual"]["semantic"].update({"age_ms": sem["age_ms"], "fresh": sem["fresh"],
                                                      "soft": sem["soft"], "stale": sem["stale"]})
                    obs["visual"]["semantic_fresh"] = sem["fresh"]
                    obs["visual"]["available"] = bool(sem["fresh"] or
                                                      ((obs.get("escalation") or {}).get("holo") or {}).get("ok"))
                obs["stale"]["semantic_stale"] = sem["stale"]
                obs["stale"]["ages_ms"]["semantic"] = sem["age_ms"]
                obs["freshness_ms"]["semantic"] = sem["age_ms"]
        if stale_now:
            return None, "stale:" + ",".join(stale_now)
        total_ms = (time.perf_counter() - t0) * 1000.0
        self._obs_count += 1
        self._counters["observations"] += 1
        self._counters["cache_hits"] += 1
        self._route_counts["cache:" + str(obs.get("route"))] += 1
        obs["seq"] = self._obs_count
        obs["ts"] = round(now_epoch, 4)
        obs["changed"] = False
        obs["forced"] = False
        obs["baseline"] = bool(gate.get("baseline"))
        obs["change_score"] = gate.get("change_score")
        obs["threshold"] = cfg.gate_threshold
        obs["cache"] = {"hit": True, "age_ms": _r(age), "ttl_ms": _r(ttl), "source_latency_from_cache": True}
        obs["events"] = []
        obs["latency_ms"]["total"] = _r(total_ms)
        obs["latency_ms"]["gate"] = _r(gate_ms)
        over = list((obs.get("budget") or {}).get("over_sources") or [])
        if gate_ms > cfg.gate_budget_ms + 0.5 and "gate" not in over:
            over.append("gate")
        obs["budget"] = {"fast_ms": cfg.fast_budget_ms, "exceeded": bool(total_ms > cfg.fast_budget_ms),
                         "over_sources": over, "per_source_ms": obs.get("budgets_ms") or {}}
        obs["latency_class"] = "fast" if total_ms <= cfg.fast_budget_ms else "slow"
        obs["tier"] = "cache"
        # refresh frame source block
        frame = (obs.get("sources") or {}).get("frame") or {}
        fr = dict(frame)
        fr.update({"ok": bool(gate.get("ok") and gate.get("frame_ok")), "changed": False,
                   "baseline": bool(gate.get("baseline")), "change_score": gate.get("change_score"),
                   "seq": gate.get("seq"), "daemon_gen": gate.get("daemon_gen"),
                   "frame_age_ms": gate.get("frame_age_ms"), "stream_running": gate.get("stream_running"),
                   "fps": gate.get("fps"), "ms": _r(gate_ms), "ts": round(now_epoch, 4),
                   "age_ms": gate.get("frame_age_ms"),
                   "fresh": bool(gate.get("ok") and (gate.get("frame_age_ms") is None or float(gate.get("frame_age_ms")) <= cfg.frame_fresh_ms)),
                   "stale": bool((not gate.get("ok")) or (gate.get("frame_age_ms") is not None and float(gate.get("frame_age_ms")) > cfg.frame_stale_ms)),
                   "error": gate.get("error")})
        obs.setdefault("sources", {})["frame"] = fr
        obs["freshness_ms"]["frame"] = gate.get("frame_age_ms")
        obs["metrics_seq"] = self._obs_count
        self._last_obs_mono = time.perf_counter()
        self.trackers["total"].add(total_ms, ok=True, timeout=bool(total_ms > cfg.fast_budget_ms))
        self.trackers["cache_hit"].add(total_ms, ok=True, timeout=bool(total_ms > cfg.fast_budget_ms))
        return obs, None

    # ------------------------------------------------------------------ holo health cache
    def _holo_health(self, probe_budget: float = 40.0, allow_probe: bool = True) -> dict:
        now = _now_ms()
        c = self._holo_health_cache
        if c.get("data") is not None and (now - float(c.get("mono") or 0.0)) <= self.cfg.holo_health_ttl_ms:
            return c["data"]
        if not allow_probe:
            return c.get("data") or {"ok": False, "error": "not_probed"}
        res = _budgeted("holo_health", self.sources.holo_health, probe_budget)
        if res.get("ok") is not None:
            data = {"ok": bool(res.get("ok") and res.get("model_ready", res.get("ok"))),
                    "model_ready": bool(res.get("model_ready", res.get("ok"))),
                    "ms": _r(res.get("client_ms")), "error": res.get("error")}
        else:
            data = {"ok": False, "model_ready": False, "error": "holo_probe_failed"}
        self._holo_health_cache = {"mono": now, "data": data}
        return data

    def _safari_pid_cached(self):
        try:
            return self.sources.safari_pid() if hasattr(self.sources, "safari_pid") else None
        except Exception:
            return None

    def _looks_like_safari(self) -> bool:
        return bool(self._safari_pid_cached())

    # ------------------------------------------------------------------ optional helpers
    def semantic_trigger_now(self) -> dict:
        tr = _budgeted("semantic_trigger", self.sources.semantic_trigger, self.cfg.trigger_budget_ms)
        self.trackers["semantic_trigger"].add(tr.get("client_ms", 0.0), ok=bool(tr.get("ok")),
                                              timeout=bool(tr.get("timeout")))
        return tr

    def visual_fallback(self, *, target: str | None = None, timeout_ms: float = 8000.0,
                        backend: str = "auto") -> dict:
        """Opt-in slow fallback: direct VLM semantic (+ optional grounding) on the current frame."""
        img = None
        try:
            img = self.sources.frame_bytes()
        except Exception:
            img = None
        out = {"ts": round(time.time(), 4), "frame_bytes": len(img) if img else 0}
        if hasattr(self.sources, "vlm_semantic"):
            t0 = time.perf_counter()
            r = _budgeted("vlm_semantic", lambda: self.sources.vlm_semantic(img, timeout_ms / 1000.0, backend), timeout_ms)
            out["semantic"] = r
            out["ms"] = _r((time.perf_counter() - t0) * 1000.0)
        if target and hasattr(self.sources, "holo_ground"):
            h = _budgeted("holo_ground", lambda: self.sources.holo_ground(target, img), self.cfg.holo_budget_ms)
            out["ground"] = {k: h.get(k) for k in ("ok", "x", "y", "found", "ms", "backend", "error", "client_ms")}
            self.trackers["holo"].add(h.get("client_ms", 0.0), ok=bool(h.get("ok")), timeout=bool(h.get("timeout")))
        return out

    # ------------------------------------------------------------------ prompt text
    def prompt_text(self, obs: dict | None = None, max_elements: int = 14, **kw) -> str:
        return obs_to_prompt_text(obs if obs is not None else (self._last_obs or {}), max_elements=max_elements, **kw)

    # ------------------------------------------------------------------ metrics
    def metrics(self) -> dict:
        with self._state_lock:
            c = dict(self._counters)
            obs_n = max(1, int(c.get("observations", 0)))
            hits = int(c.get("cache_hits", 0))
            refresh = int(c.get("refreshes", 0))
            lat = {k: t.stats() for k, t in self.trackers.items()}
            cache_stats = lat.get("cache_hit") or {}
            refresh_stats = lat.get("refresh") or {}
            return {
                "service": "perception_fusion", "version": SERVICE_VERSION,
                "uptime_s": _r(time.perf_counter() - self._started_mono, 1),
                "observations": c.get("observations", 0),
                "cache_hits": hits, "refreshes": refresh,
                "cache_hit_rate": _r(hits / obs_n, 3),
                "cache_misses": c.get("cache_misses", 0),
                "cache_miss_reasons": dict(self._cache_miss_reasons),
                "routes": dict(self._route_counts),
                "gate": {"checks": c.get("gate_checks", 0), "change_events": c.get("gate_change_events", 0),
                         "threshold": self.cfg.gate_threshold},
                "latency_ms": lat,
                "cache_hit_latency_ms": {k: cache_stats.get(k) for k in ("p50", "p90", "p95", "max", "count")},
                "refresh_latency_ms": {k: refresh_stats.get(k) for k in ("p50", "p90", "p95", "p99", "max", "count")},
                "conflict": {"observations": c.get("conflict_observations", 0),
                             "rate": _r(c.get("conflict_observations", 0) / obs_n, 3),
                             "flags": dict(self._conflict_flags)},
                "stale": {"observations": c.get("stale_observations", 0),
                          "rate": _r(c.get("stale_observations", 0) / obs_n, 3),
                          "sources": dict(self._stale_sources)},
                "escalations": {"observations": c.get("escalations", 0),
                                "triggered": c.get("visual_escalations", 0),
                                "triggers_sent": c.get("semantic_triggers", 0),
                                "reasons": dict(self._escalation_reasons)},
                "degraded_observations": c.get("degraded_observations", 0),
                "semantic_fresh_observations": c.get("semantic_fresh", 0),
                "ocr_upgrades": c.get("ocr_upgrades", 0),
                "source_errors": dict(self._source_errors),
                "budget": {"fast_ms": self.cfg.fast_budget_ms,
                           "total_over_budget": (self.trackers["total"].over_budget),
                           "cache_hit_over_budget": (self.trackers["cache_hit"].over_budget),
                           "refresh_over_budget": (self.trackers["refresh"].over_budget)},
                "budgets_ms": {k: v.budget_ms for k, v in self.trackers.items()},
                "event_seq": self._event_seq,
                "pending_events": len(self._events),
                "last_route": self._last_route,
            }

    def reset_metrics(self):
        with self._state_lock:
            self._counters.clear()
            self._route_counts.clear()
            self._conflict_flags.clear()
            self._escalation_reasons.clear()
            self._stale_sources.clear()
            self._source_errors.clear()
            self._cache_miss_reasons.clear()
            for t in self.trackers.values():
                t.__init__(t.budget_ms, t.samples.maxlen or 600)


# ------------------------------------------------------------------------------------
# Pure helpers used above
# ------------------------------------------------------------------------------------
def _dom_state(d: dict) -> dict:
    if not d:
        return {}
    return {
        "pressed": [str(x) for x in (d.get("pressed") or [])][:6],
        "inputs": d.get("inputs") or [],
        "dialogs": [str(x) for x in (d.get("dialogs") or [])][:2],
        "active": d.get("active") or {},
        "text": str(d.get("text") or "")[:400],
    }


def _compute_conflict(cfg: FusionConfig, *, ax_url, dom_url, ax_texts, ocr_texts, ocr_is_fast,
                      ax_ok, ocr_ok, ax_els, texts, dom_state, dom_used, sem,
                      front_name, focus_divergent, stagnant) -> dict:
    flags: list[str] = []
    detail: dict = {}
    score = 0.0

    # 1) AX URL vs DOM URL (both from Safari) -- strongest structural disagreement
    if ax_url and dom_url and _norm_url(ax_url) != _norm_url(dom_url):
        flags.append("url_mismatch")
        score += 0.45
        detail["url_mismatch"] = {"ax": str(ax_url)[:120], "dom": str(dom_url)[:120]}

    # 2) AX text vs OCR text disagreement
    ov = text_overlap_score(ax_texts, ocr_texts) if (len(ax_texts) >= 2 and len(ocr_texts) >= 2) else None
    if ov is not None:
        detail["ax_ocr_overlap"] = _r(ov, 3)
        if ov < cfg.min_ax_ocr_overlap:
            flags.append("ax_ocr_mismatch")
            score += 0.35 if not ocr_is_fast else 0.25
            detail["ax_ocr_mismatch"] = {"overlap": _r(ov, 3), "n_ax": len(ax_texts), "n_ocr": len(ocr_texts),
                                          "ocr_fast": bool(ocr_is_fast)}

    # 3) semantic app vs current front app (only while semantic is still meaningful)
    sem_app = str(sem.get("app") or "").strip() if sem.get("available") else ""
    sem_age = sem.get("age_ms")
    if sem_app and front_name and sem_age is not None and float(sem_age) <= cfg.semantic_stale_ms:
        if not app_names_compatible(sem_app, front_name):
            flags.append("semantic_app_mismatch")
            w = 0.16 if float(sem_age) <= cfg.semantic_fresh_ms else 0.06
            score += w
            detail["semantic_app_mismatch"] = {"semantic": sem_app, "front": front_name,
                                               "age_ms": sem_age, "weight": w}

    # 4) pixels changed repeatedly while structure identical
    if stagnant >= 1:
        flags.append("structure_stagnant")
        w = 0.18 * min(2, int(stagnant))
        score += w
        detail["structure_stagnant"] = {"count": int(stagnant), "weight": w}

    # 5) DOM dialog not seen in AX/OCR structure
    dialogs = (dom_state or {}).get("dialogs") or []
    if dom_used and dialogs and not _dialog_mentioned(ax_els, texts):
        flags.append("dialog_unseen_by_structure")
        score += 0.12
        detail["dialog_unseen_by_structure"] = {"dialogs": [str(x)[:60] for x in dialogs[:2]]}

    # 6) front app differs from explicit target (focus stole / cross-app modal)
    if focus_divergent:
        flags.append("focus_divergence")
        score += 0.15
        detail["focus_divergence"] = {"target_pid": None, "note": "front app != target_pid"}

    score = min(1.0, score)
    return {"score": _r(score, 3), "active": bool(score >= cfg.conflict_threshold),
            "flags": flags, "detail": detail}


def _normalize_semantic(sem_res: dict, cfg: FusionConfig, now_epoch: float) -> dict:
    out = {"available": False, "app": "", "state": "", "progress": "", "backend": None,
           "age_ms": None, "fresh": False, "soft": False, "stale": True,
           "processed": None, "change_events": None, "vlm_ms": None, "ttft_ms": None, "last_ts": None}
    if not isinstance(sem_res, dict) or not sem_res.get("ok"):
        return out
    out["available"] = True
    out["app"] = str(sem_res.get("app") or "")[:80]
    out["state"] = str(sem_res.get("state") or "")[:240]
    out["progress"] = str(sem_res.get("progress") or "")[:160]
    out["backend"] = sem_res.get("backend")
    out["processed"] = sem_res.get("processed")
    out["change_events"] = sem_res.get("change_events")
    out["vlm_ms"] = sem_res.get("vlm_ms")
    out["ttft_ms"] = sem_res.get("ttft_ms")
    out["last_ts"] = sem_res.get("last_ts")
    age = sem_res.get("age_ms")
    if age is None and out["last_ts"]:
        age = max(0.0, (now_epoch - float(out["last_ts"])) * 1000.0)
    if age is None:
        out["fresh"] = False
        out["stale"] = True
        out["soft"] = False
        return out
    age = float(age)
    out["age_ms"] = _r(age)
    out["fresh"] = bool(age <= cfg.semantic_fresh_ms)
    out["soft"] = bool(not out["fresh"] and age <= cfg.semantic_stale_ms)
    out["stale"] = bool(age > cfg.semantic_stale_ms)
    return out


# =====================================================================================
# Prompt rendering (compact, mirrors real_mac_live_agent_fast.observation_text)
# =====================================================================================
def obs_to_prompt_text(obs: dict, max_elements: int = 14, *, include_dom: bool = True,
                       include_video: bool = True, include_state: bool = True) -> str:
    els = (obs or {}).get("elements") or []
    lines = []
    for e in els[:max_elements]:
        t = " ".join(str(e.get("text") or "").split())[:56]
        role = str(e.get("role") or "text")
        flags = []
        if e.get("selected"):
            flags.append("selected")
        if e.get("checked"):
            flags.append("checked")
        if e.get("focused"):
            flags.append("focused")
        if e.get("enabled") is False:
            flags.append("disabled")
        val = str(e.get("value") or "").strip()
        if val and val != t:
            flags.append("value=" + val[:40])
        suffix = (" [" + ", ".join(flags) + "]") if flags else ""
        lines.append(f'{e.get("id", "?")}:{role} "{t}"{suffix}')
    out = "Screen:\n" + "\n".join(lines)
    if include_state:
        parts = []
        st = (obs or {}).get("state") or {}
        if st.get("pressed"):
            parts.append("selected=[" + ", ".join(str(x) for x in st["pressed"][:6]) + "]")
        if st.get("dialogs"):
            parts.append("dialog=[" + " | ".join(str(x)[:60] for x in st["dialogs"][:2]) + "]")
        labels = {" ".join(str(e.get("text") or "").split()).lower() for e in els}
        status = [str(t) for t in (obs or {}).get("texts") or []
                  if str(t).strip().lower() not in labels and is_status_text(t)][:6]
        if status:
            parts.append(" | ".join(status))
        if parts:
            out += "\nState: " + "; ".join(parts)
    if include_dom:
        dom = (obs or {}).get("dom") or {}
        if dom.get("used"):
            st = (obs or {}).get("state") or {}
            parts = []
            if st.get("inputs"):
                vals = []
                for it in st["inputs"][:6]:
                    if isinstance(it, dict):
                        extra = ("*" if it.get("checked") else "") + ("(disabled)" if it.get("disabled") else "")
                        vals.append(f"{it.get('id', 'input')}={str(it.get('value') or '')!r}{extra}")
                if vals:
                    parts.append("inputs=[" + ", ".join(vals) + "]")
            act = st.get("active") or {}
            if act.get("id") and act.get("tag") not in (None, "BODY"):
                parts.append(f"focus={act.get('tag', '')}#{act.get('id', '')}")
            if parts:
                out += "\nDOM: " + "; ".join(parts)[:240]
    if include_video:
        sem = (obs or {}).get("semantic") or {}
        if sem.get("fresh") and sem.get("state"):
            app = str(sem.get("app") or "").strip()
            st = str(sem.get("state") or "").strip()
            out += "\nVideo: " + ((f"{app}: {st}" if app else st)[:140])
    return out + "\nNext action? JSON only."


# =====================================================================================
# Optional HTTP micro-service
# =====================================================================================
class PerceptionFusionServer:
    """Tiny read-mostly HTTP wrapper: /observe /events(SSE) /metrics /health /trigger."""

    def __init__(self, router: PerceptionRouter, host: str | None = None, port: int | None = None):
        self.router = router
        self.host = host or router.cfg.host
        self.port = int(port if port is not None else router.cfg.port)
        self._httpd = None
        self._thread = None
        self._stop = threading.Event()

    def _handler(self):
        router = self.router
        stop = self._stop

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def _send(self, code, ctype, body: bytes):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, obj, code=200):
                self._send(code, "application/json; charset=utf-8",
                           json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode())

            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                q = urllib.parse.parse_qs(parsed.query)
                def flag(name, default=False):
                    if name not in q:
                        return default
                    return str(q[name][-1]).lower() in ("1", "true", "yes", "on")
                def qint(name):
                    try:
                        return int(q[name][-1]) if name in q else None
                    except Exception:
                        return None
                if path == "/health":
                    last = router._last_obs or {}
                    self._json({"ok": True, "service": "perception_fusion", "version": SERVICE_VERSION,
                                "observations": router._obs_count, "last_route": last.get("route"),
                                "last_ok": last.get("ok"), "cache_hit": (last.get("cache") or {}).get("hit")})
                    return
                if path == "/metrics":
                    self._json(router.metrics())
                    return
                if path == "/observe":
                    dom = q["dom"][-1] if "dom" in q else "auto"
                    if dom in ("1", "true", "yes"):
                        dom = "sync"
                    elif dom in ("0", "false", "no", "none"):
                        dom = "off"
                    try:
                        obs = router.observe(
                            force=flag("fresh", False),
                            target_pid=qint("target_pid") or qint("pid"),
                            allow_ocr=not flag("no_ocr", False) and (q.get("ocr", ["1"])[-1].lower() not in ("0", "false", "no")),
                            allow_dom=dom,
                            allow_slow_ocr=q.get("slow_ocr", ["1"])[-1].lower() not in ("0", "false", "no"),
                            allow_front_ax=q.get("front_ax", ["1"])[-1].lower() not in ("0", "false", "no"),
                            allow_visual_trigger=q.get("trigger", ["1"])[-1].lower() not in ("0", "false", "no"),
                            allow_holo=flag("holo", False),
                            target=(q["target"][-1] if "target" in q else None),
                        )
                        if flag("prompt", False):
                            txt = obs_to_prompt_text(obs, max_elements=qint("max_elements") or 14)
                            self._send(200, "text/plain; charset=utf-8", txt.encode())
                        else:
                            self._json(obs)
                    except Exception as e:  # noqa: BLE001
                        self._json({"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}, 500)
                    return
                if path == "/events":
                    if flag("once", False):
                        n = qint("n") or 200
                        self._json({"ok": True, "events": router.drain_events(n)})
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    last_ping = time.time()
                    try:
                        while not stop.is_set():
                            evs = router.drain_events(50)
                            for ev in evs:
                                self.wfile.write(("data: " + json.dumps(ev, ensure_ascii=False) + "\n\n").encode())
                            if evs:
                                self.wfile.flush()
                            elif time.time() - last_ping >= 1.0:
                                self.wfile.write(b": ping\n\n")
                                self.wfile.flush()
                                last_ping = time.time()
                            time.sleep(0.08)
                    except Exception:
                        pass
                    return
                if path == "/frame.jpg":
                    img = router.sources.frame_bytes() if hasattr(router.sources, "frame_bytes") else None
                    if img:
                        self._send(200, "image/jpeg", img)
                    else:
                        self._json({"ok": False, "error": "no frame"}, 503)
                    return
                if path == "/":
                    self._send(200, "text/plain; charset=utf-8",
                               b"perception_fusion: /health /observe /events /metrics /frame.jpg\n")
                    return
                self._json({"ok": False, "error": "not found"}, 404)

            def do_POST(self):
                path = urllib.parse.urlparse(self.path).path
                if path in ("/trigger", "/semantic/trigger"):
                    tr = router.semantic_trigger_now()
                    self._json({"ok": bool(tr.get("ok")), "result": tr})
                    return
                self._json({"ok": False, "error": "not found"}, 404)

        return Handler

    def start(self):
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._handler())
        self._httpd.daemon_threads = True
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True, name="pf-http")
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None


# =====================================================================================
# CLI
# =====================================================================================
def _print_json(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Skydive Live perception fusion router")
    ap.add_argument("--once", action="store_true", help="print one fused observation")
    ap.add_argument("--fresh", action="store_true", help="force refresh (bypass gate cache)")
    ap.add_argument("--pid", type=int, default=None, help="target pid (e.g. Safari); default front app")
    ap.add_argument("--dom", choices=["auto", "sync", "off"], default="auto")
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--no-slow-ocr", action="store_true")
    ap.add_argument("--no-front-ax", action="store_true")
    ap.add_argument("--no-trigger", action="store_true")
    ap.add_argument("--holo", action="store_true")
    ap.add_argument("--target", default=None, help="grounding target text for Holo fallback")
    ap.add_argument("--prompt", action="store_true", help="print compact controller prompt text")
    ap.add_argument("--watch", action="store_true", help="watch event-driven change signals")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--poll-ms", type=float, default=45.0)
    ap.add_argument("--no-peek", action="store_true", help="poll gate instead of peek wait_change")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--metrics", action="store_true")
    a = ap.parse_args(argv)

    cfg = FusionConfig()
    if a.host:
        cfg.host = a.host
    if a.port:
        cfg.port = a.port
    router = PerceptionRouter(cfg)

    if a.serve:
        srv = PerceptionFusionServer(router, a.host, a.port).start()
        print(f"[perception-fusion] serving http://{srv.host}:{srv.port}/ (observe/events/metrics/health)", flush=True)
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            srv.stop()
        return 0

    if a.watch:
        deadline = time.time() + max(0.1, a.seconds)
        n = 0
        try:
            while time.time() < deadline:
                left_ms = int(min(2000, max(20, (deadline - time.time()) * 1000)))
                ev = router.wait_for_change(timeout_ms=left_ms, prefer_peek=not a.no_peek, poll_ms=a.poll_ms)
                if ev.get("changed"):
                    n += 1
                    print(json.dumps({"watch_event": n, **ev}, ensure_ascii=False), flush=True)
        except KeyboardInterrupt:
            pass
        _print_json({"watch_seconds": a.seconds, "events": n, "metrics": router.metrics()})
        return 0

    if a.metrics:
        _print_json(router.metrics())
        return 0

    obs = router.observe(force=a.fresh or True, target_pid=a.pid, allow_ocr=not a.no_ocr,
                         allow_dom=a.dom, allow_slow_ocr=not a.no_slow_ocr,
                         allow_front_ax=not a.no_front_ax, allow_visual_trigger=not a.no_trigger,
                         allow_holo=a.holo, target=a.target)
    if a.prompt:
        print(obs_to_prompt_text(obs, max_elements=14))
    else:
        _print_json(obs)
    return 0 if obs.get("ok") else 2


# Integration plan for real_mac_live_agent_fast.py (not applied; owned by another track):
INTEGRATION_NOTES = """
1. Construct once per task/run: `router = PerceptionRouter(FusionConfig(logical_w=sw, logical_h=sh,
   ax_min_y=170))` (170 mirrors fast agent's page-only filter; for generic apps use 0).
2. In the step loop replace `perceive(safari_pid, sw, sh, cfg)` with
   `obs = router.observe(target_pid=safari_pid, allow_dom="auto", force=after_action)`.  On an
   unchanged screen this hits the gate cache in ~3-8 ms; after an action pass force=True (or call
   `router.wait_for_change(timeout_ms=...)` and force only when changed).
3. Convert `obs["elements"]` into `Element` objects directly: fields id/role/text/x/y/w/h/source/
   conf/focused/selected/checked/value/enabled/desc already match skydive_pipeline.som.Element.
   IMPORTANT: AX elements carry `axd_id` (original skydive_axd cache id for this dump/rev) and
   `ref="axd:<pid>:<axd_id>"`.  Fused `id` is a display id; do not pass it to axd.press for OCR
   elements.  For AX elements call `c.press(safari_pid, el["axd_id"], rev=obs["ax_meta"]["rev"])`
   or use el.cx/el.cy coordinates; any new dump invalidates prior axd_ids (existing retry covers it).
4. Observation text: `obs_to_prompt_text(obs, max_elements=14)` already produces Screen/State/DOM/
   Video lines in the same format as `observation_text(...)` + `dom_summary(...)` +
   `video_semantic_context()`.  Replace the manual `vctx`/`ds` appends; Video is emitted only when
   `obs["semantic"]["fresh"]` (and prefer it when obs["sparse"] or route contains "ocr").
5. Fast-path fallbacks now automatic: AX timeout/empty -> OCR-fast (parallel) -> accurate OCR
   (tier-2, ~250-450 ms) when sparse/low-quality -> front-app AX when focus diverged on sparse ->
   semantic daemon trigger + Holo (:18100, only if /health model_ready; never auto-starts) when
   sparse/stale/conflict/stagnant.  Set allow_holo=True + target=<semantic target> only on the slow
   recovery path where a 1-3 s wait is acceptable.
6. Replace local `refresh_dom_async/current_dom` with `router.start_dom_async()` / obs["state"]
   (dialogs/inputs/pressed) + obs["dom"]["used"]; url mismatch is scored into obs["conflict"].
7. Latency reporting: record `obs["latency_ms"]`, `obs["route"]`, `obs["tier"]`, `obs["cache"]["hit"]`
   in each step; use `router.metrics()` for p50/p90/p95 by source and cache-hit rate (gap #4).
8. For verification after "done": `router.observe(force=True, target_pid=safari_pid)` and verify on
   fresh obs["texts"] + obs["state"]["dom_text"] (avoids stale cache).
9. Optional cross-process: `python3 perception_fusion.py --serve --port 18102`; GET
   `/observe?pid=<safari_pid>&fresh=1`, `/events` SSE, `/metrics`.  Single-flight router keeps one
   shared gate/cache/history across UI, voice and controller.
10. AX cold-cache caveat measured live: first dump after window/tree change ~180-600 ms, warm
    dumps ~4-7 ms.  Keep the existing page-ready warm loop (it warms axd) and rely on 70 ms
    ax_budget_ms + OCR fallback otherwise.  First OCR-fast call may be ~65-200 ms under daemon
    contention, warm ~32-40 ms.
"""


if __name__ == "__main__":
    sys.exit(main())