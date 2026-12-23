#!/usr/bin/env python3
"""continuous_video_v6.py — continuous screen video -> fast path -> action decision loop (prototype).

Track: CLOSED-LOOP CONTINUOUS VIDEO PERCEPTION -> FAST PATH -> ACTION, LOW LATENCY.
This prototype composes the pieces already in the product / hard-test stack (read-only reuse,
no product service is restarted, no CGEvent/AX action is ever executed here):

  * frames:  GET http://127.0.0.1:8898/frame.jpg (read-only poll of the existing live stream;
             same source as hard_tests/mario_rhythm/screens.py PollJpegSource) OR local frames
             (ListSource / DirSource replay at a chosen fps)
  * gate:    cheap frame-change gate — raw-byte BLAKE2b duplicate hash -> 48x27 grayscale diff
             (canonical `perception_fusion.ChangeGateScorer` math, threshold 4.5, level 14) ->
             64-bit dHash Hamming distance -> changed-cell ROI bbox (normalized + pixel)
  * fast:    only on change/baseline: RGB decode -> generic ROI/scene features (edges, bright /
             dark / saturation ratios, 64-bin color histogram + scene delta) + game-aware CV when
             a calibrated game canvas is detected (cvlib.detect_rhythm / detect_mario, the same
             <15 ms/frame detectors used by the hard tests) -> policy -> action decision
  * slow:    HEDGED / ASYNC only; never required for the fast decision:
               - MockSlowVLM (deterministic latency/failure model, for bench/tests)
               - CachedSemanticVLM (read-only cache of the running video_semantic_daemon :18094)
               - VisionClientVLM (optional real Basalt / Splash / local-Holo call, explicit opt-in)
               - OCR: PeekOCRBackend (existing skydive-peek daemon, from_stream or ocr_file) or
                 FakeOCRBackend; async by default, optional bounded sync
             slow results are coalesced (1 in-flight), change-gated, and only attached to frames
             of the same screen epoch; when they arrive while the screen is unchanged they enrich
             the reused decision at gate cost.
  * budget:  every frame produces a decision inside `budget_ms` (default 50 ms). Slow tiers never
             block beyond `hedge_wait_ms` and the remaining budget (bounded waits reserve
             `timer_slack_ms` for OS timer/sleep overshoot); if no slow result is available the
             decision is emitted as an explicit fast fallback (`hedge="fallback_fast"`).
  * metrics: frame-recv -> action-decision latency (p50/p90/p95/p99/max = tail), cold vs warm,
             change-gate stats (changed/unchanged/exact-dup/scene-cut, score, ROI cells, hamming),
             hedge outcomes, fallback/budget overrun counts, slow/OCR backend stats.

Public API
----------
    cfg = EngineConfig(budget_ms=50.0, hedge_wait_ms=0.0)
    slow = SlowTier(MockSlowVLM(latency_ms=120.0))          # or CachedSemanticVLM(:18094), or None
    ocr = OCRWorker(PeekOCRBackend(fast=True)) if ... else None
    engine = ContinuousVideoEngine(cfg, slow=slow, ocr=ocr, policy=default_policy)
    loop = ContinuousVideoLoop(LiveStreamSource("http://127.0.0.1:8898"), engine, target_fps=30.0)
    loop.run(duration_s=10.0, on_decision=...)
    print(engine.metrics())

CLI
---
    python continuous_video_v6.py --once [--json]
    python continuous_video_v6.py --watch --seconds 10 [--metrics]
    python continuous_video_v6.py --serve --port 18106 [--source live|dir]  # optional daemon

Product integration (design only; no product file is edited by this prototype)
--------------------------------------------------------------------------------
See CONTINUOUS_VIDEO_V6_REPORT.md.  Short version: opt-in env flag `SKYDIVE_CONT_VIDEO_V6=1`
(default off) would start this module as an optional daemon on 127.0.0.1:18106 (like
video_semantic_daemon on :18094) and/or embed `ContinuousVideoEngine` in the controller process.
The fast controller reads the latest decision via `:18106/state` (in-memory, sub-ms) instead of
calling the VLM; slow VLM/OCR stay off the control path.  Nothing is applied here.

Honest limits
-------------
* No 30 fps token-streaming claim: VLM/OCR are change-gated and async; on an unchanged screen
  they are not called.  The fast path is pixel/hash/CV only (descriptor heuristics, not semantics).
* Game CV is calibrated to the hard-test game canvas (magenta border); generic screens get ROI /
  edge / colour / scene-delta descriptors, not grounding.
* `frame_to_action_ms` is receive -> decision (dry-run dict); no CGEvent/AX action is executed.
  `content_to_action_ms_est` adds /status frame_age + shot time and is an estimate only.
* Slow VLM quality is not evaluated here; MockSlowVLM models latency/failure only, the real slow
  source in the live bench is the cached :18094 state (read-only).  An empty/unparsed daemon
  semantic (app and state both blank) is treated as missing, never attached as if valid.
* `changed_events` in metrics excludes the first-frame baseline; `changed_frames_incl_baseline`
  includes it. Unchanged frames are split into `reuse_exact_dup` (raw-byte hash hit, no decode)
  and `reuse_gray_unchanged` (48x27 gray diff below threshold).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass, field, asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np
from PIL import Image

PIPELINE_DIR = Path(__file__).resolve().parent
SCRATCH_DIR = Path(os.environ.get("SKYDIVE_SCRATCH", str(PIPELINE_DIR.parent)))
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

# Reuse the product's canonical change-gate scorer and latency tracker (read-only import).
from perception_fusion import ChangeGateScorer, LatencyTracker  # noqa: E402

SERVICE_VERSION = "6.0-proto"
DEFAULT_STREAM_URL = "http://127.0.0.1:8898"
DEFAULT_SEMANTIC_URL = "http://127.0.0.1:18094"
DEFAULT_STATE_PORT = 18106
GATE_W, GATE_H = 48, 27
HASH_W, HASH_H = 9, 8  # dHash -> 8*8 = 64 bits


# =====================================================================================
# Small stats / timing helpers
# =====================================================================================
def pct(xs, q: float):
    """Linear-interpolated percentile (same interpolation as latency_bench.py)."""
    vals = sorted(float(x) for x in xs if x is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return round(vals[0], 3)
    k = (len(vals) - 1) * (q / 100.0)
    lo, hi = int(k), min(len(vals) - 1, int(k) + 1)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 3)


def ms_stats(xs, budget_ms: float | None = None) -> dict:
    vals = [float(x) for x in xs if x is not None]
    if not vals:
        return {"n": 0, "p50": None, "p90": None, "p95": None, "p99": None, "tail_p99": None,
                "tail_max": None, "max": None, "min": None, "mean": None,
                "budget_ms": budget_ms, "over_budget": 0, "over_budget_rate": 0.0}
    s = sorted(vals)
    over = sum(1 for v in s if budget_ms is not None and v > budget_ms)
    return {
        "n": len(s),
        "p50": pct(s, 50), "p90": pct(s, 90), "p95": pct(s, 95), "p99": pct(s, 99),
        "tail_p99": pct(s, 99), "tail_max": round(s[-1], 3),
        "max": round(s[-1], 3), "min": round(s[0], 3), "mean": round(sum(s) / len(s), 3),
        "budget_ms": budget_ms, "over_budget": over,
        "over_budget_rate": round(over / len(s), 4),
    }


def tracker_stats(t: LatencyTracker | None) -> dict | None:
    if t is None:
        return None
    s = t.stats()
    s["tail"] = {"p99": s.get("p99"), "max": s.get("max")}
    n = max(1, int(s.get("count") or 0))
    s["over_budget_rate"] = round(float(s.get("over_budget") or 0) / n, 4)
    return s


def _r(x, n: int = 3):
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return None
        return round(v, n)
    except Exception:
        return None


# =====================================================================================
# Frame container + sources
# =====================================================================================
@dataclass
class RawFrame:
    seq: int
    jpeg: bytes
    t_recv: float                 # time.perf_counter() right after acquisition
    t_wall: float                 # time.time()
    path: str | None = None       # local path (enables PeekClient.ocr_file in replay)
    label: str | None = None
    source_seq: int | None = None  # hub seq from /status (live)
    frame_age_ms: float | None = None
    stream_shot_ms: float | None = None
    stream_status: dict | None = None


class ListSource:
    """Deterministic local frame replay (bytes / paths / dicts), optional fps pacing and loop."""

    def __init__(self, frames: Iterable, *, loop: bool = False, labels: list[str] | None = None):
        self._items = list(frames)
        self.loop = bool(loop)
        self.labels = labels
        self._idx = 0
        self._seq = 0
        self.exhausted = len(self._items) == 0
        self.errors = 0
        self.last_error = None

    def __len__(self):
        return len(self._items)

    def _resolve(self, item, idx: int):
        path = None
        label = self.labels[idx] if self.labels and idx < len(self.labels) else None
        source_seq = None
        frame_age_ms = None
        if isinstance(item, RawFrame):
            data = item.jpeg
            path = item.path
            label = item.label or label
            source_seq = item.source_seq
            frame_age_ms = item.frame_age_ms
        elif isinstance(item, dict):
            path = item.get("path")
            data = item.get("jpeg")
            if data is None and path is not None:
                data = Path(path).read_bytes()
            label = item.get("label", label)
            source_seq = item.get("source_seq")
            frame_age_ms = item.get("frame_age_ms")
        elif isinstance(item, (str, os.PathLike)):
            path = str(item)
            data = Path(path).read_bytes()
        else:
            data = item
        if data is None:
            raise ValueError(f"frame item {idx} has no bytes")
        return bytes(data), path, label, source_seq, frame_age_ms

    def get(self) -> RawFrame | None:
        if not self._items:
            self.exhausted = True
            return None
        if self._idx >= len(self._items):
            if self.loop:
                self._idx = 0
            else:
                self.exhausted = True
                return None
        idx = self._idx
        try:
            data, path, label, source_seq, frame_age_ms = self._resolve(self._items[idx], idx)
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            self.last_error = f"{type(e).__name__}: {e}"[:200]
            self._idx += 1
            return None
        self._idx += 1
        t_recv = time.perf_counter()
        raw = RawFrame(seq=self._seq, jpeg=data, t_recv=t_recv, t_wall=time.time(),
                       path=path, label=label, source_seq=source_seq, frame_age_ms=frame_age_ms)
        self._seq += 1
        return raw


class DirSource(ListSource):
    """Replay all image files (sorted) in a local directory."""

    def __init__(self, directory: str | os.PathLike, *, exts=(".jpg", ".jpeg", ".png"),
                 loop: bool = False, limit: int | None = None):
        d = Path(directory)
        paths = [p for p in sorted(d.iterdir()) if p.is_file() and p.suffix.lower() in exts]
        if limit:
            paths = paths[:limit]
        super().__init__([str(p) for p in paths], loop=loop, labels=[p.name for p in paths])


class LiveStreamSource:
    """Read-only poller of the existing live stream /frame.jpg (+ occasional /status).

    Mirrors hard_tests/mario_rhythm/screens.py PollJpegSource: tight GET of the hub's latest
    JPEG; /status supplies hub seq + daemon frame age + shot latency for the content-age
    estimate.  Never triggers captures or changes any service state.
    """

    def __init__(self, base_url: str = DEFAULT_STREAM_URL, *, timeout: float = 1.5,
                 status_every_s: float = 0.5):
        self.base = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.status_every_s = float(status_every_s)
        self._seq = 0
        self.errors = 0
        self.exhausted = False
        self.last_error = None
        self._status: dict = {}
        self._status_wall = 0.0
        self._status_ms: float | None = None
        self.status_fetches = 0
        self.status_errors = 0

    # -- read-only helpers ---------------------------------------------------------
    @staticmethod
    def _get(url: str, timeout: float) -> bytes:
        req = urllib.request.Request(url, headers={"Cache-Control": "no-store"})
        with urllib.request.urlopen(req, timeout=max(0.05, float(timeout))) as r:
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}")
            return r.read()

    def refresh_status(self) -> dict | None:
        t0 = time.perf_counter()
        try:
            raw = self._get(self.base + "/status", self.timeout)
            st = json.loads(raw.decode("utf-8", "ignore"))
            if not isinstance(st, dict):
                raise ValueError("bad status json")
            self._status = st
            self._status_wall = time.time()
            self._status_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.status_fetches += 1
            return st
        except Exception as e:  # noqa: BLE001
            self.status_errors += 1
            self.last_error = f"status:{type(e).__name__}: {e}"[:200]
            return None

    def status_snapshot(self) -> dict:
        return dict(self._status or {})

    def status_age_ms(self) -> float | None:
        if not self._status_wall:
            return None
        return round((time.time() - self._status_wall) * 1000.0, 2)

    def get(self) -> RawFrame | None:
        # Refresh /status BEFORE issuing the frame GET so t_recv stays clean.
        if (not self._status_wall) or (time.time() - self._status_wall >= self.status_every_s):
            self.refresh_status()
        try:
            data = self._get(self.base + "/frame.jpg", self.timeout)
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            self.last_error = f"frame:{type(e).__name__}: {e}"[:200]
            return None
        t_recv = time.perf_counter()
        t_wall = time.time()
        st = self._status or {}
        last_shot = st.get("last_shot") if isinstance(st.get("last_shot"), dict) else {}
        shot_ms = last_shot.get("wall_ms")
        if shot_ms is None:
            shot_ms = st.get("shot_ms_p50")
        try:
            frame_age = float(st["frame_age_ms"]) if st.get("frame_age_ms") is not None else None
        except Exception:
            frame_age = None
        try:
            source_seq = int(st["seq"]) if st.get("seq") is not None else None
        except Exception:
            source_seq = None
        raw = RawFrame(
            seq=self._seq, jpeg=data, t_recv=t_recv, t_wall=t_wall,
            source_seq=source_seq, frame_age_ms=frame_age,
            stream_shot_ms=(float(shot_ms) if shot_ms is not None else None),
            stream_status={k: st.get(k) for k in (
                "ok", "seq", "width", "height", "fps", "frame_age_ms", "shot_ms_p50",
                "daemon_gen", "stream_running", "errors") if k in st},
        )
        self._seq += 1
        return raw

    def close(self):
        return None


# =====================================================================================
# Change gate: raw hash -> 48x27 gray diff -> dHash -> ROI bbox
# =====================================================================================
@dataclass
class GateConfig:
    width: int = GATE_W
    height: int = GATE_H
    threshold: float = 4.5          # canonical score threshold (video_semantic_daemon / fusion)
    diff_level: float = 14.0        # per-cell abs diff counted as "changed"
    hash_hamming_threshold: int = 10
    hash_min_score: float = 1.0
    scene_cut_ratio: float = 0.45
    scene_cut_score: float = 22.0


def _dhash_64(gray9: np.ndarray) -> int:
    """64-bit difference hash from a 9x8 grayscale array (8 rows * 8 bits)."""
    bits = gray9[:, 1:] > gray9[:, :-1]
    val = 0
    for b in bits.reshape(-1).tolist():
        val = (val << 1) | (1 if b else 0)
    return val


class ChangeGateV6:
    """Cheap frame-change gate with raw duplicate hash, gray diff, dHash and changed-cell ROI."""

    def __init__(self, cfg: GateConfig | None = None):
        self.cfg = cfg or GateConfig()
        self.scorer = ChangeGateScorer(self.cfg.threshold, self.cfg.diff_level)
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self.scorer.reset()
            self._prev_gray: np.ndarray | None = None
            self._prev_dhash: int | None = None
            self._prev_byte_hash: str | None = None
            self._prev_w = 0
            self._prev_h = 0
            self._prev_ok = False
            self.seen = 0

    def evaluate(self, jpeg: bytes) -> dict:
        t0 = time.perf_counter()
        with self._lock:
            try:
                byte_hash = hashlib.blake2b(jpeg, digest_size=8).hexdigest()
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "error": f"hash:{type(e).__name__}: {e}"[:200],
                        "changed": False, "baseline": False, "timing": {"gate_ms": 0.0}}
            t_hash = time.perf_counter()
            if self._prev_ok and self._prev_byte_hash == byte_hash:
                self.seen += 1
                dt = (t_hash - t0) * 1000.0
                return {
                    "ok": True, "changed": False, "baseline": False, "exact_dup": True,
                    "byte_hash": byte_hash, "dhash": (f"{self._prev_dhash:016x}" if self._prev_dhash is not None else None),
                    "hash_hamming": 0, "change_score": 0.0, "mean_abs": 0.0, "changed_ratio": 0.0,
                    "threshold": self.cfg.threshold, "level": self.cfg.diff_level,
                    "roi_norm": None, "roi_px": None, "changed_cells": 0, "changed_frac": 0.0,
                    "scene_cut": False, "w": self._prev_w, "h": self._prev_h,
                    "timing": {"hash_ms": round(dt, 3), "gray_decode_ms": 0.0, "diff_ms": 0.0,
                               "gate_ms": round(dt, 3)},
                }
            try:
                im = Image.open(io.BytesIO(jpeg))
                w, h = im.size
                g48_im = im.convert("L").resize((self.cfg.width, self.cfg.height), Image.BILINEAR)
                gray = np.asarray(g48_im, dtype=np.float32)
                gray9 = np.asarray(g48_im.resize((HASH_W, HASH_H), Image.BILINEAR), dtype=np.float32)
            except Exception as e:  # noqa: BLE001
                dt = (time.perf_counter() - t0) * 1000.0
                return {"ok": False, "error": f"decode:{type(e).__name__}: {e}"[:200],
                        "changed": False, "baseline": False,
                        "timing": {"hash_ms": round((t_hash - t0) * 1000.0, 3),
                                   "gray_decode_ms": round(dt, 3), "diff_ms": 0.0,
                                   "gate_ms": round(dt, 3)}}
            t_dec = time.perf_counter()
            dhash = _dhash_64(gray9)
            baseline = self._prev_gray is None
            hamming = 0
            score = 0.0
            mean_abs = 0.0
            changed_ratio = 0.0
            changed = False
            roi_norm = [0.0, 0.0, 1.0, 1.0]
            roi_px = [0, 0, int(w), int(h)]
            changed_cells = self.cfg.width * self.cfg.height
            scene_cut = False
            if baseline:
                changed = True
                self.scorer.score_gray(gray)  # set canonical scorer's previous frame
            else:
                # canonical score (same math as video_semantic_daemon / perception_fusion)
                sc = self.scorer.score_gray(gray)
                score = float(sc["change_score"])
                mean_abs = float(sc["mean_abs"])
                changed_ratio = float(sc["changed_ratio"])
                assert self._prev_dhash is not None
                hamming = int((dhash ^ self._prev_dhash).bit_count())
                changed = bool(score >= self.cfg.threshold or
                               (hamming >= self.cfg.hash_hamming_threshold and score >= self.cfg.hash_min_score))
                diff = np.abs(gray - self._prev_gray)
                mask = diff > self.cfg.diff_level
                changed_cells = int(mask.sum())
                if changed_cells > 0:
                    rows = np.where(mask.any(axis=1))[0]
                    cols = np.where(mask.any(axis=0))[0]
                    r0, r1 = int(rows[0]), int(rows[-1])
                    c0, c1 = int(cols[0]), int(cols[-1])
                    roi_norm = [round(c0 / self.cfg.width, 4), round(r0 / self.cfg.height, 4),
                                round((c1 + 1) / self.cfg.width, 4), round((r1 + 1) / self.cfg.height, 4)]
                    roi_px = [int(round(c0 * w / self.cfg.width)), int(round(r0 * h / self.cfg.height)),
                              int(round((c1 + 1) * w / self.cfg.width)), int(round((r1 + 1) * h / self.cfg.height))]
                elif changed:
                    # hash-triggered change without any diff>level cell: fall back to diff>0 cells
                    m2 = diff > 0.0
                    changed_cells = int(m2.sum())
                    if changed_cells > 0:
                        rows = np.where(m2.any(axis=1))[0]
                        cols = np.where(m2.any(axis=0))[0]
                        r0, r1, c0, c1 = int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])
                        roi_norm = [round(c0 / self.cfg.width, 4), round(r0 / self.cfg.height, 4),
                                    round((c1 + 1) / self.cfg.width, 4), round((r1 + 1) / self.cfg.height, 4)]
                        roi_px = [int(round(c0 * w / self.cfg.width)), int(round(r0 * h / self.cfg.height)),
                                  int(round((c1 + 1) * w / self.cfg.width)), int(round((r1 + 1) * h / self.cfg.height))]
                scene_cut = bool(changed and (changed_ratio >= self.cfg.scene_cut_ratio or score >= self.cfg.scene_cut_score))
            t_diff = time.perf_counter()
            self._prev_gray = gray
            self._prev_dhash = dhash
            self._prev_byte_hash = byte_hash
            self._prev_w, self._prev_h = int(w), int(h)
            self._prev_ok = True
            self.seen += 1
            gate_ms = (t_diff - t0) * 1000.0
            return {
                "ok": True, "changed": bool(changed), "baseline": bool(baseline), "exact_dup": False,
                "byte_hash": byte_hash, "dhash": f"{dhash:016x}", "hash_hamming": int(hamming),
                "change_score": round(score, 3), "mean_abs": round(mean_abs, 3),
                "changed_ratio": round(changed_ratio, 4), "threshold": self.cfg.threshold,
                "level": self.cfg.diff_level, "roi_norm": roi_norm, "roi_px": roi_px,
                "changed_cells": int(changed_cells),
                "changed_frac": round(changed_cells / float(self.cfg.width * self.cfg.height), 4),
                "scene_cut": bool(scene_cut), "w": int(w), "h": int(h),
                "timing": {
                    "hash_ms": round((t_hash - t0) * 1000.0, 3),
                    "gray_decode_ms": round((t_dec - t_hash) * 1000.0, 3),
                    "diff_ms": round((t_diff - t_dec) * 1000.0, 3),
                    "gate_ms": round(gate_ms, 3),
                },
            }


# =====================================================================================
# Fast path: generic ROI/scene features + optional game-aware CV (cvlib)
# =====================================================================================
@dataclass
class FastConfig:
    enable_generic: bool = True
    enable_game_cv: bool = True
    game_magenta_min_frac: float = 0.004
    game_prefilter_wh: tuple = (320, 180)
    feature_max_side: int = 128
    rhythm_hit_window_px: float = 42.0
    rhythm_default_hit_y: float = 590.0
    mario_enemy_ahead_px: float = 150.0


def decode_rgb_jpeg(jpeg: bytes) -> dict:
    t0 = time.perf_counter()
    try:
        im = Image.open(io.BytesIO(jpeg)).convert("RGB")
        rgb = np.asarray(im, dtype=np.uint8)
        return {"rgb": rgb, "ms": round((time.perf_counter() - t0) * 1000.0, 3), "error": None}
    except Exception as e:  # noqa: BLE001
        return {"rgb": None, "ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "error": f"{type(e).__name__}: {e}"[:200]}


class GenericFeatureExtractor:
    """Cheap generic screen descriptors on the changed ROI + a 64x36 whole-frame scene histogram."""

    def __init__(self, cfg: FastConfig | None = None):
        self.cfg = cfg or FastConfig()
        self._lock = threading.Lock()
        self._prev_hist: np.ndarray | None = None

    def reset(self):
        with self._lock:
            self._prev_hist = None

    def warmup(self) -> float:
        """Warm PIL/numpy code paths outside the per-frame budget."""
        t0 = time.perf_counter()
        try:
            im = Image.new("RGB", (160, 90), (30, 40, 60))
            self.analyze(np.asarray(im, dtype=np.uint8), {"roi_norm": [0.0, 0.0, 1.0, 1.0]})
            self.reset()
        except Exception:  # noqa: BLE001
            pass
        return round((time.perf_counter() - t0) * 1000.0, 3)

    def analyze(self, rgb: np.ndarray, gate: dict) -> dict:
        t0 = time.perf_counter()
        h, w = rgb.shape[:2]
        # whole-frame scene signature: fast box reduce then 64x36 -> 64-bin (4x4x4) colour histogram
        factor = max(1, int(round(h / 180.0)))
        red = Image.fromarray(rgb).reduce(factor)
        small = red.resize((64, 36), Image.BILINEAR)
        arr = np.asarray(small, dtype=np.uint8)
        q = arr >> 6  # 0..3 per channel
        idx = (q[..., 0].astype(np.int32) << 4) | (q[..., 1].astype(np.int32) << 2) | q[..., 2].astype(np.int32)
        hist = np.bincount(idx.ravel(), minlength=64).astype(np.float32)
        hist /= max(1.0, float(hist.sum()))
        with self._lock:
            prev = self._prev_hist
            self._prev_hist = hist
        scene_delta = float(0.5 * np.abs(hist - prev).sum()) if prev is not None else 0.0
        order = np.argsort(hist)[::-1][:4]
        hist_top = [{"bin": int(i), "p": round(float(hist[i]), 4)} for i in order if hist[i] > 0]
        dominant = int(order[0]) if len(order) else 0

        # ROI crop stats (downsampled to <= feature_max_side)
        roi_norm = gate.get("roi_norm") or [0.0, 0.0, 1.0, 1.0]
        x0 = max(0, min(w - 1, int(math.floor(float(roi_norm[0]) * w))))
        y0 = max(0, min(h - 1, int(math.floor(float(roi_norm[1]) * h))))
        x1 = max(x0 + 1, min(w, int(math.ceil(float(roi_norm[2]) * w))))
        y1 = max(y0 + 1, min(h, int(math.ceil(float(roi_norm[3]) * h))))
        crop = rgb[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        ms = self.cfg.feature_max_side
        if max(ch, cw) > ms:
            scale = ms / float(max(ch, cw))
            nw = max(8, int(round(cw * scale)))
            nh = max(8, int(round(ch * scale)))
            carr = np.asarray(Image.fromarray(crop).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
        else:
            carr = crop
        f = carr.astype(np.float32)
        R, G, B = f[..., 0], f[..., 1], f[..., 2]
        gray = 0.299 * R + 0.587 * G + 0.114 * B
        if gray.shape[0] > 1 and gray.shape[1] > 1:
            gx = np.abs(gray[:, 1:] - gray[:, :-1])
            gy = np.abs(gray[1:, :] - gray[:-1, :])
            edge_mean = float((gx.mean() + gy.mean()) * 0.5)
            edge_ratio = float(((gx > 18).mean() + (gy > 18).mean()) * 0.5)
        else:
            edge_mean = 0.0
            edge_ratio = 0.0
        bright = float((gray > 210).mean())
        dark = float((gray < 40).mean())
        sat = float((f.max(axis=2) - f.min(axis=2)).mean())
        features = {
            "roi_area_norm": round(((x1 - x0) * (y1 - y0)) / float(w * h), 4),
            "roi_px": [x0, y0, x1, y1],
            "scene_delta": round(scene_delta, 4),
            "dominant_color_bin": dominant,
            "scene_hist_top": hist_top,
            "edge_mean": round(edge_mean, 2),
            "edge_ratio": round(edge_ratio, 4),
            "bright_ratio": round(bright, 4),
            "dark_ratio": round(dark, 4),
            "saturation_mean": round(sat, 2),
            "roi_mean_rgb": [round(float(R.mean()), 1), round(float(G.mean()), 1), round(float(B.mean()), 1)],
            "text_like": bool(edge_ratio > 0.08 and bright > 0.35),
            "frame_wh": [int(w), int(h)],
        }
        return {"features": features, "ms": round((time.perf_counter() - t0) * 1000.0, 3)}


class GameCVAdapter:
    """Game-aware fast CV: only runs when the calibrated game canvas (magenta border) is present.

    Reuses hard_tests/mario_rhythm/cvlib.py read-only (imported from file path).  The rhythm /
    Mario policies here are simple demo decision rules on top of the detectors, NOT the tuned
    short-horizon controllers from the hard tests.
    """

    def __init__(self, cfg: FastConfig | None = None):
        self.cfg = cfg or FastConfig()
        self._cv = None
        self._import_err: str | None = None
        self._import_tried = False
        self._import_ms: float | None = None
        self._lock = threading.Lock()

    def warmup(self) -> float:
        """Import cvlib + run one full-size calibrated detector pass outside the per-frame budget."""
        t0 = time.perf_counter()
        if self._load() is not None:
            try:
                # 1280x720 synthetic rhythm canvas so full-size numpy/PIL buffers are warm too
                rgb = np.full((720, 1280, 3), 20, dtype=np.uint8)
                rgb[:4, :, :] = (255, 0, 255)
                rgb[-4:, :, :] = (255, 0, 255)
                rgb[:, :4, :] = (255, 0, 255)
                rgb[:, -4:, :] = (255, 0, 255)
                rgb[589:593, 338:959, :] = (40, 220, 80)
                rgb[550:595, 384:429, :] = (245, 245, 245)
                self.analyze(rgb)
                # also warm the Mario detector on a full-size frame with coloured game-like blobs
                rgb2 = np.full((720, 1280, 3), 40, dtype=np.uint8)
                rgb2[:4, :, :] = (255, 0, 255)
                rgb2[-4:, :, :] = (255, 0, 255)
                rgb2[:, :4, :] = (255, 0, 255)
                rgb2[:, -4:, :] = (255, 0, 255)
                rgb2[600:700, 100:900] = (80, 200, 90)
                rgb2[560:604, 500:548] = (140, 90, 200)
                rgb2[560:612, 300:334] = (230, 60, 60)
                rgb2[520:700, 760:820] = (60, 160, 170)
                rgb2[300:340, 700:740] = (60, 210, 230)
                self._cv.detect_mario(rgb2)
            except Exception:  # noqa: BLE001
                pass
        return round((time.perf_counter() - t0) * 1000.0, 3)

    def _load(self):
        with self._lock:
            if self._import_tried:
                return self._cv
            self._import_tried = True
            try:
                p = PIPELINE_DIR / "hard_tests" / "mario_rhythm" / "cvlib.py"
                spec = importlib.util.spec_from_file_location("skydive_mario_cvlib", str(p))
                if spec is None or spec.loader is None:
                    raise RuntimeError("cvlib spec unavailable")
                mod = importlib.util.module_from_spec(spec)
                t0 = time.perf_counter()
                spec.loader.exec_module(mod)
                self._import_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._cv = mod
            except Exception as e:  # noqa: BLE001
                self._import_err = f"{type(e).__name__}: {e}"[:200]
                self._cv = None
            return self._cv

    def _magenta_frac(self, rgb: np.ndarray) -> float:
        try:
            h = rgb.shape[0]
            factor = max(1, int(round(h / 180.0)))
            a = np.asarray(Image.fromarray(rgb).reduce(factor), dtype=np.uint8)
            R = a[..., 0]
            G = a[..., 1]
            B = a[..., 2]
            m = (R > 200) & (G < 62) & (B > 200)
            return float(m.mean())
        except Exception:
            return 0.0

    def _mario_compact(self, m: dict) -> tuple[dict, dict]:
        p = m.get("player") or {}
        surfaces = m.get("surfaces") or []
        enemies = m.get("enemies") or []
        key = m.get("key")
        gate = m.get("gate")
        state = {
            "player": ({"x": round(float(p.get("x", 0.0)), 1), "feet_y": round(float(p.get("feet_y", 0.0)), 1)}
                       if p else None),
            "surfaces": [{"x1": _r(s.get("x1"), 1), "x2": _r(s.get("x2"), 1), "y": _r(s.get("y"), 1)}
                         for s in surfaces[:6]],
            "enemies": [{"x": _r(e.get("x"), 1), "feet_y": _r(e.get("feet_y", e.get("y_bottom")), 1)}
                        for e in enemies[:6]],
            "key": ({"x": _r(key.get("x"), 1), "y": _r(key.get("y"), 1)} if key else None),
            "gate": ({"x1": _r(gate.get("x1"), 1), "x2": _r(gate.get("x2"), 1), "top": _r(gate.get("top"), 1)}
                     if gate else None),
        }
        if p:
            px = float(p.get("x", 0.0))
            ahead = [e for e in enemies if 0.0 < (float(e.get("x", 0.0)) - px) <= self.cfg.mario_enemy_ahead_px]
            if ahead:
                nearest = min(ahead, key=lambda e: float(e.get("x", 0.0)) - px)
                action = {"action": "jump", "reason": "enemy_ahead", "source": "game_cv",
                          "enemy_x": _r(nearest.get("x"), 1),
                          "dx_px": _r(float(nearest.get("x", 0.0)) - px, 1), "confidence": 0.8}
            elif key or gate:
                action = {"action": "run_right", "reason": "objective_visible", "source": "game_cv",
                          "objective": "key" if key else "gate", "confidence": 0.7}
            else:
                action = {"action": "run_right", "reason": "no_threat", "source": "game_cv", "confidence": 0.6}
        else:
            action = {"action": "wait", "reason": "player_not_detected", "source": "game_cv", "confidence": 0.5}
        return state, action

    def _rhythm_compact(self, r: dict) -> tuple[dict, dict]:
        hy = r.get("hit_line_y")
        notes = r.get("notes") or []
        compact_notes = []
        for n in notes[:8]:
            d = {"type": n.get("type"), "lane": n.get("lane"),
                 "y": _r(n.get("y"), 1), "x": _r(n.get("x"), 1)}
            if n.get("type") == "slide":
                d["startLane"] = n.get("startLane")
                d["endLane"] = n.get("endLane")
            compact_notes.append(d)
        hy_use = float(hy) if hy is not None else float(self.cfg.rhythm_default_hit_y)
        state = {"hit_line_y": _r(hy, 1), "notes": compact_notes, "n_notes": len(notes)}
        if notes:
            nearest = min(notes, key=lambda n: abs(float(n.get("y", 0.0)) - hy_use))
            dy = float(nearest.get("y", 0.0)) - hy_use
            state["nearest"] = {"type": nearest.get("type"), "lane": nearest.get("lane"), "dy_px": _r(dy, 1)}
            if abs(dy) <= self.cfg.rhythm_hit_window_px:
                conf = round(max(0.55, 1.0 - abs(dy) / (2.0 * self.cfg.rhythm_hit_window_px)), 2)
                typ = nearest.get("type")
                if typ == "slide":
                    action = {"action": "slide", "from_lane": nearest.get("startLane"),
                              "to_lane": nearest.get("endLane"), "dy_px": _r(dy, 1),
                              "confidence": conf, "source": "game_cv", "reason": "note_in_hit_window"}
                elif typ == "hold":
                    action = {"action": "hold", "lane": nearest.get("lane"), "dy_px": _r(dy, 1),
                              "confidence": conf, "source": "game_cv", "reason": "note_in_hit_window"}
                else:
                    action = {"action": "tap", "lane": nearest.get("lane"), "dy_px": _r(dy, 1),
                              "confidence": conf, "source": "game_cv", "reason": "note_in_hit_window"}
            else:
                action = {"action": "wait", "reason": "note_outside_window", "source": "game_cv",
                          "dy_px": _r(dy, 1), "confidence": 0.6}
        else:
            action = {"action": "wait", "reason": "no_notes", "source": "game_cv", "confidence": 0.5}
        return state, action

    def analyze(self, rgb: np.ndarray) -> dict:
        t0 = time.perf_counter()
        base = {"game": None, "calibrated": False, "state": None, "suggested_action": None,
                "ms": 0.0, "magenta_frac": 0.0}
        if not self.cfg.enable_game_cv:
            return base
        cv = self._load()
        if cv is None:
            base["error"] = self._import_err or "cvlib_unavailable"
            return base
        try:
            frac = self._magenta_frac(rgb)
            base["magenta_frac"] = round(frac, 5)
            if frac < self.cfg.game_magenta_min_frac:
                return base
            cal = cv.calibrate_border(rgb)
            if cal is None:
                return base
            base["calibrated"] = True
            # rhythm first (hit line + notes); otherwise Mario.
            r = cv.detect_rhythm(rgb)
            if r.get("hit_line_y") is not None and (r.get("notes") or []):
                state, action = self._rhythm_compact(r)
                base.update({"game": "rhythm", "state": state, "suggested_action": action,
                             "detector": "cvlib.detect_rhythm"})
                return base
            m = cv.detect_mario(rgb)
            m_has = bool(m.get("player") or m.get("surfaces") or m.get("enemies") or m.get("key") or m.get("gate"))
            if m_has:
                state, action = self._mario_compact(m)
                base.update({"game": "mario", "state": state, "suggested_action": action,
                             "detector": "cvlib.detect_mario"})
            elif r.get("notes"):
                state, action = self._rhythm_compact(r)
                base.update({"game": "rhythm", "state": state, "suggested_action": action,
                             "detector": "cvlib.detect_rhythm"})
            else:
                base.update({"game": "unknown_game", "state": {"calibration": cal.to_dict()}})
        except Exception as e:  # noqa: BLE001
            base["error"] = f"{type(e).__name__}: {e}"[:200]
        finally:
            base["ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return base


# =====================================================================================
# Slow tier: async VLM backends + hedge/coalescing helpers
# =====================================================================================
class MockSlowVLM:
    """Deterministic slow-VLM latency/failure model (NOT a model; quality is not evaluated)."""

    def __init__(self, latency_ms: float = 120.0, *, fail: bool = False,
                 error: str = "mock_slow_failure", name: str = "mock_slow",
                 app: str = "MockApp", state: str | None = None, progress: str = "mock_progress"):
        self.name = name
        self.latency_ms = float(latency_ms)
        self.fail = bool(fail)
        self.error = error
        self.app = app
        self.state = state
        self.progress = progress
        self.calls = 0
        self._lock = threading.Lock()

    def analyze(self, jpeg: bytes, meta: dict, stop_event: threading.Event | None = None) -> dict:
        with self._lock:
            self.calls += 1
        t0 = time.perf_counter()
        wait_s = self.latency_ms / 1000.0
        if stop_event is not None:
            stop_event.wait(wait_s)
        else:
            time.sleep(wait_s)
        ms = (time.perf_counter() - t0) * 1000.0
        if self.fail:
            return {"ok": False, "error": self.error, "ms": round(ms, 2), "backend": self.name}
        state = self.state if self.state is not None else f"mock screen epoch={meta.get('epoch')} seq={meta.get('seq')}"
        return {"ok": True, "app": self.app, "state": state, "progress": self.progress,
                "ms": round(ms, 2), "backend": self.name, "echo_epoch": meta.get("epoch")}


class CachedSemanticVLM:
    """Read-only cache of the running video_semantic_daemon (:18094 /state).

    This is the real slow tier already in the product: the daemon itself is change-gated and
    calls Qwen4-Vision asynchronously; we only read its latest result.  No trigger/POST.
    """

    name = "semantic_daemon_cache"
    read_only = True

    def __init__(self, url: str = DEFAULT_SEMANTIC_URL, *, poll_s: float = 0.5, timeout: float = 0.3):
        self.url = url.rstrip("/")
        self.poll_s = float(poll_s)
        self.timeout = float(timeout)
        self._lock = threading.Lock()
        self._latest: dict | None = None
        self._daemon: dict = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.polls = 0
        self.errors = 0
        self.last_error: str | None = None
        self.last_poll_ms: float | None = None

    def _poll_once(self):
        t0 = time.perf_counter()
        req = urllib.request.Request(self.url + "/state", headers={"Cache-Control": "no-store"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            d = json.loads(r.read().decode("utf-8", "ignore"))
        ms = (time.perf_counter() - t0) * 1000.0
        last = d.get("last") if isinstance(d.get("last"), dict) else None
        now = time.time()
        rec = None
        if last:
            age_ms = None
            if last.get("age_s") is not None:
                try:
                    age_ms = float(last["age_s"]) * 1000.0
                except Exception:
                    age_ms = None
            if age_ms is None and last.get("ts") is not None:
                age_ms = max(0.0, (now - float(last["ts"])) * 1000.0)
            app_s = str(last.get("app") or "")[:80]
            state_s = str(last.get("state") or "")[:240]
            if state_s.strip() or app_s.strip():
                rec = {
                    "ok": True, "app": app_s, "state": state_s,
                    "progress": str(last.get("progress") or "")[:160],
                    "ms": last.get("ms"), "ttft_ms": last.get("ttft_ms"),
                    "backend": last.get("backend"), "ts": last.get("ts"),
                    "age_ms": _r(age_ms, 1), "change_score": last.get("change_score"),
                }
            else:
                # daemon produced an empty/unparsed semantic: treat as missing, never attach "".
                rec = {"ok": False, "error": "empty_cached_semantic", "ms": last.get("ms"),
                       "backend": last.get("backend"), "ts": last.get("ts"),
                       "age_ms": _r(age_ms, 1)}
        with self._lock:
            self.polls += 1
            self.last_poll_ms = round(ms, 2)
            self._latest = rec
            self.last_error = None
            self._daemon = {"processed": d.get("processed"), "change_events": d.get("change_events"),
                            "frames_seen": d.get("frames_seen"), "last_error": d.get("last_error"),
                            "gate_ms_p50": d.get("gate_ms_p50"), "vlm_ms_p50": d.get("vlm_ms_p50"),
                            "skipped_busy": d.get("skipped_busy")}

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        try:
            self._poll_once()
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self.errors += 1
                self.last_error = f"{type(e).__name__}: {e}"[:200]
        self._stop.clear()

        def _run():
            while not self._stop.is_set():
                try:
                    self._poll_once()
                except Exception as e:  # noqa: BLE001
                    with self._lock:
                        self.errors += 1
                        self.last_error = f"{type(e).__name__}: {e}"[:200]
                self._stop.wait(self.poll_s)

        self._thread = threading.Thread(target=_run, name="cv6-sem-poll", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=1.0)

    def latest(self) -> dict | None:
        with self._lock:
            return dict(self._latest) if self._latest else None

    def analyze(self, jpeg: bytes, meta: dict, stop_event=None) -> dict:
        return self.latest() or {"ok": False, "error": "no_cached_semantic"}

    def stats(self) -> dict:
        with self._lock:
            return {"polls": self.polls, "errors": self.errors, "last_error": self.last_error,
                    "last_poll_ms": self.last_poll_ms, "daemon": dict(self._daemon),
                    "latest": dict(self._latest) if self._latest else None}


class VisionClientVLM:
    """Optional real VLM slow tier via skydive_pipeline.vision_client (explicit opt-in).

    Keeps the image small (max_width=640, semantic_state max_tokens=120, short JSON prompt);
    never used by default / never used in unit tests, and no API key is read or printed here
    (the local Splash path loads its key internally inside vision_client/q4_rescore).
    """

    def __init__(self, backend: str = "splash", *, max_width: int = 640, timeout: float = 12.0):
        self.backend = backend
        self.max_width = int(max_width)
        self.timeout = float(timeout)
        self.name = f"vision_client:{backend}"
        self._vc = None

    def analyze(self, jpeg: bytes, meta: dict, stop_event=None) -> dict:
        if self._vc is None:
            src = PIPELINE_DIR / "src"
            if str(src) not in sys.path:
                sys.path.insert(0, str(src))
            from skydive_pipeline import vision_client as vc
            self._vc = vc
        r = self._vc.semantic_state(jpeg, self.backend, max_width=self.max_width, timeout=self.timeout)
        if not r.get("ok"):
            return {"ok": False, "error": str(r.get("error") or "vision_failed")[:300], "backend": self.name}
        return {"ok": True, "app": str(r.get("app") or "")[:80], "state": str(r.get("state") or "")[:240],
                "progress": str(r.get("progress") or "")[:160], "ms": r.get("ms"),
                "ttft_ms": r.get("ttft_ms"), "backend": r.get("backend"), "image_bytes": r.get("image_bytes")}


class SlowVLMWorker:
    """Single-in-flight coalescing worker for an async slow VLM backend."""

    def __init__(self, backend, *, min_interval_ms: float = 0.0):
        self.backend = backend
        self.name = getattr(backend, "name", type(backend).__name__)
        self.min_interval_ms = float(min_interval_ms)
        self._lock = threading.Lock()
        self._inflight: dict | None = None
        self._latest: dict | None = None
        self._last_error: str | None = None
        self._last_submit_mono = -1e9
        self.submitted = 0
        self.completed = 0
        self.ok = 0
        self.errors = 0
        self.dropped_busy = 0
        self.skipped_cooldown = 0
        self.tracker = LatencyTracker(budget_ms=None, max_samples=4000)
        self._seq = 0

    def submit(self, jpeg: bytes, meta: dict) -> str:
        now = time.perf_counter()
        with self._lock:
            if self._inflight is not None and self._inflight["thread"].is_alive():
                self.dropped_busy += 1
                return "busy"
            if self.min_interval_ms > 0 and (now - self._last_submit_mono) * 1000.0 < self.min_interval_ms:
                self.skipped_cooldown += 1
                return "cooldown"
            self.submitted += 1
            self._seq += 1
            job = {"id": self._seq, "epoch": int(meta.get("epoch", -1)), "seq": int(meta.get("seq", -1)),
                   "event": threading.Event(), "t0": now, "t_wall": time.time(), "thread": None,
                   "done": False, "error": None}
            th = threading.Thread(target=self._run, args=(job, jpeg, dict(meta)),
                                  daemon=True, name=f"cv6-slow-{self._seq}")
            job["thread"] = th
            self._inflight = job
            self._last_submit_mono = now
        th.start()
        return "started"

    def _run(self, job: dict, jpeg: bytes, meta: dict):
        try:
            r = self.backend.analyze(jpeg, meta)
            if not isinstance(r, dict):
                r = {"ok": False, "error": "bad_backend_result"}
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "error": f"{type(e).__name__}: {e}"[:240]}
        t_done = time.perf_counter()
        dt = (t_done - job["t0"]) * 1000.0
        r = dict(r)
        r["latency_ms"] = round(dt, 2)
        r["backend_latency_ms"] = r.get("ms")
        r["epoch"] = job["epoch"]
        r["seq"] = job["seq"]
        r["job_id"] = job["id"]
        r["completed_mono"] = t_done
        r["completed_wall"] = time.time()
        with self._lock:
            self.completed += 1
            job["done"] = True
            if r.get("ok"):
                self.ok += 1
                self._latest = r
            else:
                self.errors += 1
                self._last_error = str(r.get("error") or "slow_vlm_error")[:240]
                job["error"] = self._last_error
            self.tracker.add(dt, ok=bool(r.get("ok")), timeout=bool(r.get("timeout")))
            if self._inflight is job:
                self._inflight = None
            evt = job["event"]
        evt.set()

    def wait_epoch(self, epoch: int, timeout_s: float) -> bool:
        with self._lock:
            j = self._inflight
            latest = self._latest
        if j is not None and j["epoch"] == epoch:
            return bool(j["event"].wait(max(0.0, float(timeout_s))))
        return bool(latest and latest.get("epoch") == epoch)

    def in_flight(self) -> bool:
        with self._lock:
            return bool(self._inflight is not None and self._inflight["thread"].is_alive())

    def cached_any(self, max_age_ms: float) -> dict | None:
        with self._lock:
            r = self._latest
        if not r:
            return None
        age = (time.perf_counter() - r["completed_mono"]) * 1000.0
        if age > max_age_ms:
            return None
        d = dict(r)
        d["cache_age_ms"] = round(age, 2)
        return d

    def wait_idle(self, timeout_s: float = 2.0) -> bool:
        with self._lock:
            j = self._inflight
        if j is None:
            return True
        return bool(j["event"].wait(max(0.0, float(timeout_s))))

    def stats(self) -> dict:
        with self._lock:
            last_err = self._last_error
            latest = self._latest
            inflight = self._inflight is not None
        d = {
            "backend": self.name, "min_interval_ms": self.min_interval_ms,
            "submitted": self.submitted, "completed": self.completed, "ok": self.ok,
            "errors": self.errors, "dropped_busy": self.dropped_busy,
            "skipped_cooldown": self.skipped_cooldown, "in_flight": inflight,
            "last_error": last_err, "latency_ms": tracker_stats(self.tracker),
            "latest_epoch": (latest or {}).get("epoch"),
            "latest_cache_age_ms": (round((time.perf_counter() - latest["completed_mono"]) * 1000.0, 2)
                                    if latest else None),
        }
        if hasattr(self.backend, "calls"):
            d["backend_calls"] = self.backend.calls
        return d


class SlowTier:
    """Wraps an async backend (worker) or a read-only cache; freshness + counters + submit."""

    def __init__(self, backend, *, min_interval_ms: float = 0.0, fresh_ms: float = 8000.0,
                 max_age_ms: float = 30000.0, daemon_max_age_ms: float = 1800000.0):
        self.backend = backend
        self.name = getattr(backend, "name", type(backend).__name__)
        self.read_only = bool(getattr(backend, "read_only", False))
        self.fresh_ms = float(fresh_ms)
        self.max_age_ms = float(max_age_ms)
        self.daemon_max_age_ms = float(daemon_max_age_ms)
        self.worker: SlowVLMWorker | None = None if self.read_only else SlowVLMWorker(
            backend, min_interval_ms=min_interval_ms)
        self._lock = threading.Lock()
        self.submit_started = 0
        self.submit_busy = 0
        self.submit_cooldown = 0
        self.submit_read_only = 0
        self.fresh_hits = 0
        self.stale_hits = 0
        self.misses = 0
        self.in_budget_hits = 0
        self.reuse_enrich = 0

    def start(self):
        if hasattr(self.backend, "start"):
            try:
                self.backend.start()
            except Exception:  # noqa: BLE001
                pass

    def stop(self):
        if hasattr(self.backend, "stop"):
            try:
                self.backend.stop()
            except Exception:  # noqa: BLE001
                pass

    def lookup(self, epoch: int, *, fresh_ms: float | None = None, max_age_ms: float | None = None,
               allow_epochless: bool = True, allow_stale: bool = True) -> dict | None:
        fresh_ms = self.fresh_ms if fresh_ms is None else float(fresh_ms)
        max_age_ms = self.max_age_ms if max_age_ms is None else float(max_age_ms)
        if self.read_only:
            if not allow_epochless:
                return None
            r = self.backend.latest() if hasattr(self.backend, "latest") else None
            if not r or not r.get("ok"):
                with self._lock:
                    self.misses += 1
                return None
            age = r.get("age_ms")
            if age is None:
                with self._lock:
                    self.misses += 1
                return None
            age = float(age)
            limit = self.daemon_max_age_ms if allow_stale else fresh_ms
            if age > limit:
                with self._lock:
                    self.misses += 1
                return None
            stale = bool(age > fresh_ms)
            with self._lock:
                if stale:
                    self.stale_hits += 1
                else:
                    self.fresh_hits += 1
            out = dict(r)
            out.update({"stale": stale, "fresh": not stale, "cache_age_ms": round(age, 2),
                        "source": "semantic_daemon_cache", "id": f"daemon:{r.get('ts')}", "epoch": None})
            return out
        r = self.worker.cached_any(max_age_ms) if self.worker else None
        if not r or r.get("epoch") != epoch:
            with self._lock:
                self.misses += 1
            return None
        age = float(r.get("cache_age_ms", 0.0))
        fresh = bool(age <= fresh_ms)
        if not fresh and not allow_stale:
            with self._lock:
                self.misses += 1
            return None
        with self._lock:
            if fresh:
                self.fresh_hits += 1
            else:
                self.stale_hits += 1
        out = dict(r)
        out.update({"stale": not fresh, "fresh": fresh,
                    "id": f"slow:{epoch}:{r.get('job_id')}:{r.get('completed_mono')}",
                    "source": "slow_worker"})
        return out

    def submit(self, jpeg: bytes, meta: dict) -> str:
        if self.read_only:
            with self._lock:
                self.submit_read_only += 1
            return "read_only"
        if self.worker is None:
            return "unavailable"
        st = self.worker.submit(jpeg, meta)
        with self._lock:
            if st == "started":
                self.submit_started += 1
            elif st == "busy":
                self.submit_busy += 1
            elif st == "cooldown":
                self.submit_cooldown += 1
        return st

    def wait_epoch(self, epoch: int, timeout_s: float) -> bool:
        if self.read_only or self.worker is None:
            return False
        return self.worker.wait_epoch(epoch, timeout_s)

    def wait_idle(self, timeout_s: float = 2.0) -> bool:
        if self.worker is None:
            return True
        return self.worker.wait_idle(timeout_s)

    def stats(self) -> dict:
        with self._lock:
            d = {
                "backend": self.name, "read_only": self.read_only,
                "fresh_ms": self.fresh_ms, "max_age_ms": self.max_age_ms,
                "daemon_max_age_ms": self.daemon_max_age_ms,
                "submit_started": self.submit_started, "submit_busy": self.submit_busy,
                "submit_cooldown": self.submit_cooldown, "submit_read_only": self.submit_read_only,
                "fresh_hits": self.fresh_hits, "stale_hits": self.stale_hits,
                "misses": self.misses, "in_budget_hits": self.in_budget_hits,
                "reuse_enrich": self.reuse_enrich,
            }
        if self.worker is not None:
            d["worker"] = self.worker.stats()
        if self.read_only and hasattr(self.backend, "stats"):
            d["cache"] = self.backend.stats()
        return d


# =====================================================================================
# OCR tier (async coalesced or bounded sync)
# =====================================================================================
class PeekOCRBackend:
    """OCR through the existing skydive-peek daemon (read-only): ocr_file for replay, from_stream for live."""

    name = "peek_ocr"

    def __init__(self, *, maxdim: int = 960, lang: str = "en-US,zh-Hans", fast: bool = True,
                 timeout_s: float = 2.5, minh: float = 0.004, scratch_dir: str | None = None):
        self.maxdim = int(maxdim)
        self.lang = lang
        self.fast = bool(fast)
        self.timeout_s = float(timeout_s)
        self.minh = float(minh)
        self.scratch_dir = Path(scratch_dir) if scratch_dir else SCRATCH_DIR
        self._client = None
        self._lock = threading.Lock()
        self.calls = 0
        self.errors = 0
        self.last_error: str | None = None

    def _get_client(self):
        with self._lock:
            if self._client is not None:
                return self._client
            daemon_dir = self.scratch_dir / "perception_daemon"
            if str(daemon_dir) not in sys.path:
                sys.path.insert(0, str(daemon_dir))
            from client import PeekClient
            self._client = PeekClient(autostart=False, timeout=self.timeout_s)
            return self._client

    def analyze(self, frame: RawFrame, epoch: int | None = None, stop_event=None) -> dict:
        t0 = time.perf_counter()
        with self._lock:
            self.calls += 1
        try:
            pc = self._get_client()
            if frame.path:
                r = pc.ocr_file(frame.path, maxdim=self.maxdim, lang=self.lang, fast=self.fast,
                                timeout=self.timeout_s)
                via = "peek_file"
            else:
                r = pc.ocr(from_stream=True, maxdim=self.maxdim, lang=self.lang, minh=self.minh,
                           fast=self.fast, timeout=self.timeout_s)
                via = "peek_stream"
            ms = (time.perf_counter() - t0) * 1000.0
            raw_items = r.get("items") or []
            items = []
            for it in raw_items:
                try:
                    items.append({
                        "text": str(it.get("text") or "")[:64],
                        "x": round(float(it.get("x") or 0.0), 3),
                        "y": round(float(it.get("y") or 0.0), 3),
                        "w": round(float(it.get("w") or 0.0), 3),
                        "h": round(float(it.get("h") or 0.0), 3),
                        "conf": round(float(it.get("conf") or 0.0), 2),
                    })
                except Exception:
                    continue
            items.sort(key=lambda z: (-z["conf"], z["y"], z["x"]))
            ok = bool(r.get("ok"))
            if not ok:
                with self._lock:
                    self.errors += 1
                    self.last_error = str(r.get("error") or "ocr_not_ok")[:200]
            return {"ok": ok, "items": items[:12], "n_items": len(raw_items), "ms": round(ms, 2),
                    "via": via, "fast": self.fast, "frame_age_ms": r.get("frame_age_ms"),
                    "error": (str(r.get("error"))[:200] if r.get("error") else None)}
        except Exception as e:  # noqa: BLE001
            ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.errors += 1
                self.last_error = f"{type(e).__name__}: {e}"[:200]
            return {"ok": False, "items": [], "n_items": 0, "ms": round(ms, 2), "via": "peek_error",
                    "fast": self.fast, "error": f"{type(e).__name__}: {e}"[:200]}


class FakeOCRBackend:
    name = "fake_ocr"

    def __init__(self, items: list[dict] | None = None, *, latency_ms: float = 20.0, fail: bool = False):
        self.items = items
        self.latency_ms = float(latency_ms)
        self.fail = bool(fail)
        self.calls = 0

    def analyze(self, frame: RawFrame, epoch: int | None = None, stop_event=None) -> dict:
        self.calls += 1
        t0 = time.perf_counter()
        if stop_event is not None:
            stop_event.wait(self.latency_ms / 1000.0)
        else:
            time.sleep(self.latency_ms / 1000.0)
        ms = (time.perf_counter() - t0) * 1000.0
        if self.fail:
            return {"ok": False, "items": [], "n_items": 0, "ms": round(ms, 2), "via": "fake",
                    "error": "fake_ocr_failure", "fast": True}
        items = self.items if self.items is not None else [
            {"text": "Place Order", "x": 0.5, "y": 0.5, "w": 0.2, "h": 0.05, "conf": 0.9}]
        return {"ok": True, "items": [dict(z) for z in items], "n_items": len(items),
                "ms": round(ms, 2), "via": "fake", "fast": True}


class OCRWorker:
    """Single-in-flight coalescing OCR worker with async + bounded-sync helpers."""

    def __init__(self, backend, *, min_interval_ms: float = 400.0):
        self.backend = backend
        self.name = getattr(backend, "name", type(backend).__name__)
        self.min_interval_ms = float(min_interval_ms)
        self._lock = threading.Lock()
        self._inflight: dict | None = None
        self._jobs_by_epoch: dict[int, dict] = {}
        self._latest: dict | None = None
        self._last_error: str | None = None
        self._last_submit_mono = -1e9
        self._seq = 0
        self.submitted = 0
        self.completed = 0
        self.ok = 0
        self.errors = 0
        self.dropped_busy = 0
        self.skipped_cooldown = 0
        self.sync_calls = 0
        self.sync_timeouts = 0
        self.sync_done = 0
        self.tracker = LatencyTracker(budget_ms=None, max_samples=2000)

    def submit(self, frame: RawFrame, epoch: int, *, force: bool = False) -> str:
        now = time.perf_counter()
        with self._lock:
            if self._inflight is not None and self._inflight["thread"].is_alive():
                self.dropped_busy += 1
                return "busy"
            if (not force) and self.min_interval_ms > 0 and (now - self._last_submit_mono) * 1000.0 < self.min_interval_ms:
                self.skipped_cooldown += 1
                return "cooldown"
            self.submitted += 1
            self._seq += 1
            job = {"id": self._seq, "epoch": int(epoch), "event": threading.Event(), "t0": now,
                   "thread": None, "done": False, "error": None}
            th = threading.Thread(target=self._run, args=(job, frame), daemon=True, name=f"cv6-ocr-{self._seq}")
            job["thread"] = th
            self._inflight = job
            self._jobs_by_epoch[int(epoch)] = job
            if len(self._jobs_by_epoch) > 32:
                for old in list(self._jobs_by_epoch.keys())[:-32]:
                    self._jobs_by_epoch.pop(old, None)
            self._last_submit_mono = now
        th.start()
        return "started"

    def _run(self, job: dict, frame: RawFrame):
        try:
            r = self.backend.analyze(frame, epoch=job["epoch"])
            if not isinstance(r, dict):
                r = {"ok": False, "items": [], "n_items": 0, "error": "bad_ocr_result"}
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "items": [], "n_items": 0, "error": f"{type(e).__name__}: {e}"[:200]}
        t_done = time.perf_counter()
        dt = (t_done - job["t0"]) * 1000.0
        r = dict(r)
        r["epoch"] = job["epoch"]
        r["job_id"] = job["id"]
        r["latency_ms"] = round(dt, 2)
        r["completed_mono"] = t_done
        r["completed_wall"] = time.time()
        with self._lock:
            self.completed += 1
            job["done"] = True
            if r.get("ok"):
                self.ok += 1
                self._latest = r
            else:
                self.errors += 1
                self._last_error = str(r.get("error") or "ocr_error")[:200]
                job["error"] = self._last_error
            self.tracker.add(dt, ok=bool(r.get("ok")), timeout=False)
            if self._inflight is job:
                self._inflight = None
            evt = job["event"]
        evt.set()

    def cached_any(self, max_age_ms: float) -> dict | None:
        with self._lock:
            r = self._latest
        if not r:
            return None
        age = (time.perf_counter() - r["completed_mono"]) * 1000.0
        if age > max_age_ms:
            return None
        d = dict(r)
        d["cache_age_ms"] = round(age, 2)
        return d

    def lookup(self, epoch: int, reuse_ms: float = 3000.0) -> dict | None:
        r = self.cached_any(max(1.0, float(reuse_ms)))
        if not r or r.get("epoch") != epoch:
            return None
        age = float(r.get("cache_age_ms", 0.0))
        out = dict(r)
        out.update({"fresh": True, "stale": False, "age_ms": round(age, 2),
                    "id": f"ocr:{epoch}:{r.get('job_id')}"})
        return out

    def wait_for(self, epoch: int, budget_ms: float) -> dict | None:
        """Wait at most budget_ms for the in-flight OCR job of `epoch`; job keeps running on timeout.

        Returns a fresh OCR dict on success, an explicit failure dict if the job failed, or None
        on timeout / no matching job (pending async result will attach on a later frame).
        """
        with self._lock:
            j = self._inflight
            if j is None or j["epoch"] != epoch:
                j = self._jobs_by_epoch.get(int(epoch))
        done = False
        if j is not None and j["epoch"] == epoch:
            done = bool(j["event"].wait(max(0.0, float(budget_ms) / 1000.0)))
            if not done:
                done = bool(j["done"])
        else:
            r0 = self.lookup(epoch, reuse_ms=max(1000.0, float(budget_ms)))
            done = r0 is not None
        with self._lock:
            self.sync_calls += 1
            if done:
                self.sync_done += 1
            else:
                self.sync_timeouts += 1
        r = self.lookup(epoch, reuse_ms=max(1000.0, float(budget_ms)))
        if r is None and j is not None and j["epoch"] == epoch and j.get("error"):
            return {"ok": False, "items": [], "n_items": 0, "error": j["error"], "epoch": epoch,
                    "via": "sync_error", "fresh": False, "stale": True}
        return r

    def run_sync(self, frame: RawFrame, epoch: int, budget_ms: float) -> dict | None:
        """Start (or join) OCR and wait at most budget_ms; convenience wrapper around wait_for."""
        self.submit(frame, epoch, force=True)
        return self.wait_for(epoch, budget_ms)

    def wait_idle(self, timeout_s: float = 2.0) -> bool:
        with self._lock:
            j = self._inflight
        if j is None:
            return True
        return bool(j["event"].wait(max(0.0, float(timeout_s))))

    def stats(self) -> dict:
        with self._lock:
            latest = self._latest
            last_err = self._last_error
            inflight = self._inflight is not None
        d = {
            "backend": self.name, "min_interval_ms": self.min_interval_ms,
            "submitted": self.submitted, "completed": self.completed, "ok": self.ok,
            "errors": self.errors, "dropped_busy": self.dropped_busy,
            "skipped_cooldown": self.skipped_cooldown, "sync_calls": self.sync_calls,
            "sync_done": self.sync_done, "sync_timeouts": self.sync_timeouts,
            "in_flight": inflight, "last_error": last_err, "latency_ms": tracker_stats(self.tracker),
            "latest": ({"ok": latest.get("ok"), "n_items": latest.get("n_items"),
                        "epoch": latest.get("epoch"), "via": latest.get("via"),
                        "ms": latest.get("ms"), "latency_ms": latest.get("latency_ms")}
                       if latest else None),
        }
        if hasattr(self.backend, "calls"):
            d["backend_calls"] = self.backend.calls
        return d


# =====================================================================================
# Policy: fast features + optional semantic/OCR -> dry-run action decision
# =====================================================================================
def default_policy(fast: dict, semantic: dict | None, ocr: dict | None, gate: dict,
                   prev: dict | None, cfg: "EngineConfig") -> dict:
    """Deterministic demo policy. Emits dry-run action dicts only (never executes input)."""
    game = fast.get("game") or {}
    ga = game.get("suggested_action") if isinstance(game, dict) else None
    if isinstance(ga, dict) and ga.get("action"):
        out = dict(ga)
        out.setdefault("policy", "game_cv")
        out["confidence"] = _r(out.get("confidence", 0.7), 2)
        return out
    if gate.get("baseline"):
        return {"action": "observe", "policy": "default", "confidence": 0.4, "reason": "baseline"}
    roi = fast.get("roi_norm") or [0.0, 0.0, 1.0, 1.0]
    px = fast.get("roi_px") or [0, 0, int(gate.get("w") or 0), int(gate.get("h") or 0)]
    cx = round((float(roi[0]) + float(roi[2])) * 0.5, 4)
    cy = round((float(roi[1]) + float(roi[3])) * 0.5, 4)
    ppx = [int(round((px[0] + px[2]) * 0.5)), int(round((px[1] + px[3]) * 0.5))]
    score = float(fast.get("change_score") or gate.get("change_score") or 0.0)
    conf = 0.5 + min(0.25, score / 40.0)
    if semantic and not semantic.get("stale"):
        conf = min(0.9, conf + 0.15)
    if ocr and ocr.get("items"):
        conf = min(0.95, conf + 0.1)
    reasons = ["screen_change"]
    if fast.get("scene_cut"):
        reasons.append("scene_cut")
    return {"action": "inspect_roi", "policy": "default", "confidence": round(conf, 3),
            "reason": "+".join(reasons), "roi_norm": [round(float(x), 4) for x in roi],
            "point_norm": [cx, cy], "point_px": ppx}


# =====================================================================================
# Engine config + continuous video engine
# =====================================================================================
@dataclass
class EngineConfig:
    budget_ms: float = 50.0                 # frame-recv -> action-decision budget
    reserve_ms: float = 4.0                 # headroom kept inside budget for policy/dict build
    timer_slack_ms: float = 8.0             # headroom for OS timer/sleep overshoot on bounded waits
    hedge_wait_ms: float = 0.0              # max time to wait for an in-flight slow VLM (clamped to budget)
    ocr_mode: str = "async"                 # "off" | "async" | "sync"
    ocr_sync_budget_ms: float = 120.0       # bounded sync OCR wait (clamped to remaining budget)
    ocr_reuse_ms: float = 3000.0
    ocr_min_interval_ms: float = 400.0
    semantic_reuse_ms: float = 8000.0
    semantic_max_age_ms: float = 30000.0
    daemon_semantic_max_age_ms: float = 1800000.0
    include_stale_semantic: bool = True
    slow_min_interval_ms: float = 400.0
    keep_decisions: int = 64
    gate: GateConfig = field(default_factory=GateConfig)
    fast: FastConfig = field(default_factory=FastConfig)

    def summary(self) -> dict:
        return {
            "budget_ms": self.budget_ms, "reserve_ms": self.reserve_ms,
            "timer_slack_ms": self.timer_slack_ms,
            "hedge_wait_ms": self.hedge_wait_ms, "ocr_mode": self.ocr_mode,
            "ocr_sync_budget_ms": self.ocr_sync_budget_ms, "ocr_reuse_ms": self.ocr_reuse_ms,
            "semantic_reuse_ms": self.semantic_reuse_ms, "semantic_max_age_ms": self.semantic_max_age_ms,
            "daemon_semantic_max_age_ms": self.daemon_semantic_max_age_ms,
            "include_stale_semantic": self.include_stale_semantic,
            "slow_min_interval_ms": self.slow_min_interval_ms,
            "gate": asdict(self.gate), "fast": {
                "enable_generic": self.fast.enable_generic, "enable_game_cv": self.fast.enable_game_cv,
                "rhythm_hit_window_px": self.fast.rhythm_hit_window_px,
                "mario_enemy_ahead_px": self.fast.mario_enemy_ahead_px,
            },
        }


def _gate_public(gate: dict) -> dict:
    keys = ("changed", "baseline", "exact_dup", "change_score", "mean_abs", "changed_ratio",
            "hash_hamming", "dhash", "byte_hash", "roi_norm", "roi_px", "changed_cells",
            "changed_frac", "scene_cut", "threshold", "w", "h")
    return {k: gate.get(k) for k in keys if k in gate}


def _semantic_public(sem: dict | None) -> dict | None:
    if not sem:
        return None
    return {
        "app": str(sem.get("app") or "")[:80], "state": str(sem.get("state") or "")[:240],
        "progress": str(sem.get("progress") or "")[:160], "ms": sem.get("ms"),
        "ttft_ms": sem.get("ttft_ms"), "backend": sem.get("backend"),
        "source": sem.get("source"), "stale": bool(sem.get("stale")),
        "fresh": bool(sem.get("fresh")), "age_ms": _r(sem.get("cache_age_ms", sem.get("age_ms")), 1),
        "id": sem.get("id"), "epoch": sem.get("epoch"), "change_score": sem.get("change_score"),
    }


def _ocr_public(ocr: dict | None) -> dict | None:
    if not ocr:
        return None
    return {
        "items": [dict(it) for it in (ocr.get("items") or [])[:8]],
        "n_items": ocr.get("n_items", len(ocr.get("items") or [])),
        "ms": ocr.get("ms"), "latency_ms": ocr.get("latency_ms"),
        "via": ocr.get("via"), "fast": ocr.get("fast"),
        "fresh": bool(ocr.get("fresh", False)), "age_ms": _r(ocr.get("age_ms", ocr.get("cache_age_ms")), 2),
        "id": ocr.get("id"), "epoch": ocr.get("epoch"), "ok": bool(ocr.get("ok", True)),
        "error": ocr.get("error"),
    }


class ContinuousVideoEngine:
    """Consumes frames sequentially; emits a decision per frame within the latency budget."""

    HEDGES = ("fast_only", "fast_cached", "slow_in_budget", "fallback_fast", "error_fallback",
              "reuse_unchanged", "reuse_enriched")

    def __init__(self, config: EngineConfig | None = None, *, slow: SlowTier | None = None,
                 ocr: OCRWorker | None = None, policy: Callable | None = None):
        self.cfg = config or EngineConfig()
        self.gate = ChangeGateV6(self.cfg.gate)
        self.features = GenericFeatureExtractor(self.cfg.fast)
        self.game_cv = GameCVAdapter(self.cfg.fast)
        self.slow = slow
        self.ocr = ocr
        self.policy = policy or default_policy
        self._lock = threading.Lock()
        self._started_mono = time.perf_counter()
        self._warmup_ms: float | None = None
        self._reset_state()

    # -- lifecycle ---------------------------------------------------------------------
    def _reset_state(self):
        self._epoch = -1
        self._frame_index = 0
        self._prev_decision: dict | None = None
        self._history: deque = deque(maxlen=int(self.cfg.keep_decisions))
        self._counters: Counter = Counter()
        self._hedge_counts: Counter = Counter()
        self._semantic_counts: Counter = Counter()
        self._slow_submit_counts: Counter = Counter()
        self._ocr_submit_counts: Counter = Counter()
        self._gate_scores: deque = deque(maxlen=4000)
        self._gate_ratios: deque = deque(maxlen=4000)
        self._gate_hamming: deque = deque(maxlen=4000)
        self._roi_cells: deque = deque(maxlen=4000)
        self._cold: dict | None = None
        self._trackers: dict[str, LatencyTracker] = {
            "decision_all": LatencyTracker(budget_ms=self.cfg.budget_ms, max_samples=20000),
            "decision_cold": LatencyTracker(budget_ms=self.cfg.budget_ms, max_samples=2000),
            "decision_warm": LatencyTracker(budget_ms=self.cfg.budget_ms, max_samples=20000),
            "changed_decision": LatencyTracker(budget_ms=self.cfg.budget_ms, max_samples=20000),
            "reuse_decision": LatencyTracker(budget_ms=self.cfg.budget_ms, max_samples=20000),
            "reuse_exact_dup": LatencyTracker(budget_ms=self.cfg.budget_ms, max_samples=20000),
            "reuse_gray_unchanged": LatencyTracker(budget_ms=self.cfg.budget_ms, max_samples=20000),
            "reuse_enriched_decision": LatencyTracker(budget_ms=self.cfg.budget_ms, max_samples=5000),
            "gate": LatencyTracker(budget_ms=None, max_samples=20000),
            "fast_cv": LatencyTracker(budget_ms=None, max_samples=10000),
            "fast_decision": LatencyTracker(budget_ms=self.cfg.budget_ms, max_samples=10000),
            "slow_wait": LatencyTracker(budget_ms=None, max_samples=5000),
            "ocr_sync_wait": LatencyTracker(budget_ms=None, max_samples=2000),
            "content_to_action": LatencyTracker(budget_ms=None, max_samples=20000),
            "semantic_fresh_decision": LatencyTracker(budget_ms=self.cfg.budget_ms, max_samples=10000),
            "semantic_cold_decision": LatencyTracker(budget_ms=self.cfg.budget_ms, max_samples=10000),
        }

    def reset(self):
        with self._lock:
            self.gate.reset()
            self.features.reset()
            self._reset_state()
            self._started_mono = time.perf_counter()

    def start(self):
        # One-time warm-up outside the per-frame latency budget (cvlib import, PIL/numpy paths).
        if self._warmup_ms is None:
            t_w = time.perf_counter()
            if self.cfg.fast.enable_game_cv:
                self.game_cv.warmup()
            if self.cfg.fast.enable_generic:
                self.features.warmup()
            self._warmup_ms = round((time.perf_counter() - t_w) * 1000.0, 3)
        if self.slow is not None:
            self.slow.start()
        if self.ocr is not None:
            pass

    def stop(self):
        if self.slow is not None:
            self.slow.stop()
        if self.ocr is not None:
            self.ocr.wait_idle(0.2)

    # -- internals ---------------------------------------------------------------------
    def _now_latency_ms(self, t_recv: float, t_end: float | None = None) -> float:
        return max(0.0, ((t_end if t_end is not None else time.perf_counter()) - t_recv) * 1000.0)

    def _content_est(self, raw: RawFrame, latency_ms: float) -> float | None:
        if raw.frame_age_ms is None:
            return None
        return round(float(raw.frame_age_ms) + float(raw.stream_shot_ms or 0.0) + latency_ms, 2)

    def _timing(self, raw: RawFrame, latency_ms: float, gate: dict, *, fast_cv_ms: float = 0.0,
                slow_wait_ms: float = 0.0, ocr_wait_ms: float = 0.0, ocr_ms: float | None = None,
                policy_ms: float = 0.0) -> dict:
        gt = gate.get("timing") or {}
        est = self._content_est(raw, latency_ms)
        return {
            "frame_to_action_ms": round(latency_ms, 3),
            "content_to_action_ms_est": est,
            "budget_ms": self.cfg.budget_ms,
            "budget_ok": bool(latency_ms <= self.cfg.budget_ms),
            "gate_ms": _r(gt.get("gate_ms"), 3),
            "gate_hash_ms": _r(gt.get("hash_ms"), 3),
            "gate_gray_decode_ms": _r(gt.get("gray_decode_ms"), 3),
            "gate_diff_ms": _r(gt.get("diff_ms"), 3),
            "fast_cv_ms": _r(fast_cv_ms, 3),
            "slow_wait_ms": _r(slow_wait_ms, 3),
            "ocr_wait_ms": _r(ocr_wait_ms, 3),
            "ocr_ms": _r(ocr_ms, 2) if ocr_ms is not None else None,
            "policy_ms": _r(policy_ms, 3),
            "frame_age_ms": raw.frame_age_ms,
            "stream_shot_ms": raw.stream_shot_ms,
        }

    def _record(self, dec: dict, t_recv: float, *, cold: bool, changed: bool, enriched: bool,
                fast_cv_ms: float, slow_wait_ms: float, ocr_wait_ms: float,
                semantic_fresh: bool, semantic_stale: bool, hedge: str,
                exact_dup: bool = False) -> None:
        lat = float(dec["timing"]["frame_to_action_ms"])
        ok = bool(dec["timing"]["budget_ok"])
        self._trackers["decision_all"].add(lat, ok=ok)
        self._trackers["decision_cold" if cold else "decision_warm"].add(lat, ok=ok)
        if changed:
            self._trackers["changed_decision"].add(lat, ok=ok)
            self._trackers["fast_decision"].add(lat, ok=ok)
        else:
            self._trackers["reuse_decision"].add(lat, ok=ok)
            self._trackers["reuse_exact_dup" if exact_dup else "reuse_gray_unchanged"].add(lat, ok=ok)
            if enriched:
                self._trackers["reuse_enriched_decision"].add(lat, ok=ok)
        self._trackers["gate"].add(float(dec["timing"].get("gate_ms") or 0.0), ok=True)
        if changed:
            self._trackers["fast_cv"].add(fast_cv_ms, ok=True)
        if slow_wait_ms > 0:
            self._trackers["slow_wait"].add(slow_wait_ms, ok=True)
        if ocr_wait_ms > 0:
            self._trackers["ocr_sync_wait"].add(ocr_wait_ms, ok=True)
        est = dec["timing"].get("content_to_action_ms_est")
        if est is not None:
            self._trackers["content_to_action"].add(float(est), ok=ok)
        if changed:
            if semantic_fresh:
                self._trackers["semantic_fresh_decision"].add(lat, ok=ok)
            else:
                self._trackers["semantic_cold_decision"].add(lat, ok=ok)
        self._hedge_counts[hedge] += 1
        if not ok:
            self._counters["budget_overruns"] += 1
        if dec.get("fallback"):
            self._counters["fallback_decisions"] += 1
        if dec.get("degraded"):
            self._counters["degraded_decisions"] += 1
        if semantic_fresh:
            self._semantic_counts["fresh"] += 1
        elif semantic_stale:
            self._semantic_counts["stale"] += 1
        else:
            self._semantic_counts["none"] += 1

    def _base_decision(self, raw: RawFrame, gate: dict, *, epoch: int, changed: bool, baseline: bool,
                       reason: str, action: dict, fast_block: dict | None, semantic: dict | None,
                       ocr: dict | None, hedge: str, fallback: bool, degraded: bool,
                       timing: dict) -> dict:
        return {
            "frame_seq": raw.seq, "source_seq": raw.source_seq, "epoch": epoch,
            "t_wall": round(raw.t_wall, 4),
            "changed": bool(changed), "baseline": bool(baseline), "reason": reason,
            "action": action,
            "gate": _gate_public(gate),
            "fast": fast_block,
            "semantic": _semantic_public(semantic),
            "ocr": _ocr_public(ocr),
            "hedge": hedge, "fallback": bool(fallback), "degraded": bool(degraded),
            "timing": timing,
        }

    # -- main per-frame entry point -------------------------------------------------------
    def process(self, raw: RawFrame) -> dict:
        if raw is None or not raw.jpeg:
            raise ValueError("process() requires a RawFrame with jpeg bytes")
        t_proc0 = time.perf_counter()
        t_recv = raw.t_recv if raw.t_recv else t_proc0
        t_recv = min(t_recv, t_proc0)  # never negative
        cfg = self.cfg
        cold = (self._frame_index == 0)
        self._frame_index += 1
        self._counters["frames_seen"] += 1

        gate = self.gate.evaluate(raw.jpeg)
        gate_ms = float((gate.get("timing") or {}).get("gate_ms") or 0.0)

        # ---- gate error -> explicit fallback, never raise --------------------------------
        if not gate.get("ok"):
            self._counters["gate_errors"] += 1
            t_dec = time.perf_counter()
            lat = self._now_latency_ms(t_recv, t_dec)
            timing = self._timing(raw, lat, gate)
            fast_block = {"error": gate.get("error"), "roi_norm": None, "roi_px": None,
                          "scene_cut": False, "change_score": 0.0, "features": None, "game": None}
            action = {"action": "noop", "policy": "error_fallback", "confidence": 0.0,
                      "reason": "gate_error", "error": gate.get("error")}
            dec = self._base_decision(raw, gate, epoch=self._epoch, changed=False, baseline=False,
                                      reason="gate_error", action=action, fast_block=fast_block,
                                      semantic=None, ocr=None, hedge="error_fallback",
                                      fallback=True, degraded=True, timing=timing)
            self._record(dec, t_recv, cold=cold, changed=False, enriched=False, fast_cv_ms=0.0,
                         slow_wait_ms=0.0, ocr_wait_ms=0.0, semantic_fresh=False,
                         semantic_stale=False, hedge="error_fallback")
            self._prev_decision = dec
            self._history.append(self._slim_row(dec))
            return dec

        # ---- unchanged path: reuse previous decision (optionally enriched by async slow) ----
        if not gate.get("changed") and not gate.get("baseline") and self._prev_decision is not None:
            self._counters["unchanged_frames"] += 1
            if gate.get("exact_dup"):
                self._counters["exact_dup_frames"] += 1
            self._gate_scores.append(float(gate.get("change_score") or 0.0))
            self._gate_ratios.append(float(gate.get("changed_ratio") or 0.0))
            self._gate_hamming.append(int(gate.get("hash_hamming") or 0))
            prev = self._prev_decision
            epoch = self._epoch
            sem_new = None
            ocr_new = None
            if self.slow is not None and not self.slow.read_only:
                s = self.slow.lookup(epoch, allow_epochless=False, allow_stale=False)
                if s is not None and s.get("id") != (prev.get("semantic") or {}).get("id"):
                    sem_new = s
            if self.ocr is not None and cfg.ocr_mode != "off":
                o = self.ocr.lookup(epoch, reuse_ms=cfg.ocr_reuse_ms)
                if o is not None and o.get("id") != (prev.get("ocr") or {}).get("id"):
                    ocr_new = o
            enriched = bool(sem_new or ocr_new)
            if enriched:
                self._counters["reuse_enriched_frames"] += 1
                if sem_new is not None and self.slow is not None:
                    self.slow.reuse_enrich += 1
                sem_internal = sem_new if sem_new is not None else self._public_to_semantic(prev.get("semantic"))
                ocr_use = ocr_new if ocr_new is not None else self._public_to_ocr(prev.get("ocr"))
                t_pol0 = time.perf_counter()
                action = self.policy(prev.get("fast") or {}, sem_internal, ocr_use, gate, prev, cfg)
                policy_ms = (time.perf_counter() - t_pol0) * 1000.0
                t_dec = time.perf_counter()
                lat = self._now_latency_ms(t_recv, t_dec)
                timing = self._timing(raw, lat, gate, fast_cv_ms=0.0, slow_wait_ms=0.0,
                                      ocr_wait_ms=0.0, policy_ms=policy_ms)
                sem_for_dec = sem_new if sem_new is not None else self._public_to_semantic(prev.get("semantic"))
                ocr_for_dec = ocr_new if ocr_new is not None else self._public_to_ocr(prev.get("ocr"))
                degraded = bool((sem_for_dec or {}).get("stale")) or (
                    sem_for_dec is None and self.slow is not None)
                dec = self._base_decision(
                    raw, gate, epoch=epoch, changed=False, baseline=False, reason="unchanged",
                    action=action, fast_block=prev.get("fast"), semantic=sem_for_dec,
                    ocr=ocr_for_dec, hedge="reuse_enriched", fallback=False, degraded=degraded,
                    timing=timing)
                dec["enriched_by"] = (["semantic"] if sem_new is not None else []) + (
                    ["ocr"] if ocr_new is not None else [])
                dec["cold"] = False
                self._record(dec, t_recv, cold=False, changed=False, enriched=True, fast_cv_ms=0.0,
                             slow_wait_ms=0.0, ocr_wait_ms=0.0,
                             semantic_fresh=bool(sem_for_dec and not sem_for_dec.get("stale")),
                             semantic_stale=bool(sem_for_dec and sem_for_dec.get("stale")),
                             hedge="reuse_enriched", exact_dup=bool(gate.get("exact_dup")))
                self._prev_decision = dec
                self._history.append(self._slim_row(dec))
                return dec
            # pure reuse
            t_dec = time.perf_counter()
            lat = self._now_latency_ms(t_recv, t_dec)
            timing = self._timing(raw, lat, gate)
            dec = {
                **prev,
                "frame_seq": raw.seq, "source_seq": raw.source_seq, "epoch": epoch,
                "t_wall": round(raw.t_wall, 4),
                "changed": False, "baseline": False, "reason": "unchanged", "cold": False,
                "gate": _gate_public(gate), "hedge": "reuse_unchanged", "fallback": False,
                "timing": timing,
            }
            sem_prev = self._public_to_semantic(prev.get("semantic"))
            dec["degraded"] = bool((sem_prev or {}).get("stale")) or (
                sem_prev is None and self.slow is not None)
            self._record(dec, t_recv, cold=False, changed=False, enriched=False, fast_cv_ms=0.0,
                         slow_wait_ms=0.0, ocr_wait_ms=0.0,
                         semantic_fresh=bool(sem_prev and not sem_prev.get("stale")),
                         semantic_stale=bool(sem_prev and sem_prev.get("stale")),
                         hedge="reuse_unchanged", exact_dup=bool(gate.get("exact_dup")))
            self._prev_decision = dec
            self._history.append(self._slim_row(dec))
            return dec

        # ---- changed / baseline path --------------------------------------------------------
        self._epoch += 1
        epoch = self._epoch
        baseline = bool(gate.get("baseline"))
        self._counters["changed_frames"] += 1
        if baseline:
            self._counters["baseline_frames"] += 1
        if gate.get("scene_cut"):
            self._counters["scene_cuts"] += 1
        self._gate_scores.append(float(gate.get("change_score") or 0.0))
        self._gate_ratios.append(float(gate.get("changed_ratio") or 0.0))
        self._gate_hamming.append(int(gate.get("hash_hamming") or 0))
        self._roi_cells.append(int(gate.get("changed_cells") or 0))

        # 1) slow tier: lookup (read-only cache) + async submit
        sem: dict | None = None
        slow_submit = None
        slow_status = "not_configured"
        if self.slow is not None:
            sem = self.slow.lookup(epoch, allow_epochless=True, allow_stale=cfg.include_stale_semantic)
            if sem is not None:
                slow_status = "cache_fresh" if sem.get("fresh") else "cache_stale"
            else:
                meta = {"seq": raw.seq, "epoch": epoch, "change_score": gate.get("change_score"),
                        "t_wall": raw.t_wall, "baseline": baseline}
                slow_submit = self.slow.submit(raw.jpeg, meta)
                self._slow_submit_counts[slow_submit] += 1
                slow_status = "cache_miss" if self.slow.read_only else "submitted"

        # 2) OCR tier: cached (same epoch) else start the job now; sync waits AFTER the fast path
        #    (the OCR job overlaps the fast path; sync wait uses only leftover budget).
        ocr_res: dict | None = None
        ocr_submit = None
        ocr_wait_ms = 0.0
        ocr_sync_pending = False
        if self.ocr is not None and cfg.ocr_mode != "off":
            ocr_res = self.ocr.lookup(epoch, reuse_ms=cfg.ocr_reuse_ms)
            if ocr_res is None:
                if cfg.ocr_mode == "sync":
                    st_o = self.ocr.submit(raw, epoch, force=True)
                    ocr_submit = "sync" if st_o in ("started", "busy") else f"sync_{st_o}"
                    ocr_sync_pending = st_o in ("started", "busy")
                else:
                    ocr_submit = self.ocr.submit(raw, epoch)
                self._ocr_submit_counts[ocr_submit] += 1

        # 3) fast path: RGB decode -> generic features -> optional game CV
        t_fast0 = time.perf_counter()
        rgb_res = decode_rgb_jpeg(raw.jpeg)
        rgb = rgb_res["rgb"]
        rgb_ms = float(rgb_res.get("ms") or 0.0)
        fast_block: dict = {
            "roi_norm": gate.get("roi_norm"), "roi_px": gate.get("roi_px"),
            "scene_cut": bool(gate.get("scene_cut")), "change_score": gate.get("change_score"),
            "hash_hamming": gate.get("hash_hamming"), "rgb_decode_ms": _r(rgb_ms, 3),
            "features": None, "game": None, "error": rgb_res.get("error"),
        }
        feat_ms = 0.0
        game_ms = 0.0
        if rgb is not None:
            # game CV first: when a calibrated game canvas is recognised the game policy owns
            # the action and generic ROI descriptors are unnecessary (saves ~2-4 ms on game frames).
            game_recognized = False
            if cfg.fast.enable_game_cv:
                gr = self.game_cv.analyze(rgb)
                fast_block["game"] = gr
                game_ms = float(gr.get("ms") or 0.0)
                game_recognized = bool(gr.get("game") in ("mario", "rhythm") and gr.get("suggested_action"))
            if cfg.fast.enable_generic and not game_recognized:
                fr = self.features.analyze(rgb, gate)
                fast_block["features"] = fr["features"]
                feat_ms = float(fr["ms"])
            else:
                fast_block["features_skipped"] = "game_recognized" if game_recognized else "disabled"
        fast_cv_ms = (time.perf_counter() - t_fast0) * 1000.0
        fast_block["feature_ms"] = _r(feat_ms, 3)
        fast_block["game_ms"] = _r(game_ms, 3)
        fast_block["fast_cv_ms"] = _r(fast_cv_ms, 3)

        # 3b) bounded sync OCR wait: only leftover budget after the fast path; job keeps running
        if ocr_sync_pending and ocr_res is None and self.ocr is not None:
            elapsed = self._now_latency_ms(t_recv)
            remaining = cfg.budget_ms - cfg.reserve_ms - cfg.timer_slack_ms - elapsed
            budget = max(0.0, min(cfg.ocr_sync_budget_ms, remaining))
            t_o = time.perf_counter()
            ocr_res = self.ocr.wait_for(epoch, budget)
            ocr_wait_ms = (time.perf_counter() - t_o) * 1000.0

        # 4) hedge wait for an in-flight slow VLM (bounded by hedge_wait_ms AND remaining budget)
        slow_wait_ms = 0.0
        if (self.slow is not None and not self.slow.read_only and slow_submit == "started"
                and (sem is None or not sem.get("fresh"))):
            if cfg.hedge_wait_ms > 0:
                elapsed = self._now_latency_ms(t_recv)
                budget_left = cfg.budget_ms - cfg.reserve_ms - cfg.timer_slack_ms - elapsed
                wait_ms = min(float(cfg.hedge_wait_ms), max(0.0, budget_left))
                t_w0 = time.perf_counter()
                if wait_ms > 0:
                    self.slow.wait_epoch(epoch, wait_ms / 1000.0)
                slow_wait_ms = (time.perf_counter() - t_w0) * 1000.0
                r = self.slow.lookup(epoch, fresh_ms=1e12, max_age_ms=max(cfg.semantic_max_age_ms, 1e6),
                                     allow_epochless=False, allow_stale=True)
                if r is not None:
                    r["source"] = "slow_worker"
                    r["fresh"] = True
                    r["stale"] = False
                    sem = r
                    slow_status = "slow_in_budget"
                    with self.slow._lock:
                        self.slow.in_budget_hits += 1
                else:
                    slow_status = "fallback_fast"
            else:
                slow_status = "fallback_fast"
        if self.slow is not None and sem is None:
            slow_status = "fallback_fast"

        # 5) policy + decision timing (action decision point)
        t_pol0 = time.perf_counter()
        action = self.policy(fast_block, sem, ocr_res, gate, self._prev_decision, cfg)
        policy_ms = (time.perf_counter() - t_pol0) * 1000.0
        t_decision = time.perf_counter()
        latency_ms = self._now_latency_ms(t_recv, t_decision)

        semantic_stale = bool(sem and sem.get("stale"))
        semantic_fresh = bool(sem and not sem.get("stale"))
        if self.slow is None:
            hedge = "fast_only"
            fallback = False
            degraded = False
        elif slow_status == "slow_in_budget":
            hedge = "slow_in_budget"
            fallback = False
            degraded = False
        elif sem is not None:
            hedge = "fast_cached"
            fallback = False
            degraded = bool(semantic_stale)
        else:
            hedge = "fallback_fast"
            fallback = True
            degraded = True
        if ocr_res is not None and not ocr_res.get("ok"):
            degraded = True

        timing = self._timing(raw, latency_ms, gate, fast_cv_ms=fast_cv_ms,
                              slow_wait_ms=slow_wait_ms, ocr_wait_ms=ocr_wait_ms,
                              ocr_ms=(ocr_res.get("ms") if ocr_res is not None else None),
                              policy_ms=policy_ms)
        dec = self._base_decision(
            raw, gate, epoch=epoch, changed=True, baseline=baseline,
            reason="baseline" if baseline else ("scene_cut" if gate.get("scene_cut") else "changed"),
            action=action, fast_block=fast_block, semantic=sem, ocr=ocr_res,
            hedge=hedge, fallback=fallback, degraded=degraded, timing=timing)
        dec["slow_status"] = slow_status
        dec["slow_submit"] = slow_submit
        dec["ocr_submit"] = ocr_submit
        dec["cold"] = bool(cold)
        self._record(dec, t_recv, cold=cold, changed=True, enriched=False, fast_cv_ms=fast_cv_ms,
                     slow_wait_ms=slow_wait_ms, ocr_wait_ms=ocr_wait_ms,
                     semantic_fresh=semantic_fresh, semantic_stale=semantic_stale, hedge=hedge)
        if cold and self._cold is None:
            self._cold = {
                "frame_seq": raw.seq, "baseline": baseline, "latency_ms": round(latency_ms, 3),
                "gate_ms": _r(gate_ms, 3), "fast_cv_ms": _r(fast_cv_ms, 3),
                "slow_wait_ms": _r(slow_wait_ms, 3), "ocr_wait_ms": _r(ocr_wait_ms, 3),
                "hedge": hedge, "fallback": fallback, "degraded": degraded,
                "content_to_action_ms_est": timing.get("content_to_action_ms_est"),
                "budget_ms": cfg.budget_ms, "budget_ok": bool(latency_ms <= cfg.budget_ms),
            }
        self._prev_decision = dec
        self._history.append(self._slim_row(dec))
        return dec

    # -- helpers to reconstruct internal blocks from public decision (for enrichment) -----
    @staticmethod
    def _public_to_semantic(sem: dict | None) -> dict | None:
        if not sem:
            return None
        return {
            "app": sem.get("app"), "state": sem.get("state"), "progress": sem.get("progress"),
            "ms": sem.get("ms"), "ttft_ms": sem.get("ttft_ms"), "backend": sem.get("backend"),
            "source": sem.get("source"), "stale": bool(sem.get("stale")), "fresh": bool(sem.get("fresh")),
            "cache_age_ms": sem.get("age_ms"), "id": sem.get("id"), "epoch": sem.get("epoch"),
            "change_score": sem.get("change_score"),
        }

    @staticmethod
    def _public_to_ocr(ocr: dict | None) -> dict | None:
        if not ocr:
            return None
        return {
            "items": [dict(it) for it in (ocr.get("items") or [])],
            "n_items": ocr.get("n_items"), "ms": ocr.get("ms"), "latency_ms": ocr.get("latency_ms"),
            "via": ocr.get("via"), "fast": ocr.get("fast"), "fresh": bool(ocr.get("fresh")),
            "stale": not bool(ocr.get("fresh")), "age_ms": ocr.get("age_ms"),
            "id": ocr.get("id"), "epoch": ocr.get("epoch"), "ok": bool(ocr.get("ok", True)),
            "error": ocr.get("error"),
        }

    @staticmethod
    def _slim_row(dec: dict) -> dict:
        t = dec.get("timing") or {}
        game = ((dec.get("fast") or {}).get("game") or {}).get("game")
        sem = dec.get("semantic") or {}
        ocr = dec.get("ocr") or {}
        return {
            "frame_seq": dec.get("frame_seq"), "epoch": dec.get("epoch"),
            "changed": dec.get("changed"), "baseline": dec.get("baseline"),
            "reason": dec.get("reason"), "hedge": dec.get("hedge"),
            "fallback": dec.get("fallback"), "degraded": dec.get("degraded"),
            "action": (dec.get("action") or {}).get("action"),
            "game": game,
            "change_score": (dec.get("gate") or {}).get("change_score"),
            "roi_cells": (dec.get("gate") or {}).get("changed_cells"),
            "frame_to_action_ms": t.get("frame_to_action_ms"),
            "gate_ms": t.get("gate_ms"), "fast_cv_ms": t.get("fast_cv_ms"),
            "slow_wait_ms": t.get("slow_wait_ms"), "ocr_wait_ms": t.get("ocr_wait_ms"),
            "budget_ok": t.get("budget_ok"),
            "semantic_source": sem.get("source"), "semantic_stale": sem.get("stale"),
            "ocr_n": ocr.get("n_items"),
        }

    # -- API ---------------------------------------------------------------------------
    def history(self) -> list[dict]:
        with self._lock:
            return list(self._history)

    def last_decision(self) -> dict | None:
        return self._prev_decision

    def snapshot(self) -> dict:
        """Compact state for optional daemon /state."""
        last = self._prev_decision
        slim_last = None
        if last is not None:
            slim_last = {
                "frame_seq": last.get("frame_seq"), "epoch": last.get("epoch"),
                "changed": last.get("changed"), "baseline": last.get("baseline"),
                "reason": last.get("reason"), "hedge": last.get("hedge"),
                "fallback": last.get("fallback"), "degraded": last.get("degraded"),
                "action": last.get("action"), "semantic": last.get("semantic"),
                "ocr": ({"n_items": (last.get("ocr") or {}).get("n_items"),
                         "via": (last.get("ocr") or {}).get("via")} if last.get("ocr") else None),
                "game": ((last.get("fast") or {}).get("game") or {}).get("game"),
                "roi_norm": (last.get("fast") or {}).get("roi_norm"),
                "timing": last.get("timing"),
            }
        return {
            "ok": True, "service": "continuous_video_v6", "version": SERVICE_VERSION,
            "uptime_s": round(time.perf_counter() - self._started_mono, 1),
            "frames_seen": self._counters.get("frames_seen", 0),
            "changed_frames": self._counters.get("changed_frames", 0),
            "unchanged_frames": self._counters.get("unchanged_frames", 0),
            "epoch": self._epoch,
            "last": slim_last,
            "hedge_counts": dict(self._hedge_counts),
            "counters": dict(self._counters),
            "latency_ms": {
                "decision_all": tracker_stats(self._trackers["decision_all"]),
                "decision_warm": tracker_stats(self._trackers["decision_warm"]),
                "decision_cold": tracker_stats(self._trackers["decision_cold"]),
            },
            "budget": {"budget_ms": self.cfg.budget_ms,
                       "over_budget": self._trackers["decision_all"].over_budget},
            "mode": "continuous video -> change-gated fast path -> dry-run action decision; async slow tier",
        }

    def metrics(self) -> dict:
        with self._lock:
            counters = dict(self._counters)
            hedge_counts = dict(self._hedge_counts)
            sem_counts = dict(self._semantic_counts)
            slow_submits = dict(self._slow_submit_counts)
            ocr_submits = dict(self._ocr_submit_counts)
            trackers = {k: tracker_stats(t) for k, t in self._trackers.items()}
            gate_scores = list(self._gate_scores)
            gate_ratios = list(self._gate_ratios)
            gate_ham = list(self._gate_hamming)
            roi_cells = list(self._roi_cells)
            cold = dict(self._cold) if self._cold else None
            history_len = len(self._history)
            last = self._slim_row(self._prev_decision) if self._prev_decision else None
            all_stats = trackers["decision_all"]
            n_all = max(1, int(all_stats.get("count") or 0))
            fallback_n = int(counters.get("fallback_decisions", 0))
            changed_n = int(counters.get("changed_frames", 0))
            unchanged_n = int(counters.get("unchanged_frames", 0))
            n_nondup = sum(1 for _ in gate_scores) or 0
        slow_stats = self.slow.stats() if self.slow is not None else None
        ocr_stats = self.ocr.stats() if self.ocr is not None else None
        return {
            "service": "continuous_video_v6", "version": SERVICE_VERSION,
            "uptime_s": round(time.perf_counter() - self._started_mono, 1),
            "warmup_ms": self._warmup_ms,
            "config": self.cfg.summary(),
            "counters": counters,
            "change_gate": {
                "frames_scored": n_nondup,
                "changed_events": int(counters.get("changed_frames", 0) - counters.get("baseline_frames", 0)),
                "changed_frames_incl_baseline": int(counters.get("changed_frames", 0)),
                "baseline_frames": int(counters.get("baseline_frames", 0)),
                "unchanged_frames": unchanged_n,
                "exact_dup_frames": int(counters.get("exact_dup_frames", 0)),
                "scene_cuts": int(counters.get("scene_cuts", 0)),
                "gate_errors": int(counters.get("gate_errors", 0)),
                "change_score": ms_stats(gate_scores, budget_ms=self.cfg.gate.threshold),
                "changed_ratio": ms_stats(gate_ratios),
                "hash_hamming": ms_stats(gate_ham),
                "roi_cells": ms_stats(roi_cells),
            },
            "latency_ms": trackers,
            "cold": cold,
            "warm": {
                "frames": max(0, int(counters.get("frames_seen", 0)) - 1),
                "decision": trackers["decision_warm"],
                "changed": trackers["changed_decision"],
                "reuse": trackers["reuse_decision"],
                "reuse_exact_dup": trackers["reuse_exact_dup"],
                "reuse_gray_unchanged": trackers["reuse_gray_unchanged"],
                "reuse_enriched": trackers["reuse_enriched_decision"],
                "fast_cv": trackers["fast_cv"],
            },
            "hedge": {
                "counts": hedge_counts,
                "fallback_count": fallback_n,
                "fallback_rate": round(fallback_n / max(1, int(all_stats.get("count") or 0)), 4),
                "changed_fallback_rate": round(fallback_n / max(1, changed_n), 4),
                "budget_ms": self.cfg.budget_ms,
                "over_budget": int(counters.get("budget_overruns", 0)),
                "over_budget_rate": round(int(counters.get("budget_overruns", 0)) / n_all, 4),
                "slow_submits": slow_submits,
                "ocr_submits": ocr_submits,
            },
            "semantic": {
                "fresh_decisions": int(sem_counts.get("fresh", 0)),
                "stale_decisions": int(sem_counts.get("stale", 0)),
                "none_decisions": int(sem_counts.get("none", 0)),
                "fresh_decision_latency_ms": trackers["semantic_fresh_decision"],
                "cold_decision_latency_ms": trackers["semantic_cold_decision"],
                "slow_tier": slow_stats,
            },
            "ocr": ocr_stats,
            "history_len": history_len,
            "last": last,
        }


# =====================================================================================
# Continuous loop driver
# =====================================================================================
class ContinuousVideoLoop:
    """Pull frames from a source at an optional target fps and feed the engine."""

    def __init__(self, source, engine: ContinuousVideoEngine, *, target_fps: float | None = None,
                 on_decision: Callable[[dict], None] | None = None, max_source_errors: int = 8,
                 retry_sleep_s: float = 0.01):
        self.source = source
        self.engine = engine
        self.target_fps = float(target_fps) if target_fps else None
        self.on_decision = on_decision
        self.max_source_errors = int(max_source_errors)
        self.retry_sleep_s = float(retry_sleep_s)
        self.frames = 0
        self.source_errors = 0
        self.consecutive_errors = 0
        self.elapsed_s = 0.0
        self.achieved_fps = 0.0
        self.started_wall: float | None = None
        self.ended_wall: float | None = None
        self.stopped_early = False
        self.last_error: str | None = None

    def run(self, *, max_frames: int | None = None, duration_s: float | None = None,
            stop_event: threading.Event | None = None) -> dict:
        stop = stop_event or threading.Event()
        self.engine.start()
        t0 = time.perf_counter()
        self.started_wall = time.time()
        period = (1.0 / self.target_fps) if self.target_fps else 0.0
        next_t = t0
        self.frames = 0
        self.source_errors = 0
        self.consecutive_errors = 0
        self.last_error = None
        while not stop.is_set():
            now = time.perf_counter()
            if duration_s is not None and (now - t0) >= duration_s:
                break
            if max_frames is not None and self.frames >= max_frames:
                break
            if period:
                if next_t > now:
                    if stop.wait(next_t - now):
                        break
                next_t += period
                if next_t < time.perf_counter():
                    next_t = time.perf_counter()
            raw = self.source.get()
            if raw is None:
                if getattr(self.source, "exhausted", False):
                    break
                self.source_errors += 1
                self.consecutive_errors += 1
                self.last_error = getattr(self.source, "last_error", None) or "source_returned_none"
                if self.consecutive_errors >= self.max_source_errors:
                    self.stopped_early = True
                    break
                if self.retry_sleep_s > 0:
                    stop.wait(self.retry_sleep_s)
                continue
            self.consecutive_errors = 0
            try:
                dec = self.engine.process(raw)
            except Exception as e:  # noqa: BLE001
                # defensive: engine.process should never raise for valid frames
                self.source_errors += 1
                self.last_error = f"engine:{type(e).__name__}: {e}"[:200]
                continue
            self.frames += 1
            if self.on_decision is not None:
                try:
                    self.on_decision(dec)
                except Exception:
                    pass
        self.elapsed_s = round(time.perf_counter() - t0, 3)
        self.ended_wall = time.time()
        self.achieved_fps = round(self.frames / max(1e-6, self.elapsed_s), 2)
        return self.summary()

    def summary(self) -> dict:
        return {
            "frames": self.frames, "source_errors": self.source_errors,
            "stopped_early": self.stopped_early, "last_error": self.last_error,
            "elapsed_s": self.elapsed_s, "achieved_fps": self.achieved_fps,
            "target_fps": self.target_fps, "started_wall": self.started_wall,
            "ended_wall": self.ended_wall,
        }


# =====================================================================================
# Optional read-only state HTTP server (integration sketch: GET /health /state /metrics)
# =====================================================================================
class StateHTTPServer:
    """Tiny JSON server exposing engine.snapshot()/metrics(); no POST, no control endpoints."""

    def __init__(self, engine: ContinuousVideoEngine, *, loop: ContinuousVideoLoop | None = None,
                 host: str = "127.0.0.1", port: int = DEFAULT_STATE_PORT):
        self.engine = engine
        self.loop = loop
        self.host = host
        self.port = int(port)
        self._srv: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _handler(self):
        engine = self.engine
        loop = self.loop

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def _send(self, code: int, obj: dict):
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/health", "/state"):
                    d = engine.snapshot()
                    if loop is not None:
                        d["loop"] = {"frames": loop.frames, "source_errors": loop.source_errors,
                                     "achieved_fps": loop.achieved_fps}
                    self._send(200, d)
                elif path == "/metrics":
                    d = engine.metrics()
                    if loop is not None:
                        d["loop"] = loop.summary()
                    self._send(200, d)
                elif path == "/history":
                    self._send(200, {"ok": True, "history": engine.history()})
                else:
                    self._send(404, {"ok": False, "error": "not found"})

            def do_POST(self):
                self._send(405, {"ok": False, "error": "read-only state server"})

        return Handler

    @property
    def server_address(self):
        return self._srv.server_address if self._srv is not None else (self.host, self.port)

    def start_background(self):
        self._srv = ThreadingHTTPServer((self.host, self.port), self._handler())
        self._srv.daemon_threads = True
        self.port = int(self._srv.server_address[1])
        self._thread = threading.Thread(target=self._srv.serve_forever, name="cv6-state-http", daemon=True)
        self._thread.start()
        return self._srv

    def stop(self):
        if self._srv is not None:
            try:
                self._srv.shutdown()
                self._srv.server_close()
            except Exception:
                pass
            self._srv = None


# =====================================================================================
# Convenience builders + CLI
# =====================================================================================
def build_engine(*, budget_ms: float = 50.0, hedge_wait_ms: float = 0.0,
                 slow_backend: str = "none", slow_latency_ms: float = 120.0,
                 slow_fail: bool = False, ocr_mode: str = "off",
                 semantic_url: str = DEFAULT_SEMANTIC_URL, ocr_fast: bool = True,
                 include_stale_semantic: bool = True, ocr_sync_budget_ms: float = 120.0,
                 policy: Callable | None = None) -> ContinuousVideoEngine:
    cfg = EngineConfig(budget_ms=float(budget_ms), hedge_wait_ms=float(hedge_wait_ms),
                       ocr_mode=ocr_mode, ocr_sync_budget_ms=float(ocr_sync_budget_ms),
                       include_stale_semantic=bool(include_stale_semantic))
    slow = None
    sb = (slow_backend or "none").lower()
    if sb == "mock":
        slow = SlowTier(MockSlowVLM(latency_ms=slow_latency_ms, fail=slow_fail),
                        min_interval_ms=cfg.slow_min_interval_ms, fresh_ms=cfg.semantic_reuse_ms,
                        max_age_ms=cfg.semantic_max_age_ms,
                        daemon_max_age_ms=cfg.daemon_semantic_max_age_ms)
    elif sb in ("cached", "daemon", "semantic", "cached_daemon"):
        slow = SlowTier(CachedSemanticVLM(semantic_url), fresh_ms=cfg.semantic_reuse_ms,
                        max_age_ms=cfg.semantic_max_age_ms,
                        daemon_max_age_ms=cfg.daemon_semantic_max_age_ms)
    elif sb in ("basalt", "splash", "local", "holo", "auto"):
        slow = SlowTier(VisionClientVLM(sb), min_interval_ms=cfg.slow_min_interval_ms,
                        fresh_ms=cfg.semantic_reuse_ms, max_age_ms=cfg.semantic_max_age_ms)
    ocr = None
    if ocr_mode != "off":
        ocr = OCRWorker(PeekOCRBackend(fast=bool(ocr_fast)), min_interval_ms=cfg.ocr_min_interval_ms)
    return ContinuousVideoEngine(cfg, slow=slow, ocr=ocr, policy=policy)


def _print_json(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="continuous video v6 prototype (fast path + async slow tier)")
    ap.add_argument("--once", action="store_true", help="process one frame and print the decision")
    ap.add_argument("--watch", action="store_true", help="run the loop for --seconds and print metrics")
    ap.add_argument("--serve", action="store_true", help="run loop + read-only state HTTP server")
    ap.add_argument("--source", choices=["live", "dir"], default="live")
    ap.add_argument("--dir", default=None, help="local frame directory for --source dir")
    ap.add_argument("--stream-url", default=DEFAULT_STREAM_URL)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--budget-ms", type=float, default=50.0)
    ap.add_argument("--hedge-wait-ms", type=float, default=0.0)
    ap.add_argument("--slow", choices=["none", "mock", "cached", "basalt", "splash", "local"],
                    default="none", help="slow VLM tier (basalt/splash/local = explicit real call)")
    ap.add_argument("--slow-latency-ms", type=float, default=120.0)
    ap.add_argument("--ocr", choices=["off", "async", "sync"], default="off")
    ap.add_argument("--ocr-sync-budget-ms", type=float, default=120.0)
    ap.add_argument("--port", type=int, default=DEFAULT_STATE_PORT)
    ap.add_argument("--json", action="store_true", help="print raw JSON only")
    a = ap.parse_args(argv)

    engine = build_engine(budget_ms=a.budget_ms, hedge_wait_ms=a.hedge_wait_ms,
                          slow_backend=a.slow, slow_latency_ms=a.slow_latency_ms,
                          ocr_mode=a.ocr, ocr_sync_budget_ms=a.ocr_sync_budget_ms)

    def make_source():
        if a.source == "dir":
            if not a.dir:
                raise SystemExit("--dir is required for --source dir")
            return DirSource(a.dir, loop=True)
        return LiveStreamSource(a.stream_url)

    if a.once:
        src = make_source()
        if a.source == "dir":
            src.loop = False
        engine.start()  # warm up before acquiring the frame so warmup is not counted in latency
        raw = src.get()
        if raw is None:
            engine.stop()
            _print_json({"ok": False, "error": getattr(src, "last_error", None) or "no frame"})
            return 2
        dec = engine.process(raw)
        engine.stop()
        if a.json:
            _print_json(dec)
        else:
            _print_json({"decision": {k: v for k, v in dec.items() if k != "fast"}, "metrics": engine.metrics()})
        return 0

    if a.watch or a.serve:
        loop = ContinuousVideoLoop(make_source(), engine, target_fps=a.fps if a.fps > 0 else None)
        stop = threading.Event()
        if a.serve:
            srv = StateHTTPServer(engine, loop=loop, port=a.port)
            srv.start_background()
            print(f"[cv6] state http://127.0.0.1:{srv.port}/state (read-only)", flush=True)
            th = threading.Thread(target=loop.run, kwargs={"duration_s": a.seconds, "stop_event": stop},
                                  daemon=True)
            th.start()
            try:
                while th.is_alive():
                    th.join(timeout=0.25)
            except KeyboardInterrupt:
                stop.set()
                th.join(timeout=1.0)
            srv.stop()
        else:
            loop.run(duration_s=a.seconds, stop_event=stop)
        out = {"loop": loop.summary(), "metrics": engine.metrics()}
        if a.json:
            _print_json(out)
        else:
            m = out["metrics"]
            _print_json({
                "loop": out["loop"],
                "counters": m["counters"],
                "latency_ms": {k: {kk: vv for kk, vv in (v or {}).items() if kk in ("count", "p50", "p90", "p95", "p99", "max", "over_budget")} for k, v in m["latency_ms"].items()},
                "hedge": m["hedge"]["counts"],
                "cold": m["cold"],
            })
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())