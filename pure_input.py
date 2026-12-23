#!/usr/bin/env python3
"""Fixed CoreGraphics input layer for T1 pure-model evaluation.

One persistent `pure_input_helper` process; one deterministic method per action; no retries and
no silent fallbacks. Coordinates in the pure action schema are normalised 0..1000 on the full
logical display; they map linearly to logical display points.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import time
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
DEFAULT_HELPER = PIPELINE_DIR / "pure_input_helper"


class PureInput:
    def __init__(self, helper: str | None = None, timeout: float = 4.0):
        self.helper = str(helper or os.environ.get("SKYDIVE_PURE_INPUT_HELPER") or DEFAULT_HELPER)
        self.timeout = timeout
        self.proc = subprocess.Popen(
            [self.helper, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        line = self.proc.stdout.readline()
        if not line:
            err = ""
            try:
                err = self.proc.stderr.read()[:400]
            except Exception:
                pass
            raise RuntimeError(f"pure_input_helper failed to start: {err}")
        self.ready = json.loads(line)
        if not self.ready.get("ok") or not self.ready.get("post_event_access", False):
            raise RuntimeError(f"pure_input_helper lacks CGEvent post permission: {self.ready}")
        d = self.ready.get("display") or {}
        self.display_w = float(d.get("w") or 2560.0)
        self.display_h = float(d.get("h") or 1440.0)
        self.actions = 0

    def _cmd(self, *parts) -> dict:
        line = " ".join(str(p) for p in parts) + "\n"
        t0 = time.perf_counter()
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        out = self.proc.stdout.readline()
        if not out:
            raise RuntimeError("pure_input_helper closed unexpectedly")
        r = json.loads(out)
        r["_py_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        self.actions += 1
        return r

    def click(self, x_norm: float, y_norm: float, hold_ms: float = 30.0) -> dict:
        px = x_norm / 1000.0 * self.display_w
        py = y_norm / 1000.0 * self.display_h
        return self._cmd("click", f"{px:.2f}", f"{py:.2f}", f"{hold_ms:.1f}")

    def type_text(self, text: str) -> dict:
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        return self._cmd("type", b64)

    def key(self, spec: str) -> dict:
        return self._cmd("key", spec)

    def scroll(self, dy: float) -> dict:
        return self._cmd("scroll", f"{float(dy):.1f}")

    def ping(self) -> dict:
        return self._cmd("ping")

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
                try:
                    self.proc.wait(timeout=0.5)
                except Exception:
                    self.proc.kill()
        except Exception:
            pass