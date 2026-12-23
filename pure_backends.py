#!/usr/bin/env python3
"""Model backends for the T1 pure-model evaluation runner.

online_deepseek: DeepSeek V4.1 Flash 1214 via the Alibaba Token Plan API (image_url + text).
local_2b: local MLX Qwen3.5-2B 4-bit (+ optional SKYDIVE_LOCAL_ADAPTER) text-only server at :18099.
No silent provider fallback.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.request
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
LOCAL_PORT_DEFAULT = 18099


class DeepSeekPureBackend:
    name = "online_deepseek"

    def __init__(self, timeout: float = 20.0):
        import deepseek_client as ds
        self.ds = ds
        self.timeout = timeout
        self.model = ds.model_name()
        self.endpoint_host = ds.endpoint_host()

    def health(self) -> dict:
        return {"provider": "deepseek", "model": self.model, "endpoint_host": self.endpoint_host,
                "key_source": self.ds.key_source(), "reasoning_effort": self.ds.reasoning_effort()}

    def chat(self, system: str, user_text: str, image_path: str | None = None,
             max_tokens: int = 128, temperature: float = 0.0) -> dict:
        t0 = time.time()
        if image_path:
            b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
            user_content = [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
            ]
        else:
            user_content = user_text
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user_content}]
        r = self.ds.chat_stream(messages, timeout=self.timeout, max_tokens=max_tokens,
                                temperature=temperature, effort="none", enable_thinking=False,
                                json_mode=True, retries=1, emit_begin=False, emit_ready=False)
        return {
            "content": r.get("content") or "",
            "ttft_ms": r.get("ttft_ms"),
            "total_ms": r.get("total_ms"),
            "api_wall_ms": round((time.time() - t0) * 1000.0, 1),
            "usage": r.get("usage") or {},
            "finish_reason": r.get("finish_reason"),
            "model": r.get("model") or self.model,
            "provider": "deepseek",
        }


class LocalMLXPureBackend:
    name = "local_2b"

    def __init__(self, port: int | None = None, timeout: float = 30.0):
        self.port = int(port or os.environ.get("SKYDIVE_LOCAL_PORT") or LOCAL_PORT_DEFAULT)
        self.timeout = timeout

    def health(self) -> dict:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2.0) as r:
            d = json.loads(r.read().decode("utf-8"))
        return {"provider": "local_mlx", "port": self.port, "model": d.get("model"),
                "adapter": d.get("adapter"), "prefix_cache": d.get("prefix_cache")}

    def chat(self, system: str, user_text: str, image_path: str | None = None,
             max_tokens: int = 96, temperature: float = 0.0) -> dict:
        if image_path is not None:
            raise RuntimeError("local_mlx server is text-only; use --obs ocr for local_2b")
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user_text}]
        body = {"model": "local", "messages": messages, "max_tokens": int(max_tokens),
                "temperature": float(temperature), "stream": False}
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            d = json.loads(r.read().decode("utf-8"))
        wall = round((time.time() - t0) * 1000.0, 1)
        ch = (d.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        timing = d.get("_timing") or {}
        return {
            "content": msg.get("content") or "",
            "ttft_ms": timing.get("ttft_ms"),
            "total_ms": timing.get("total_ms") or wall,
            "api_wall_ms": wall,
            "usage": d.get("usage") or {},
            "finish_reason": ch.get("finish_reason"),
            "model": d.get("model") or "qwen3.5-2b-4bit",
            "provider": "local_mlx",
        }


def make_backend(name: str, timeout: float = 20.0):
    if name == "online_deepseek":
        return DeepSeekPureBackend(timeout=timeout)
    if name == "local_2b":
        return LocalMLXPureBackend(timeout=timeout)
    raise ValueError(f"unsupported pure backend {name!r} (allowed: online_deepseek, local_2b)")