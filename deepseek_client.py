#!/usr/bin/env python3
"""DeepSeek V4.1 Flash 1214 client for the Alibaba Bailian Token Plan API
(OpenAI-compatible /chat/completions, SSE streaming).

Used by real_mac_live_agent_fast.py backend "deepseek"/"ds" and by
eval_real_tasks.py backend "online_deepseek".

Configuration (environment variables; nothing is ever logged or written to disk):
  SKYDIVE_DEEPSEEK_URL / SKYDIVE_DEEPSEEK_BASE   base URL, default public Token Plan endpoint
  SKYDIVE_DEEPSEEK_MODEL                         default deepseek-v4.1-flash-1214
  SKYDIVE_DEEPSEEK_KEY_FILE                      default <CONFIG> (0600)
  SKYDIVE_DEEPSEEK_API_KEY                       optional in-process env override (never written)
  SKYDIVE_DEEPSEEK_REASONING_EFFORT              default "none" (thinking off -> direct JSON)
  SKYDIVE_DEEPSEEK_MAX_TOKENS                    default 64 (GUI action JSON is ~10-25 tokens)
  SKYDIVE_DEEPSEEK_TEMPERATURE                   default 0.0
  SKYDIVE_DEEPSEEK_TIMEOUT                       per-request socket timeout seconds, default 12
  SKYDIVE_DEEPSEEK_RETRIES                       retries on timeout/connection/429/5xx, default 1
  SKYDIVE_DEEPSEEK_JSON                          "1" (default) sends response_format json_object
  SKYDIVE_DEEPSEEK_ENABLE_THINKING               "0" (default) sends enable_thinking=false when effort=none

Measured facts (see results/deepseek_api_probe.json):
  - With default settings the model spends its max_tokens on reasoning_content and returns empty
    content; reasoning_effort="none" (or enable_thinking=false / thinking={"type":"disabled"})
    disables thinking and yields direct JSON in ~0.8-1.5 s.
  - reasoning_effort="off" is rejected with HTTP 400; valid values: none, minimal, low, medium,
    high, xhigh, max, ultra. "minimal"/"low" still think and need a much larger max_tokens.
  - image_url content parts are accepted (image_tokens billed); not used by the text picker.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_URL = "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash-1214"
DEFAULT_KEY_FILE = "<CONFIG>"
DEFAULT_REASONING_EFFORT = "none"
VALID_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")


def _getenv(name: str, default: str = "") -> str:
    v = os.environ.get(name)
    return default if v is None or str(v).strip() == "" else str(v).strip()


def _getenv_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None or str(v).strip() == "":
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def base_url() -> str:
    return _getenv("SKYDIVE_DEEPSEEK_URL") or _getenv("SKYDIVE_DEEPSEEK_BASE") or DEFAULT_BASE_URL


def endpoint_url(base: str | None = None) -> str:
    b = (base or base_url()).rstrip("/")
    if b.endswith("/chat/completions"):
        return b
    return b + "/chat/completions"


def endpoint_host(base: str | None = None) -> str:
    """Host[:port] only, safe to log/record (no path, no key)."""
    u = endpoint_url(base)
    m = re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://([^/]+)", u)
    return m.group(1) if m else u


def model_name() -> str:
    return _getenv("SKYDIVE_DEEPSEEK_MODEL", DEFAULT_MODEL)


def key_file() -> Path:
    return Path(os.path.expanduser(_getenv("SKYDIVE_DEEPSEEK_KEY_FILE", DEFAULT_KEY_FILE)))


def reasoning_effort() -> str:
    return _getenv("SKYDIVE_DEEPSEEK_REASONING_EFFORT", DEFAULT_REASONING_EFFORT).strip().lower()


def max_tokens_default() -> int:
    try:
        return max(1, int(_getenv("SKYDIVE_DEEPSEEK_MAX_TOKENS", "64")))
    except Exception:
        return 64


def temperature_default() -> float:
    try:
        return float(_getenv("SKYDIVE_DEEPSEEK_TEMPERATURE", "0.0"))
    except Exception:
        return 0.0


def timeout_default() -> float:
    try:
        return max(1.0, float(_getenv("SKYDIVE_DEEPSEEK_TIMEOUT", "12")))
    except Exception:
        return 12.0


def retries_default() -> int:
    try:
        return max(0, min(3, int(_getenv("SKYDIVE_DEEPSEEK_RETRIES", "1"))))
    except Exception:
        return 1


def json_mode_default() -> bool:
    return _getenv_bool("SKYDIVE_DEEPSEEK_JSON", True)


def enable_thinking_default() -> bool:
    return _getenv_bool("SKYDIVE_DEEPSEEK_ENABLE_THINKING", False)


def redact(text: str, key: str | None = None) -> str:
    """Strip anything that could contain a credential before it reaches logs/JSON."""
    s = str(text or "")
    if key:
        s = s.replace(key, "<REDACTED>")
    s = re.sub(r"(Bearer\s+)[A-Za-z0-9._~+/\-=]+", r"\1<REDACTED>", s, flags=re.I)
    s = re.sub(r"\bsk-[A-Za-z0-9._\-]{6,}", "<REDACTED>", s)
    return s


def load_api_key() -> str:
    """Read the API key in-process (0600 file preferred; env override supported). Never log it."""
    env_k = _getenv("SKYDIVE_DEEPSEEK_API_KEY") or _getenv("ALIBABA_TOKEN_PLAN_API_KEY")
    if env_k:
        return env_k
    p = key_file()
    try:
        st = p.stat()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"deepseek api key file unavailable: {p} ({type(e).__name__})") from None
    if st.st_mode & 0o077:
        # Do not fail (some setups mount files 0644), but surface it in errors only.
        pass
    try:
        k = p.read_text(encoding="utf-8").strip()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"deepseek api key file unreadable: {p} ({type(e).__name__})") from None
    if not k:
        raise RuntimeError(f"deepseek api key file empty: {p}")
    return k


def key_source() -> str:
    if _getenv("SKYDIVE_DEEPSEEK_API_KEY") or _getenv("ALIBABA_TOKEN_PLAN_API_KEY"):
        return "env"
    p = key_file()
    try:
        return "file:" + oct(p.stat().st_mode & 0o777)
    except Exception:
        return "file:missing"


def _normalize_effort(effort: str | None) -> str:
    e = (effort if effort is not None else reasoning_effort()).strip().lower()
    if e in ("", "off", "disabled", "false", "0"):
        return "none"
    return e


def build_payload(messages, *, model: str | None = None, max_tokens: int | None = None,
                  temperature: float | None = None, effort: str | None = None,
                  enable_thinking: bool | None = None, json_mode: bool | None = None,
                  stream: bool = True) -> dict:
    eff = _normalize_effort(effort)
    payload = {
        "model": model or model_name(),
        "messages": messages,
        "temperature": temperature_default() if temperature is None else float(temperature),
        "max_tokens": int(max_tokens_default() if max_tokens is None else max_tokens),
        "stream": bool(stream),
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if eff in ("default", "server"):
        # omit reasoning fields entirely (also used by the probe to document server-default thinking)
        jm = json_mode_default() if json_mode is None else bool(json_mode)
        if jm:
            payload["response_format"] = {"type": "json_object"}
        return payload
    # unknown values are passed through so the server returns a clear 400 instead of silently thinking
    payload["reasoning_effort"] = eff
    if eff == "none":
        et = enable_thinking_default() if enable_thinking is None else bool(enable_thinking)
        # Token Plan config uses Qwen-style thinkingFormat: enable_thinking=false is accepted
        # in addition to reasoning_effort=none and forces thinking off on every server variant.
        if not et:
            payload["enable_thinking"] = False
    jm = json_mode_default() if json_mode is None else bool(json_mode)
    if jm:
        payload["response_format"] = {"type": "json_object"}
    return payload


def _retryable_status(code: int) -> bool:
    return code in (408, 409, 425, 429) or 500 <= code < 600


def chat_stream(messages, *, timeout: float | None = None, on_event=None, model: str | None = None,
                base: str | None = None, max_tokens: int | None = None, temperature: float | None = None,
                effort: str | None = None, enable_thinking: bool | None = None,
                json_mode: bool | None = None, retries: int | None = None,
                emit_begin: bool = True, emit_ready: bool = True, api_key: str | None = None,
                extra_body: dict | None = None) -> dict:
    """Stream one chat completion. Returns dict with content, ttft_ms, total_ms, usage, etc.

    Events passed to on_event:
      {"type":"begin", "model":..., "endpoint_host":..., "t":...} (emit_begin=True)
      {"type":"delta", "text":..., "ttft_ms":..., "elapsed_ms":...} per content chunk
      {"type":"ready", "content_chars":..., "ttft_ms":..., "total_ms":..., ...} (emit_ready=True)
    The fast agent calls this with emit_begin=False/emit_ready=False because run_task emits its
    own step-level begin and action-level ready events (delta is the model-stream event).
    """
    key = api_key or load_api_key()
    url = endpoint_url(base)
    payload = build_payload(messages, model=model, max_tokens=max_tokens, temperature=temperature,
                            effort=effort, enable_thinking=enable_thinking, json_mode=json_mode, stream=True)
    if extra_body:
        payload.update(extra_body)
    req_timeout = timeout_default() if timeout is None else float(timeout)
    n_retries = retries_default() if retries is None else max(0, int(retries))
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    t_all0 = time.time()

    def emit(ev: dict):
        if on_event:
            try:
                on_event(ev)
            except Exception:
                pass

    if emit_begin:
        emit({"type": "begin", "model": payload["model"], "endpoint_host": endpoint_host(base),
              "reasoning_effort": payload.get("reasoning_effort"), "max_tokens": payload.get("max_tokens"),
              "reasoning_off": payload.get("reasoning_effort") == "none", "t": time.time()})

    attempts = 0
    while attempts <= n_retries:
        attempts += 1
        attempt_t0 = time.time()
        parts: list[str] = []
        reasoning_parts: list[str] = []
        usage: dict = {}
        ttft = None
        finish_reason = None
        try:
            req = urllib.request.Request(
                url, data=body,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream",
                         "Authorization": "Bearer " + key})
            with urllib.request.urlopen(req, timeout=req_timeout) as r:
                for raw in r:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        j = json.loads(data)
                    except Exception:
                        continue
                    if isinstance(j.get("error"), dict):
                        raise RuntimeError("stream error: " + str(j["error"].get("message") or j["error"])[:240])
                    if j.get("usage"):
                        usage = j["usage"]
                    chs = j.get("choices") or []
                    if chs:
                        if chs[0].get("finish_reason"):
                            finish_reason = chs[0].get("finish_reason")
                        delta = chs[0].get("delta") or {}
                        rc = delta.get("reasoning_content") or ""
                        if rc:
                            reasoning_parts.append(rc)
                        txt = delta.get("content") or ""
                        if txt:
                            if ttft is None:
                                ttft = round((time.time() - attempt_t0) * 1000.0, 1)
                            parts.append(txt)
                            emit({"type": "delta", "text": txt, "ttft_ms": ttft,
                                  "elapsed_ms": round((time.time() - attempt_t0) * 1000.0, 1)})
            content = "".join(parts)
            if not content:
                if finish_reason == "length" or reasoning_parts:
                    raise RuntimeError(
                        f"empty content (finish={finish_reason}, reasoning_chars={len(''.join(reasoning_parts))}; "
                        "thinking is on - set reasoning_effort=none or raise max_tokens)")
                raise RuntimeError(f"empty stream (finish={finish_reason})")
            total_ms = round((time.time() - t_all0) * 1000.0, 1)
            res = {
                "content": content, "ttft_ms": ttft, "total_ms": total_ms,
                "attempt_ms": round((time.time() - attempt_t0) * 1000.0, 1),
                "usage": usage, "finish_reason": finish_reason,
                "reasoning_chars": len("".join(reasoning_parts)),
                "model": payload["model"], "endpoint_host": endpoint_host(base),
                "attempts": attempts, "max_tokens": payload.get("max_tokens"),
                "reasoning_effort": payload.get("reasoning_effort"),
            }
            if emit_ready:
                emit({"type": "ready", "content_chars": len(content), "ttft_ms": ttft,
                      "total_ms": total_ms, "attempts": attempts, "usage": usage, "t": time.time()})
            return res
        except urllib.error.HTTPError as e:
            try:
                raw_body = e.read().decode("utf-8", "ignore")
            except Exception:
                raw_body = ""
            msg = redact(f"HTTP {e.code}: {raw_body[:300]}", key)
            last_err = RuntimeError(msg)
            if not _retryable_status(int(e.code)) or attempts > n_retries:
                raise RuntimeError("deepseek api failed: " + msg) from None
        except Exception as e:  # noqa: BLE001
            # RuntimeError from stream error / empty content: "empty content" is deterministic -> no retry.
            s = str(e)
            deterministic = s.startswith("empty content") or s.startswith("stream error")
            msg = redact(f"{type(e).__name__}: {s}", key)
            last_err = RuntimeError(msg)
            if deterministic or attempts > n_retries:
                raise RuntimeError("deepseek api failed: " + msg) from None
        time.sleep(0.12 * attempts)
    raise RuntimeError("deepseek api failed: " + (str(last_err) if last_err else "unknown"))


# --------------------------------------------------------------------------- probe / self-test
SYS_PROBE = (
    "You control a Mac via screen. Each message lists interactive elements as `id:role text` and page State. "
    "Choose ONE next action toward the goal; reply ONLY JSON: {\"action\":\"click\",\"id\":N} or "
    "{\"action\":\"type\",\"text\":\"...\"} or {\"action\":\"key\",\"key\":\"enter|cmd+a|escape|tab\"} or "
    "{\"action\":\"scroll\",\"dy\":-600} or {\"action\":\"menu\",\"text\":\"Menu Item\"} or "
    "{\"action\":\"done\"}. Click a listed element id; type only into a focused text field; "
    "done only when the goal is visibly achieved."
)
OBS_PROBE = (
    "Screen:\n"
    "1:link \"Skydive\"\n"
    "2:text \"Shopping order\"\n"
    "3:button \"+\"\n"
    "4:button \"-\"\n"
    "5:text \"Quantity: 1\"\n"
    '6:button "Express"\n'
    '7:button "Pickup"\n'
    '8:button "Place Order"\n'
    "State: Quantity 1 | Shipping none\n"
    "Next action? JSON only."
)
GOAL_PROBE = "Order 2 items with Express shipping and place the order."


def _probe_messages():
    return [{"role": "system", "content": SYS_PROBE + "\nGoal: " + GOAL_PROBE},
            {"role": "user", "content": OBS_PROBE}]


def _parse_action(content: str):
    if not content:
        return None
    t = content.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I).strip()
    try:
        d = json.loads(t)
        return d.get("action") if isinstance(d, dict) and d.get("action") else None
    except Exception:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            try:
                d = json.loads(m.group(0))
                return d.get("action") if isinstance(d, dict) and d.get("action") else None
            except Exception:
                return None
    return None


def _pct(vals, p):
    xs = sorted(float(x) for x in vals if isinstance(x, (int, float)))
    if not xs:
        return None
    if len(xs) == 1:
        return round(xs[0], 1)
    k = (len(xs) - 1) * (p / 100.0)
    lo, hi = int(k), min(len(xs) - 1, int(k) + 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 1)


def _safe_usage(u: dict) -> dict:
    u = u or {}
    ptd = u.get("prompt_tokens_details") or {}
    ctd = u.get("completion_tokens_details") or {}
    return {
        "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
        "total_tokens": u.get("total_tokens"),
        "cached_tokens": ptd.get("cached_tokens", u.get("prompt_cache_hit_tokens")),
        "reasoning_tokens": ctd.get("reasoning_tokens"),
        "image_tokens": ptd.get("image_tokens"),
    }


def run_probe(out_path: str | Path | None = None, repeats: int = 5, include_image: bool = True) -> dict:
    """Pure API probe (~5+ calls per variant). Writes JSON with no secrets."""
    out_path = Path(out_path) if out_path else (PIPELINE_DIR / "results" / "deepseek_api_probe.json")
    key = load_api_key()
    calls: list[dict] = []

    def one(name: str, *, extra: dict | None = None, messages=None, model: str | None = None,
            base: str | None = None, max_tokens: int | None = None, stream: bool = True,
            raw_call=None) -> dict:
        t0 = time.time()
        rec = {"variant": name, "stream": stream, "ts": round(t0, 3)}
        try:
            if raw_call is not None:
                r = raw_call()
                rec.update(r)
            else:
                evs: list[dict] = []
                kw = dict(model=model, base=base, max_tokens=max_tokens, emit_begin=False,
                          emit_ready=False, api_key=key, retries=0, on_event=evs.append)
                if extra:
                    kw.update(extra)
                if messages is not None:
                    kw["messages"] = messages
                else:
                    kw["messages"] = _probe_messages()
                if not stream:
                    r = _chat_nonstream(**kw)
                else:
                    r = chat_stream(**kw)
                content = r.get("content") or ""
                rec.update({"ok": True, "content": content[:200], "parsed_action": _parse_action(content),
                            "json_ok": _parse_action(content) is not None,
                            "ttft_ms": r.get("ttft_ms"), "total_ms": r.get("total_ms"),
                            "finish_reason": r.get("finish_reason"),
                            "reasoning_chars": r.get("reasoning_chars"),
                            "n_delta_events": sum(1 for e in evs if e.get("type") == "delta"),
                            "usage": _safe_usage(r.get("usage") or {}),
                            "endpoint_host": r.get("endpoint_host")})
        except Exception as e:  # noqa: BLE001
            rec.update({"ok": False, "error": redact(f"{type(e).__name__}: {e}", key)[:400],
                        "parsed_action": None, "json_ok": False,
                        "total_ms": round((time.time() - t0) * 1000.0, 1)})
        calls.append(rec)
        return rec

    def summarize(rs: list[dict]) -> dict:
        ok = [r for r in rs if r.get("ok")]
        return {
            "n": len(rs), "ok": len(ok),
            "json_ok": sum(1 for r in ok if r.get("json_ok")),
            "ttft_ms_p50": _pct([r.get("ttft_ms") for r in ok], 50),
            "ttft_ms_p90": _pct([r.get("ttft_ms") for r in ok], 90),
            "total_ms_p50": _pct([r.get("total_ms") for r in ok], 50),
            "total_ms_p90": _pct([r.get("total_ms") for r in ok], 90),
            "cached_tokens_avg": round(statistics.mean([(r.get("usage") or {}).get("cached_tokens") or 0 for r in ok]), 1) if ok else None,
            "n_delta_events_avg": round(statistics.mean([r.get("n_delta_events") or 0 for r in ok]), 1) if ok else None,
            "prompt_tokens_avg": round(statistics.mean([(r.get("usage") or {}).get("prompt_tokens") or 0 for r in ok]), 1) if ok else None,
            "completion_tokens_avg": round(statistics.mean([(r.get("usage") or {}).get("completion_tokens") or 0 for r in ok]), 1) if ok else None,
            "reasoning_tokens_avg": round(statistics.mean([(r.get("usage") or {}).get("reasoning_tokens") or 0 for r in ok]), 1) if ok else None,
            "errors": [r.get("error") for r in rs if not r.get("ok")],
        }

    # 1) recommended config, N sequential calls on the public endpoint (streaming SSE)
    main_runs = [one(f"main_stream_{i}", max_tokens=64) for i in range(repeats)]

    # 2) parameter variants (2 calls each) to document latency/thinking behaviour
    variants = {
        # no reasoning_effort field at all -> server-default thinking (reasoning_content)
        "server_default_thinking_on": {"extra": {"effort": "default"}, "max_tokens": 64},
        # same but a small max_tokens: thinking consumes the budget -> empty content (expected failure)
        "server_default_max_tokens_40": {"extra": {"effort": "default"}, "max_tokens": 40},
        "effort_none_no_jsonmode": {"extra": {"effort": "none", "json_mode": False}, "max_tokens": 64},
        "effort_none_enable_thinking_false": {"extra": {"effort": "none", "enable_thinking": False}, "max_tokens": 64},
        "thinking_disabled_body": {"extra": {"effort": "none", "extra_body": {"thinking": {"type": "disabled"}}}, "max_tokens": 64},
        "effort_minimal": {"extra": {"effort": "minimal"}, "max_tokens": 64},
        "effort_low": {"extra": {"effort": "low"}, "max_tokens": 64},
        "effort_off_invalid": {"extra": {"effort": "none", "extra_body": {"reasoning_effort": "off"}}, "max_tokens": 64},
        "max_tokens_24": {"extra": {"effort": "none"}, "max_tokens": 24},
        "max_tokens_128": {"extra": {"effort": "none"}, "max_tokens": 128},
        "nonstream_effort_none": {"extra": {"effort": "none"}, "max_tokens": 64, "stream": False},
    }
    variant_summary = {}
    for vname, cfg in variants.items():
        rs = [one(vname, **cfg) for _ in range(2)]
        variant_summary[vname] = summarize(rs)

    # 3) local tunnel endpoint (if reachable) - 3 calls
    tunnel_base = "http://127.0.0.1:18765/compatible-mode/v1"
    tunnel_runs = [one(f"tunnel_stream_{i}", base=tunnel_base, max_tokens=64) for i in range(3)]

    # 4) history-style multi-turn prompt (system + 1 action + new observation)
    hist_msgs = _probe_messages() + [
        {"role": "assistant", "content": '{"action":"click","id":3}'},
        {"role": "user", "content": OBS_PROBE.replace("Quantity: 1", "Quantity: 2")},
    ]
    hist_runs = [one(f"history_stream_{i}", messages=hist_msgs, max_tokens=64) for i in range(2)]

    # 5) image_url content part (optional): 1x1 PNG data URL
    image_rec = None
    if include_image:
        png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
        b64 = base64.b64encode(png).decode()
        img_msgs = [{"role": "system", "content": SYS_PROBE + "\nGoal: " + GOAL_PROBE},
                    {"role": "user", "content": [{"type": "text", "text": OBS_PROBE},
                                                 {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}]
        image_rec = one("image_url_1x1_png", messages=img_msgs, max_tokens=64)

    result = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_name(),
        "endpoint_host": endpoint_host(),
        "key_source": key_source(),
        "config": {
            "reasoning_effort": reasoning_effort(),
            "max_tokens": max_tokens_default(),
            "temperature": temperature_default(),
            "timeout_s": timeout_default(),
            "retries": retries_default(),
            "response_format_json_object": json_mode_default(),
            "enable_thinking_false": not enable_thinking_default(),
            "stream": True,
        },
        "main_stream": {
            "summary": summarize(main_runs),
            "calls": main_runs,
        },
        "variants": variant_summary,
        "variant_calls": [c for c in calls if c["variant"] in variants],
        "tunnel_stream": {"summary": summarize(tunnel_runs), "calls": tunnel_runs},
        "history_stream": {"summary": summarize(hist_runs), "calls": hist_runs},
        "image_url": image_rec,
        "notes": [
            "No secrets are stored in this file; the API key is read in-process and only sent in the Authorization header.",
            "Default model behaviour thinks (reasoning_content, ~50 reasoning tokens) and returns empty content under small "
            "max_tokens (see server_default_max_tokens_40); reasoning_effort=none (plus enable_thinking=false) disables "
            "thinking and returns direct action JSON.",
            "reasoning_effort='off' is rejected by the API (HTTP 400; see effort_off_invalid); 'minimal'/'low' still think "
            "and can truncate the JSON under max_tokens=64.",
            "TTFT/total include public-endpoint network jitter; cached_tokens shows prefix-cache hits on repeated system prompt.",
            "n_delta_events counts incremental SSE content chunks delivered through on_event (delta events).",
        ],
    }
    blob = json.dumps(result, ensure_ascii=False, indent=1)
    if key in blob:  # paranoia: never write the key even if an error echoed it
        blob = blob.replace(key, "<REDACTED>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(blob + "\n", encoding="utf-8")
    return result


def _chat_nonstream(*, messages, model=None, base=None, max_tokens=None, temperature=None, effort=None,
                    enable_thinking=None, json_mode=None, api_key=None, extra_body=None, **_) -> dict:
    """Non-streaming call (used only by the probe for comparison)."""
    key = api_key or load_api_key()
    url = endpoint_url(base)
    payload = build_payload(messages, model=model, max_tokens=max_tokens, temperature=temperature,
                            effort=effort, enable_thinking=enable_thinking, json_mode=json_mode, stream=False)
    if extra_body:
        payload.update(extra_body)
    payload.pop("stream_options", None)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout_default()) as r:
            d = json.loads(r.read().decode("utf-8", "ignore"))
    except urllib.error.HTTPError as e:
        try:
            raw = e.read().decode("utf-8", "ignore")
        except Exception:
            raw = ""
        raise RuntimeError(redact(f"HTTP {e.code}: {raw[:300]}", key)) from None
    ms = round((time.time() - t0) * 1000.0, 1)
    ch = (d.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    return {"content": content, "ttft_ms": ms, "total_ms": ms, "attempt_ms": ms, "usage": d.get("usage") or {},
            "finish_reason": ch.get("finish_reason"), "reasoning_chars": len(msg.get("reasoning_content") or ""),
            "model": payload["model"], "endpoint_host": endpoint_host(base), "attempts": 1}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DeepSeek V4.1 Flash 1214 client probe / smoke test")
    ap.add_argument("--probe", action="store_true", help="run the full API probe and write results/deepseek_api_probe.json")
    ap.add_argument("--repeats", type=int, default=5, help="stream calls for the main config (probe)")
    ap.add_argument("--out", default=str(PIPELINE_DIR / "results" / "deepseek_api_probe.json"))
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--prompt", default=None, help="single ad-hoc prompt (streaming smoke, no probe file)")
    args = ap.parse_args(argv)
    if args.prompt:
        res = chat_stream([{"role": "system", "content": SYS_PROBE},
                           {"role": "user", "content": args.prompt}],
                          on_event=lambda ev: print(json.dumps({k: v for k, v in ev.items() if k != "t"}, ensure_ascii=False), flush=True))
        print("content:", res["content"], "ttft_ms:", res["ttft_ms"], "total_ms:", res["total_ms"])
        return 0
    if args.probe:
        res = run_probe(args.out, repeats=args.repeats, include_image=not args.no_image)
        s = res["main_stream"]["summary"]
        print(f"WROTE {args.out} main: n={s['n']} ok={s['ok']} json_ok={s['json_ok']} "
              f"ttft_p50={s['ttft_ms_p50']} ttft_p90={s['ttft_ms_p90']} "
              f"total_p50={s['total_ms_p50']} total_p90={s['total_ms_p90']} "
              f"cached_avg={s['cached_tokens_avg']}")
        for k, v in res["variants"].items():
            print(f"  variant {k:<36} ok={v['ok']}/{v['n']} json={v['json_ok']} ttft50={v['ttft_ms_p50']} "
                  f"total50={v['total_ms_p50']} rtok={v['reasoning_tokens_avg']} err={(v['errors'] or [''])[0][:90]}")
        ts = res["tunnel_stream"]["summary"]
        print(f"  tunnel: ok={ts['ok']}/{ts['n']} ttft50={ts['ttft_ms_p50']} total50={ts['total_ms_p50']}")
        im = res.get("image_url") or {}
        print(f"  image_url: ok={im.get('ok')} image_tokens={(im.get('usage') or {}).get('image_tokens')} "
              f"json_ok={im.get('json_ok')} total={im.get('total_ms')}")
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
