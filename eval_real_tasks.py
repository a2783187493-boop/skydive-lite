#!/usr/bin/env python3
"""Held-out real-Mac benchmark harness for Skydive Live.

Runs the 14 held-out tasks in pipeline/heldout_tasks.json against:
  online            Basalt Qwen4 text picker (existing fast live agent)
  online_deepseek   DeepSeek V4.1 Flash 1214 via Alibaba Bailian Token Plan API (existing fast live agent;
                    aliases: deepseek, deepseek_api, v41flash; Safari + native_office + cross_app via unified_text)
  online_vision     Basalt Qwen4 full vision-only controller (alias: vision_basalt)
  local_2b          local MLX Qwen3.5-2B 4-bit (existing fast live agent)
  local_4b          local MLX Qwen3-4B 4-bit (existing fast live agent; dedicated server port)
  vision_splash     Splash Qwen4-35B vision-only controller
  vision_holo       Holo-3.1-0.8B grounding-only controller (click-only tasks)
  hybrid_plan       existing plan_once_agent (Basalt planner + local AX/vision executor)
  hybrid_local_vision  local 2B text + Basalt vision fallback (alias: hybrid)

Each run performs a clean reset, baseline verification, the agent run, ground-truth
verification, cleanup, and writes a per-run raw JSONL event stream plus a prediction row.

Examples
  python eval_real_tasks.py --smoke
  python eval_real_tasks.py --list-tasks
  python eval_real_tasks.py --backends online,local_2b --tasks fix_tabs_filter,web_wiki_article --repeats 3
  python eval_real_tasks.py --backends all --repeats 3
  python eval_real_tasks.py --check-setup --tasks fix_modal_wizard,app_calc_expression
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import html as html_mod
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
import urllib.parse
import urllib.request
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
SCR = PIPELINE_DIR.parent
HELDOUT_DIR = PIPELINE_DIR / "heldout"
FIXTURES_DIR = HELDOUT_DIR / "fixtures"
TASKS_PATH = PIPELINE_DIR / "heldout_tasks.json"
MEMO_DEFAULT_NAMES = ["textedit_memo.txt", "dispatch_memo.txt"]

sys.path.insert(0, str(PIPELINE_DIR / "src"))
sys.path.insert(0, str(PIPELINE_DIR))

from skydive_pipeline import axd, native, vision_client as vc  # noqa: E402
from skydive_pipeline.actions import Action, Executor  # noqa: E402
from skydive_pipeline.config import load_config  # noqa: E402
from skydive_pipeline.som import Element, build_elements  # noqa: E402

_AGENTS: dict | None = None


def load_agents() -> dict:
    """Import the existing product agent modules lazily (same process, no file edits)."""
    global _AGENTS
    if _AGENTS is None:
        import real_mac_live_agent as va
        import real_mac_live_agent_fast as fast
        import real_app_fast_agent as ra
        _AGENTS = {"va": va, "fast": fast, "ra": ra, "vc": vc, "native": native}
    return _AGENTS


# --------------------------------------------------------------------------- backend registry
BACKENDS: dict[str, dict] = {
    "online": {
        "id": "online", "kind": "text", "provider": "basalt",
        "label": "Basalt Qwen4-35B text picker (existing fast live agent)",
        "model": "qwen4-35b-a3b (Basalt :18084..)",
    },
    "online_deepseek": {
        "id": "online_deepseek", "kind": "text", "provider": "deepseek",
        "label": "DeepSeek V4.1 Flash 1214 via Alibaba Bailian Token Plan API (existing fast live agent)",
        "model": "deepseek-v4.1-flash-1214 (Alibaba Token Plan API)",
    },
    "online_vision": {
        "id": "online_vision", "kind": "vision", "provider": "basalt",
        "label": "Basalt Qwen4-35B vision-only controller (screenshot -> JSON action)",
        "model": "qwen4-35b-a3b vision (Basalt :18084..)",
    },
    "local_2b": {
        "id": "local_2b", "kind": "text", "provider": "local_mlx",
        "label": "Local MLX Qwen3.5-2B 4-bit text picker (existing fast live agent)",
        "model": "qwen3.5-2b-4bit", "model_rel": "qwen3.5-2b-4bit",
    },
    "local_4b": {
        "id": "local_4b", "kind": "text", "provider": "local_mlx",
        "label": "Local MLX Qwen3-4B 4-bit text picker (existing fast live agent)",
        "model": "qwen3-4b-4bit", "model_rel": "qwen3-4b-4bit",
    },
    "vision_splash": {
        "id": "vision_splash", "kind": "vision", "provider": "splash",
        "label": "Splash Qwen4-35B vision-only controller (screenshot -> JSON action)",
        "model": "qwen4-35b-a3b vision (Splash :8080)",
    },
    "vision_holo": {
        "id": "vision_holo", "kind": "holo", "provider": "holo",
        "label": "Holo-3.1-0.8B-4bit grounding-only controller (click-only tasks, task target sequence)",
        "model": "holo-3.1-0.8b-4bit", "model_rel": "holo-3.1-0.8b-4bit",
    },
    "hybrid_plan": {
        "id": "hybrid_plan", "kind": "hybrid_plan", "provider": "basalt+local",
        "label": "Existing plan_once_agent: Basalt plan-once + local AX/vision executor (Safari); local 2B + vision fallback elsewhere",
        "model": "qwen4 planner + AX/vision executor",
    },
    "hybrid_local_vision": {
        "id": "hybrid_local_vision", "kind": "hybrid_unified", "provider": "local_mlx+basalt",
        "label": "Local 2B text picker with Basalt vision fallback (unified controller)",
        "model": "qwen3.5-2b-4bit + qwen4-35b-a3b vision",
    },
}

BACKEND_ALIASES = {
    "online": "online", "online_text": "online", "basalt": "online", "basalt_text": "online",
    "online_deepseek": "online_deepseek", "deepseek": "online_deepseek", "deepseek_api": "online_deepseek",
    "v41flash": "online_deepseek", "v4.1flash": "online_deepseek", "deepseek_v41flash": "online_deepseek",
    "online_vision": "online_vision", "vision_basalt": "online_vision", "vision": "online_vision",
    "local": "local_2b", "local2b": "local_2b", "local_2b": "local_2b",
    "local4b": "local_4b", "local_4b": "local_4b",
    "vision_splash": "vision_splash", "splash": "vision_splash",
    "vision_holo": "vision_holo", "holo": "vision_holo",
    "hybrid_plan": "hybrid_plan", "plan_once": "hybrid_plan",
    "hybrid": "hybrid_local_vision", "hybrid_local_vision": "hybrid_local_vision", "hybrid_2b_vision": "hybrid_local_vision",
}
BACKEND_ORDER = ["online", "online_deepseek", "local_2b", "local_4b", "online_vision", "vision_splash", "vision_holo",
                 "hybrid_plan", "hybrid_local_vision"]
SMOKE_DEFAULT_TASK = "fix_tabs_filter"
SMOKE_DEFAULT_BACKEND = "online"


# --------------------------------------------------------------------------- small utilities
def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    try:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""


def dir_model_hash(path: Path) -> str:
    p = Path(path)
    if not p.exists():
        return "missing"
    h = hashlib.sha256()
    cfg = p / "config.json"
    if cfg.exists():
        h.update(cfg.read_bytes())
    for f in sorted(p.glob("*.safetensors")):
        h.update(f.name.encode())
        h.update(str(f.stat().st_size).encode())
    return h.hexdigest()[:16]


def normalize_ws(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def percentile(vals, q: float):
    xs = sorted(float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v)))
    if not xs:
        return None
    if len(xs) == 1:
        return round(xs[0], 1)
    k = (len(xs) - 1) * q
    f = int(math.floor(k))
    c = min(len(xs) - 1, f + 1)
    return round(xs[f] + (xs[c] - xs[f]) * (k - f), 1)


def latency_stats(vals) -> dict:
    xs = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
    return {
        "n": len(xs),
        "p50": percentile(xs, 0.5), "p90": percentile(xs, 0.9), "p95": percentile(xs, 0.95),
        "min": round(min(xs), 1) if xs else None,
        "max": round(max(xs), 1) if xs else None,
        "mean": round(sum(xs) / len(xs), 1) if xs else None,
    }


def pgrep_pid(name: str) -> int | None:
    try:
        out = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True, timeout=2).stdout.split()
        return int(out[0]) if out else None
    except Exception:
        return None


def app_pid(name: str, launch: bool = True) -> int | None:
    pid = pgrep_pid(name)
    if pid is None and launch:
        try:
            subprocess.run(["open", "-a", name], capture_output=True, timeout=15)
        except Exception:
            pass
        for _ in range(45):
            time.sleep(0.12)
            pid = pgrep_pid(name)
            if pid is not None:
                break
    return pid


def osa(script: str, timeout: float = 10.0) -> tuple[int, str, str]:
    try:
        rc, out, err = native.osascript(script, timeout=timeout)
        return int(rc), str(out or "").strip(), str(err or "").strip()
    except Exception as e:  # noqa: BLE001
        return -1, "", f"{type(e).__name__}: {e}"


def match_app_name(s: str) -> str:
    low = str(s or "").strip().lower()
    for cand in ("Safari", "Calculator", "TextEdit", "Notes"):
        if cand.lower() in low:
            return cand
    if "计算" in low:
        return "Calculator"
    if "文本" in low:
        return "TextEdit"
    if "备忘" in low:
        return "Notes"
    return "unknown"


def front_canonical() -> tuple[str, str]:
    raw = ""
    try:
        r = axd.client().front()
        raw = str((r or {}).get("name") or "")
    except Exception:
        raw = ""
    if not raw:
        try:
            asn = subprocess.run(["lsappinfo", "front"], capture_output=True, text=True, timeout=1).stdout.strip()
            if asn:
                q = subprocess.run(["lsappinfo", "info", "-only", "name", asn], capture_output=True, text=True, timeout=1).stdout
                m = re.search(r'"([^"]+)"', q or "")
                raw = m.group(1) if m else ""
        except Exception:
            pass
    return match_app_name(raw), raw


def ensure_app_front(canon: str, pid: int | None = None, timeout: float = 2.5) -> bool:
    """Bring a native app or Safari to the front and wait until lsappinfo/axd agree."""
    if not canon or canon == "unknown":
        return False
    if front_canonical()[0] == canon:
        return True
    pid = pid or pgrep_pid(canon) or app_pid(canon)
    if not pid:
        return False
    t0 = time.perf_counter()
    try:
        axd.client().activate(pid=pid)
    except Exception:
        pass
    if front_canonical()[0] == canon:
        return True
    try:
        osa(f'tell application "{canon}" to activate', timeout=3)
    except Exception:
        pass
    while time.perf_counter() - t0 < timeout:
        if front_canonical()[0] == canon:
            return True
        time.sleep(0.08)
    if front_canonical()[0] != canon:
        try:
            subprocess.run(["open", "-a", canon], capture_output=True, timeout=5)
        except Exception:
            pass
        time.sleep(0.25)
    return front_canonical()[0] == canon


def current_safari_url() -> str:
    rc, out, _err = osa('tell application "Safari" to get URL of front document', timeout=4)
    return out.strip() if rc == 0 else ""


def html_to_text(s: str) -> str:
    s = re.sub(r"(?i)<br\s*/?>", "\n", str(s or ""))
    s = re.sub(r"(?i)</(?:div|p|h[1-6]|li|tr)>", "\n", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html_mod.unescape(s)
    return normalize_ws(s)


def compact_verifier(v: dict | None, text_limit: int = 1200) -> dict:
    if not isinstance(v, dict):
        return {}
    out = {"ok": bool(v.get("ok")), "ms": v.get("ms"), "attempts": v.get("attempts")}
    if v.get("error"):
        out["error"] = str(v["error"])[:300]
    details = v.get("details") or {}
    if isinstance(details, dict):
        d2 = {}
        for k, val in details.items():
            if k == "state" and isinstance(val, dict):
                d2["state"] = {kk: (str(vv)[:text_limit] if isinstance(vv, str) else vv) for kk, vv in val.items()}
            elif k == "eval_result" and isinstance(val, dict):
                # drop echoed checks to keep summary compact; keep ok/mode and check details
                def slim(g):
                    if not isinstance(g, dict):
                        return g
                    if "groups" in g:
                        return {"ok": g.get("ok"), "mode": g.get("mode"), "groups": [slim(x) for x in g["groups"]]}
                    return {"ok": g.get("ok"), "mode": g.get("mode"),
                            "checks": [{"type": c.get("type"), "ok": c.get("ok"), "detail": c.get("detail")} for c in g.get("checks", [])]}
                d2["eval_result"] = slim(val)
            else:
                d2[k] = val
        out["details"] = d2
    return out


# --------------------------------------------------------------------------- raw JSONL log
class RawLog:
    def __init__(self, path: Path, run_id: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.f = open(self.path, "w", encoding="utf-8")
        self.count = 0
        self.model_calls = 0

    def write(self, event: str, **fields):
        obj = {"ts": round(time.time(), 4), "run_id": self.run_id, "event": event}
        for k, v in fields.items():
            if k == "event":
                obj["sub_event"] = v
            else:
                obj[k] = v
        try:
            line = json.dumps(obj, ensure_ascii=False, default=str)
        except Exception:
            line = json.dumps({"ts": obj["ts"], "run_id": self.run_id, "event": event, "unserializable": True})
        self.f.write(line + "\n")
        self.f.flush()
        self.count += 1
        if event == "model_call":
            self.model_calls += 1

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- template resolution
_PH_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def resolve_value(obj, values: dict, encode_keys: set[str] | None = None):
    encode_keys = encode_keys or set()

    def repl(m):
        k = m.group(1)
        if k not in values:
            return m.group(0)
        s = str(values[k])
        if k in encode_keys:
            s = urllib.parse.quote(s, safe="")
        return s

    if isinstance(obj, str):
        return _PH_RE.sub(repl, obj)
    if isinstance(obj, list):
        return [resolve_value(x, values, encode_keys) for x in obj]
    if isinstance(obj, dict):
        return {k: resolve_value(v, values, encode_keys) for k, v in obj.items()}
    return obj


def resolve_task(raw_task: dict, seed: int, run_dir: Path) -> dict:
    run_dir = Path(run_dir).resolve()
    variants = raw_task.get("variants") or [{}]
    vi = seed % len(variants) if len(variants) > 1 else 0
    variant = variants[vi] or {}
    values = {
        "fixtures_path": str(FIXTURES_DIR),
        "run_dir": str(run_dir),
        "seed": seed,
        "scratch": str(SCR),
        "pipeline": str(PIPELINE_DIR),
    }
    values.update({k: v for k, v in variant.items()})
    encode_keys = set(variant.keys())
    task = json.loads(json.dumps(raw_task))
    task["goal"] = resolve_value(raw_task["goal_template"], values)
    if raw_task.get("url_template"):
        task["url"] = resolve_value(raw_task["url_template"], values, encode_keys)
    task["agent_expect"] = resolve_value(raw_task.get("agent_expect") or {}, values)
    ae = task["agent_expect"]
    if ae.get("expect_re"):
        task["expect_re"] = ae["expect_re"]
    if ae.get("expect_url_any"):
        task["expect_url_any"] = list(ae["expect_url_any"])
    if ae.get("expect_url_substr"):
        task["expect_url_substr"] = ae["expect_url_substr"]
    reset = resolve_value(raw_task.get("reset") or {}, values)
    if isinstance(raw_task.get("reset"), dict) and raw_task["reset"].get("url_template"):
        reset["url_template"] = resolve_value(raw_task["reset"]["url_template"], values, encode_keys)
    task["reset"] = reset
    task["verifier"] = resolve_value(raw_task["verifier"], values)
    if raw_task.get("holo_targets_template"):
        task["holo_targets"] = resolve_value(raw_task["holo_targets_template"], values)
    task["holo_post_click_wait_s"] = list(raw_task.get("holo_post_click_wait_s") or [])
    task["_seed"] = seed
    task["_variant_index"] = vi
    task["_variant"] = variant
    return task


# --------------------------------------------------------------------------- verifiers
_SAFARI_STATE_JS = (
    "JSON.stringify({url:location.href,title:document.title,"
    "status:((document.querySelector('#status')||{}).innerText||''),"
    "text:((document.body&&document.body.innerText)||'').slice(0,6000),"
    "eval:(typeof window.__heldoutState==='function')?window.__heldoutState():null})"
)


def safari_js_state(timeout: float = 2.5) -> dict:
    cmd = ["osascript", "-e",
           f'tell application "Safari" to do JavaScript {json.dumps(_SAFARI_STATE_JS)} in current tab of front window']
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        raw = (r.stdout or "").strip()
        if raw:
            try:
                d = json.loads(raw)
                if isinstance(d, dict):
                    return d
            except Exception:
                pass
        return {"_error": (r.stderr or "empty or unparseable JS result").strip()[:240],
                "url": "", "title": "", "status": "", "text": "", "eval": {}}
    except Exception as e:  # noqa: BLE001
        return {"_error": f"{type(e).__name__}: {e}", "url": "", "title": "", "status": "", "text": "", "eval": {}}


def _eval_checks(checks: list[dict], state: dict) -> list[dict]:
    results = []
    for chk in checks or []:
        t = chk.get("type")
        ok = False
        detail = ""
        try:
            if t == "url_regex":
                ok = bool(re.search(chk["regex"], str(state.get("url", "")), re.I))
                detail = f"url={str(state.get('url', ''))[:220]}"
            elif t == "title_regex":
                ok = bool(re.search(chk["regex"], str(state.get("title", "")), re.I))
                detail = f"title={str(state.get('title', ''))[:160]}"
            elif t == "status_regex":
                s = normalize_ws(state.get("status", ""))
                ok = bool(re.search(chk["regex"], s, re.I))
                detail = f"status={s[:240]}"
            elif t == "text_regex":
                txt = str(state.get("text", ""))
                ok = bool(re.search(chk["regex"], txt, re.I | re.S))
                detail = f"text_len={len(txt)}"
            elif t == "eval_equals":
                ev = state.get("eval") or {}
                actual = ev
                for part in str(chk.get("path", "")).split("."):
                    if isinstance(actual, dict) and part in actual:
                        actual = actual[part]
                    else:
                        actual = None
                        break
                exp = chk.get("value")
                if isinstance(exp, bool):
                    ok = (bool(actual) is exp)
                elif exp is None:
                    ok = (actual is None)
                else:
                    ok = (str(actual).strip().lower() == str(exp).strip().lower())
                detail = f"eval.{chk.get('path')}={actual!r} expected={exp!r}"
            else:
                detail = f"unknown check type {t}"
        except Exception as e:  # noqa: BLE001
            detail = f"check error: {type(e).__name__}: {e}"
        results.append({"type": t, "ok": bool(ok), "detail": detail})
    return results


def _eval_group(group: dict, state: dict) -> dict:
    mode = str(group.get("mode", "all")).lower()
    if group.get("groups"):
        subs = [_eval_group(g, state) for g in group["groups"]]
        oks = [s["ok"] for s in subs]
        ok = (any(oks) if mode == "any" else all(oks)) if oks else False
        return {"ok": ok, "mode": mode, "groups": subs}
    res = _eval_checks(group.get("checks") or [], state)
    oks = [r["ok"] for r in res]
    ok = (any(oks) if mode == "any" else all(oks)) if oks else False
    return {"ok": ok, "mode": mode, "checks": res}


def verify_safari_state(verifier: dict, ctx: dict) -> dict:
    st = safari_js_state(timeout=2.5)
    ev = _eval_group(verifier, st)
    details = {
        "state": {k: (str(v)[:800] if k == "text" else v) for k, v in st.items()},
        "eval_result": ev,
    }
    if st.get("_error"):
        details["js_error"] = st["_error"]
    return {"ok": bool(ev["ok"]), "details": details}


def textedit_state(doc_name: str | None = None) -> dict:
    if doc_name:
        script = f'''tell application "TextEdit"
if (count of documents) = 0 then return "NO_DOCUMENT"
try
  set d to document {json.dumps(doc_name, ensure_ascii=False)}
on error
  set d to front document
end try
return (name of d) & "<<<>>>" & (text of d)
end tell'''
    else:
        script = '''tell application "TextEdit"
if (count of documents) = 0 then return "NO_DOCUMENT"
set d to front document
return (name of d) & "<<<>>>" & (text of d)
end tell'''
    rc, out, err = osa(script, timeout=8)
    if rc != 0 or not out or out.startswith("NO_DOCUMENT"):
        return {"ok": False, "name": None, "text": "", "error": err or "no document"}
    if "<<<>>>" in out:
        nm, txt = out.split("<<<>>>", 1)
        return {"ok": True, "name": nm, "text": txt, "error": None}
    return {"ok": True, "name": doc_name, "text": out, "error": None}


def verify_textedit_doc(verifier: dict, ctx: dict) -> dict:
    file_path = Path(verifier.get("file")).resolve() if verifier.get("file") else None
    doc_name = file_path.name if file_path else None
    st = textedit_state(doc_name)
    doc_ws = normalize_ws(st.get("text", ""))
    details = {"doc_name": st.get("name"), "doc_ok": st.get("ok"), "doc_error": st.get("error"),
               "doc_text_preview": doc_ws[:300], "checks": {}}
    ok = True
    if verifier.get("doc_regex"):
        m = bool(re.search(verifier["doc_regex"], doc_ws, re.I))
        details["checks"]["doc_regex"] = m
        ok = ok and m
    if verifier.get("doc_not_regex"):
        m = not bool(re.search(verifier["doc_not_regex"], doc_ws, re.I))
        details["checks"]["doc_not_regex_absent"] = m
        ok = ok and m
    if file_path is not None:
        exists = file_path.exists()
        details["file"] = str(file_path)
        details["file_exists"] = exists
        ftext = file_path.read_text(encoding="utf-8", errors="ignore") if exists else ""
        fws = normalize_ws(ftext)
        details["file_text_preview"] = fws[:300]
        if verifier.get("file_regex"):
            m = bool(exists and re.search(verifier["file_regex"], fws, re.I))
            details["checks"]["file_regex"] = m
            ok = ok and m
        if verifier.get("file_not_regex"):
            m = bool(exists and not re.search(verifier["file_not_regex"], fws, re.I))
            details["checks"]["file_not_regex_absent"] = m
            ok = ok and m
    if not details["checks"]:
        ok = False
    return {"ok": bool(ok), "details": details}


def notes_bodies(folder: str) -> list[str]:
    script = f'''tell application "Notes"
try
  set f to folder {json.dumps(folder, ensure_ascii=False)}
on error
  return ""
end try
set res to ""
repeat with n in notes of f
  set res to res & ((body of n) as string) & "@@NOTE@@"
end repeat
return res
end tell'''
    rc, out, err = osa(script, timeout=10)
    if rc != 0 or not out:
        return []
    return [x.strip() for x in out.split("@@NOTE@@") if x.strip()]


def verify_notes_folder(verifier: dict, ctx: dict) -> dict:
    folder = verifier.get("folder", "SkydiveHeldout")
    bodies = notes_bodies(folder)
    texts = [html_to_text(b) for b in bodies]
    blob = " \n ".join(texts)
    details = {"folder": folder, "note_count": len(bodies), "note_text_previews": [t[:300] for t in texts[:4]], "checks": {}}
    ok = bool(bodies)
    if verifier.get("body_regex"):
        m = any(re.search(verifier["body_regex"], t, re.I) for t in texts)
        details["checks"]["body_regex"] = m
        ok = ok and m
    if verifier.get("not_regex"):
        m = not any(re.search(verifier["not_regex"], t, re.I) for t in texts)
        details["checks"]["not_regex_absent"] = m
        ok = ok and m
    if not details["checks"]:
        ok = False
    return {"ok": bool(ok), "details": details}


def verify_calculator_ax(verifier: dict, ctx: dict) -> dict:
    pat = verifier.get("result_regex") or ""
    pid = app_pid("Calculator")
    c = axd.client()
    texts: list[str] = []
    ax_ok = False
    if pid:
        r = c.dump(pid, max_interactive=30, max_static=12, page_only=False)
        ax_ok = bool(r.get("ok"))
        if ax_ok:
            texts = [str(x) for x in (r.get("static") or [])] + [str(e.get("text", "")) for e in (r.get("elements") or [])]
    joined = normalize_ws(" | ".join(texts))
    ok = bool(pat and re.search(pat, joined, re.I))
    details = {"pid": pid, "ax_ok": ax_ok, "ax_texts": texts[:20], "pattern": pat, "matched_in": "ax" if ok else None}
    if not ok and pid:
        try:
            ra = load_agents()["ra"]
            win = ra.app_window(pid)
            if win:
                ot = ra.ocr_window(win, Path(ctx["run_dir"]))
                details["ocr_texts"] = ot[:20]
                if pat and re.search(pat, " ".join(ot), re.I):
                    ok = True
                    details["matched_in"] = "ocr"
        except Exception as e:  # noqa: BLE001
            details["ocr_error"] = f"{type(e).__name__}: {e}"
    return {"ok": bool(ok), "details": details}


def run_verifier(task: dict, ctx: dict) -> dict:
    t0 = time.perf_counter()
    try:
        v = task["verifier"]
        kind = v.get("kind")
        if kind == "safari_state":
            res = verify_safari_state(v, ctx)
        elif kind == "calculator_ax":
            res = verify_calculator_ax(v, ctx)
        elif kind == "textedit_doc":
            res = verify_textedit_doc(v, ctx)
        elif kind == "notes_folder":
            res = verify_notes_folder(v, ctx)
        else:
            res = {"ok": False, "details": {"error": f"unknown verifier kind {kind}"}}
    except Exception as e:  # noqa: BLE001
        res = {"ok": False, "details": {"error": f"{type(e).__name__}: {e}"}, "verifier_exception": True}
    res["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return res


def verify_poll(task: dict, ctx: dict, timeout: float = 0.8, interval: float = 0.15) -> dict:
    t0 = time.perf_counter()
    last = None
    tries = 0
    while True:
        last = run_verifier(task, ctx)
        tries += 1
        if last.get("ok"):
            break
        if time.perf_counter() - t0 >= timeout:
            break
        time.sleep(interval)
    out = dict(last or {"ok": False, "details": {}})
    out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    out["attempts"] = tries
    return out


# --------------------------------------------------------------------------- reset / cleanup
def textedit_dismiss_alerts(max_n: int = 8):
    """Dismiss stacked TextEdit alerts and open/save sheets (e.g. a sheet left by a previous cmd+s)."""
    pid = pgrep_pid("TextEdit")
    if not pid:
        return
    c = axd.client()
    for _ in range(max_n):
        try:
            r = c.dump(pid, max_interactive=24, max_static=8, page_only=False)
        except Exception:
            return
        els = r.get("elements") or []
        if not r.get("ok") or not els:
            return
        target = None
        for label in ("取消", "Cancel", "不保存", "Don't Save", "删除", "Delete", "Discard"):
            target = next((e for e in els if str(e.get("role")) == "button" and str(e.get("text")) in (label,)), None)
            if target is not None:
                break
        if target is None and len(els) == 1 and str(els[0].get("role")) == "button" and str(els[0].get("text")) in ("好", "OK", "确定"):
            target = els[0]
        if target is None:
            return
        try:
            c.press(pid, int(target["id"]))
        except Exception:
            pass
        time.sleep(0.45)


def textedit_close_memos(ctx: dict):
    names = ctx.get("memo_names") or MEMO_DEFAULT_NAMES
    if not pgrep_pid("TextEdit"):
        return
    cond = " or ".join(f'nm is {json.dumps(n, ensure_ascii=False)}' for n in names)
    script = f'''tell application "TextEdit"
set toClose to {{}}
repeat with d in documents
  set nm to (name of d) as string
  if {cond} then set end of toClose to nm
end repeat
repeat with nm in toClose
  try
    close (first document whose name is (nm as string)) saving no
  end try
end repeat
end tell'''
    osa(script, timeout=8)


def safari_ensure_responsive(timeout: float = 3.5) -> bool:
    """If Safari's Apple Event handling is hung (observed after a vision agent opened a search/favorites
    overlay or left a broken page), restart the automation browser before resetting the task page."""
    try:
        p = subprocess.run(["osascript", "-e", 'tell application "Safari" to get count of documents'],
                           capture_output=True, text=True, timeout=timeout)
        if p.returncode == 0:
            return True
    except Exception:
        pass
    try:
        subprocess.run(["pkill", "-9", "-x", "Safari"], capture_output=True, timeout=3)
        time.sleep(1.2)
        subprocess.run(["open", "-a", "Safari"], capture_output=True, timeout=8)
        time.sleep(2.5)
    except Exception:
        pass
    return False


def reset_safari_open(task: dict, cfg, ctx: dict) -> dict:
    t0 = time.perf_counter()
    safari_ensure_responsive()
    A = load_agents()
    va, fast = A["va"], A["fast"]
    url = task["url"]
    open_task = {"id": task["id"], "url": url}
    rc, err = va.open_task_page(open_task, wait_s=0.2)
    task["_nav_url"] = open_task.get("_nav_url", url)
    sw, sh = fast.screen_wh()
    safari_pid = app_pid("Safari")
    want_base = url.split("://", 1)[-1].split("?", 1)[0]
    ready = False
    info = {}
    deadline = time.perf_counter() + (10.0 if url.startswith("http") else 5.0)
    while time.perf_counter() < deadline:
        cur = va.current_safari_url() or ""
        if safari_pid:
            els, texts, pms, src, cur2 = fast.perceive(safari_pid, sw, sh, cfg)
            cur_all = f"{cur} {cur2 or ''}"
            if want_base and want_base in cur_all and (len(els) >= 1 or len(texts) >= 1):
                ready = True
                info = {"els": len(els), "texts": len(texts), "percep_src": src, "url": cur2 or cur}
                break
        time.sleep(0.12)
    time.sleep(0.25)
    ctx["safari_pid"] = safari_pid
    return {"ok": bool(rc == 0 and ready), "kind": "safari_open", "url": url, "nav_url": task.get("_nav_url"),
            "open_rc": rc, "err": err if rc != 0 else "", "ready": ready,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1), **info}


def reset_calculator(ctx: dict) -> dict:
    t0 = time.perf_counter()
    pid = app_pid("Calculator")
    if not pid:
        return {"ok": False, "kind": "calculator_clear", "error": "Calculator unavailable"}
    c = axd.client()
    ensure_app_front("Calculator", pid, timeout=2.0)
    time.sleep(0.25)
    cleared_by = None
    for attempt in range(2):
        r = c.dump(pid, max_interactive=30, max_static=12, page_only=False)
        btn = None
        for e in r.get("elements") or []:
            if str(e.get("text")) in ("全部清除", "Clear", "AC", "C", "清除"):
                btn = e
                break
        if btn is not None:
            pr = c.press(pid, int(btn["id"]))
            cleared_by = btn.get("text")
            if pr.get("ok"):
                break
            time.sleep(0.12)
        else:
            break
    time.sleep(0.25)
    r2 = c.dump(pid, max_interactive=30, max_static=12, page_only=False)
    texts = [str(x) for x in (r2.get("static") or [])] + [str(e.get("text", "")) for e in (r2.get("elements") or [])]
    ok = bool(cleared_by) and any(str(x).strip() in ("0", "0.") for x in texts)
    return {"ok": ok, "kind": "calculator_clear", "pid": pid, "cleared_by": cleared_by,
            "texts": texts[:12], "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}


def textedit_ensure_responsive(timeout: float = 3.0) -> bool:
    """TextEdit can remain AX-responsive while Apple Events hang (e.g. after a vision run left a
    save/open sheet); restart the benchmark document app if Apple Events do not answer promptly."""
    try:
        p = subprocess.run(["osascript", "-e", 'tell application "TextEdit" to get count of documents'],
                           capture_output=True, text=True, timeout=timeout)
        if p.returncode == 0:
            return True
    except Exception:
        pass
    try:
        subprocess.run(["pkill", "-9", "-x", "TextEdit"], capture_output=True, timeout=3)
        time.sleep(0.9)
    except Exception:
        pass
    return False


def reset_textedit_open_memo(reset: dict, ctx: dict) -> dict:
    t0 = time.perf_counter()
    file_path = Path(reset["file"]).resolve()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(reset.get("content", ""), encoding="utf-8")
    pid_pre = pgrep_pid("TextEdit")
    if pid_pre:
        if not textedit_ensure_responsive(3.0):
            pid_pre = None
    if pid_pre:
        # cancel any open/save sheet with Escape without sending an AppleEvent to TextEdit
        try:
            osa('tell application "System Events" to key code 53', timeout=3)
        except Exception:
            pass
        textedit_dismiss_alerts()
        textedit_close_memos(ctx)
    # open via LaunchServices (does not block behind an AppleEvent modal sheet)
    rc, out, err = 0, "", ""
    try:
        rr = subprocess.run(["open", "-a", "TextEdit", str(file_path)], capture_output=True, text=True, timeout=8)
        rc = rr.returncode; err = rr.stderr
    except Exception as e:  # noqa: BLE001
        rc, err = -1, f"{type(e).__name__}: {e}"
    if rc != 0 and pid_pre:
        # last-resort recovery for benchmark host: benchmark memo docs are disposable; restart TextEdit
        try:
            subprocess.run(["pkill", "-x", "TextEdit"], capture_output=True, timeout=3)
            time.sleep(0.8)
            rr = subprocess.run(["open", "-a", "TextEdit", str(file_path)], capture_output=True, text=True, timeout=8)
            rc, err = rr.returncode, rr.stderr
        except Exception as e:  # noqa: BLE001
            err = (err or "") + f" retry:{type(e).__name__}: {e}"
    time.sleep(0.45)
    pid = app_pid("TextEdit")
    time.sleep(0.25)
    if pid:
        ensure_app_front("TextEdit", pid, timeout=2.5)
        time.sleep(0.15)
    st = textedit_state(file_path.name)
    want = normalize_ws(reset.get("content", "")).split(" ")[0]
    ok = bool(rc == 0 and st.get("ok") and ("ORIGINAL" in normalize_ws(st.get("text", "")) or want in normalize_ws(st.get("text", ""))))
    return {"ok": ok, "kind": "textedit_open_memo", "file": str(file_path), "pid": pid, "doc_name": st.get("name"),
            "doc_preview": normalize_ws(st.get("text", ""))[:120], "rc": rc, "err": err,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}


def notes_ensure_responsive(timeout: float = 3.0):
    """Restart Notes if its Apple Events are wedged (transient macOS automation stall)."""
    pid = pgrep_pid("Notes")
    if not pid:
        return
    try:
        p = subprocess.run(["osascript", "-e", 'tell application "Notes" to get count of folders'],
                           capture_output=True, text=True, timeout=timeout)
        if p.returncode == 0:
            return
    except Exception:
        pass
    try:
        subprocess.run(["pkill", "-9", "-x", "Notes"], capture_output=True, timeout=3)
        time.sleep(1.0)
        subprocess.run(["open", "-a", "Notes"], capture_output=True, timeout=8)
        time.sleep(2.0)
    except Exception:
        pass


def reset_notes_edit_note(reset: dict, ctx: dict) -> dict:
    t0 = time.perf_counter()
    notes_ensure_responsive()
    folder = reset.get("folder", "SkydiveHeldout")
    name = reset.get("placeholder_name", "Heldout Reset Note")
    body = reset.get("placeholder_body", "<div>ORIGINAL NOTE — replace this text.</div>")
    # Reuse one dedicated note and neutralize extras by clearing bodies instead of deleting:
    # Notes moves deleted notes into "Recently Deleted", which AppleScript cannot purge.
    script = f'''tell application "Notes"
activate
if not (exists folder {json.dumps(folder, ensure_ascii=False)}) then make new folder at default account with properties {{name:{json.dumps(folder, ensure_ascii=False)}}}
set f to folder {json.dumps(folder, ensure_ascii=False)}
set cnt to count of notes of f
if cnt = 0 then
  set n to make new note at f with properties {{name:{json.dumps(name, ensure_ascii=False)}, body:{json.dumps(body, ensure_ascii=False)}}}
else
  set n to first note of f
  try
    set body of n to {json.dumps(body, ensure_ascii=False)}
  end try
  if cnt > 1 then
    set idx to 0
    repeat with other in notes of f
      if idx > 0 then
        try
          set body of other to "<div></div>"
        end try
      end if
      set idx to idx + 1
    end repeat
  end if
end if
show n
delay 0.4
end tell'''
    rc, out, err = osa(script, timeout=18)
    pid = app_pid("Notes")
    time.sleep(0.5)
    if pid:
        ensure_app_front("Notes", pid, timeout=2.5)
        time.sleep(0.3)
    bodies = notes_bodies(folder)
    ok = bool(rc == 0 and any("ORIGINAL NOTE" in html_to_text(b) for b in bodies))
    return {"ok": ok, "kind": "notes_edit_note", "folder": folder, "pid": pid, "note_count": len(bodies),
            "note_previews": [html_to_text(b)[:120] for b in bodies[:3]], "rc": rc, "err": err,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}


def reset_cross_calc_form(task: dict, cfg, ctx: dict) -> dict:
    r1 = reset_calculator(ctx)
    url = task["reset"].get("url_template") or task["url"]
    r2 = reset_safari_open({"id": task["id"], "url": url}, cfg, ctx)
    pid = pgrep_pid("Calculator")
    front = ""
    if pid:
        ensure_app_front("Calculator", pid, timeout=2.5)
        time.sleep(0.15)
        front, _ = front_canonical()
    return {"ok": bool(r1.get("ok") and r2.get("ok")), "kind": "cross_calc_form", "calculator": r1,
            "safari": r2, "front_after": front,
            "elapsed_ms": round(float(r1.get("elapsed_ms") or 0) + float(r2.get("elapsed_ms") or 0), 1)}


def reset_cross_safari_textedit(task: dict, cfg, ctx: dict) -> dict:
    r1 = reset_textedit_open_memo(task["reset"], ctx)
    r2 = reset_safari_open(task, cfg, ctx)
    pid = pgrep_pid("Safari")
    if pid:
        try:
            load_agents()["fast"].fast_front(pid)
        except Exception:
            pass
        time.sleep(0.2)
    return {"ok": bool(r1.get("ok") and r2.get("ok")), "kind": "cross_safari_textedit",
            "textedit": r1, "safari": r2,
            "elapsed_ms": round(float(r1.get("elapsed_ms") or 0) + float(r2.get("elapsed_ms") or 0), 1)}


def reset_task(task: dict, cfg, ctx: dict) -> dict:
    runner = task["runner"]
    if runner == "safari":
        return reset_safari_open(task, cfg, ctx)
    if runner == "native_calc":
        return reset_calculator(ctx)
    if runner == "native_textedit":
        return reset_textedit_open_memo(task["reset"], ctx)
    if runner == "native_notes":
        return reset_notes_edit_note(task["reset"], ctx)
    if runner == "cross_calc_form":
        return reset_cross_calc_form(task, cfg, ctx)
    if runner == "cross_safari_textedit":
        return reset_cross_safari_textedit(task, cfg, ctx)
    return {"ok": False, "error": f"unknown runner {runner}"}


def cleanup_task(task: dict, ctx: dict):
    runner = task.get("runner")
    try:
        if runner in ("native_textedit", "cross_safari_textedit"):
            textedit_close_memos(ctx)
        elif runner == "native_notes":
            folder = (task.get("reset") or {}).get("folder", "SkydiveHeldout")
            script = f'''tell application "Notes"
try
  set f to folder {json.dumps(folder, ensure_ascii=False)}
on error
  return ""
end try
repeat with n in notes of f
  try
    set body of n to "<div>Benchmark placeholder — held-out content cleared.</div>"
  end try
end repeat
return ""
end tell'''
            osa(script, timeout=12)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return {"ok": True}


# --------------------------------------------------------------------------- local MLX server manager
class LocalServerManager:
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.started_ports: set[int] = set()
        self.started_info: list[dict] = []
        self.health_before: dict[str, dict] = {}

    @staticmethod
    def health(port: int, timeout: float = 1.0) -> dict | None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{int(port)}/health", timeout=timeout) as r:
                return json.loads(r.read().decode())
        except Exception:
            return None

    @staticmethod
    def _port_open(port: int) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=0.35):
                return True
        except Exception:
            return False

    def ensure(self, model_path: Path, preferred_port: int) -> tuple[int, bool, dict]:
        want = Path(model_path).name
        h = self.health(preferred_port)
        self.health_before[str(preferred_port)] = h or {}
        if not (h and h.get("status") == "ok") and self._port_open(preferred_port):
            # server is bound but temporarily unhealthy (e.g. another track switching models): wait briefly
            deadline = time.time() + 8.0
            while time.time() < deadline:
                time.sleep(0.4)
                h = self.health(preferred_port)
                if h and h.get("status") == "ok":
                    break
        if h and h.get("status") == "ok" and want in str(h.get("model", "")):
            return preferred_port, False, h
        port = preferred_port
        if h and h.get("status") == "ok" and want not in str(h.get("model", "")):
            # shared port serves another model: start a dedicated instance on an alternate port
            port = preferred_port + 2
            while port in (18099, 18100) or (self.health(port) or {}).get("status") == "ok":
                port += 1
        env = dict(os.environ)
        env["SKYDIVE_LOCAL_MODEL"] = str(model_path)
        env["SKYDIVE_LOCAL_PORT"] = str(port)
        env["HF_HUB_OFFLINE"] = "1"
        log = self.out_dir / "local_server_start.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        rc = -1
        try:
            with open(log, "ab") as lf:
                p = subprocess.run(["bash", str(PIPELINE_DIR / "local_vlm_server.sh"), "start"],
                                   env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=75)
                rc = p.returncode
        except Exception as e:  # noqa: BLE001
            return port, False, {"error": f"{type(e).__name__}: {e}"}
        h3 = self.health(port, timeout=2.0)
        if h3 and h3.get("status") == "ok":
            self.started_ports.add(port)
            info = {"port": port, "model": str(model_path), "rc": rc, "health": h3}
            self.started_info.append(info)
            return port, True, h3
        return port, False, {"error": f"local server start failed rc={rc}", "log": str(log)}

    def stop_started(self):
        for port in sorted(self.started_ports):
            try:
                env = dict(os.environ)
                env["SKYDIVE_LOCAL_PORT"] = str(port)
                subprocess.run(["bash", str(PIPELINE_DIR / "local_vlm_server.sh"), "stop"],
                               env=env, capture_output=True, timeout=10)
            except Exception:
                pass


def configure_fast_backend(backend_id: str, ctx: dict, args) -> dict:
    A = load_agents()
    fast = A["fast"]
    spec = BACKENDS[backend_id]
    if spec["kind"] == "text" and spec["provider"] == "basalt":
        fast._VLM_BACKEND = "basalt"
        return {"provider": "basalt", "port": int(ctx["text_port"]), "model": spec["model"]}
    if spec["kind"] == "text" and spec["provider"] == "deepseek":
        # DeepSeek V4.1 Flash 1214 via Alibaba Bailian Token Plan (OpenAI-compatible SSE).
        # No silent fallback: explicit deepseek does not fall back to Basalt/local unless
        # SKYDIVE_DEEPSEEK_FALLBACK is set, so results stay attributable to DeepSeek alone.
        fast._VLM_BACKEND = "deepseek"
        try:
            import deepseek_client as _ds
            return {"provider": "deepseek", "port": 0, "model": _ds.model_name(),
                    "endpoint_host": _ds.endpoint_host(), "reasoning_effort": _ds.reasoning_effort(),
                    "max_tokens": _ds.max_tokens_default(), "timeout_s": _ds.timeout_default(),
                    "retries": _ds.retries_default(), "key_source": _ds.key_source()}
        except Exception as e:  # noqa: BLE001
            return {"provider": "deepseek", "port": 0, "model": spec["model"],
                    "error": f"{type(e).__name__}: {e}"}
    if spec["kind"] == "text" and spec["provider"] == "local_mlx":
        model_path = SCR / "models" / spec["model_rel"]
        pref = args.local_2b_port if backend_id == "local_2b" else args.local_4b_port
        port, started, health = ctx["lsm"].ensure(model_path, pref)
        fast._VLM_BACKEND = "local"
        fast.LOCAL_PORT = int(port)
        fast.LOCAL_URL = f"http://127.0.0.1:{port}/v1/chat/completions"
        fast.LOCAL_MODEL = str(model_path)
        return {"provider": "local_mlx", "port": int(port), "model_path": str(model_path),
                "server_started": bool(started), "health": health}
    return {"provider": spec.get("provider"), "port": int(ctx["text_port"])}


def patch_local_ensure(fast):
    """Tolerate concurrent local MLX server model switching (health 000 for a few seconds) and
    keep the launcher path pointing at the real pipeline script even when PIPELINE_DIR is
    temporarily redirected for action-ledger isolation."""
    orig = fast.ensure_local_server

    def robust(warm: bool = False):
        if getattr(fast, "_VLM_BACKEND", "") in ("local", "offline"):
            deadline = time.time() + 25.0
            while time.time() < deadline:
                try:
                    if fast._local_server_ready():
                        return True
                except Exception:
                    pass
                time.sleep(0.3)
            env = dict(os.environ)
            env["SKYDIVE_LOCAL_MODEL"] = str(getattr(fast, "LOCAL_MODEL", ""))
            env["SKYDIVE_LOCAL_PORT"] = str(getattr(fast, "LOCAL_PORT", 18099))
            env["HF_HUB_OFFLINE"] = "1"
            for _ in range(2):
                try:
                    subprocess.run(["bash", str(PIPELINE_DIR / "local_vlm_server.sh"), "start"],
                                   env=env, capture_output=True, timeout=75)
                except Exception:
                    pass
                if fast._local_server_ready():
                    return True
                time.sleep(0.5)
            return False
        return orig(warm)

    fast.ensure_local_server = robust
    return orig


# --------------------------------------------------------------------------- capture full raw model output
class AskCapture:
    def __init__(self, fast, logger: RawLog):
        self.fast = fast
        self.logger = logger
        self.calls: list[dict] = []
        self._orig = None

    def __enter__(self):
        self._orig = self.fast.ask_text

        def wrapper(messages, port, timeout=1.8, on_event=None):
            res = self._orig(messages, port, timeout=timeout, on_event=on_event)
            try:
                content, ms, usage, p, ttft = res
                prov = (usage or {}).get("_provider") if isinstance(usage, dict) else None
                clean_usage = {k: v for k, v in (usage or {}).items() if not str(k).startswith("_")} if isinstance(usage, dict) else {}
                rec = {"provider": prov, "port": p, "vlm_ms": ms, "ttft_ms": ttft, "raw": content, "usage": clean_usage}
                self.logger.write("model_call", **rec)
                self.calls.append(rec)
            except Exception:
                pass
            return res

        self.fast.ask_text = wrapper
        return self

    def __exit__(self, *a):
        if self._orig is not None:
            self.fast.ask_text = self._orig


def derive_recovery_fast(steps: list, rec: dict) -> list[str]:
    ev: list[str] = []
    for s in steps or []:
        if not isinstance(s, dict):
            continue
        if s.get("blocked"):
            ev.append("duplicate_blocked")
        err = s.get("error")
        if err:
            e = str(err)
            if "parse" in e:
                ev.append("parse_error")
            elif "invalid_id" in e:
                ev.append("invalid_id")
            elif "stale" in e:
                ev.append("stale_element")
            elif "focus_not_safari" in e:
                ev.append("focus_recovery")
            else:
                ev.append("action_error")
        if s.get("verify_after_done") is False:
            ev.append("done_unverified")
        if s.get("dom_verify_used"):
            ev.append("dom_verify_fallback")
        if s.get("axd_setvalue_err"):
            ev.append("axd_setvalue_fallback")
    return ev


# --------------------------------------------------------------------------- existing agent adapters
def run_fast_safari(task: dict, backend: str, cfg, run_dir: Path, logger: RawLog, max_steps: int, args, ctx: dict) -> dict:
    A = load_agents()
    fast, va = A["fast"], A["va"]
    port = int(ctx["model_cfg"].get("port", ctx["text_port"]))
    task_agent = dict(task)
    logger.write("agent_start", runner="fast_safari", backend=backend, port=port, goal=task["goal"],
                 url=task.get("url"), nav_url=task.get("_nav_url"), max_steps=max_steps,
                 existing_module="real_mac_live_agent_fast.run_task")
    ledger_dir = Path(run_dir)
    (ledger_dir / "results").mkdir(parents=True, exist_ok=True)
    orig_pipe = fast.PIPELINE_DIR
    orig_ensure = patch_local_ensure(fast)
    fast.PIPELINE_DIR = ledger_dir  # keep existing action_ledger write inside this run's directory
    t0 = time.time()
    try:
        with AskCapture(fast, logger) as cap:
            def on_event(ev):
                logger.write("agent_event", agent_event=ev)
            rec = fast.run_task(task_agent, cfg, port, max_steps=max_steps, on_event=on_event)
        wall_s = round(time.time() - t0, 2)
        raw_calls = list(cap.calls)
    finally:
        fast.ensure_local_server = orig_ensure
        fast.PIPELINE_DIR = orig_pipe
    logger.write("runner_result", result=rec)
    steps = rec.get("steps") or []
    return {
        "agent_success": bool(rec.get("success")), "steps": steps, "error": rec.get("error"),
        "recovery_events": derive_recovery_fast(steps, rec),
        "extra": {**{k: rec.get(k) for k in ("page_ready", "page_wait_ms", "nav_open_ms", "focus_clear_ok", "focus_clear_ms",
                                           "axd", "history", "final_texts", "final_url", "open_s", "safari_pid")},
                  "verified_at": ("agent_internal_verify" if rec.get("success") else None),
                  "fusion_enabled": rec.get("fusion_enabled")},
        "runner_name": "fast_safari", "wall_s": wall_s, "raw_model_calls": raw_calls,
    }


def run_native_app(task: dict, backend: str, cfg, run_dir: Path, logger: RawLog, max_steps: int, args, ctx: dict) -> dict:
    A = load_agents()
    fast, ra = A["fast"], A["ra"]
    port = int(ctx["model_cfg"].get("port", ctx["text_port"]))
    expect_re = (task.get("agent_expect") or {}).get("expect_re") or ""
    logger.write("agent_start", runner="native_app", backend=backend, app=task["app"], port=port, goal=task["goal"],
                 expect_re=expect_re, max_steps=max_steps, existing_module="real_app_fast_agent.run_app_task")
    t0 = time.time()
    orig_ensure = patch_local_ensure(fast)
    try:
        with AskCapture(fast, logger) as cap:
            def on_event(ev):
                logger.write("agent_event", agent_event=ev)
            rec = ra.run_app_task(task["app"], task["goal"], expect_re, cfg, port, run_dir, max_steps, on_event=on_event)
    finally:
        fast.ensure_local_server = orig_ensure
    wall_s = round(time.time() - t0, 2)
    logger.write("runner_result", result=rec)
    steps = rec.get("steps") or []
    return {
        "agent_success": bool(rec.get("success")), "steps": steps, "error": rec.get("error"),
        "recovery_events": derive_recovery_fast(steps, rec),
        "extra": {**{k: rec.get(k) for k in ("app", "pid", "window", "history", "final_ocr_texts",
                                           "vlm_ms_p50", "step_ms_p50", "ttft_ms_p50", "wall_s")},
                  "verified_at": ("agent_internal_verify" if rec.get("success") else None)},
        "runner_name": "native_app", "wall_s": wall_s, "raw_model_calls": list(cap.calls),
    }


def run_plan_once(task: dict, backend: str, cfg, run_dir: Path, logger: RawLog, max_steps: int, args, ctx: dict) -> dict:
    expect = task.get("agent_expect") or {}
    plan_task = {"id": task["id"], "goal": task["goal"], "url": task["url"]}
    if expect.get("expect_re"):
        plan_task["expect_re"] = expect["expect_re"]
    if expect.get("expect_url_any"):
        plan_task["expect_url_any"] = list(expect["expect_url_any"])
    if expect.get("expect_url_substr"):
        plan_task["expect_url_substr"] = expect["expect_url_substr"]
    tj = run_dir / "plan_task.json"
    tj.write_text(json.dumps(plan_task, ensure_ascii=False), encoding="utf-8")
    out = run_dir / "plan_out.json"
    events = run_dir / "plan_events.jsonl"
    cmd = [sys.executable, str(HELDOUT_DIR / "run_plan_once_task.py"),
           "--task-json", str(tj), "--out", str(out), "--events", str(events),
           "--ports", args.plan_ports, "--vision-backend", args.plan_vision_backend,
           "--max-replans", str(args.plan_max_replans), "--max-actions", str(max_steps)]
    env = dict(os.environ)
    env["SKYDIVE_OUT_DIR"] = str(run_dir)
    logger.write("agent_start", runner="plan_once", backend=backend, cmd=cmd, goal=task["goal"],
                 url=task["url"], max_steps=max_steps, existing_module="plan_once_agent.main via run_plan_once_task.py")
    t0 = time.time()
    timed_out = False
    rc = -1
    stdout = ""
    stderr = ""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=float(ctx["timeout_s"]) + 25, env=env)
        rc = p.returncode
        stdout = p.stdout or ""
        stderr = p.stderr or ""
    except subprocess.TimeoutExpired as e:
        timed_out = True
        stdout = (e.stdout or "") if isinstance(e.stdout, str) else (e.stdout or b"").decode("utf-8", "ignore")
        stderr = (e.stderr or "") if isinstance(e.stderr, str) else (e.stderr or b"").decode("utf-8", "ignore")
    wall_s = round(time.time() - t0, 2)
    (run_dir / "plan_stdout.log").write_text(stdout, encoding="utf-8")
    (run_dir / "plan_stderr.log").write_text(stderr, encoding="utf-8")
    for line in stdout.splitlines()[-200:]:
        logger.write("agent_stdout", line=line)
    for line in stderr.splitlines()[-80:]:
        logger.write("agent_stderr", line=line)
    rec = {"success": False, "steps": [], "error": None}
    if out.exists():
        try:
            data = json.loads(out.read_text(encoding="utf-8"))
            tasks = data.get("tasks") or []
            rec = tasks[0] if tasks else rec
            logger.write("runner_result", result=data)
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"parse plan output failed: {e}"
    else:
        rec["error"] = rec.get("error") or f"plan output missing (rc={rc})"
    if events.exists():
        try:
            for line in events.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        logger.write("plan_event", plan_event=json.loads(line))
                    except Exception:
                        pass
        except Exception:
            pass
    steps = rec.get("steps") or []
    recov: list[str] = []
    if int(rec.get("replans") or 0) > 0:
        recov.append("replan")
    for s in steps:
        if isinstance(s, dict) and s.get("error"):
            recov.append("action_error")
    err = rec.get("error")
    if not err and timed_out:
        err = "plan_once subprocess timeout"
    return {
        "agent_success": bool(rec.get("success")), "steps": steps, "error": err,
        "recovery_events": recov,
        "extra": {**{k: rec.get(k) for k in ("planner_calls", "planner_ms_total", "replans", "actions_executed",
                                           "history", "final_texts", "wall_s", "page_ready")},
                  "verified_at": ("agent_internal_verify" if rec.get("success") else None)},
        "runner_name": "plan_once", "wall_s": wall_s, "timed_out": timed_out, "parse_fails": 0, "dup_blocks": 0,
    }


# --------------------------------------------------------------------------- unified controller
UNIFIED_SYS = (
    "You control a Mac via screen. Each message shows the Front app and interactive elements as "
    "`id:role \"text\"` plus State. Choose ONE next action toward the Goal; reply ONLY JSON: "
    '{"action":"click","id":N} or {"action":"type","text":"..."} or '
    '{"action":"key","key":"enter|cmd+a|cmd+s|escape|tab|pagedown"} or '
    '{"action":"app","name":"Safari|Calculator|TextEdit|Notes"} or {"action":"scroll","dy":-600} or {"action":"done"}. '
    "Click a listed element id; type only when a text field is focused (or after clicking the field); "
    "use app to switch between Safari, Calculator, TextEdit and Notes; done only when the goal is visibly achieved."
)
UNIFIED_LOCAL_RULES = (
    " Rules: IDs are the numbers before ':'. Never repeat an action that already succeeded. "
    "To switch apps reply {\"action\":\"app\",\"name\":\"Safari\"} (or Calculator/TextEdit/Notes). "
    "To save a TextEdit document reply {\"action\":\"key\",\"key\":\"cmd+s\"}. "
    "State shows status text and Calculator display; read it before choosing the next action."
)
VISION_SYS = (
    "You are a vision-only GUI agent controlling a macOS desktop. You receive a full-screen screenshot "
    "and the user's goal. Choose exactly ONE next action; reply ONLY a JSON object:\n"
    '  {"action":"click","x":<0-1000>,"y":<0-1000>,"reason":"short"}\n'
    '  {"action":"type","text":"...","reason":"short"}\n'
    '  {"action":"key","key":"enter|escape|tab|cmd+a|cmd+s|pagedown","reason":"short"}\n'
    '  {"action":"app","name":"Safari|Calculator|TextEdit|Notes","reason":"short"}\n'
    '  {"action":"done","reason":"short"}\n'
    "Coordinates are normalized to the full screen: x=0 left edge, x=1000 right edge; y=0 top edge, y=1000 bottom edge. "
    "Click the CENTER of the target. Use previous actions; never repeat an action that already succeeded. "
    "If a text field is focused, type text directly; to replace all text use cmd+a before typing. "
    "Return done only when the goal is visibly achieved."
)


def build_unified_system(goal: str, local: bool = False) -> str:
    return UNIFIED_SYS + (UNIFIED_LOCAL_RULES if local else "") + f"\nGoal: {goal}"


def build_observation(front: str, raw_front: str, cfg, sw: float, sh: float) -> dict:
    A = load_agents()
    fast, va = A["fast"], A["va"]
    c = axd.client()
    pid = pgrep_pid(front) if front in ("Safari", "Calculator", "TextEdit", "Notes") else None
    els: list[Element] = []
    texts: list[str] = []
    percep_ms = 0.0
    percep_src = "none"
    url = ""
    if front == "Safari" and pid:
        els, texts, pms, src, surl = fast.perceive(pid, sw, sh, cfg)
        percep_ms, percep_src, url = float(pms or 0.0), src, surl or ""
        obs = f"Front: Safari  URL: {url}\n" + fast.observation_text(els, texts)
    elif front in ("Calculator", "TextEdit", "Notes") and pid:
        r = c.dump(pid, max_interactive=26, max_static=10, page_only=False, min_y=0.0, max_y=float(sh))
        text_els = []
        if r.get("ok"):
            for it in r.get("elements") or []:
                try:
                    text_els.append(Element(id=int(it["id"]), role=str(it.get("role", "")), text=str(it.get("text", "")),
                                            x=float(it.get("x", 0)), y=float(it.get("y", 0)),
                                            w=float(it.get("w", 0)), h=float(it.get("h", 0)),
                                            source="ax", focused=bool(it.get("focused", False)),
                                            enabled=bool(it.get("enabled", True)),
                                            selected=bool(it.get("selected", False)),
                                            checked=bool(it.get("checked", False)),
                                            value=str(it.get("value", "") or ""), desc=str(it.get("desc", "") or "")))
                except Exception:
                    pass
            els = text_els
            texts = [str(x) for x in (r.get("static") or [])]
            percep_ms, percep_src = float(r.get("ms") or 0.0), "axd"
        if not els:
            try:
                raw_ocr, otexts, oms = fast.ocr_stream(cfg, fast=False)
                els = build_elements(raw_ocr, logical_w=sw, logical_h=sh, min_conf=cfg.ocr_min_conf, max_n=16)
                texts = otexts
                percep_ms, percep_src = float(oms or 0.0), "ocr"
            except Exception:
                pass
        obs = f"Front: {front}\n" + fast.observation_text(els, texts)
    else:
        obs = (f"Front: {raw_front or 'unknown'}. Use the app action to focus one of: "
               "Safari, Calculator, TextEdit, Notes.\nNext action? JSON only.")
    return {"front": front, "raw_front": raw_front, "pid": pid, "els": els, "texts": texts,
            "percep_ms": round(percep_ms, 1), "percep_src": percep_src, "url": url, "obs": obs}


def short_action(act: dict) -> str:
    a = str(act.get("action", "")).lower()
    if a == "click":
        return f"click({act.get('id') if act.get('id') is not None else str(act.get('x')) + ',' + str(act.get('y'))})"
    if a == "type":
        return f"type({str(act.get('text', ''))[:40]!r})"
    if a == "key":
        return f"key({act.get('key')})"
    if a == "app":
        return f"app({act.get('name')})"
    if a == "scroll":
        return f"scroll({act.get('dy')})"
    return a or "unknown"


def action_key(act: dict, obs_obj: dict) -> tuple:
    return (str(act.get("action", "")).lower(), str(act.get("id", "")), str(act.get("text", ""))[:120],
            str(act.get("key", "")), str(act.get("name", "")), str(act.get("x", "")), str(act.get("y", "")),
            str(act.get("dy", "")))


def _ui_sig(front: str, els: list, texts: list):
    rows = []
    for e in els or []:
        if isinstance(e, dict):
            rows.append((str(e.get("text") or ""), bool(e.get("selected", False)),
                         bool(e.get("checked", False)), str(e.get("value") or "")))
        else:
            rows.append((str(getattr(e, "text", "") or ""), bool(getattr(e, "selected", False)),
                         bool(getattr(e, "checked", False)), str(getattr(e, "value", "") or "")))
    return (front, tuple(rows), tuple(str(x) for x in (texts or [])[:10]))


def quick_ui_sig(front: str, pid: int | None, sh: float):
    if pid is None:
        return None
    try:
        c = axd.client()
        if front == "Safari":
            r = c.dump(pid, max_interactive=10, max_static=8, min_y=170.0, max_y=float(sh) - 6.0)
        else:
            r = c.dump(pid, max_interactive=26, max_static=10, page_only=False, min_y=0.0, max_y=float(sh))
        if not r.get("ok"):
            return None
        return _ui_sig(front, r.get("elements") or [], r.get("static") or [])
    except Exception:
        return None


def reliable_click_point(px: float, py: float, obs_obj: dict, exe: Executor, sh: float) -> dict:
    """Coordinate click with an observable-change check: CGEvent click first (same as actions.Executor),
    and if the AX/static UI signature is unchanged, retry with System Events click-at fallback.
    Observed on this Mac: CG clicks can be silently dropped while another screen session is active."""
    A = load_agents()
    native_mod = A["native"]
    front = obs_obj.get("front", "unknown")
    pid = obs_obj.get("pid")
    els = obs_obj.get("els") or []
    texts = obs_obj.get("texts") or []
    if front and front != "unknown" and pid:
        ensure_app_front(front, pid, timeout=1.6)
    if front == "Safari" and pid:
        try:
            native_mod.osascript('tell application "Safari" to activate', timeout=3)
        except Exception:
            pass
    sig0 = _ui_sig(front, els, texts)
    ex = exe.execute(Action(kind="click", point=(px, py)))
    if not ex.executed or ex.simulated:
        return {"executed": bool(ex.executed), "simulated": bool(ex.simulated), "detail": ex.detail,
                "error": (None if ex.executed else "click_not_executed"), "exec_ms": round(ex.ms, 1),
                "point": [round(px, 1), round(py, 1)], "extra": {}}
    time.sleep(0.12)
    sig1 = quick_ui_sig(front, pid, sh)
    if sig1 is not None and sig1 == sig0:
        rc, out, err = native_mod.osascript(f'tell application "System Events" to click at {{{px:.1f}, {py:.1f}}}', timeout=6)
        return {"executed": rc == 0, "simulated": False,
                "detail": f"{ex.detail}; osascript_click_fallback rc={rc}",
                "error": None if rc == 0 else (err or "osa_click_failed")[:160],
                "exec_ms": round(ex.ms, 1), "point": [round(px, 1), round(py, 1)],
                "extra": {"cg_sig_unchanged": True, "osascript_click_fallback": True}}
    return {"executed": True, "simulated": False, "detail": ex.detail, "error": None,
            "exec_ms": round(ex.ms, 1), "point": [round(px, 1), round(py, 1)],
            "extra": {"cg_sig_unchanged": False}}


def exec_unified_action(act: dict, obs_obj: dict, ctx: dict, exe: Executor) -> dict:
    A = load_agents()
    fast, native_mod = A["fast"], A["native"]
    c = axd.client()
    sw, sh = fast.screen_wh()
    front = obs_obj.get("front", "unknown")
    pid = obs_obj.get("pid")
    els = obs_obj.get("els") or []
    if not isinstance(els, list):
        els = []
    action = str(act.get("action") or "").lower().strip()
    if not action and act.get("x") is not None and act.get("y") is not None:
        action = "click"
    t0 = time.perf_counter()

    def res(executed=True, detail="", error=None, point=None, extra=None):
        return {"executed": bool(executed), "simulated": False, "detail": detail, "error": error,
                "exec_ms": round((time.perf_counter() - t0) * 1000, 1), "point": point, "extra": extra or {}}

    try:
        if action == "app":
            name = str(act.get("name") or act.get("app") or act.get("target") or "")
            canon = match_app_name(name)
            if canon == "unknown":
                return res(False, "", f"unknown_app:{name}")
            p = app_pid(canon)
            if not p:
                return res(False, "", f"app_not_running:{canon}")
            if canon == "Safari":
                ok, fm = fast.fast_front(p)
            else:
                ok = ensure_app_front(canon, p, timeout=2.5)
            time.sleep(0.12)
            return res(True, f"activate {canon} pid={p} front={ok}")
        if action == "click":
            eid = act.get("id")
            if isinstance(eid, list) and eid:
                eid = eid[0]
            if isinstance(eid, str) and re.fullmatch(r"-?\d+", eid.strip()):
                eid = int(eid.strip())
            if isinstance(eid, (int, float)):
                el = next((e for e in els if e.id == int(eid)), None)
                if el is None:
                    return res(False, "", f"invalid_id:{eid}")
                if pid is None:
                    return res(False, "", "no_front_app")
                pr = c.press(pid, el.id)
                if not pr.get("ok") and front == "Safari":
                    dl = fast.axd_dump_page(pid, sh, max_interactive=10, max_static=8)
                    if dl and dl[0]:
                        el2 = next((e for e in dl[0] if e.text == el.text and e.role == el.role), None)
                        if el2 is not None:
                            el = el2
                            pr = c.press(pid, el.id)
                if pr.get("ok"):
                    time.sleep(0.04)
                    return res(True, f"axpress id={el.id} ({pr.get('ms')}ms)",
                               point=[round(el.cx, 1), round(el.cy, 1)],
                               extra={"axd_used": True, "target_text": el.text})
                ensure_app_front(front, pid, timeout=1.6)
                ex = exe.execute(Action(kind="click", point=(el.cx, el.cy)))
                err = None if (ex.executed or not ex.simulated) else "exec_simulated"
                return res(bool(ex.executed), ex.detail, err, point=[round(el.cx, 1), round(el.cy, 1)],
                           extra={"axd_used": False, "target_text": el.text})
            if act.get("x") is not None and act.get("y") is not None:
                try:
                    x = float(act.get("x"))
                    y = float(act.get("y"))
                except Exception:
                    return res(False, "", "invalid_coords")
                px = max(2.0, min(sw - 2.0, x / 1000.0 * sw))
                py = max(2.0, min(sh - 2.0, y / 1000.0 * sh))
                rr = reliable_click_point(px, py, obs_obj, exe, sh)
                return res(bool(rr.get("executed")), rr.get("detail") or "", rr.get("error"),
                           point=rr.get("point"), extra={**rr.get("extra", {}), "axd_used": False})
            return res(False, "", "missing_click_target")
        if action == "type":
            text = str(act.get("text") if act.get("text") is not None else (act.get("value") or ""))
            if not text:
                return res(False, "", "empty_text")
            if front == "Safari" and pid:
                fld = (next((e for e in els if e.role.lower() in ("textfield", "searchfield", "textarea", "combobox")
                             and getattr(e, "focused", False)), None)
                       or next((e for e in els if e.role.lower() in ("textfield", "searchfield", "textarea", "combobox")), None))
                sv = c.setvalue(pid, text, eid=fld.id) if fld is not None else c.setvalue(pid, text)
                if sv.get("ok"):
                    time.sleep(0.05)
                    return res(True, f"axset id={getattr(fld, 'id', None)} ({sv.get('ms')}ms)",
                               extra={"axd_setvalue": True, "target_text": getattr(fld, "text", None)})
                ensure_app_front("Safari", pid, timeout=1.6)
                try:
                    native_mod.osascript('tell application "System Events" to keystroke "a" using command down')
                    time.sleep(0.05)
                except Exception:
                    pass
                subprocess.run(["pbcopy"], input=text.encode("utf-8"), timeout=5)
                native_mod.osascript('tell application "System Events" to keystroke "v" using command down')
                return res(True, f"paste({text[:40]!r}) axd_setvalue_err={str(sv)[:80]}",
                           extra={"axd_setvalue": False, "axd_setvalue_err": sv})
            if front in ("TextEdit", "Notes") and pid:
                el = (next((e for e in els if getattr(e, "focused", False)
                            and e.role.lower() in ("textarea", "textfield", "combobox")), None)
                      or next((e for e in els if e.role.lower() in ("textarea", "textfield", "combobox")), None))
                sv = None
                if el is not None:
                    sv = c.setvalue(pid, text, eid=el.id)
                    time.sleep(0.18)
                    r2 = c.dump(pid, max_interactive=26, max_static=10, page_only=False)
                    blob = " ".join([str(r2.get("static") or "")] +
                                    [str(e.get("text", "")) + " " + str(e.get("value", "")) for e in r2.get("elements") or []])
                    token = text.strip()[:16]
                    if sv.get("ok") and token and token in blob:
                        return res(True, f"axset id={el.id} ({sv.get('ms')}ms)",
                                   extra={"axd_setvalue": True, "target_text": el.text})
                ensure_app_front(front, pid, timeout=2.0)
                time.sleep(0.08)
                if el is not None:
                    try:
                        c.press(pid, el.id)
                        time.sleep(0.12)
                    except Exception:
                        pass
                subprocess.run(["pbcopy"], input=text.encode("utf-8"), timeout=5)
                native_mod.osascript('tell application "System Events" to keystroke "v" using command down')
                time.sleep(0.15)
                return res(True, f"paste({text[:40]!r}) axset={'ok-noverify' if sv and sv.get('ok') else 'failed'}",
                           extra={"axd_setvalue": False, "axd_setvalue_err": sv})
            if pid:
                ensure_app_front(front, pid, timeout=1.6)
            ex = exe.execute(Action(kind="type", text=text))
            err = None if (ex.executed or not ex.simulated) else "exec_simulated"
            return res(bool(ex.executed), ex.detail, err)
        if action == "key":
            key = str(act.get("key") or act.get("value") or "").strip()
            if not key:
                return res(False, "", "empty_key")
            kl = key.lower()
            if front == "Safari" and pid and kl in ("enter", "return"):
                submit = next((e for e in els if e.role.lower() == "button"
                               and (e.text or "").strip().lower() in ("search", "go", "submit", "ok", "确定", "提交", "搜索")), None)
                if submit is not None:
                    pr = c.press(pid, submit.id)
                    if pr.get("ok"):
                        time.sleep(0.05)
                        return res(True, f"axpress-submit id={submit.id} ({pr.get('ms')}ms)",
                                   extra={"axd_used": True, "target_text": submit.text})
            if pid:
                ensure_app_front(front, pid, timeout=2.0)
            ex = exe.execute(Action(kind="key", key=key))
            err = None if (ex.executed or not ex.simulated) else "exec_simulated"
            return res(bool(ex.executed), ex.detail, err, extra={"key": key})
        if action == "scroll":
            try:
                dy = int(float(act.get("dy", -600)))
            except Exception:
                dy = -600
            if pid:
                ensure_app_front(front, pid, timeout=1.6)
            rr = c.request({"cmd": "scroll", "x": sw * 0.5, "y": sh * 0.55, "dy": dy}, timeout=3.0)
            if rr.get("ok"):
                return res(True, f"axd_scroll dy={dy} ({rr.get('ms')}ms)", extra={"scroll_dy": dy})
            ex = exe.execute(Action(kind="key", key=("pagedown" if dy < 0 else "pageup")))
            err = None if (ex.executed or not ex.simulated) else "exec_simulated"
            return res(bool(ex.executed), ex.detail, err, extra={"scroll_dy": dy, "fallback_key": True})
        return res(False, "", f"unsupported_action:{action}")
    except Exception as e:  # noqa: BLE001
        return res(False, "", f"{type(e).__name__}: {e}")


def vision_decide(task: dict, history: list[str], provider: str, vision_ports: list[int], timeout: float, step: int) -> dict:
    A = load_agents()
    va = A["va"]
    t0 = time.perf_counter()
    try:
        img = va.get_frame()
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"frame_fetch: {type(e).__name__}: {e}", "raw": "", "ms": 0.0,
                "ttft_ms": None, "frame_ms": 0.0, "backend": None, "action": None}
    frame_ms = round((time.perf_counter() - t0) * 1000, 1)
    hist = "; ".join(history[-8:]) if history else "none"
    prompt = (f"Goal: {task['goal']}\n\nPrevious actions: {hist}\n\nStep {step}. "
              "What is the single next action? Reply with ONE JSON object only.")
    if provider == "basalt":
        r = vc.call_vision(img, VISION_SYS, prompt, backend="basalt", ports=vision_ports,
                           max_tokens=140, timeout=timeout, max_width=960)
    elif provider == "splash":
        r = vc.call_vision(img, VISION_SYS, prompt, backend="splash", max_tokens=140,
                           timeout=max(float(timeout), 90.0), max_width=960)
    else:
        return {"ok": False, "error": f"unknown_vision_provider:{provider}", "raw": "", "ms": 0.0,
                "ttft_ms": None, "frame_ms": frame_ms, "backend": None, "action": None}
    ms = float(r.get("ms") or 0.0)
    ttft = float(r.get("ttft_ms") or 0.0)
    raw = str(r.get("content") or r.get("error") or "")
    if not r.get("ok"):
        return {"ok": False, "error": str(r.get("error") or "vision_call_failed"), "raw": raw, "ms": ms,
                "ttft_ms": ttft, "frame_ms": frame_ms, "backend": r.get("backend"), "action": None}
    d = vc.parse_json_obj(raw)
    act = None
    if isinstance(d, dict):
        a = str(d.get("action") or "").lower().strip()
        if not a and ("x" in d or "point" in d):
            a = "click"
        if a == "click":
            x, y = d.get("x"), d.get("y")
            if (x is None or y is None) and isinstance(d.get("point"), (list, tuple)) and len(d["point"]) >= 2:
                x, y = d["point"][0], d["point"][1]
            if x is not None and y is not None:
                try:
                    act = {"action": "click", "x": float(x), "y": float(y), "reason": str(d.get("reason") or "")[:120]}
                except Exception:
                    act = None
        elif a in ("type", "key", "app", "scroll", "done"):
            act = dict(d)
            act["action"] = a
            if a == "app":
                act["name"] = str(d.get("name") or d.get("app") or d.get("target") or "")
            if a == "key":
                act["key"] = str(d.get("key") or d.get("value") or "")
            if a == "type":
                act["text"] = str(d.get("text") or d.get("value") or "")
    if act is None:
        return {"ok": False, "error": "parse_failed", "raw": raw, "ms": ms, "ttft_ms": ttft,
                "frame_ms": frame_ms, "backend": r.get("backend"), "action": None}
    return {"ok": True, "action": act, "raw": raw, "ms": ms, "ttft_ms": ttft, "frame_ms": frame_ms,
            "backend": r.get("backend"), "error": None}


def run_unified_loop(task: dict, backend: str, cfg, run_dir: Path, logger: RawLog, max_steps: int,
                     timeout_s: float, args, ctx: dict, mode: str = "text", vision_provider: str = "basalt",
                     local_backend: str = "local_2b") -> dict:
    A = load_agents()
    fast, va = A["fast"], A["va"]
    exe = Executor(cfg)
    sw, sh = fast.screen_wh()
    goal = task["goal"]
    port = int(ctx["text_port"])
    if mode in ("text", "hybrid"):
        b_for_text = local_backend if mode == "hybrid" else backend
        tcfg = configure_fast_backend(b_for_text, ctx, args)
        ctx["unified_model_cfg"] = tcfg
        port = int(tcfg.get("port", ctx["text_port"]))
        chat = [{"role": "system", "content": build_unified_system(goal, local=(BACKENDS[b_for_text]["provider"] == "local_mlx"))}]
    else:
        chat = []
    history: list[str] = []
    steps: list[dict] = []
    recovery: list[str] = []
    model_calls: list[dict] = []
    parse_fails = 0
    dup_blocks = 0
    last_guard = None
    ui_sig_prev = None
    last_error = None
    timed_out = False
    success = False
    verified_at = None
    hybrid_force_vision = False
    t_all = time.time()
    orig_ensure = patch_local_ensure(fast)
    logger.write("agent_start", runner=f"unified_{mode}", backend=backend, mode=mode,
                 vision_provider=(vision_provider if mode in ("vision", "hybrid") else None),
                 local_backend=(local_backend if mode == "hybrid" else None),
                 goal=goal, max_steps=max_steps, timeout_s=timeout_s)

    for k in range(max_steps):
        if time.time() - t_all > timeout_s:
            timed_out = True
            break
        step_t0 = time.perf_counter()
        front, raw_front = front_canonical()
        obs_obj = build_observation(front, raw_front, cfg, sw, sh)
        obs_obj["front"] = front
        ui_sig = (front, tuple((e.id, e.role, e.text, getattr(e, "selected", False),
                                getattr(e, "checked", False), getattr(e, "value", "")) for e in obs_obj["els"]),
                  tuple(obs_obj["texts"][:10]))
        obs = obs_obj["obs"]
        raw = ""
        vlm_ms = None
        ttft_ms = None
        vlm_provider = None
        vlm_port = None
        act = None
        step_error = None
        mode_used = mode
        vision_fallback = False
        vision_frame_ms = None
        if mode in ("text", "hybrid") and not hybrid_force_vision:
            msgs = chat + [{"role": "user", "content": obs}]
            try:
                raw, vlm_ms, usage, vlm_port, ttft_ms = fast.ask_text(msgs, port)
                vlm_provider = (usage or {}).get("_provider") if isinstance(usage, dict) else None
                clean_usage = {kk: vv for kk, vv in (usage or {}).items() if not str(kk).startswith("_")} if isinstance(usage, dict) else {}
                mc = {"event": "model_call", "provider": vlm_provider, "port": vlm_port, "vlm_ms": vlm_ms,
                      "ttft_ms": ttft_ms, "raw": raw, "step": k + 1, "mode": "text", "usage": clean_usage}
                logger.write("model_call", **{kk: vv for kk, vv in mc.items() if kk != "event"})
                model_calls.append(mc)
                act = va.parse_action(raw)
                if act is None:
                    parse_fails += 1
                    step_error = "parse_failed"
                    recovery.append("parse_error")
                else:
                    chat.append({"role": "user", "content": obs})
                    chat.append({"role": "assistant", "content": raw})
            except Exception as e:  # noqa: BLE001
                step_error = f"model_error: {type(e).__name__}: {e}"
                last_error = step_error
                parse_fails += 1
        was_forced_vision = hybrid_force_vision
        hybrid_force_vision = False
        if act is None and (mode == "vision" or (mode == "hybrid" and (step_error or was_forced_vision))):
            mode_used = "vision"
            vision_fallback = (mode == "hybrid")
            if vision_fallback:
                recovery.append("vision_fallback")
            vr = vision_decide(task, history, vision_provider, ctx["vision_ports"], args.vision_timeout, k + 1)
            vlm_ms = vr.get("ms")
            ttft_ms = vr.get("ttft_ms")
            vlm_provider = vr.get("backend")
            raw = vr.get("raw") or ""
            vision_frame_ms = vr.get("frame_ms")
            mc = {"event": "model_call", "provider": vr.get("backend"), "vlm_ms": vlm_ms,
                  "ttft_ms": ttft_ms, "raw": raw, "step": k + 1, "mode": "vision", "error": vr.get("error")}
            logger.write("model_call", **{kk: vv for kk, vv in mc.items() if kk != "event"})
            model_calls.append(mc)
            act = vr.get("action") if vr.get("ok") else None
            if act is None:
                parse_fails += 1
                step_error = vr.get("error") or step_error or "parse_failed"
                if step_error == "parse_failed":
                    recovery.append("parse_error")
        if act is None:
            step = {"step": k + 1, "action": None, "error": step_error or "no_action",
                    "raw": raw[:2000], "raw_full": raw, "vlm_ms": vlm_ms, "ttft_ms": ttft_ms,
                    "vlm_provider": vlm_provider, "percep_ms": (vision_frame_ms if vision_frame_ms is not None else obs_obj.get("percep_ms")),
                    "percep_src": ("frame" if vision_frame_ms is not None else obs_obj.get("percep_src")),
                    "front": front, "mode": mode_used, "vision_fallback": vision_fallback,
                    "step_ms": round((time.perf_counter() - step_t0) * 1000, 1), "verify": False}
            steps.append(step)
            logger.write("step", **{kk: vv for kk, vv in step.items() if kk != "event"})
            last_error = step_error
            last_guard = None
            if parse_fails >= (4 if mode == "hybrid" else 3):
                break
            time.sleep(0.05)
            continue
        parse_fails = 0
        action = str(act.get("action") or "").lower()
        if action == "done":
            vres = run_verifier(task, ctx)
            step = {"step": k + 1, "action": act, "raw": raw[:2000], "raw_full": raw, "vlm_ms": vlm_ms,
                    "ttft_ms": ttft_ms, "vlm_provider": vlm_provider,
                    "percep_ms": (vision_frame_ms if vision_frame_ms is not None else obs_obj.get("percep_ms")),
                    "percep_src": ("frame" if vision_frame_ms is not None else obs_obj.get("percep_src")),
                    "front": front, "mode": mode_used, "vision_fallback": vision_fallback,
                    "verify_after_done": bool(vres.get("ok")), "verify": bool(vres.get("ok")),
                    "step_ms": round((time.perf_counter() - step_t0) * 1000, 1), "verify_ms": vres.get("ms")}
            steps.append(step)
            logger.write("step", **{kk: vv for kk, vv in step.items() if kk != "event"})
            logger.write("verify", source="done", ok=bool(vres.get("ok")), details=compact_verifier(vres), ms=vres.get("ms"))
            if vres.get("ok"):
                success = True
                verified_at = "done"
                break
            recovery.append("done_unverified")
            if mode in ("text", "hybrid"):
                chat.append({"role": "user", "content": obs})
                chat.append({"role": "assistant", "content": raw})
                chat.append({"role": "user", "content": "Your previous done was not verified. The goal is NOT visibly achieved yet; take the next needed action."})
            time.sleep(0.05)
            continue
        akey = action_key(act, obs_obj)
        if akey == last_guard and ui_sig == ui_sig_prev and mode != "vision":
            dup_blocks += 1
            recovery.append("duplicate_blocked")
            step = {"step": k + 1, "action": act, "raw": raw[:2000], "raw_full": raw, "vlm_ms": vlm_ms,
                    "ttft_ms": ttft_ms, "vlm_provider": vlm_provider, "blocked": "duplicate_action_no_state_change",
                    "front": front, "mode": mode_used, "vision_fallback": vision_fallback,
                    "step_ms": round((time.perf_counter() - step_t0) * 1000, 1), "verify": False}
            steps.append(step)
            logger.write("step", **{kk: vv for kk, vv in step.items() if kk != "event"})
            if mode in ("text", "hybrid"):
                chat.append({"role": "user", "content": obs})
                chat.append({"role": "assistant", "content": raw})
                chat.append({"role": "user", "content": "Guard blocked that action: you already did it and the screen state did not change. Do not repeat it; choose the next needed control."})
                if mode == "hybrid":
                    hybrid_force_vision = True
            if dup_blocks >= 4:
                last_error = "duplicate_loop"
                break
            time.sleep(0.03)
            continue
        er = exec_unified_action(act, obs_obj, ctx, exe)
        history.append(short_action(act))
        settle = {"app": 0.45, "click": 0.18, "type": 0.12, "key": 0.12, "scroll": 0.25}.get(action, 0.15)
        time.sleep(settle)
        t_before_verify = time.perf_counter()
        vres = verify_poll(task, ctx, timeout=(0.9 if action in ("click", "app") else 0.6), interval=0.15)
        vms = vres.get("ms")
        step_ms = round((t_before_verify - step_t0) * 1000, 1)
        step = {"step": k + 1, "action": act, "raw": raw[:2000], "raw_full": raw, "vlm_ms": vlm_ms,
                "ttft_ms": ttft_ms, "vlm_provider": vlm_provider,
                "percep_ms": (vision_frame_ms if vision_frame_ms is not None else obs_obj.get("percep_ms")),
                "percep_src": ("frame" if vision_frame_ms is not None else obs_obj.get("percep_src")),
                "front": front, "mode": mode_used, "vision_fallback": vision_fallback,
                "executed": er.get("executed"), "exec_detail": er.get("detail"), "exec_ms": er.get("exec_ms"),
                "exec_error": er.get("error"), "target_text": er.get("extra", {}).get("target_text"),
                "point": er.get("point"), "step_ms": step_ms, "verify_ms": vms, "verify": bool(vres.get("ok"))}
        if er.get("extra", {}).get("axd_used") is not None:
            step["axd_used"] = er["extra"]["axd_used"]
        if er.get("extra", {}).get("axd_setvalue_err"):
            step["axd_setvalue_err"] = er["extra"]["axd_setvalue_err"]
        if er.get("error"):
            step["error"] = er["error"]
            last_error = er["error"]
            if "invalid_id" in str(er["error"]):
                recovery.append("invalid_id")
            elif "stale" in str(er["error"]):
                recovery.append("stale_element")
            else:
                recovery.append("action_error")
            if mode == "hybrid":
                hybrid_force_vision = True
        steps.append(step)
        logger.write("step", **{kk: vv for kk, vv in step.items() if kk != "event"})
        logger.write("verify", source="step", ok=bool(vres.get("ok")), details=compact_verifier(vres), ms=vms)
        if mode in ("text", "hybrid"):
            chat.append({"role": "user", "content": obs})
            chat.append({"role": "assistant", "content": raw})
            if er.get("error"):
                chat.append({"role": "user", "content": f"Action error: {er.get('error')}. Choose a valid element id from the latest Screen."})
        last_guard = akey
        ui_sig_prev = ui_sig
        if vres.get("ok"):
            success = True
            verified_at = "step"
            break
    if not success:
        vres = run_verifier(task, ctx)
        if vres.get("ok"):
            success = True
            verified_at = "final"
            logger.write("verify", source="final", ok=True, details=compact_verifier(vres), ms=vres.get("ms"))
    wall_s = round(time.time() - t_all, 2)
    fast.ensure_local_server = orig_ensure
    logger.write("runner_end", agent_success=bool(success), verified_at=verified_at, steps=len(steps),
                 wall_s=wall_s, timed_out=timed_out, error=last_error)
    return {"agent_success": bool(success), "steps": steps, "error": last_error, "recovery_events": recovery,
            "extra": {"verified_at": verified_at, "history": history}, "runner_name": f"unified_{mode}",
            "wall_s": wall_s, "timed_out": timed_out, "parse_fails": parse_fails, "dup_blocks": dup_blocks,
            "raw_model_calls": model_calls}


def run_holo_loop(task: dict, cfg, run_dir: Path, logger: RawLog, max_steps: int, timeout_s: float, args, ctx: dict) -> dict:
    A = load_agents()
    va = A["va"]
    fast = A["fast"]
    orig_ensure = patch_local_ensure(fast)
    targets = task.get("holo_targets") or []
    waits = task.get("holo_post_click_wait_s") or [1.0] * len(targets)
    exe = Executor(cfg)
    sw, sh = fast_wh = load_agents()["fast"].screen_wh()
    logger.write("agent_start", runner="holo_grounding", backend="vision_holo", targets=targets,
                 goal=task["goal"], note="grounding-only controller; target sequence provided by task metadata")
    t_all = time.time()
    steps: list[dict] = []
    recovery: list[str] = []
    model_calls: list[dict] = []
    success = False
    timed_out = False
    last_error = None
    verified_at = None
    if not targets:
        return {"agent_success": False, "steps": [], "error": "no holo targets", "recovery_events": [],
                "extra": {}, "runner_name": "holo_grounding", "wall_s": 0.0, "timed_out": False}
    if not vc.ensure_holo_server():
        return {"agent_success": False, "steps": [], "error": "holo_server_unavailable", "recovery_events": [],
                "extra": {}, "runner_name": "holo_grounding", "wall_s": 0.0, "timed_out": False}
    for i, target in enumerate(targets):
        if time.time() - t_all > timeout_s:
            timed_out = True
            break
        attempts = 4 if i == len(targets) - 1 else 2
        target_done = False
        for att in range(1, attempts + 1):
            if time.time() - t_all > timeout_s:
                timed_out = True
                break
            t_step = time.perf_counter()
            try:
                img = va.get_frame()
            except Exception as e:  # noqa: BLE001
                step = {"step": len(steps) + 1, "target": target, "attempt": att, "error": f"frame: {e}", "verify": False}
                steps.append(step)
                logger.write("step", **step)
                recovery.append("frame_error")
                continue
            gr = vc.ground_target(img, target, "holo", max_width=960, timeout=25.0)
            ms = gr.get("ms")
            raw = str(gr.get("content") or gr.get("error") or "")
            mc = {"event": "model_call", "provider": gr.get("backend"), "vlm_ms": ms, "ttft_ms": ms,
                  "raw": raw, "target": target, "attempt": att, "step": len(steps) + 1, "mode": "vision_holo", "ok": gr.get("ok")}
            logger.write("model_call", **{kk: vv for kk, vv in mc.items() if kk != "event"})
            model_calls.append(mc)
            step = {"step": len(steps) + 1, "target": target, "attempt": att, "vlm_ms": ms, "ttft_ms": ms,
                    "vlm_provider": gr.get("backend"), "raw": raw}
            if not gr.get("ok") or gr.get("x") is None or gr.get("y") is None:
                step["error"] = str(gr.get("error") or "ground_failed")
                step["verify"] = False
                step["step_ms"] = round((time.perf_counter() - t_step) * 1000, 1)
                steps.append(step)
                logger.write("step", **step)
                recovery.append("ground_failed")
                time.sleep(0.7)
                continue
            px = max(2.0, min(sw - 2.0, float(gr["x"]) / 1000.0 * sw))
            py = max(2.0, min(sh - 2.0, float(gr["y"]) / 1000.0 * sh))
            f_can, f_raw = front_canonical()
            h_obs = build_observation(f_can, f_raw, cfg, sw, sh)
            rr = reliable_click_point(px, py, h_obs, exe, sh)
            step["point"] = [round(px, 1), round(py, 1)]
            step["exec_detail"] = rr.get("detail")
            step["executed"] = bool(rr.get("executed"))
            if rr.get("extra", {}).get("osascript_click_fallback"):
                recovery.append("osascript_click_fallback")
            time.sleep(0.25)
            if i < len(targets) - 1:
                time.sleep(float(waits[i]) if i < len(waits) else 1.0)
                step["verify"] = None
                step["step_ms"] = round((time.perf_counter() - t_step) * 1000, 1)
                steps.append(step)
                logger.write("step", **step)
                target_done = True
                break
            vres = verify_poll(task, ctx, timeout=max(1.0, float(waits[i]) if i < len(waits) else 1.0), interval=0.2)
            step["verify"] = bool(vres.get("ok"))
            step["verify_ms"] = vres.get("ms")
            step["step_ms"] = round((time.perf_counter() - t_step) * 1000, 1)
            steps.append(step)
            logger.write("step", **step)
            logger.write("verify", source="step", ok=bool(vres.get("ok")), details=compact_verifier(vres), ms=vres.get("ms"))
            if vres.get("ok"):
                success = True
                verified_at = "step"
                target_done = True
                break
            if att < attempts:
                time.sleep(0.9)
                continue
        if success:
            break
        if not target_done:
            last_error = f"target_not_grounded_or_verified:{target}"
            break
    if not success:
        vres = run_verifier(task, ctx)
        if vres.get("ok"):
            success = True
            verified_at = "final"
            logger.write("verify", source="final", ok=True, details=compact_verifier(vres), ms=vres.get("ms"))
        if not last_error:
            last_error = "not_verified"
    wall_s = round(time.time() - t_all, 2)
    fast.ensure_local_server = orig_ensure
    logger.write("runner_end", agent_success=bool(success), verified_at=verified_at, steps=len(steps),
                 wall_s=wall_s, timed_out=timed_out, error=last_error)
    return {"agent_success": bool(success), "steps": steps, "error": last_error, "recovery_events": recovery,
            "extra": {"verified_at": verified_at, "targets": targets}, "runner_name": "holo_grounding",
            "wall_s": wall_s, "timed_out": timed_out, "parse_fails": 0, "dup_blocks": 0, "raw_model_calls": model_calls}


# --------------------------------------------------------------------------- runner dispatch
def choose_runner(task: dict, backend: str) -> tuple[str, str | None]:
    spec = BACKENDS[backend]
    kind = spec["kind"]
    if kind == "holo":
        if task.get("holo_targets"):
            return "holo", None
        return "not_applicable", "holo_grounder_requires_click_only_task_with_task_target_sequence"
    if kind == "vision":
        return "unified_vision", None
    tr = task["runner"]
    if tr == "safari":
        if kind == "text":
            return "fast_safari", None
        if kind == "hybrid_plan":
            return "plan_once", None
        return "unified_hybrid", None
    if tr in ("native_calc", "native_textedit", "native_notes"):
        if kind == "text":
            return "native_app", None
        return "unified_hybrid", None
    if tr in ("cross_calc_form", "cross_safari_textedit"):
        if kind == "text":
            return "unified_text", None
        return "unified_hybrid", None
    return "not_applicable", f"runner {tr} unsupported"


# --------------------------------------------------------------------------- latency extraction
def extract_latency(steps: list) -> dict:
    step_ms, vlm_ms, ttft_ms, ocr_ms, percep_ms, planner_ms = [], [], [], [], [], []
    for s in steps or []:
        if not isinstance(s, dict):
            continue
        if isinstance(s.get("step_ms"), (int, float)):
            step_ms.append(float(s["step_ms"]))
        if isinstance(s.get("vlm_ms"), (int, float)):
            vlm_ms.append(float(s["vlm_ms"]))
        if isinstance(s.get("ttft_ms"), (int, float)):
            ttft_ms.append(float(s["ttft_ms"]))
        if isinstance(s.get("planner_ms"), (int, float)):
            planner_ms.append(float(s["planner_ms"]))
        src = s.get("percep_src")
        if isinstance(s.get("percep_ms"), (int, float)):
            percep_ms.append(float(s["percep_ms"]))
        elif isinstance(s.get("ocr_ms"), (int, float)):
            percep_ms.append(float(s["ocr_ms"]))
        if isinstance(s.get("ocr_ms"), (int, float)) and src == "ocr":
            ocr_ms.append(float(s["ocr_ms"]))
        fl = s.get("fusion") if isinstance(s.get("fusion"), dict) else {}
        lm = fl.get("latency_ms") if isinstance(fl.get("latency_ms"), dict) else {}
        route = str(fl.get("route") or src or "")
        if "ocr" in route:
            o = lm.get("ocr_full") if isinstance(lm.get("ocr_full"), (int, float)) else lm.get("ocr_fast")
            if isinstance(o, (int, float)):
                ocr_ms.append(float(o))
    return {
        "step_ms_list": [round(x, 1) for x in step_ms],
        "vlm_ms_list": [round(x, 1) for x in vlm_ms],
        "ttft_ms_list": [round(x, 1) for x in ttft_ms],
        "ocr_ms_list": [round(x, 1) for x in ocr_ms],
        "percep_ms_list": [round(x, 1) for x in percep_ms],
        "planner_ms_list": [round(x, 1) for x in planner_ms],
        "first_step_ms": round(step_ms[0], 1) if step_ms else None,
        "steady_step_ms_list": [round(x, 1) for x in step_ms[1:]],
    }


# --------------------------------------------------------------------------- failure / recovery classification
def classify_failure(pred: dict, res: dict | None, base_res: dict, setup_error: str | None) -> tuple[str | None, str | None]:
    if not pred.get("applicable", True):
        return "not_applicable", pred.get("skip_reason")
    if pred.get("environment_preempted"):
        return "environment_preempted", str(pred.get("preempt_reason") or "")[:240]
    if pred.get("agent_left_expected_host"):
        return "wrong_navigation", str(pred.get("agent_left_expected_host"))[:240]
    if setup_error:
        return "setup_error", setup_error
    if pred.get("verifier_exception"):
        return "verifier_error", str((pred.get("verifier") or {}).get("error") or "verifier exception")[:240]
    if pred.get("success"):
        return None, None
    if pred.get("timed_out"):
        return "timeout", f"exceeded timeout_s={pred.get('timeout_s')}"
    if pred.get("agent_reported_success") and not pred.get("success"):
        return "false_positive_agent_verify", "agent internal verifier said success but ground-truth verifier failed"
    err = str(pred.get("error") or "")
    if "model_error" in err or "all vlm endpoints failed" in err or "deepseek api failed" in err or "vision_call_failed" in err or "holo_server_unavailable" in err or "local server" in err:
        return "model_error", err[:240] or None
    if int(pred.get("dup_blocks") or 0) >= 2:
        return "duplicate_action_loop", f"duplicate guard blocked {pred.get('dup_blocks')} actions"
    if int(pred.get("parse_fails") or 0) >= 2:
        return "parse_error", f"{pred.get('parse_fails')} parse failures"
    if pred.get("steps", 0) >= pred.get("max_steps", 0):
        return "max_steps_exhausted", f"reached max_steps={pred.get('max_steps')}"
    if err:
        return "action_error", err[:240]
    return "incomplete_no_progress", "agent stopped before ground-truth goal was satisfied"


# --------------------------------------------------------------------------- suite aggregation
def summarize_subset(preds: list[dict]) -> dict:
    valid = [p for p in preds if not p.get("environment_preempted")]
    preempted_n = len(preds) - len(valid)
    app = [p for p in valid if p.get("applicable", True)]
    n = len(app)
    succ = [p for p in app if p.get("success")]
    fails = collections.Counter(p.get("failure_type") or "unknown" for p in app if not p.get("success"))
    rec_runs = [p for p in app if p.get("recovery_occurred")]
    rec_ok = [p for p in rec_runs if p.get("success")]
    rec_events = collections.Counter()
    for p in app:
        for e in p.get("recovery_event_list") or []:
            rec_events[e] += 1
    pooled_steps = [x for p in app for x in (p.get("step_ms_list") or [])]
    pooled_vlm = [x for p in app for x in (p.get("vlm_ms_list") or [])]
    pooled_ttft = [x for p in app for x in (p.get("ttft_ms_list") or [])]
    pooled_ocr = [x for p in app for x in (p.get("ocr_ms_list") or [])]
    pooled_percep = [x for p in app for x in (p.get("percep_ms_list") or [])]
    pooled_planner = [x for p in app for x in (p.get("planner_ms_list") or [])]
    steady = [x for p in app for x in (p.get("steady_step_ms_list") or [])]
    firsts = [p.get("first_step_ms") for p in app if isinstance(p.get("first_step_ms"), (int, float))]
    wall = [p.get("wall_s") for p in app if isinstance(p.get("wall_s"), (int, float))]
    return {
        "runs": len(preds), "applicable": n, "not_applicable": len(valid) - n,
        "environment_preempted_excluded": preempted_n,
        "successes": len(succ),
        "success_rate": round(len(succ) / n, 4) if n else None,
        "failure_taxonomy": dict(fails),
        "recovery": {
            "runs_with_recovery_events": len(rec_runs),
            "recovered": len(rec_ok),
            "recovery_rate": round(len(rec_ok) / len(rec_runs), 4) if rec_runs else None,
            "event_counts": dict(rec_events),
            "event_total": int(sum(rec_events.values())),
        },
        "latency": {
            "wall_s": latency_stats(wall),
            "step_ms": latency_stats(pooled_steps),
            "vlm_ms": latency_stats(pooled_vlm),
            "ttft_ms": latency_stats(pooled_ttft),
            "ocr_ms": latency_stats(pooled_ocr),
            "percep_ms": latency_stats(pooled_percep),
            "planner_ms": latency_stats(pooled_planner),
            "first_step_ms": latency_stats(firsts),
            "steady_step_ms": latency_stats(steady),
        },
    }


def aggregate_predictions(preds: list[dict], manifest: dict) -> dict:
    by_backend = {}
    for b in manifest["plan"]["backends"]:
        sub = [p for p in preds if p["backend"] == b]
        if sub:
            by_backend[b] = summarize_subset(sub)
    by_backend_cold_warm = {}
    for b in by_backend:
        for cw in ("cold", "warm"):
            sub = [p for p in preds if p["backend"] == b and p.get("cold_warm") == cw]
            if sub:
                by_backend_cold_warm[f"{b}::{cw}"] = summarize_subset(sub)
    by_backend_category = {}
    for b in by_backend:
        cats = sorted({p["category"] for p in preds if p["backend"] == b})
        for c in cats:
            sub = [p for p in preds if p["backend"] == b and p["category"] == c]
            by_backend_category[f"{b}::{c}"] = summarize_subset(sub)
    by_backend_task = {}
    for b in by_backend:
        by_backend_task[b] = {}
        for p in preds:
            if p["backend"] != b:
                continue
            by_backend_task[b].setdefault(p["task_id"], []).append(p)
        for t in list(by_backend_task[b].keys()):
            by_backend_task[b][t] = summarize_subset(by_backend_task[b][t])
    by_task = {}
    for p in preds:
        by_task.setdefault(p["task_id"], []).append(p)
    by_task = {t: summarize_subset(v) for t, v in by_task.items()}
    return {
        "overall": summarize_subset(preds),
        "by_backend": by_backend,
        "by_backend_cold_warm": by_backend_cold_warm,
        "by_backend_category": by_backend_category,
        "by_backend_task": by_backend_task,
        "by_task": by_task,
    }


def write_summary_md(path: Path, metrics: dict, manifest: dict):
    lines = []
    lines.append(f"# Held-out real-Mac benchmark — run `{manifest['suite_run_id']}`\n")
    lines.append(f"- Started: {manifest.get('started_at')}")
    lines.append(f"- Host: {manifest.get('host', {}).get('macos', '')} / {manifest.get('host', {}).get('machine', '')} / Python {manifest.get('host', {}).get('python', '')}")
    lines.append(f"- Tasks: {len(manifest['plan']['tasks'])} · Backends: {', '.join(manifest['plan']['backends'])} · Repeats: {manifest['plan']['repeats']} · seed_base: {manifest['plan']['seed_base']} · cold_runs: {manifest['plan']['cold_runs']}")
    lines.append("")
    ov = metrics["overall"]
    lines.append("## Overall\n")
    lines.append(f"- Applicable runs: {ov['applicable']} (not applicable: {ov['not_applicable']})")
    lines.append(f"- Success: {ov['successes']}/{ov['applicable']} = {ov['success_rate']}")
    lines.append(f"- Recovery: {ov['recovery']['recovered']}/{ov['recovery']['runs_with_recovery_events']} runs with recovery events succeeded (rate {ov['recovery']['recovery_rate']})")
    lines.append("")
    lines.append("## Per backend\n")
    lines.append("| backend | success | recovery | wall p50/p90/p95 (s) | step p50/p90/p95 (ms) | VLM p50/p90/p95 (ms) | OCR p50/p90/p95 (ms) |")
    lines.append("|---|---|---|---|---|---|---|")
    for b, m in metrics["by_backend"].items():
        lat = m["latency"]
        def trio(st):
            return f"{st['p50']}/{st['p90']}/{st['p95']}" if st["n"] else "—"
        rec = f"{m['recovery']['recovered']}/{m['recovery']['runs_with_recovery_events']} ({m['recovery']['recovery_rate']})" if m["recovery"]["runs_with_recovery_events"] else "—"
        lines.append(f"| {b} | {m['successes']}/{m['applicable']} ({m['success_rate']}) | {rec} | {trio(lat['wall_s'])} | {trio(lat['step_ms'])} | {trio(lat['vlm_ms'])} | {trio(lat['ocr_ms'])} |")
    lines.append("")
    lines.append("## Cold vs warm\n")
    lines.append("| backend::cold_warm | success | wall p50/p90/p95 (s) | step p50/p90/p95 (ms) | VLM p50/p90/p95 (ms) |")
    lines.append("|---|---|---|---|---|")
    for k, m in metrics["by_backend_cold_warm"].items():
        lat = m["latency"]
        def trio(st):
            return f"{st['p50']}/{st['p90']}/{st['p95']}" if st["n"] else "—"
        lines.append(f"| {k} | {m['successes']}/{m['applicable']} | {trio(lat['wall_s'])} | {trio(lat['step_ms'])} | {trio(lat['vlm_ms'])} |")
    lines.append("")
    lines.append("## Backend × task success\n")
    backs = list(metrics["by_backend"].keys())
    lines.append("| task | category | " + " | ".join(backs) + " |")
    lines.append("|---|---|" + "|".join(["---"] * len(backs)) + "|")
    cats = {t["id"]: t["category"] for t in _load_raw_tasks()}
    for tid in metrics["by_task"]:
        row = []
        for b in backs:
            m = metrics["by_backend_task"].get(b, {}).get(tid)
            if not m:
                row.append("—")
            elif m["applicable"] == 0:
                row.append("N/A")
            else:
                row.append(f"{m['successes']}/{m['applicable']}")
        lines.append(f"| {tid} | {cats.get(tid, '')} | " + " | ".join(row) + " |")
    lines.append("")
    lines.append("## Failure taxonomy (per backend)\n")
    lines.append("| backend | failures |")
    lines.append("|---|---|")
    for b, m in metrics["by_backend"].items():
        ft = ", ".join(f"{k}={v}" for k, v in sorted(m["failure_taxonomy"].items())) or "—"
        lines.append(f"| {b} | {ft} |")
    lines.append("")
    lines.append("## Notes\n")
    lines.append("- `cold` = first `cold_runs` run(s) of each backend within this suite invocation; `warm` = later runs (see manifest for run order).")
    lines.append("- Latency percentiles are computed by linear interpolation over pooled step samples; wall_s over runs. See `metrics.json` for full stats and per-run lists.")
    lines.append("- Raw per-run JSONL logs: `raw/<run_id>.jsonl`; predictions: `predictions.jsonl`; task/model/seed manifest: `manifest.json`.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- task loading
def _load_raw_tasks() -> list[dict]:
    data = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    return data["tasks"]


def load_task_defs() -> tuple[dict, list[dict]]:
    data = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    tasks = data["tasks"]
    for i, t in enumerate(tasks):
        t["_task_index"] = i
    return data, tasks


def select_tasks(all_tasks: list[dict], spec: str | None, smoke: bool) -> list[dict]:
    if spec in (None, ""):
        if smoke:
            spec = SMOKE_DEFAULT_TASK
        else:
            spec = "all"
    if spec.strip().lower() == "all":
        return list(all_tasks)
    wanted = [x.strip() for x in spec.split(",") if x.strip()]
    by_id = {t["id"]: t for t in all_tasks}
    out = []
    for w in wanted:
        if w not in by_id:
            raise SystemExit(f"unknown task id {w!r}; available: {', '.join(by_id)}")
        out.append(by_id[w])
    return out


def select_backends(spec: str | None, smoke: bool) -> list[str]:
    if spec in (None, ""):
        spec = SMOKE_DEFAULT_BACKEND if smoke else "all"
    if spec.strip().lower() == "all":
        return list(BACKEND_ORDER)
    out = []
    for tok in [x.strip() for x in spec.split(",") if x.strip()]:
        key = BACKEND_ALIASES.get(tok.lower())
        if not key:
            raise SystemExit(f"unknown backend {tok!r}; available: {', '.join(BACKEND_ORDER)}")
        if key not in out:
            out.append(key)
    return out


# --------------------------------------------------------------------------- single run
def wait_holo_health() -> bool:
    return bool(LocalServerManager.health(18100, timeout=1.0) and (LocalServerManager.health(18100, timeout=1.0) or {}).get("model_ready"))


def run_single(task_raw: dict, backend: str, repeat: int, seed: int, run_index: int, args, suite_dir: Path,
               suite_id: str, backend_run_index: int, cold_warm: str, manifest: dict, attempt: int = 0,
               lsm: LocalServerManager | None = None) -> dict:
    task_id = task_raw["id"]
    run_id = f"{backend}__{task_id}__r{repeat}_s{seed}" + (f"__retry{attempt}" if attempt else "")
    run_dir = suite_dir / "runs_data" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_path = suite_dir / "raw" / f"{run_id}.jsonl"
    logger = RawLog(raw_path, run_id)
    t_run0 = time.time()
    task = resolve_task(task_raw, seed, run_dir)
    ctx = {
        "run_dir": run_dir, "suite_dir": suite_dir, "run_id": run_id, "cfg": None, "lsm": lsm,
        "text_port": int(args.port), "vision_ports": [int(x) for x in args.vision_ports.split(",") if x.strip()],
        "timeout_s": float(task.get("timeout_s", 90)), "memo_names": MEMO_DEFAULT_NAMES,
    }
    cfg = load_config()
    cfg.out_dir = run_dir
    ctx["cfg"] = cfg
    max_steps = int(args.max_steps) if args.max_steps else int(task.get("max_steps", 12))
    spec = BACKENDS[backend]
    runner, skip_reason = choose_runner(task, backend)
    log = logger.write
    log("run_start", suite_run_id=suite_id, task_id=task_id, task_category=task["category"],
        task_runner=task["runner"], backend=backend, backend_label=spec["label"], provider=spec["provider"],
        model=spec["model"], model_hash=manifest["backends"].get(backend, {}).get("model_hash"),
        repeat=repeat, seed=seed, variant_index=task["_variant_index"], variant=task["_variant"],
        cold_warm=cold_warm, backend_run_index=backend_run_index, runner=runner,
        goal=task["goal"], url=task.get("url"), verifier=task["verifier"], timeout_s=ctx["timeout_s"],
        max_steps=max_steps, applicable=(runner != "not_applicable"))
    pred = {
        "run_id": run_id, "suite_run_id": suite_id, "ts": now_iso(), "task_id": task_id,
        "task_title": task_raw.get("title"), "category": task_raw.get("category"),
        "task_runner": task_raw.get("runner"), "backend": backend, "backend_label": spec["label"],
        "provider": spec["provider"], "model": spec["model"],
        "model_hash": manifest["backends"].get(backend, {}).get("model_hash"),
        "repeat": repeat, "seed": seed, "variant_index": task["_variant_index"], "variant": task["_variant"],
        "cold_warm": cold_warm, "backend_run_index": backend_run_index, "runner": runner,
        "applicable": runner != "not_applicable", "skip_reason": skip_reason,
        "timeout_s": ctx["timeout_s"], "max_steps": max_steps,
        "raw_log": str(raw_path), "run_dir": str(run_dir),
        "success": False,
    }
    try:
        if runner == "not_applicable":
            log("not_applicable", reason=skip_reason)
            log("run_end", success=False, applicable=False, failure_type="not_applicable", wall_s=0.0)
            pred.update({"success": False, "failure_type": "not_applicable", "failure_detail": skip_reason,
                         "wall_s": 0.0, "steps": 0, "agent_reported_success": False, "recovery_occurred": False,
                         "recovered": False, "recovery_event_list": [], "step_ms_list": [], "vlm_ms_list": [],
                         "ttft_ms_list": [], "ocr_ms_list": [], "percep_ms_list": [], "planner_ms_list": [],
                         "steady_step_ms_list": [], "first_step_ms": None, "latency": {},
                         "error": skip_reason, "baseline_ok": None, "verified_at": None,
                         "verifier": {}, "agent_reported_success": False, "timed_out": False,
                         "parse_fails": 0, "dup_blocks": 0, "model_call_count": 0, "notes": "not applicable",
                         "environment_preempted": False, "preempt_reason": "", "final_safari_url": ""})
            return pred

        # Configure model backend before reset (starts local server if needed; lets reset baseline be clean)
        model_cfg = {}
        if spec["kind"] in ("text", "hybrid_plan", "hybrid_unified"):
            if runner in ("fast_safari", "native_app", "unified_text") or runner == "unified_hybrid":
                if runner == "unified_hybrid":
                    # hybrid always uses local_2b text (+ vision fallback)
                    local_backend = "local_2b"
                    tb = local_backend
                    if spec["kind"] == "hybrid_unified":
                        ctx["text_port"] = int(args.port)
                        model_cfg = configure_fast_backend("local_2b", ctx, args)
                    else:
                        model_cfg = configure_fast_backend("local_2b", ctx, args)
                    ctx["model_cfg"] = {"port": model_cfg.get("port"), **model_cfg}
                else:
                    model_cfg = configure_fast_backend(backend, ctx, args)
                    ctx["model_cfg"] = {"port": model_cfg.get("port", args.port), **model_cfg}
            elif runner == "plan_once":
                model_cfg = {"provider": "basalt+local", "port": args.port}
                ctx["model_cfg"] = {"port": args.port}
        else:
            ctx["model_cfg"] = {"port": args.port}
        log("model_config", model_cfg=model_cfg)

        # Reset
        t_r = time.perf_counter()
        reset_res = reset_task(task, cfg, ctx)
        reset_ms = round((time.perf_counter() - t_r) * 1000, 1)
        log("reset", ok=bool(reset_res.get("ok")), elapsed_ms=reset_ms, result=reset_res)
        setup_error = None
        if not reset_res.get("ok"):
            reset_res = reset_task(task, cfg, ctx)
            log("reset_retry", ok=bool(reset_res.get("ok")), result=reset_res)
        if not reset_res.get("ok"):
            setup_error = f"reset failed: {reset_res.get('error') or reset_res.get('kind')}"

        base_res = {"ok": None, "details": {}}
        if not setup_error and args.verify_baseline:
            base_res = run_verifier(task, ctx)
            log("baseline_verify", ok=bool(base_res.get("ok")), details=compact_verifier(base_res))
            if base_res.get("ok"):
                # one retry of reset to clear stale state
                reset_res = reset_task(task, cfg, ctx)
                log("reset_retry", ok=bool(reset_res.get("ok")), result=reset_res)
                base_res = run_verifier(task, ctx)
                log("baseline_verify_retry", ok=bool(base_res.get("ok")), details=compact_verifier(base_res))
                if base_res.get("ok"):
                    setup_error = "baseline verifier already true after reset (contaminated state)"
        pred["baseline_ok"] = base_res.get("ok")

        res = None
        final_v = {"ok": False, "details": {}}
        timed_out = False
        if not setup_error:
            t_a = time.time()
            try:
                if runner == "fast_safari":
                    res = run_fast_safari(task, backend, cfg, run_dir, logger, max_steps, args, ctx)
                elif runner == "native_app":
                    res = run_native_app(task, backend, cfg, run_dir, logger, max_steps, args, ctx)
                elif runner == "plan_once":
                    res = run_plan_once(task, backend, cfg, run_dir, logger, max_steps, args, ctx)
                elif runner == "unified_text":
                    res = run_unified_loop(task, backend, cfg, run_dir, logger, max_steps, ctx["timeout_s"], args, ctx,
                                           mode="text", vision_provider="basalt")
                elif runner == "unified_hybrid":
                    res = run_unified_loop(task, backend, cfg, run_dir, logger, max_steps, ctx["timeout_s"], args, ctx,
                                           mode="hybrid", vision_provider="basalt", local_backend="local_2b")
                elif runner == "unified_vision":
                    res = run_unified_loop(task, backend, cfg, run_dir, logger, max_steps, ctx["timeout_s"], args, ctx,
                                           mode="vision", vision_provider=spec["provider"])
                elif runner == "holo":
                    res = run_holo_loop(task, cfg, run_dir, logger, max_steps, ctx["timeout_s"], args, ctx)
                else:
                    raise RuntimeError(f"no adapter for runner {runner}")
            except Exception as e:  # noqa: BLE001
                tb = traceback.format_exc()
                log("runner_exception", error=f"{type(e).__name__}: {e}", traceback=tb)
                res = {"agent_success": False, "steps": [], "error": f"{type(e).__name__}: {e}",
                       "recovery_events": ["runner_exception"], "extra": {}, "runner_name": runner,
                       "wall_s": round(time.time() - t_a, 2), "timed_out": False}
            wall_agent_s = round(time.time() - t_a, 2)
            # final ground-truth verification (after agent, before cleanup)
            final_v = run_verifier(task, ctx)
            log("final_verify", ok=bool(final_v.get("ok")), details=compact_verifier(final_v), ms=final_v.get("ms"))
            pred["verified_at"] = (res.get("extra") or {}).get("verified_at") or ("ground_truth_final" if final_v.get("ok") else None)
        else:
            wall_agent_s = 0.0
            log("setup_error", error=setup_error)
        # external-preemption detection vs agent-caused off-site navigation:
        # if the agent itself made actions and ended on a different host/page (e.g. clicked an
        # external story link on Hacker News), that is a controller failure ("wrong_navigation"),
        # not environment preemption; only runs with zero agent actions are excluded/retried.
        preempted = False
        preempt_reason = ""
        left_expected = ""
        pre_steps = (res or {}).get("steps") or []
        agent_made_actions = any(isinstance(s, dict) and bool(s.get("action")) for s in pre_steps)
        try:
            if task.get("url") and runner not in ("not_applicable", "native_app") and not (res and res.get("success") and final_v.get("ok")):
                cur_url = current_safari_url()
                base_u = task["url"].split("://", 1)[-1].split("?", 1)[0]
                if task.get("category") == "public_web":
                    host = urllib.parse.urlparse(task["url"]).netloc
                    if host and host not in (cur_url or ""):
                        if agent_made_actions:
                            left_expected = f"Agent navigated off expected host {host} to {cur_url[:160]}"
                        else:
                            preempted = True
                            preempt_reason = f"Safari left expected host {host}: {cur_url[:160]}"
                elif base_u and base_u not in (cur_url or ""):
                    if agent_made_actions:
                        left_expected = f"Agent navigated off expected page {base_u[:100]} to {cur_url[:160]}"
                    else:
                        preempted = True
                        preempt_reason = f"Safari left expected page {base_u[:100]}: {cur_url[:160]}"
        except Exception:
            pass
        if preempted:
            log("environment_preempted", reason=preempt_reason, final_safari_url=current_safari_url())
        if left_expected:
            log("agent_left_expected_host", reason=left_expected, final_safari_url=current_safari_url())
        # cleanup after verification
        t_c = time.perf_counter()
        cleanup_res = cleanup_task(task, ctx)
        log("cleanup", ok=bool(cleanup_res.get("ok")), elapsed_ms=round((time.perf_counter() - t_c) * 1000, 1), result=cleanup_res)

        steps = (res or {}).get("steps") or []
        lat = extract_latency(steps)
        recovery_list = list((res or {}).get("recovery_events") or [])
        rec_counts = dict(collections.Counter(recovery_list))
        rec_occurred = len(recovery_list) > 0
        success = bool(final_v.get("ok"))
        agent_success = bool((res or {}).get("agent_success")) if res else False
        timed_out = bool((res or {}).get("timed_out")) or (wall_agent_s > ctx["timeout_s"] + 2 and not success)
        wall_s = round(time.time() - t_run0, 2)
        pred.update({
            "success": success,
            "agent_reported_success": agent_success,
            "steps": len([s for s in steps if isinstance(s, dict) and s.get("step_ms") is not None]),
            "raw_step_count": len(steps),
            "wall_s": wall_s,
            "agent_wall_s": wall_agent_s,
            "timed_out": timed_out,
            "error": (res or {}).get("error") or setup_error,
            "parse_fails": int((res or {}).get("parse_fails") or 0),
            "dup_blocks": int((res or {}).get("dup_blocks") or 0),
            "model_call_count": int(getattr(logger, "model_calls", 0)),
            "recovery_event_list": recovery_list,
            "recovery_event_counts": rec_counts,
            "recovery_occurred": rec_occurred,
            "recovered": bool(success and rec_occurred),
            "first_step_ms": lat["first_step_ms"],
            "step_ms_list": lat["step_ms_list"],
            "steady_step_ms_list": lat["steady_step_ms_list"],
            "vlm_ms_list": lat["vlm_ms_list"],
            "ttft_ms_list": lat["ttft_ms_list"],
            "ocr_ms_list": lat["ocr_ms_list"],
            "percep_ms_list": lat["percep_ms_list"],
            "planner_ms_list": lat["planner_ms_list"],
            "latency": {
                "wall_s": latency_stats([wall_s]),
                "step_ms": latency_stats(lat["step_ms_list"]),
                "vlm_ms": latency_stats(lat["vlm_ms_list"]),
                "ttft_ms": latency_stats(lat["ttft_ms_list"]),
                "ocr_ms": latency_stats(lat["ocr_ms_list"]),
                "percep_ms": latency_stats(lat["percep_ms_list"]),
                "planner_ms": latency_stats(lat["planner_ms_list"]),
                "first_step_ms": latency_stats([lat["first_step_ms"]] if lat["first_step_ms"] is not None else []),
                "steady_step_ms": latency_stats(lat["steady_step_ms_list"]),
            },
            "verifier": compact_verifier(final_v),
            "verifier_exception": bool(final_v.get("verifier_exception")),
            "reset": {k: v for k, v in (reset_res or {}).items() if k not in ("url", "nav_url")},
            "setup_error": setup_error,
            "environment_preempted": bool(preempted),
            "preempt_reason": preempt_reason,
            "agent_left_expected_host": left_expected,
            "final_safari_url": current_safari_url() if task.get("url") else "",
            "extra": (res or {}).get("extra") or {},
            "history": ((res or {}).get("extra") or {}).get("history") or [],
            "steps_summary": [compact_step(s) for s in steps[:30]],
        })
        failure_type, failure_detail = classify_failure(pred, res, base_res, setup_error)
        pred["failure_type"] = failure_type
        pred["failure_detail"] = failure_detail
        log("run_end", success=success, agent_reported_success=agent_success, failure_type=failure_type,
            failure_detail=failure_detail, wall_s=wall_s, steps=pred["steps"], recovery_events=rec_counts,
            recovered=pred["recovered"], verified_at=pred.get("verified_at"))
        return pred
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc()
        try:
            log("harness_exception", error=f"{type(e).__name__}: {e}", traceback=tb)
            log("run_end", success=False, failure_type="harness_error", failure_detail=str(e)[:300])
        except Exception:
            pass
        pred.update({
            "success": False, "failure_type": "harness_error", "failure_detail": f"{type(e).__name__}: {e}",
            "error": f"{type(e).__name__}: {e}", "wall_s": round(time.time() - t_run0, 2),
            "recovery_occurred": False, "recovered": False, "recovery_event_list": [],
            "step_ms_list": [], "vlm_ms_list": [], "ttft_ms_list": [], "ocr_ms_list": [], "percep_ms_list": [],
            "planner_ms_list": [], "steady_step_ms_list": [], "first_step_ms": None, "latency": {},
            "steps": 0, "agent_reported_success": False, "timed_out": False, "parse_fails": 0, "dup_blocks": 0,
            "model_call_count": 0, "verifier": {}, "baseline_ok": None, "verified_at": None,
        })
        return pred
    finally:
        logger.close()


def compact_step(s: dict) -> dict:
    if not isinstance(s, dict):
        return {}
    keep = ("step", "action", "target_text", "raw", "vlm_ms", "ttft_ms", "ocr_ms", "percep_ms", "percep_src",
            "step_ms", "exec_ms", "verify_ms", "verify", "verify_after_done", "executed", "exec_detail",
            "exec_error", "error", "blocked", "axd_used", "axd_setvalue_err", "percep_src", "mode",
            "vision_fallback", "front", "point", "planner_ms", "resolved", "verify_after_click", "target",
            "attempt", "dom_verify_used", "url_changed")
    out = {}
    for k in keep:
        if k in s:
            v = s[k]
            if k == "raw" and isinstance(v, str):
                v = v[:1000]
            out[k] = v
    return out


# --------------------------------------------------------------------------- setup check (no agent)
def check_setup(tasks: list[dict], args, out_dir: Path) -> int:
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    lsm = LocalServerManager(out_dir)
    for raw in tasks:
        seed = int(args.seed_base) + int(raw.get("_task_index", 0)) * 100
        run_id = f"setupcheck__{raw['id']}__s{seed}"
        run_dir = out_dir / "setup_check_data" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        task = resolve_task(raw, seed, run_dir)
        cfg = load_config()
        cfg.out_dir = run_dir
        ctx = {"run_dir": run_dir, "suite_dir": out_dir, "run_id": run_id, "cfg": cfg, "lsm": lsm,
               "text_port": int(args.port),
               "vision_ports": [int(x) for x in args.vision_ports.split(",") if x.strip()],
               "timeout_s": float(task.get("timeout_s", 90)), "memo_names": MEMO_DEFAULT_NAMES}
        reset_res = reset_task(task, cfg, ctx)
        base = run_verifier(task, ctx) if reset_res.get("ok") else {"ok": None, "details": {}}
        cleanup_res = cleanup_task(task, ctx)
        ok = bool(reset_res.get("ok")) and base.get("ok") is False
        row = {"task_id": raw["id"], "category": raw["category"], "runner": raw["runner"], "seed": seed,
               "variant": task["_variant"], "goal": task["goal"], "url": task.get("url"),
               "reset_ok": bool(reset_res.get("ok")), "reset": reset_res,
               "baseline_ok": base.get("ok"), "baseline": compact_verifier(base),
               "cleanup": cleanup_res, "check_ok": ok}
        rows.append(row)
        print(f"[setup] {raw['id']:<26} reset={'OK' if reset_res.get('ok') else 'FAIL'} "
              f"baseline={base.get('ok')} check={'OK' if ok else 'FAIL'}", flush=True)
        (run_dir / "setup_check.json").write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {"ts": now_iso(), "n": len(rows), "n_ok": sum(1 for r in rows if r["check_ok"]), "rows": rows}
    (out_dir / "setup_check.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"SETUP CHECK {summary['n_ok']}/{summary['n']} OK -> {out_dir / 'setup_check.json'}", flush=True)
    lsm.stop_started()
    return 0 if summary["n_ok"] == summary["n"] else 2


# --------------------------------------------------------------------------- manifest helpers
def build_manifest(args, tasks: list[dict], backends: list[str], suite_id: str, suite_dir: Path) -> dict:
    try:
        sw = subprocess.run(["sw_vers"], capture_output=True, text=True, timeout=3).stdout.strip().replace("\n", "; ")
    except Exception:
        sw = platform.platform()
    fixtures = {}
    for f in sorted(FIXTURES_DIR.glob("*")):
        if f.is_file():
            fixtures[f.name] = {"bytes": f.stat().st_size, "sha256": sha256_file(f)}
    b_info = {}
    for b in backends:
        spec = dict(BACKENDS[b])
        mh = ""
        if spec.get("model_rel"):
            mp = SCR / "models" / spec["model_rel"]
            mh = dir_model_hash(mp)
            spec["model_path"] = str(mp)
        elif b in ("online", "online_vision"):
            mh = "remote:basalt:qwen4"
        elif b == "online_deepseek":
            try:
                import deepseek_client as _ds
                mh = (f"remote:alibaba-token-plan:{_ds.model_name()}:effort={_ds.reasoning_effort()}"
                      f":max_tokens={_ds.max_tokens_default()}:json={int(_ds.json_mode_default())}")
                spec["endpoint_host"] = _ds.endpoint_host()
                spec["reasoning_effort"] = _ds.reasoning_effort()
                spec["max_tokens"] = _ds.max_tokens_default()
            except Exception:  # noqa: BLE001
                mh = "remote:alibaba-token-plan:deepseek-v4.1-flash-1214"
        elif b == "vision_splash":
            mh = "local:splash:qwen4-35b-a3b"
        elif b in ("hybrid_plan", "hybrid_local_vision"):
            mh = f"composite:{dir_model_hash(SCR / 'models' / 'qwen3.5-2b-4bit')}+remote:basalt:qwen4"
        spec["model_hash"] = mh
        b_info[b] = spec
    try:
        A = load_agents()
        va = A["va"]
        stream = va.get_stream_status()
    except Exception as e:  # noqa: BLE001
        stream = {"error": f"{type(e).__name__}: {e}"}
    ds_runtime = None
    if "online_deepseek" in backends:
        try:
            import deepseek_client as _ds
            ds_runtime = {"endpoint_host": _ds.endpoint_host(), "model": _ds.model_name(),
                          "reasoning_effort": _ds.reasoning_effort(), "max_tokens": _ds.max_tokens_default(),
                          "timeout_s": _ds.timeout_default(), "retries": _ds.retries_default(),
                          "response_format_json_object": _ds.json_mode_default(),
                          "enable_thinking_false": not _ds.enable_thinking_default(),
                          "key_source": _ds.key_source()}
        except Exception as e:  # noqa: BLE001
            ds_runtime = {"error": f"{type(e).__name__}: {e}"}
    return {
        "suite_run_id": suite_id, "started_at": now_iso(), "timestamp": time.time(),
        "harness": "pipeline/eval_real_tasks.py", "harness_sha256": sha256_file(Path(__file__)),
        "heldout_tasks": str(TASKS_PATH), "tasks_sha256": sha256_file(TASKS_PATH),
        "heldout_tasks_version": json.loads(TASKS_PATH.read_text())["version"],
        "fixtures": fixtures,
        "host": {"platform": platform.platform(), "macos": sw, "machine": platform.machine(),
                 "python": sys.version.split()[0], "executable": sys.executable, "cwd": os.getcwd()},
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "plan": {"suite_dir": str(suite_dir), "repeats": int(getattr(args, "_resolved_repeats", args.repeats or 1)), "seed_base": int(args.seed_base),
                 "cold_runs": int(args.cold_runs), "tasks": [t["id"] for t in tasks], "backends": backends,
                 "order": "repeat -> task -> backend"},
        "backends": b_info,
        "runtime": {"live_stream": {k: stream.get(k) for k in ("ok", "seq", "fps", "width", "height", "frame_age_ms", "clients") if isinstance(stream, dict)},
                    "ports": {"basalt": args.port, "local_2b": args.local_2b_port, "local_4b": args.local_4b_port,
                              "vision_ports": args.vision_ports, "plan_ports": args.plan_ports},
                    "local_health_start": {str(p): LocalServerManager.health(p) for p in (args.local_2b_port, args.local_4b_port)},
                    "deepseek_api": ds_runtime},
    }


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Held-out real-Mac task benchmark harness")
    ap.add_argument("--tasks", default=None, help="all | comma-separated task ids (default: all; smoke: fix_tabs_filter)")
    ap.add_argument("--backends", default=None, help="all | comma-separated backends (default: all; smoke: online)")
    ap.add_argument("--repeats", type=int, default=None, help="runs per (task, backend); default 1")
    ap.add_argument("--smoke", action="store_true", help="short smoke: default 1 local fixture, online backend, 1 run")
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--cold-runs", type=int, default=1, help="first N runs of each backend are tagged cold")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--port", type=int, default=18084, help="primary Basalt text port")
    ap.add_argument("--local-2b-port", type=int, default=18099)
    ap.add_argument("--local-4b-port", type=int, default=18102)
    ap.add_argument("--local-2b-alt-port", type=int, default=18101, help="reserved; dedicated port auto-chosen if shared port is busy")
    ap.add_argument("--local-4b-alt-port", type=int, default=18103, help="reserved")
    ap.add_argument("--keep-local-servers", action="store_true", help="do not stop local servers started by this harness")
    ap.add_argument("--vision-ports", default="18084,18088,18089,18085,18086,18090")
    ap.add_argument("--vision-timeout", type=float, default=20.0)
    ap.add_argument("--plan-ports", default="18084,18086,18089,18088,18090,18085")
    ap.add_argument("--plan-vision-backend", default="basalt")
    ap.add_argument("--plan-max-replans", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0, help="override task max_steps (0 = use per-task value)")
    ap.add_argument("--retry-preempted", type=int, default=1, help="retry a run once if Safari was externally navigated away (other agents)")
    ap.add_argument("--verify-baseline", dest="verify_baseline", action="store_true", default=True)
    ap.add_argument("--no-verify-baseline", dest="verify_baseline", action="store_false")
    ap.add_argument("--list-tasks", action="store_true")
    ap.add_argument("--list-backends", action="store_true")
    ap.add_argument("--check-setup", action="store_true", help="only reset + baseline verify + cleanup (no agent)")
    ap.add_argument("--json-only", action="store_true", help="suppress per-run progress lines")
    args = ap.parse_args(argv)

    data, all_tasks = load_task_defs()
    if args.list_tasks:
        for t in all_tasks:
            print(f"{t['id']:<26} {t['category']:<13} {t['runner']:<22} max_steps={t.get('max_steps')} timeout={t.get('timeout_s')} net={t.get('network_dependent')}")
        return 0
    if args.list_backends:
        for b in BACKEND_ORDER:
            print(f"{b:<22} {BACKENDS[b]['kind']:<14} {BACKENDS[b]['label']}")
        return 0

    tasks = select_tasks(all_tasks, args.tasks, args.smoke)
    repeats_given = args.repeats is not None
    if args.repeats is None:
        repeats = 1
    else:
        repeats = max(1, int(args.repeats))
    if args.smoke and args.tasks is None:
        tasks = tasks[:1]
    if args.smoke and args.tasks is not None and len(tasks) > 2:
        print(f"[smoke] warning: {len(tasks)} tasks requested; smoke is intended for 1-2 tasks", flush=True)
    backends = select_backends(args.backends, args.smoke)

    args._resolved_repeats = repeats
    tag = args.tag or ("smoke" if args.smoke else "suite")
    ts = time.strftime("%Y%m%d_%H%M%S")
    suite_id = f"{tag}_{ts}"
    suite_dir = Path(args.out_dir) if args.out_dir else (HELDOUT_DIR / "runs" / suite_id)
    suite_dir = suite_dir.resolve()
    (suite_dir / "raw").mkdir(parents=True, exist_ok=True)
    (suite_dir / "runs_data").mkdir(parents=True, exist_ok=True)
    (suite_dir / "artifacts").mkdir(parents=True, exist_ok=True)

    if args.check_setup:
        return check_setup(tasks, args, suite_dir)

    manifest = build_manifest(args, tasks, backends, suite_id, suite_dir)
    (suite_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    lsm = LocalServerManager(suite_dir)
    # Detect whether Holo was already running before the suite (to restore state afterwards).
    holo_pre = LocalServerManager.health(18100, timeout=1.0)
    holo_was_running = bool(holo_pre and holo_pre.get("model_ready"))

    print(f"HELDOUT SUITE {suite_id} dir={suite_dir}", flush=True)
    print(f"tasks={len(tasks)} backends={','.join(backends)} repeats={repeats} seed_base={args.seed_base} cold_runs={args.cold_runs}", flush=True)

    preds_path = suite_dir / "predictions.jsonl"
    preds: list[dict] = []
    backend_counts: dict[str, int] = collections.Counter()
    run_index = 0
    pred_f = open(preds_path, "a", encoding="utf-8")

    def emit_pred(p: dict):
        preds.append(p)
        pred_f.write(json.dumps(p, ensure_ascii=False, default=str) + "\n")
        pred_f.flush()

    abort = False
    try:
        for rep in range(repeats):
            for raw in tasks:
                for b in backends:
                    if abort:
                        break
                    seed = int(args.seed_base) + int(raw.get("_task_index", 0)) * 100 + rep
                    bidx = backend_counts[b]
                    backend_counts[b] += 1
                    cw = "cold" if bidx < int(args.cold_runs) else "warm"
                    run_index += 1
                    if not args.json_only:
                        print(f"[run {run_index}] backend={b} task={raw['id']} repeat={rep} seed={seed} cold_warm={cw} ...", flush=True)
                    attempt = 0
                    while True:
                        try:
                            pred = run_single(raw, b, rep, seed, run_index, args, suite_dir, suite_id, bidx,
                                              (cw if attempt == 0 else "warm"), manifest, attempt=attempt, lsm=lsm)
                        except KeyboardInterrupt:
                            print("[interrupt] stopping after current run", flush=True)
                            abort = True
                            break
                        emit_pred(pred)
                        if not args.json_only:
                            ft = pred.get("failure_type")
                            print(f"    -> success={pred.get('success')} steps={pred.get('steps')} wall={pred.get('wall_s')}s "
                                  f"failure={ft} recovery={pred.get('recovery_event_counts')} verified_at={pred.get('verified_at')}", flush=True)
                        if pred.get("environment_preempted") and attempt < int(args.retry_preempted) and not abort:
                            attempt += 1
                            print(f"    !! Safari was externally preempted ({pred.get('preempt_reason')}); retrying attempt {attempt}", flush=True)
                            continue
                        break
                    if abort:
                        break
                    # Persist incremental metrics so a long matrix can be inspected while running
                    try:
                        metrics_now = aggregate_predictions(preds, manifest)
                        (suite_dir / "metrics.json").write_text(json.dumps(metrics_now, ensure_ascii=False, indent=1), encoding="utf-8")
                    except Exception:
                        pass
                if abort:
                    break
            if abort:
                break
    finally:
        pred_f.close()
        if not args.keep_local_servers:
            lsm.stop_started()
        if not holo_was_running and os.environ.get("SKYDIVE_KEEP_HOLO", "0") != "1":
            try:
                subprocess.run(["bash", str(PIPELINE_DIR / "holo_vlm_server.sh"), "stop"], capture_output=True, timeout=10)
            except Exception:
                pass

    metrics = aggregate_predictions(preds, manifest)
    manifest["finished_at"] = now_iso()
    manifest["local_servers_started"] = lsm.started_info
    (suite_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (suite_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    write_summary_md(suite_dir / "SUMMARY.md", metrics, manifest)
    # update LATEST pointer (file inside heldout/, not an existing pipeline file)
    try:
        (HELDOUT_DIR / "LATEST_RUN.txt").write_text(str(suite_dir) + "\n", encoding="utf-8")
    except Exception:
        pass

    # final console summary
    ov = metrics["overall"]
    print("", flush=True)
    print(f"SUITE DONE dir={suite_dir}", flush=True)
    print(f"OVERALL success={ov['successes']}/{ov['applicable']} ({ov['success_rate']}) "
          f"not_applicable={ov['not_applicable']} recovery={ov['recovery']['recovered']}/{ov['recovery']['runs_with_recovery_events']}", flush=True)
    for b, m in metrics["by_backend"].items():
        lat = m["latency"]
        print(f"BACKEND {b:<22} success={m['successes']}/{m['applicable']} ({m['success_rate']}) "
              f"wall_p50/p90/p95={lat['wall_s']['p50']}/{lat['wall_s']['p90']}/{lat['wall_s']['p95']}s "
              f"step_p50/p90/p95={lat['step_ms']['p50']}/{lat['step_ms']['p90']}/{lat['step_ms']['p95']}ms "
              f"vlm_p50/p90/p95={lat['vlm_ms']['p50']}/{lat['vlm_ms']['p90']}/{lat['vlm_ms']['p95']}ms "
              f"ocr_p50/p90/p95={lat['ocr_ms']['p50']}/{lat['ocr_ms']['p90']}/{lat['ocr_ms']['p95']}ms "
              f"failures={m['failure_taxonomy']}", flush=True)
    for p in preds:
        print(f"PRED {p['backend']} {p['task_id']} r{p['repeat']} seed={p['seed']} variant={p.get('variant_index')} "
              f"cold_warm={p['cold_warm']} success={p['success']} agent_success={p.get('agent_reported_success')} "
              f"steps={p.get('steps')} wall_s={p.get('wall_s')} failure={p.get('failure_type')} "
              f"recovery={p.get('recovery_event_counts')}", flush=True)
    print(f"PREDICTIONS {preds_path}", flush=True)
    print(f"METRICS {suite_dir / 'metrics.json'}", flush=True)
    print(f"SUMMARY {suite_dir / 'SUMMARY.md'}", flush=True)
    if args.smoke:
        ok = bool(preds) and preds[0].get("applicable") and preds[0].get("success")
        print(f"SMOKE_OK={ok}", flush=True)
    # exit 0 if all applicable runs succeeded, 2 otherwise (smoke returns 0 when harness executed? keep 0 for smoke? -> 0 if smoke ran, 2 if failure)
    if args.smoke:
        return 0
    return 0 if (ov["success_rate"] == 1.0) else 2


if __name__ == "__main__":
    sys.exit(main())
