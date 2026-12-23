#!/usr/bin/env python3
"""T1 PURE MODEL E2E loop for blind_final.

Each step: capture a real screen screenshot (live-stream /frame.jpg), optionally run macOS Vision OCR
on that same screenshot (raw visible lines + boxes only), send goal + screenshot/OCR + own action
history to the model, parse ONE strict JSON action, execute via fixed CoreGraphics primitives, and
re-observe. No element lists, no fusion, no hints, no guards, no skills, no pre-plan, no in-loop
verifier. The frozen ground-truth verifier runs once after the loop stops.
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pure_input
import pure_backends

PIPELINE_DIR = Path(__file__).resolve().parent

SYSTEM_PROMPT = (
    "You control a Mac desktop. You receive a screenshot and/or visible OCR lines of the current screen "
    "and a goal. Output exactly ONE JSON object for the next action and nothing else.\n"
    "Allowed actions:\n"
    '{"action":"click","x":0-1000,"y":0-1000}\n'
    '{"action":"type","text":"..."}\n'
    '{"action":"key","key":"enter|escape|tab|space|delete|backspace|pagedown|pageup|left|right|up|down|cmd+a|cmd+s|cmd+v|cmd+c|cmd+x|cmd+z"}\n'
    '{"action":"scroll","dy":-600}\n'
    '{"action":"app","name":"Safari|Calculator|TextEdit|Notes"}\n'
    '{"action":"done"}\n'
    "Coordinates are normalized to the full screen: x=0 is the left edge, x=1000 the right edge, "
    "y=0 the top edge, y=1000 the bottom edge. Each OCR line includes its visible bounding box "
    "[x= y= w= h=] in the same 0-1000 coordinates. Use done only when the goal is visibly achieved."
)

ALLOWED_ACTIONS = {"click", "type", "key", "scroll", "app", "done"}
APP_NAMES = {"Safari", "Calculator", "TextEdit", "Notes"}
KEY_NAMES = {
    "enter", "return", "escape", "esc", "tab", "space", "delete", "backspace", "forwarddelete",
    "pagedown", "pageup", "home", "end", "left", "right", "up", "down", "arrowleft", "arrowright",
    "arrowup", "arrowdown", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12",
}
SINGLE_KEYS = set("abcdefghijklmnopqrstuvwxyz0123456789=[]'-;\\,/.\u0060 ")
MODIFIERS = {"cmd", "command", "shift", "alt", "option", "opt", "ctrl", "control"}
ALLOWED_KEYS_BY_ACTION = {
    "click": {"action", "x", "y"},
    "type": {"action", "text"},
    "key": {"action", "key"},
    "scroll": {"action", "dy"},
    "app": {"action", "name"},
    "done": {"action"},
}
STREAM_URL = "http://127.0.0.1:8898/frame.jpg"
MAX_OCR_PROMPT_CHARS = 16000


def resolve_obs(obs: str, backend_name: str) -> str:
    if obs in (None, "", "auto"):
        return "screenshot+ocr" if backend_name == "online_deepseek" else "ocr"
    if obs not in ("screenshot+ocr", "screenshot", "ocr"):
        raise ValueError(f"unsupported obs {obs!r}")
    if backend_name == "local_2b" and obs != "ocr":
        raise ValueError("local_2b server is text-only: use --obs ocr for this backend")
    return obs


def validate_key_spec(spec: str) -> str:
    s = str(spec or "").strip().lower()
    parts = s.split("+")
    if not parts or not parts[-1]:
        raise ValueError("empty key")
    for p in parts[:-1]:
        if p not in MODIFIERS:
            raise ValueError(f"bad modifier {p!r}")
    base = parts[-1]
    if base not in KEY_NAMES and base not in SINGLE_KEYS:
        raise ValueError(f"unsupported key {base!r}")
    return s


def parse_action(raw: str):
    """Strict JSON parse. Only a single fenced-block strip; no repair; returns (action, error)."""
    if not isinstance(raw, str):
        return None, "non_string_reply"
    s = raw.strip()
    if s.startswith("```") and s.endswith("```"):
        lines = s.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            s = "\n".join(lines[1:-1]).strip()
        else:
            return None, "bad_code_fence"
    try:
        o = json.loads(s)
    except Exception:
        return None, "invalid_json"
    if not isinstance(o, dict):
        return None, "not_object"
    act = o.get("action")
    if not isinstance(act, str) or act not in ALLOWED_ACTIONS:
        return None, "unknown_action"
    extra = set(o.keys()) - ALLOWED_KEYS_BY_ACTION[act]
    if extra:
        return None, f"unknown_fields:{sorted(extra)}"
    try:
        if act == "click":
            x, y = o.get("x"), o.get("y")
            if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                return None, "bad_click_coords"
            if not (0 <= float(x) <= 1000 and 0 <= float(y) <= 1000):
                return None, "click_out_of_range"
            return {"action": "click", "x": float(x), "y": float(y)}, None
        if act == "type":
            t = o.get("text")
            if not isinstance(t, str) or not t:
                return None, "bad_type_text"
            if len(t) > 2000:
                return None, "type_too_long"
            return {"action": "type", "text": t}, None
        if act == "key":
            k = o.get("key")
            if not isinstance(k, str):
                return None, "bad_key"
            return {"action": "key", "key": validate_key_spec(k)}, None
        if act == "scroll":
            dy = o.get("dy")
            if isinstance(dy, bool) or not isinstance(dy, (int, float)):
                return None, "bad_scroll_dy"
            if not (-5000 <= float(dy) <= 5000):
                return None, "scroll_out_of_range"
            return {"action": "scroll", "dy": float(dy)}, None
        if act == "app":
            name = o.get("name")
            if not isinstance(name, str):
                return None, "bad_app_name"
            for a in APP_NAMES:
                if name.strip().lower() == a.lower():
                    return {"action": "app", "name": a}, None
            return None, "unsupported_app"
        return {"action": "done"}, None
    except ValueError as e:
        return None, str(e)


def short_action(act: dict) -> str:
    return json.dumps(act, ensure_ascii=False, separators=(",", ":"))


def format_ocr_lines(items: list[dict]) -> list[str]:
    out = []
    for it in items or []:
        txt = str(it.get("text") or "")
        if not txt.strip():
            continue
        x = int(round(float(it.get("x", 0.0)) * 1000))
        y = int(round(float(it.get("y", 0.0)) * 1000))
        w = int(round(float(it.get("w", 0.0)) * 1000))
        h = int(round(float(it.get("h", 0.0)) * 1000))
        out.append(f"[x={x} y={y} w={w} h={h}] {txt}")
    return out


def build_user_text(goal: str, step: int, history: list[str], ocr_lines: list[str] | None) -> str:
    lines = [f"Goal: {goal}", f"Step: {step}"]
    hist = history[-8:]
    if hist:
        lines.append("Your previous outputs:")
        lines.extend(f"{i+1}. {h}" for i, h in enumerate(hist))
    else:
        lines.append("Your previous outputs: (none)")
    if ocr_lines is not None:
        body = "\n".join(ocr_lines)
        if len(body) > MAX_OCR_PROMPT_CHARS:
            body = body[:MAX_OCR_PROMPT_CHARS] + "\n[ocr truncated]"
        lines.append("Visible OCR lines (box coordinates normalized 0-1000):")
        lines.append(body if body else "(no visible text)")
    lines.append("Return the next action JSON only.")
    return "\n".join(lines)


def capture_jpeg(path: Path, timeout: float = 3.0) -> dict:
    t0 = time.perf_counter()
    req = urllib.request.Request(STREAM_URL, headers={"Cache-Control": "no-cache"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
        ctype = r.headers.get("Content-Type", "")
        seq = r.headers.get("X-Frame-Seq") or r.headers.get("X-Seq")
    if not data:
        raise RuntimeError("empty frame from live stream")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    w = h = None
    try:
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
    except Exception:
        pass
    return {"capture_ms": ms, "bytes": len(data), "width": w, "height": h,
            "content_type": ctype, "frame_seq": seq, "path": str(path)}


def run_ocr(path: str) -> tuple[list[dict], float, dict]:
    from skydive_pipeline import native
    t0 = time.perf_counter()
    r = native.ocr_file(path)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    items = list(r.get("items") or [])
    return items, ms, {"ok": bool(r.get("ok")), "ow": r.get("ow"), "oh": r.get("oh"), "n": len(items)}


def execute_action(pi: pure_input.PureInput, act: dict) -> dict:
    a = act["action"]
    if a == "click":
        return pi.click(act["x"], act["y"])
    if a == "type":
        return pi.type_text(act["text"])
    if a == "key":
        return pi.key(act["key"])
    if a == "scroll":
        return pi.scroll(act["dy"])
    if a == "app":
        t0 = time.perf_counter()
        from skydive_pipeline import native
        ok, detail = native.activate_app(act["name"])
        time.sleep(0.25)
        return {"ok": bool(ok), "cmd": "app", "name": act["name"], "detail": detail,
                "_py_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
    return {"ok": False, "error": "unexecutable_action"}


def classify_failure(success: bool, setup_error, environment_preempted: bool, timed_out: bool,
                     stop_reason: str, parse_fails: int, n_steps: int) -> tuple[str | None, str]:
    if setup_error:
        return "setup_error", str(setup_error)
    if success:
        return None, ""
    if environment_preempted:
        return "environment_preempted", "external navigation with zero model actions"
    if timed_out or stop_reason == "timeout":
        return "timeout", f"stop_reason={stop_reason} steps={n_steps}"
    if stop_reason == "done":
        return "incomplete_no_progress", f"model emitted done but verifier false; parse_fails={parse_fails}"
    if stop_reason == "max_steps" and parse_fails and parse_fails == n_steps:
        return "parse_error", f"all {n_steps} steps unparseable"
    if stop_reason == "max_steps":
        return "max_steps_exhausted", f"steps={n_steps} parse_fails={parse_fails}"
    if stop_reason == "exec_setup_error":
        return "action_error", f"input layer unavailable"
    return "incomplete_no_progress", f"stop_reason={stop_reason}"


def run_episode(task_raw: dict, backend_name: str, backend, config: dict, suite_dir: Path,
                repeat: int, seed: int, cold_warm: str, bidx: int, run_index: int) -> dict:
    import eval_blind as eb
    ert = eb.import_ert()
    task_id = task_raw["id"]
    run_id = f"{backend_name}__{task_id}__r{repeat}_s{seed}"
    run_dir = Path(suite_dir) / "runs_data" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_path = Path(suite_dir) / "raw" / f"{run_id}.jsonl"
    logger = ert.RawLog(raw_path, run_id)
    log = logger.write
    t_run0 = time.time()
    task = ert.resolve_task(task_raw, seed, run_dir)
    cfg = ert.load_config()
    cfg.out_dir = run_dir
    ctx = {"run_dir": run_dir, "suite_dir": Path(suite_dir), "run_id": run_id, "cfg": cfg,
           "lsm": None, "memo_names": getattr(ert, "MEMO_DEFAULT_NAMES", []),
           "timeout_s": float(task.get("timeout_s", 90))}
    max_steps = int(config.get("max_steps_override") or task.get("max_steps", 12))
    timeout_s = float(config.get("timeout_override") or task.get("timeout_s", 90))
    obs_mode = config["obs"]
    settle_ms = float(config.get("settle_ms", 100.0))
    obs_dir = run_dir / "obs"
    backend_health = {}
    try:
        backend_health = backend.health()
    except Exception as e:  # noqa: BLE001
        backend_health = {"error": f"{type(e).__name__}: {e}"}
    purity = {
        "layer": "T1_PURE", "obs": obs_mode, "capture": "live_stream_frame_jpeg",
        "downscale": 0.5, "capture_size": [1280, 720], "ax_reads_for_model": 0, "dom_reads_for_model": 0,
        "fusion": False, "exp_memory_ctx": False, "video_ctx": False, "hints": 0, "guards": [],
        "guard_interventions": 0, "skills_used": 0, "preplan": 0, "calibration": 0,
        "exec_fallbacks": 0, "in_loop_verifier_calls": 0, "verifier_calls": 0,
        "baseline_verifier_calls": 0, "final_verifier_calls": 0, "baseline_verifier_ok": None,
        "verified_at": None, "step_limit": max_steps, "timeout_s": timeout_s,
        "settle_ms": settle_ms, "history_len": 8, "parse_policy": "consume_step_continue_no_hint",
    }
    log("run_start", layer="T1_PURE", suite_run_id=Path(suite_dir).name, task_id=task_id,
        category=task_raw.get("category"), backend=backend_name, repeat=repeat, seed=seed,
        variant_index=task["_variant_index"], variant=task["_variant"], cold_warm=cold_warm,
        risk=task_raw.get("risk"), tags=task_raw.get("tags"), goal=task["goal"], url=task.get("url"),
        verifier=task.get("verifier"), max_steps=max_steps, timeout_s=timeout_s,
        backend_health=backend_health, purity_audit=purity)
    steps: list[dict] = []
    history: list[str] = []
    stop_reason = ""
    setup_error = None
    timed_out = False
    parse_fails = 0
    action_errors = 0
    final_v = {"ok": False, "details": {}}
    base_res = {"ok": None, "details": {}}
    reset_res = {}
    pi = None
    wall_loop_s = 0.0
    try:
        t_r = time.perf_counter()
        reset_res = ert.reset_task(task, cfg, ctx)
        log("reset", ok=bool(reset_res.get("ok")), elapsed_ms=round((time.perf_counter() - t_r) * 1000, 1),
            result=reset_res)
        if not reset_res.get("ok"):
            reset_res = ert.reset_task(task, cfg, ctx)
            log("reset_retry", ok=bool(reset_res.get("ok")), result=reset_res)
        if not reset_res.get("ok"):
            setup_error = f"reset failed: {reset_res.get('error') or reset_res.get('kind')}"
        if not setup_error:
            purity["baseline_verifier_calls"] += 1
            purity["verifier_calls"] += 1
            base_res = ert.run_verifier(task, ctx)
            log("baseline_verify", ok=bool(base_res.get("ok")), details=base_res)
            if base_res.get("ok"):
                reset_res = ert.reset_task(task, cfg, ctx)
                purity["baseline_verifier_calls"] += 1
                purity["verifier_calls"] += 1
                base_res = ert.run_verifier(task, ctx)
                log("baseline_verify_retry", ok=bool(base_res.get("ok")), details=base_res)
                if base_res.get("ok"):
                    setup_error = "baseline verifier already true after reset (contaminated state)"
            purity["baseline_verifier_ok"] = bool(base_res.get("ok"))
        if not setup_error:
            try:
                pi = pure_input.PureInput(timeout=4.0)
            except Exception as e:  # noqa: BLE001
                setup_error = f"input layer unavailable: {type(e).__name__}: {e}"
                stop_reason = "exec_setup_error"
        if not setup_error:
            t_loop0 = time.time()
            for k in range(max_steps):
                if time.time() - t_loop0 >= timeout_s:
                    stop_reason = "timeout"
                    timed_out = True
                    break
                step_t0 = time.perf_counter()
                frame_path = obs_dir / f"step_{k:02d}.jpg"
                try:
                    cap = capture_jpeg(frame_path)
                except Exception as e:  # noqa: BLE001
                    steps.append({"step": k, "error": f"capture_error: {type(e).__name__}: {e}",
                                  "step_ms": round((time.perf_counter() - step_t0) * 1000, 1)})
                    stop_reason = "capture_error"
                    setup_error = f"capture failed: {type(e).__name__}: {e}"
                    break
                ocr_items = []
                ocr_ms = 0.0
                ocr_meta = {}
                ocr_lines = None
                if "ocr" in obs_mode:
                    try:
                        ocr_items, ocr_ms, ocr_meta = run_ocr(str(frame_path))
                        ocr_lines = format_ocr_lines(ocr_items)
                    except Exception as e:  # noqa: BLE001
                        ocr_ms = 0.0
                        ocr_meta = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                        ocr_lines = []
                user_text = build_user_text(task["goal"], k, history, ocr_lines)
                image_for_model = str(frame_path) if ("screenshot" in obs_mode) else None
                model_rec = {}
                raw_content = ""
                t_m = time.perf_counter()
                try:
                    mr = backend.chat(SYSTEM_PROMPT, user_text, image_path=image_for_model,
                                      max_tokens=int(config.get("max_tokens", 128)), temperature=0.0)
                    model_rec = {kk: mr.get(kk) for kk in ("ttft_ms", "total_ms", "api_wall_ms", "usage",
                                                           "finish_reason", "model", "provider")}
                    raw_content = mr.get("content") or ""
                except Exception as e:  # noqa: BLE001
                    model_rec = {"error": f"{type(e).__name__}: {e}"}
                model_ms = round((time.perf_counter() - t_m) * 1000.0, 1)
                log("model_call", step=k, obs_mode=obs_mode, image=bool(image_for_model),
                    ocr_n=len(ocr_lines or []), model_ms=model_ms, result=model_rec,
                    raw=raw_content[:1000])
                act, perr = parse_action(raw_content)
                step = {"step": k, "obs": {"capture_ms": cap["capture_ms"], "ocr_ms": ocr_ms,
                                           "ocr_n": len(ocr_lines or []), "ocr_meta": ocr_meta,
                                           "width": cap["width"], "height": cap["height"],
                                           "frame_path": str(frame_path.relative_to(run_dir))},
                        "vlm_ms": model_rec.get("total_ms") or model_ms, "api_wall_ms": model_ms,
                        "ttft_ms": model_rec.get("ttft_ms"), "ocr_ms": ocr_ms, "model": model_rec,
                        "raw": raw_content[:600], "parse_ok": act is not None, "parse_error": perr,
                        "action": act}
                if act is None:
                    parse_fails += 1
                    history.append(f"invalid_output: {raw_content[:80]}")
                    step["step_ms"] = round((time.perf_counter() - step_t0) * 1000.0, 1)
                    steps.append(step)
                    log("parse_error", step=k, error=perr, raw=raw_content[:400])
                else:
                    history.append(short_action(act))
                    if act["action"] == "done":
                        step["exec"] = {"ok": True, "cmd": "done"}
                        step["step_ms"] = round((time.perf_counter() - step_t0) * 1000.0, 1)
                        steps.append(step)
                        stop_reason = "done"
                        log("action", step=k, action=act, exec={"ok": True})
                        break
                    t_e = time.perf_counter()
                    try:
                        ex = execute_action(pi, act)
                    except Exception as e:  # noqa: BLE001
                        ex = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                    exec_ms = round((time.perf_counter() - t_e) * 1000.0, 1)
                    if not ex.get("ok"):
                        action_errors += 1
                    settle = settle_ms if act["action"] != "app" else 250.0
                    if settle > 0:
                        time.sleep(settle / 1000.0)
                    step["exec"] = {"ok": bool(ex.get("ok")), "cmd": ex.get("cmd"), "ms": exec_ms,
                                    "detail": {kk: vv for kk, vv in ex.items() if kk in ("x", "y", "key", "dy", "name", "error")}}
                    step["exec_ms"] = exec_ms
                    step["settle_ms"] = settle
                    step["step_ms"] = round((time.perf_counter() - step_t0) * 1000.0, 1)
                    steps.append(step)
                    log("action", step=k, action=act, exec=ex, step_ms=step["step_ms"])
                if time.time() - t_loop0 >= timeout_s:
                    stop_reason = "timeout"
                    timed_out = True
                    break
            if not stop_reason:
                stop_reason = "timeout" if (time.time() - t_loop0) >= timeout_s else "max_steps"
                if stop_reason == "timeout":
                    timed_out = True
            wall_loop_s = round(time.time() - t_loop0, 2)
        # post-run verification once (only after loop stopped), then cleanup
        if not setup_error:
            purity["final_verifier_calls"] += 1
            purity["verifier_calls"] += 1
            final_v = ert.run_verifier(task, ctx)
            purity["verified_at"] = "after_run"
            log("final_verify", ok=bool(final_v.get("ok")), details=ert.compact_verifier(final_v),
                ms=final_v.get("ms"))
        else:
            log("setup_error", error=setup_error)
    except Exception as e:  # noqa: BLE001
        import traceback
        tb = traceback.format_exc()
        setup_error = setup_error or f"harness_exception: {type(e).__name__}: {e}"
        log("harness_exception", error=f"{type(e).__name__}: {e}", traceback=tb)
    finally:
        try:
            if pi is not None:
                pi.close()
        except Exception:
            pass
    t_clean = time.perf_counter()
    cleanup_res = ert.cleanup_task(task, ctx)
    log("cleanup", ok=bool(cleanup_res.get("ok")), elapsed_ms=round((time.perf_counter() - t_clean) * 1000, 1))
    success = bool(final_v.get("ok")) if not setup_error else False
    # post-run external-preemption check only (zero model actions); never feeds the model
    preempted = False
    preempt_reason = ""
    left_expected = ""
    try:
        if task.get("url") and not success and not setup_error:
            cur_url = ert.current_safari_url() or ""
            base_u = task["url"].split("://", 1)[-1].split("?", 1)[0]
            if base_u and base_u not in cur_url:
                if any(isinstance(s, dict) and s.get("action") for s in steps):
                    left_expected = cur_url[:160]
                else:
                    preempted = True
                    preempt_reason = f"Safari left expected page: {cur_url[:160]}"
    except Exception:
        pass
    failure_type, failure_detail = classify_failure(success, setup_error, preempted, timed_out,
                                                    stop_reason, parse_fails, len(steps))
    step_ms_list = [float(s["step_ms"]) for s in steps if isinstance(s.get("step_ms"), (int, float))]
    vlm_ms_list = [float(s["vlm_ms"]) for s in steps if isinstance(s.get("vlm_ms"), (int, float))]
    ttft_ms_list = [float(s["ttft_ms"]) for s in steps if isinstance(s.get("ttft_ms"), (int, float))]
    ocr_ms_list = [float(s["ocr_ms"]) for s in steps if isinstance(s.get("ocr_ms"), (int, float))]
    cap_ms_list = [(s.get("obs") or {}).get("capture_ms") for s in steps if isinstance(s.get("obs"), dict)]
    cap_ms_list = [float(x) for x in cap_ms_list if isinstance(x, (int, float))]
    exec_ms_list = [float(s["exec_ms"]) for s in steps if isinstance(s.get("exec_ms"), (int, float))]
    wall_s = round(time.time() - t_run0, 2)
    pred = {
        "run_id": run_id, "run_index": run_index, "suite_run_id": Path(suite_dir).name,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "layer": "T1_PURE",
        "task_id": task_id, "task_title": task_raw.get("title"), "category": task_raw.get("category"),
        "task_runner": task_raw.get("runner"), "backend": backend_name,
        "model": backend_health.get("model") or (backend_health.get("error") and "error") or backend_name,
        "backend_health": backend_health, "obs": obs_mode, "repeat": repeat, "seed": seed,
        "variant_index": task["_variant_index"], "variant": task["_variant"], "cold_warm": cold_warm,
        "backend_run_index": bidx, "max_steps": max_steps, "timeout_s": timeout_s,
        "raw_log": str(raw_path), "run_dir": str(run_dir), "success": success,
        "baseline_ok": base_res.get("ok"), "verified_at": purity.get("verified_at"),
        "failure_type": failure_type, "failure_detail": failure_detail,
        "steps": len(steps), "raw_step_count": len(steps), "parse_fails": parse_fails,
        "action_errors": action_errors, "model_call_count": len([s for s in steps if s.get("raw") is not None]),
        "stop_reason": stop_reason, "timed_out": bool(timed_out),
        "wall_s": wall_s, "agent_wall_s": wall_loop_s,
        "step_ms_list": [round(x, 1) for x in step_ms_list],
        "vlm_ms_list": [round(x, 1) for x in vlm_ms_list],
        "ttft_ms_list": [round(x, 1) for x in ttft_ms_list],
        "ocr_ms_list": [round(x, 1) for x in ocr_ms_list],
        "capture_ms_list": [round(x, 1) for x in cap_ms_list],
        "exec_ms_list": [round(x, 1) for x in exec_ms_list],
        "first_step_ms": round(step_ms_list[0], 1) if step_ms_list else None,
        "latency": {
            "wall_s": ert.latency_stats([wall_s]),
            "step_ms": ert.latency_stats(step_ms_list),
            "vlm_ms": ert.latency_stats(vlm_ms_list),
            "ttft_ms": ert.latency_stats(ttft_ms_list),
            "ocr_ms": ert.latency_stats(ocr_ms_list),
            "capture_ms": ert.latency_stats(cap_ms_list),
            "exec_ms": ert.latency_stats(exec_ms_list),
            "first_step_ms": ert.latency_stats([step_ms_list[0]] if step_ms_list else []),
        },
        "verifier": ert.compact_verifier(final_v), "verifier_raw_ok": bool(final_v.get("ok")),
        "baseline_verifier": ert.compact_verifier(base_res),
        "reset": {k: v for k, v in (reset_res or {}).items() if k not in ("url", "nav_url")},
        "setup_error": setup_error, "environment_preempted": preempted, "preempt_reason": preempt_reason,
        "agent_left_expected_host": left_expected,
        "final_safari_url": (ert.current_safari_url() if (task.get("url") and not success and not setup_error) else ""),
        "purity_audit": purity,
        "steps_summary": [{kk: vv for kk, vv in s.items() if kk in ("step", "action", "parse_ok", "parse_error", "step_ms", "vlm_ms", "ttft_ms", "ocr_ms", "exec", "error")} for s in steps],
    }
    log("run_end", success=success, failure_type=failure_type, failure_detail=failure_detail,
        wall_s=wall_s, steps=len(steps), parse_fails=parse_fails, action_errors=action_errors,
        stop_reason=stop_reason, purity_audit=purity)
    logger.close()
    return pred