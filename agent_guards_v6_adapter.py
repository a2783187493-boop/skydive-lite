#!/usr/bin/env python3
"""Opt-in in-process adapter that wires agent_guards_v6 into the existing real-Mac loops.

Default behaviour is byte-for-byte unchanged: nothing is patched unless the environment flag
``SKYDIVE_AGENT_GUARDS_V6=1`` (true/yes/on) is set before :func:`install` is called.

Minimal integration surface (all monkeypatched at call time, no source edits to eval/agent files):

  * ``eval_real_tasks.run_unified_loop`` / ``run_fast_safari`` / ``run_native_app`` / ``run_plan_once``
    -> thin wrappers that create one ``GuardsSession`` per run and attach ``result["extra"]["guards_v6"]``.
  * ``eval_real_tasks.build_observation``     -> observe the unified-loop observation + append Guard hints.
  * ``eval_real_tasks.exec_unified_action``   -> vision-mode action guard/block/replace (text/hybrid go
                                                 through real_mac_live_agent.parse_action instead).
  * ``eval_real_tasks.run_verifier`` / ``verify_poll`` -> observe done-verification outcomes without
                                                 counting the per-step poll as a done claim.
  * ``eval_real_tasks.vision_decide``         -> inject Guard hints through the ephemeral history list
                                                 (vision prompt has no observation text).
  * ``real_mac_live_agent_fast.ask_text``     -> fast_safari/native_app observation hint injection + state tracking.
  * ``real_mac_live_agent.parse_action``      -> single choke point for fast/native/unified-text model actions:
                                                 loop-breaker block/replacement and done heuristics.
  * ``real_app_fast_agent.verify_ocr``        -> apply generic done heuristics to the native OCR verifier so an
                                                 early substring match (before save / replace-all) is rejected.

Usage (real validation, later)::

    SKYDIVE_AGENT_GUARDS_V6=1 PYTHONPATH=src .venv/bin/python -c "import agent_guards_v6_adapter as a; a.install(); import runpy; runpy.run_path('eval_blind.py', run_name='__main__')" -- ...
    # or in a small launcher:  import agent_guards_v6_adapter as guards; guards.install(); eval_real_tasks.main()

Options (env, all optional, only when the main flag is on):
  SKYDIVE_GUARDS_V6_AUTO_VARY=0   disable scroll/done replacement actions (advise+block only)
  SKYDIVE_GUARDS_V6_HINTS=0       disable prompt hint injection
  SKYDIVE_GUARDS_V6_DONE=0        disable done heuristics (native OCR claim / fast done)
  SKYDIVE_GUARDS_V6_NO_PROGRESS, _NO_PROGRESS_LIMIT, _NO_PROGRESS_HARD, _DONE_FAIL_LIMIT,
  SKYDIVE_GUARDS_V6_DONE_HARD_LIMIT, _ESCALATE_BLOCKS, _ACTION_CAP, _SCROLL_CAP, _DEBUG
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from agent_guards_v6 import (
    ActionDecision, AgentGuardsV6, DoneDecision, GuardConfig, Observation,
    canonical_app, guard_config_from_env, normalize_action, normalize_text,
)

ENV_FLAG = "SKYDIVE_AGENT_GUARDS_V6"
DEFAULT_OPTIONS = {
    "inject_hints": True,
    "auto_vary": True,
    "done_heuristics": True,
    "max_hints": 3,
}

_TRUTHY = ("1", "true", "yes", "on")


def is_enabled(env: dict | None = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV_FLAG, "")).strip().lower() in _TRUTHY


def get_options(env: dict | None = None, overrides: dict | None = None) -> dict:
    env = os.environ if env is None else env
    opts = dict(DEFAULT_OPTIONS)
    if str(env.get("SKYDIVE_GUARDS_V6_HINTS", "1")).strip().lower() in ("0", "false", "no", "off"):
        opts["inject_hints"] = False
    if str(env.get("SKYDIVE_GUARDS_V6_AUTO_VARY", "1")).strip().lower() in ("0", "false", "no", "off"):
        opts["auto_vary"] = False
    if str(env.get("SKYDIVE_GUARDS_V6_DONE", "1")).strip().lower() in ("0", "false", "no", "off"):
        opts["done_heuristics"] = False
    if overrides:
        opts.update(overrides)
    return opts


# --------------------------------------------------------------------------- observation-text parser
_ELEM_LINE = re.compile(r'^\s*(\d+):([A-Za-z_]+)\s+"(.*)"\s*(?:\[(.*)\])?\s*$')
_FRONT_LINE = re.compile(r"^\s*Front:\s*(.+?)\s*(?:URL:\s*(\S+))?\s*$")
_URL_LINE = re.compile(r"^\s*URL:\s*(\S+)")
_STATE_LINE = re.compile(r"^\s*State:\s*(.*)$")
_DOM_LINE = re.compile(r"^\s*DOM:\s*(.*)$")
_ADVICE_PREFIX = re.compile(r"^\s*(Guard|Experience|Note|Video)\s*:", re.I)


def parse_observation_text(text: str, front: str = "", url: str = "") -> Observation:
    """Parse the text prompt built by fast.observation_text()/build_observation() back into a
    structured Observation (front, url, elements with ids/flags, state texts, DOM summary).
    Advice lines injected by guards/experience memory are ignored so they never change signatures."""
    raw = str(text or "")
    front_v = front or ""
    url_v = url or ""
    elements: list[tuple] = []
    texts: list[str] = []
    dom = ""
    clean_lines: list[str] = []
    for ln in raw.splitlines():
        if _ADVICE_PREFIX.match(ln):
            continue
        m = _FRONT_LINE.match(ln)
        if m:
            f = m.group(1).strip()
            if f and not f.lower().startswith("unknown"):
                front_v = front_v or f
            if m.group(2):
                url_v = m.group(2)
            clean_lines.append(ln)
            continue
        m = _URL_LINE.match(ln)
        if m:
            url_v = url_v or m.group(1)
            clean_lines.append(ln)
            continue
        m = _ELEM_LINE.match(ln)
        if m:
            eid, role, txt, flags = m.group(1), m.group(2).lower(), m.group(3), m.group(4) or ""
            fl = [x.strip() for x in flags.split(",") if x.strip()]
            selected = "selected" in fl
            checked = "checked" in fl
            focused = "focused" in fl
            value = ""
            for part in fl:
                if part.startswith("value="):
                    value = part[len("value="):]
            elements.append((int(eid), role, txt, selected, checked, value, focused))
            clean_lines.append(ln)
            continue
        m = _STATE_LINE.match(ln)
        if m:
            body = m.group(1).strip()
            if body:
                texts.extend(x.strip() for x in body.split("|") if x.strip())
            clean_lines.append(ln)
            continue
        m = _DOM_LINE.match(ln)
        if m:
            dom = m.group(1).strip()
            if dom:
                texts.append("DOM " + dom)
            clean_lines.append(ln)
            continue
        clean_lines.append(ln)
    return Observation(
        front=front_v, url=url_v, text="\n".join(clean_lines), elements=tuple(elements),
        texts=tuple(texts), source="obs_text",
    )


# --------------------------------------------------------------------------- session
class GuardsSession:
    """Per-run adapter around AgentGuardsV6 for the existing loop conventions."""

    def __init__(self, goal: str = "", max_steps: int = 20, runner: str = "fast_safari",
                 backend: str = "", mode: str = "", config: GuardConfig | None = None,
                 options: dict | None = None):
        self.runner = str(runner or "fast_safari")
        self.backend = str(backend or "")
        self.mode = str(mode or (self.runner.replace("unified_", "") if self.runner.startswith("unified_") else ""))
        env = os.environ
        self.options = get_options(env, options)
        self.guard = AgentGuardsV6(
            goal=goal, max_steps=max_steps, mode=self.mode,
            config=config or guard_config_from_env(env), runner=self.runner,
        )
        self.current_obs: Observation | None = None
        self.log: list[dict] = []
        self.blocks = 0
        self.replaced = 0
        self.hint_calls = 0
        self.done_deferred = False
        self._last_claim_hint = ""
        self._claim_hint_step = -99

    # ------------------------------------------------------------------ observation
    def observe(self, obs: Observation | dict | str | None) -> Observation:
        if isinstance(obs, dict):
            obs = Observation.from_obs_obj(obs)
        elif isinstance(obs, str):
            obs = parse_observation_text(obs)
        if obs is None:
            obs = Observation()
        self.current_obs = obs
        self.guard.observe(obs)
        return obs

    def observe_text(self, text: str, front: str = "", url: str = "") -> Observation:
        return self.observe(parse_observation_text(text, front=front, url=url))

    def observe_obs_obj(self, obs_obj: dict, front: str | None = None) -> Observation:
        return self.observe(Observation.from_obs_obj(obs_obj, front=front))

    # ------------------------------------------------------------------ hints
    def hints(self, max_hints: int | None = None) -> list[str]:
        if not self.options.get("inject_hints", True):
            return []
        mh = int(max_hints or self.options.get("max_hints", 3))
        out: list[str] = []
        if self._last_claim_hint and (self.guard.step_count - self._claim_hint_step) <= 3:
            out.append(self._last_claim_hint)
        for h in self.guard.prompt_hints(self.current_obs, max_hints=mh):
            if h and h not in out:
                out.append(h)
        return out[: mh + 1]

    def augment_text(self, text: str, hints: list[str] | None = None) -> str:
        hs = self.hints() if hints is None else hints
        if not hs:
            return str(text or "")
        base = "\n".join(ln for ln in str(text or "").splitlines() if not _ADVICE_PREFIX.match(ln))
        return base.rstrip() + "\n" + "\n".join(f"Guard: {h}" for h in hs)

    # ------------------------------------------------------------------ action handling
    def _blocked_action(self, act: dict, reason: str) -> dict:
        na = normalize_action(act)
        return {"action": "guarded_block", "reason": reason, "of": na.key}

    def _record_claim_hint(self, decision: Any) -> None:
        hints = list(getattr(decision, "hints", []) or [])
        if hints:
            self._last_claim_hint = hints[0]
            self._claim_hint_step = self.guard.step_count

    def handle_action(self, act: Any, obs: Observation | None = None,
                      record_now: bool = True) -> tuple[Any, Any]:
        """Decide what the loop should actually receive for a parsed model action.

        Returns (action_to_run, decision). ``action_to_run`` may be the original action, a
        semantic variation (e.g. inverted scroll / cmd+s after a premature done / visible submit
        button), or ``{"action":"guarded_block", ...}`` which the existing loops treat as an
        unknown no-op action for one step. With ``record_now=False`` the caller records the
        outcome itself (used by the unified-vision exec hook, which knows the exec result).
        """
        if obs is not None:
            self.observe(obs)
        obs = self.current_obs or Observation()
        na = normalize_action(act)
        auto_vary = bool(self.options.get("auto_vary", True))
        done_h = bool(self.options.get("done_heuristics", True))

        # ---- done claims -----------------------------------------------------
        if na.kind == "done":
            if self.runner == "native_app":
                # native loop's verify_ocr wrapper applies the heuristics with real OCR text
                return act, None
            if not done_h:
                if self.runner.startswith("unified_"):
                    self.done_deferred = True
                    return act, None
                dd = self.guard.done(independent_ok=None, obs=obs)
                if record_now:
                    self.guard.record(act, {"executed": True})
                return act, dd
            safe, reasons, dhints, _na = self.guard._assess_done(obs)
            if self.runner.startswith("unified_") and safe:
                # let the loop's run_verifier decide; the wrapper records the authoritative result
                self.done_deferred = True
                self.log.append({"t": "done_deferred_to_verifier", "step": self.guard.step_count, "reasons": reasons})
                return act, None
            dd = self.guard.done(independent_ok=None, obs=obs)
            if dd.accept:
                if record_now:
                    self.guard.record(act, {"executed": True})
                return act, dd
            self._record_claim_hint(dd)
            if auto_vary and dd.next_actions:
                repl = dict(dd.next_actions[0])
                label = repl.pop("_label", None)
                self.replaced += 1
                self.log.append({"t": "done_replaced", "step": self.guard.step_count, "to": repl,
                                 "label": label, "reasons": dd.reasons})
                if record_now:
                    self.guard.record(repl, {"executed": True, "guard_replaced": True})
                return repl, dd
            self.blocks += 1
            self.log.append({"t": "done_blocked", "step": self.guard.step_count, "reasons": dd.reasons})
            if record_now:
                self.guard.record_blocked(act, dd)
            return self._blocked_action(act, "done_rejected"), dd

        # ---- regular actions -------------------------------------------------
        dec = self.guard.decide(act, obs)
        if not dec.block:
            if record_now:
                self.guard.record(act, {"executed": True})
            return act, dec
        self._last_claim_hint = dec.hints[0] if dec.hints else ""
        self._claim_hint_step = self.guard.step_count
        if auto_vary:
            repl = dec.variation or (dec.suggested_actions[0] if dec.suggested_actions else None)
            if repl is not None:
                self.replaced += 1
                self.log.append({"t": "replaced", "step": self.guard.step_count,
                                 "from": na.key, "to": repl, "reason": dec.reason})
                if record_now:
                    self.guard.record(repl, {"executed": True, "guard_replaced": True})
                return repl, dec
        self.blocks += 1
        self.log.append({"t": "blocked", "step": self.guard.step_count, "key": na.key, "reason": dec.reason})
        if record_now:
            self.guard.record_blocked(act, dec)
        return self._blocked_action(act, dec.reason), dec

    def handle_vision_action(self, act: Any, obs_obj: dict | None = None) -> tuple[Any, Any]:
        """Vision-mode entry (unified_vision does not use parse_action)."""
        if obs_obj is not None and self.current_obs is None:
            self.observe_obs_obj(obs_obj)
        return self.handle_action(act, None)

    def note_done_verification(self, ok: bool) -> DoneDecision:
        """Called by the harness run_verifier wrapper for a real done-branch verification."""
        obs = self.current_obs or Observation()
        dd = self.guard.done(independent_ok=bool(ok), obs=obs)
        self.guard.record({"action": "done"}, {"executed": True, "verify_ok": bool(ok)})
        if not ok:
            self._record_claim_hint(dd)
            self.log.append({"t": "done_verifier_rejected", "step": self.guard.step_count,
                             "reasons": dd.reasons, "escalate": dd.escalate})
        else:
            self.log.append({"t": "done_verifier_ok", "step": self.guard.step_count})
        return dd

    def verify_internal_claim(self, ok: bool, ocr_texts: list[str] | None = None,
                              obs: Observation | None = None) -> DoneDecision | None:
        """Apply generic done heuristics to an internal OCR/substring success claim."""
        if not ok or not self.options.get("done_heuristics", True):
            return None
        obs = obs if obs is not None else (self.current_obs or Observation())
        dd = self.guard.verify_internal_claim(obs=obs, ocr_texts=ocr_texts)
        if not dd.accept:
            self._record_claim_hint(dd)
            self.log.append({"t": "internal_claim_blocked", "step": self.guard.step_count,
                             "reasons": dd.reasons, "escalate": dd.escalate})
        else:
            self.log.append({"t": "internal_claim_ok", "step": self.guard.step_count})
        return dd

    def record_external_result(self, act: Any, executed: bool, error: str = "", verify_ok: bool | None = None) -> None:
        if not executed:
            self.guard.record(act, {"executed": False, "error": error, "blocked": False})
        else:
            self.guard.record(act, {"executed": True, "error": error, "verify_ok": verify_ok})

    # ------------------------------------------------------------------ summary
    def summary(self) -> dict:
        s = self.guard.summary()
        s.update({
            "runner": self.runner, "backend": self.backend, "mode": self.mode,
            "adapter_blocks": self.blocks, "adapter_replaced": self.replaced,
            "adapter_log": self.log[-40:],
            "last_claim_hint": self._last_claim_hint,
        })
        return s


# --------------------------------------------------------------------------- installer
_STATE: dict[str, Any] = {"active": None, "in_poll": False, "patches": [], "installed": False, "env": None}


def active_session() -> GuardsSession | None:
    return _STATE.get("active")


def _log_patch(mod: Any, attr: str, orig: Any) -> None:
    _STATE["patches"].append((mod, attr, orig))


def _set_session(sess: GuardsSession | None) -> None:
    _STATE["active"] = sess


def _extract_arg(a: tuple, kw: dict, idx: int, name: str, default=None):
    if name in kw:
        return kw[name]
    if len(a) > idx:
        return a[idx]
    return default


def _wrap_runner(ert: Any, name: str, runner_name: str) -> bool:
    if not hasattr(ert, name):
        return False
    orig = getattr(ert, name)
    if getattr(orig, "_guards_v6_wrapped", False):
        return True

    def wrapper(*a, **kw):
        if _STATE.get("env") is not None and not is_enabled(_STATE["env"]):
            return orig(*a, **kw)
        task = _extract_arg(a, kw, 0, "task", {}) or {}
        backend = _extract_arg(a, kw, 1, "backend", "") or ""
        max_steps = _extract_arg(a, kw, 5, "max_steps", 0) or (task.get("max_steps") if isinstance(task, dict) else 0) or 20
        mode = kw.get("mode")
        if name == "run_unified_loop" and mode is None:
            mode = _extract_arg(a, kw, 9, "mode", "text")
        runner = runner_name
        if name == "run_unified_loop":
            runner = f"unified_{mode or 'text'}"
        sess = GuardsSession(
            goal=str(task.get("goal") or "") if isinstance(task, dict) else "",
            max_steps=int(max_steps or 20), runner=runner, backend=str(backend),
            mode=str(mode or ""), options=get_options(_STATE.get("env")),
        )
        prev = _STATE.get("active")
        _set_session(sess)
        try:
            res = orig(*a, **kw)
        finally:
            _set_session(prev)
        if isinstance(res, dict):
            try:
                res.setdefault("extra", {})
                if isinstance(res["extra"], dict):
                    res["extra"]["guards_v6"] = sess.summary()
            except Exception:  # noqa: BLE001
                pass
        return res

    wrapper._guards_v6_wrapped = True
    wrapper._guards_v6_orig = orig
    setattr(ert, name, wrapper)
    _log_patch(ert, name, orig)
    return True


def install(ert: Any = None, fast: Any = None, parse_mod: Any = None, app_mod: Any = None,
            env: dict | None = None) -> dict:
    """Install the opt-in adapter. No-op unless SKYDIVE_AGENT_GUARDS_V6 is truthy."""
    env = os.environ if env is None else env
    _STATE["env"] = env
    if not is_enabled(env):
        return {"enabled": False, "patched": [], "skipped": ["flag_disabled"]}
    if _STATE.get("installed"):
        return {"enabled": True, "patched": [f"{getattr(m,'__name__','?')}.{a}" for m, a, _ in _STATE["patches"]],
                "skipped": []}
    patched: list[str] = []
    skipped: list[str] = []

    # ---- resolve modules lazily (tests can inject fakes) -------------------
    if ert is None:
        try:
            import eval_real_tasks as ert  # type: ignore
        except Exception as e:  # noqa: BLE001
            skipped.append(f"eval_real_tasks:{type(e).__name__}")
            ert = None
    if fast is None:
        try:
            import real_mac_live_agent_fast as fast  # type: ignore
        except Exception as e:  # noqa: BLE001
            skipped.append(f"real_mac_live_agent_fast:{type(e).__name__}")
            fast = None
    if parse_mod is None:
        try:
            import real_mac_live_agent as parse_mod  # type: ignore
        except Exception as e:  # noqa: BLE001
            skipped.append(f"real_mac_live_agent:{type(e).__name__}")
            parse_mod = None
    if app_mod is None:
        try:
            import real_app_fast_agent as app_mod  # type: ignore
        except Exception as e:  # noqa: BLE001
            skipped.append(f"real_app_fast_agent:{type(e).__name__}")
            app_mod = None

    # ---- eval_real_tasks: runner lifecycle wrappers -------------------------
    if ert is not None:
        for fn, runner in (("run_unified_loop", "unified_text"), ("run_fast_safari", "fast_safari"),
                           ("run_native_app", "native_app"), ("run_plan_once", "plan_once")):
            if _wrap_runner(ert, fn, runner):
                patched.append(f"ert.{fn}")

        if hasattr(ert, "build_observation"):
            orig_build = ert.build_observation

            def build_wrapper(front, raw_front, cfg, sw, sh):
                obs_obj = orig_build(front, raw_front, cfg, sw, sh)
                sess = _STATE.get("active")
                if sess is None:
                    return obs_obj
                try:
                    obs_obj["front"] = front
                    sess.observe_obs_obj(obs_obj, front=front)
                    if sess.options.get("inject_hints", True) and sess.runner != "unified_vision":
                        hs = sess.hints()
                        if hs:
                            obs_obj["obs"] = sess.augment_text(str(obs_obj.get("obs") or ""), hs)
                except Exception:  # noqa: BLE001
                    pass
                return obs_obj

            build_wrapper._guards_v6_wrapped = True
            ert.build_observation = build_wrapper
            _log_patch(ert, "build_observation", orig_build)
            patched.append("ert.build_observation")

        if hasattr(ert, "exec_unified_action"):
            orig_exec = ert.exec_unified_action

            def exec_wrapper(act, obs_obj, ctx, exe):
                sess = _STATE.get("active")
                if sess is None or sess.runner != "unified_vision":
                    return orig_exec(act, obs_obj, ctx, exe)
                try:
                    if sess.current_obs is None:
                        sess.observe_obs_obj(obs_obj)
                    eff, dec = sess.handle_action(act, None, record_now=False)
                    na = normalize_action(eff if isinstance(eff, dict) else {})
                    if na.kind == "guarded_block":
                        reason = str(eff.get("reason") or "guard_blocked")
                        sess.guard.record_blocked(act, dec)
                        return {"executed": False, "simulated": False, "detail": "guard_blocked",
                                "error": f"guard_blocked:{reason}", "exec_ms": 0.0, "point": None,
                                "extra": {"guard_blocked": reason}}
                    er = orig_exec(eff, obs_obj, ctx, exe)
                    sess.record_external_result(eff, bool(er.get("executed")), er.get("error") or "")
                    return er
                except Exception:  # noqa: BLE001
                    return orig_exec(act, obs_obj, ctx, exe)

            exec_wrapper._guards_v6_wrapped = True
            ert.exec_unified_action = exec_wrapper
            _log_patch(ert, "exec_unified_action", orig_exec)
            patched.append("ert.exec_unified_action")

        if hasattr(ert, "verify_poll"):
            orig_poll = ert.verify_poll

            def poll_wrapper(*a, **kw):
                prev = _STATE.get("in_poll", False)
                _STATE["in_poll"] = True
                try:
                    return orig_poll(*a, **kw)
                finally:
                    _STATE["in_poll"] = prev

            poll_wrapper._guards_v6_wrapped = True
            ert.verify_poll = poll_wrapper
            _log_patch(ert, "verify_poll", orig_poll)
            patched.append("ert.verify_poll")

        if hasattr(ert, "run_verifier"):
            orig_ver = ert.run_verifier

            def verifier_wrapper(task, ctx):
                res = orig_ver(task, ctx)
                sess = _STATE.get("active")
                if (sess is not None and sess.runner.startswith("unified_")
                        and not _STATE.get("in_poll", False) and sess.options.get("done_heuristics", True)):
                    try:
                        sess.note_done_verification(bool(res.get("ok")))
                    except Exception:  # noqa: BLE001
                        pass
                return res

            verifier_wrapper._guards_v6_wrapped = True
            ert.run_verifier = verifier_wrapper
            _log_patch(ert, "run_verifier", orig_ver)
            patched.append("ert.run_verifier")

        if hasattr(ert, "vision_decide"):
            orig_vis = ert.vision_decide

            def vision_wrapper(task, history, provider, vision_ports, timeout, step):
                sess = _STATE.get("active")
                appended = 0
                if sess is not None and isinstance(history, list) and sess.options.get("inject_hints", True):
                    try:
                        hs = sess.hints()
                        for h in hs[:2]:
                            history.append(f"[Guard] {h}")
                            appended += 1
                    except Exception:  # noqa: BLE001
                        appended = 0
                try:
                    return orig_vis(task, history, provider, vision_ports, timeout, step)
                finally:
                    if appended:
                        try:
                            del history[-appended:]
                        except Exception:  # noqa: BLE001
                            pass

            vision_wrapper._guards_v6_wrapped = True
            ert.vision_decide = vision_wrapper
            _log_patch(ert, "vision_decide", orig_vis)
            patched.append("ert.vision_decide")

    # ---- fast module: ask_text hint injection + observation tracking --------
    if fast is not None and hasattr(fast, "ask_text"):
        orig_ask = fast.ask_text

        def ask_wrapper(messages, port, timeout=1.8, on_event=None):
            sess = _STATE.get("active")
            if (sess is None or not sess.options.get("inject_hints", True)
                    or sess.runner.startswith("unified_") or not isinstance(messages, list)):
                return orig_ask(messages, port, timeout=timeout, on_event=on_event)
            try:
                obs_text = ""
                for m in reversed(messages):
                    if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str):
                        obs_text = m["content"]
                        break
                if "Screen:" not in obs_text and "Front:" not in obs_text:
                    return orig_ask(messages, port, timeout=timeout, on_event=on_event)
                front_default = "Safari" if sess.runner == "fast_safari" else ""
                sess.observe_text(obs_text, front=front_default)
                hs = sess.hints()
                if hs:
                    new_msgs = [dict(m) if isinstance(m, dict) else m for m in messages]
                    for m in reversed(new_msgs):
                        if isinstance(m, dict) and m.get("role") == "user":
                            m["content"] = sess.augment_text(str(m.get("content") or ""), hs)
                            break
                    sess.hint_calls += 1
                    messages = new_msgs
            except Exception:  # noqa: BLE001
                pass
            return orig_ask(messages, port, timeout=timeout, on_event=on_event)

        ask_wrapper._guards_v6_wrapped = True
        fast.ask_text = ask_wrapper
        _log_patch(fast, "ask_text", orig_ask)
        patched.append("fast.ask_text")

    # ---- parse_action: action decision choke point (fast/native/unified text) ----
    if parse_mod is not None and hasattr(parse_mod, "parse_action"):
        orig_parse = parse_mod.parse_action

        def parse_wrapper(text):
            act = orig_parse(text)
            sess = _STATE.get("active")
            if act is None or sess is None or sess.current_obs is None:
                return act
            if not (sess.runner.startswith("unified_") or sess.runner in ("fast_safari", "native_app")):
                return act
            try:
                eff, _dec = sess.handle_action(act, None)
                return eff
            except Exception:  # noqa: BLE001
                return act

        parse_wrapper._guards_v6_wrapped = True
        parse_mod.parse_action = parse_wrapper
        _log_patch(parse_mod, "parse_action", orig_parse)
        patched.append("parse.parse_action")

    # ---- native internal OCR verifier: done heuristics --------------------------
    if app_mod is not None and hasattr(app_mod, "verify_ocr"):
        orig_vocr = app_mod.verify_ocr

        def vocr_wrapper(win, expect_re, out_dir):
            ok, otexts = orig_vocr(win, expect_re, out_dir)
            sess = _STATE.get("active")
            if ok and sess is not None and sess.runner == "native_app":
                try:
                    dd = sess.verify_internal_claim(True, ocr_texts=list(otexts or []))
                    if dd is not None and not dd.accept:
                        return False, otexts
                except Exception:  # noqa: BLE001
                    pass
            return ok, otexts

        vocr_wrapper._guards_v6_wrapped = True
        app_mod.verify_ocr = vocr_wrapper
        _log_patch(app_mod, "verify_ocr", orig_vocr)
        patched.append("app.verify_ocr")

    _STATE["installed"] = True
    return {"enabled": True, "patched": patched, "skipped": skipped}


def uninstall() -> dict:
    """Restore every patched attribute (used by tests and callers that stop guarding)."""
    restored = []
    for mod, attr, orig in reversed(_STATE.get("patches") or []):
        try:
            setattr(mod, attr, orig)
            restored.append(f"{getattr(mod, '__name__', '?')}.{attr}")
        except Exception:  # noqa: BLE001
            pass
    _STATE["patches"] = []
    _STATE["installed"] = False
    _STATE["active"] = None
    _STATE["in_poll"] = False
    return {"restored": restored}


if __name__ == "__main__":
    print(json.dumps({"flag": ENV_FLAG, "enabled": is_enabled(), "options": get_options()}, indent=1))