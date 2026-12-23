#!/usr/bin/env python3
"""agent_guards_v6 — general, stdlib-only recovery / long-horizon guards for GUI agents.

Purpose (v6, derived from measured v5 real-task failures — see v6_failure_analysis.md):
  * progress / state signature tracking that survives volatile timestamps and renumbered ids;
  * loop breaker with action variation / replan triggers (repeat, periodic cycle, oscillation,
    scroll-no-op, app-already-front, invalid_id streak, stagnation);
  * stricter done-verification heuristics when only an internal/substring verifier is available
    (save / submit / exact-text replacement / arithmetic / code-entity / rejected-done rules);
  * cross-app handoff + context memory (recent actions/outcomes, remembered entities, typed text);
  * max-step budget + recovery planner hooks (action budget, replan decision, plan validation).

Design rules:
  * Pure stdlib, no I/O, no sleeping, deterministic: usable from the real loops and from tests.
  * No task ids / fixture names / blind-specific constants: every rule is driven by generic
    observation state, action history and goal text patterns.
  * Never raises on malformed inputs: actions/observations may come from models or logs.
  * Opt-in only: the existing harness is NOT imported or modified here. The companion
    `agent_guards_v6_adapter.py` wires this module into the existing loops behind
    `SKYDIVE_AGENT_GUARDS_V6=1` and leaves default behavior unchanged.

Quick usage (controller-agnostic)::

    g = AgentGuardsV6(goal=goal, max_steps=max_steps, mode="text")
    obs0 = Observation(front=..., url=..., elements=..., texts=...)  # or Observation.from_obs_obj(obs_obj)
    g.observe(obs0)
    dec = g.decide(action, obs0, step_index=k)
    if dec.block:
        ...  # skip the action, feed dec.hints to the model, call g.record_blocked(action, dec)
    else:
        outcome = execute(action)
        g.record(action, outcome, obs_after=next_obs)
    dd = g.done(independent_ok=verifier_ok)     # or independent_ok=None -> heuristics
"""
from __future__ import annotations

import ast
import collections
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

__all__ = [
    "GuardConfig", "Observation", "NormalizedAction", "ActionDecision", "DoneDecision",
    "BudgetPlan", "GoalRequirements", "ContextMemory", "AgentGuardsV6",
    "normalize_action", "normalize_text", "normalize_url", "canonical_app",
    "state_signature", "detect_cycle", "extract_entities", "parse_goal_requirements",
    "extract_arithmetic", "guard_config_from_env",
]

# --------------------------------------------------------------------------- text / value normalisation
_VOLATILE_PATTERNS = [
    (re.compile(r"skydive_ts=\d+"), "skydive_ts=<ts>"),
    (re.compile(r"\b\d+\s+(?:second|minute|hour|day|month|year)s?\s+ago\b", re.I), "<ago>"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?\b"), "<datetime>"),
]
_URL_QUERY = re.compile(r"[?#].*$")
_WS = re.compile(r"\s+")
_ADVICE_LINE = re.compile(r"^\s*(?:Guard|Experience|Note|Video)\s*:", re.I)
_NEXT_ACTION_TAIL = re.compile(r"Next action\?\s*JSON only\.?\s*$", re.I)
_ELEMENT_ID_PREFIX = re.compile(r"^\s*\d+:", re.M)


def normalize_text(s: Any, limit: int | None = None) -> str:
    """Collapse whitespace and neutralise volatile tokens (timestamps, relative times)."""
    if s is None:
        return ""
    out = str(s)
    if limit is not None:
        out = out[:limit]
    for pat, repl in _VOLATILE_PATTERNS:
        out = pat.sub(repl, out)
    out = _WS.sub(" ", out).strip()
    return out


def normalize_url(u: Any) -> str:
    if not u:
        return ""
    s = str(u).strip()
    s = _URL_QUERY.sub("", s)
    return normalize_text(s)


def canonical_app(name: Any) -> str:
    s = str(name or "").strip()
    low = s.lower()
    if not low:
        return ""
    if "safari" in low:
        return "Safari"
    if "calc" in low or "计算" in s:
        return "Calculator"
    if "textedit" in low or "text edit" in low:
        return "TextEdit"
    if "note" in low or "备忘录" in s:
        return "Notes"
    if "chrome" in low:
        return "Chrome"
    # keep short product names readable (e.g. "Finder")
    return s[:24]


def normalize_observation_text(text: str) -> str:
    """Normalise a raw observation prompt for signatures (drop advice lines & element ids)."""
    lines = []
    for ln in str(text or "").splitlines():
        if _ADVICE_LINE.match(ln):
            continue
        ln = _NEXT_ACTION_TAIL.sub("", ln).rstrip()
        if not ln.strip():
            continue
        lines.append(_ELEMENT_ID_PREFIX.sub("id:", ln))
    return normalize_text("\n".join(lines), 4000)


# --------------------------------------------------------------------------- Observation
def _elem_tuple(e: Any) -> tuple | None:
    """Normalise an Element-like object / dict / tuple into (id, role, text, sel, chk, value, focused)."""
    try:
        if isinstance(e, dict):
            return (
                e.get("id", e.get("element_id")),
                str(e.get("role") or "").lower(),
                normalize_text(e.get("text") or "", 120),
                bool(e.get("selected", False)),
                bool(e.get("checked", False)),
                normalize_text(e.get("value") or "", 80),
                bool(e.get("focused", False)),
            )
        if isinstance(e, (tuple, list)) and len(e) >= 3:
            t = list(e) + [None] * (7 - len(e))
            return (
                t[0], str(t[1] or "").lower(), normalize_text(t[2] or "", 120),
                bool(t[3]) if t[3] is not None else False,
                bool(t[4]) if t[4] is not None else False,
                normalize_text(t[5] or "", 80),
                bool(t[6]) if t[6] is not None else False,
            )
        return (
            getattr(e, "id", getattr(e, "element_id", None)),
            str(getattr(e, "role", "") or "").lower(),
            normalize_text(getattr(e, "text", "") or "", 120),
            bool(getattr(e, "selected", False)),
            bool(getattr(e, "checked", False)),
            normalize_text(getattr(e, "value", "") or "", 80),
            bool(getattr(e, "focused", False)),
        )
    except Exception:  # noqa: BLE001 — observation objects may be partial
        return None


def normalize_elements(elements: Iterable) -> tuple[tuple, ...]:
    out = []
    for e in elements or ():
        t = _elem_tuple(e)
        if t is not None:
            out.append(t)
    return tuple(out)


@dataclass
class Observation:
    """One screen observation. Construct from components, from an existing obs_obj dict, or from
    a logged state snapshot / observation string."""

    front: str = ""
    url: str = ""
    text: str = ""
    elements: tuple = ()
    texts: tuple = ()
    state: dict | None = None
    sig: str | None = None
    source: str = ""

    def __post_init__(self):
        self.front = canonical_app(self.front)
        self.url = normalize_url(self.url)
        self.elements = normalize_elements(self.elements)
        self.texts = tuple(normalize_text(x, 240) for x in (self.texts or ()) if str(x or "").strip())
        if self.state is not None and not isinstance(self.state, dict):
            self.state = None

    # ---- constructors -----------------------------------------------------
    @classmethod
    def from_obs_obj(cls, obs_obj: dict, front: str | None = None) -> "Observation":
        """Build from eval_real_tasks.build_observation() output (unified loop) or a compatible dict."""
        if not isinstance(obs_obj, dict):
            return cls(text=str(obs_obj or ""))
        return cls(
            front=front if front is not None else str(obs_obj.get("front") or ""),
            url=str(obs_obj.get("url") or ""),
            text=str(obs_obj.get("obs") or obs_obj.get("text") or ""),
            elements=tuple(obs_obj.get("els") or obs_obj.get("elements") or ()),
            texts=tuple(obs_obj.get("texts") or ()),
            state=obs_obj.get("state") if isinstance(obs_obj.get("state"), dict) else None,
            source="obs_obj",
        )

    @classmethod
    def from_state(cls, state: dict | None, front: str = "", source: str = "state") -> "Observation":
        st = state if isinstance(state, dict) else {}
        return cls(
            front=front or "",
            url=str(st.get("url") or ""),
            text=str(st.get("text") or ""),
            texts=tuple(
                [str(st.get("status") or "")] + [str(x) for x in (st.get("text") or "").split("\n")[:12]]
            ),
            state=st if st else None,
            source=source,
        )

    @classmethod
    def from_text(cls, text: str, front: str = "", url: str = "", source: str = "text") -> "Observation":
        return cls(front=front, url=url, text=str(text or ""), source=source)

    # ---- derived text -----------------------------------------------------
    def state_text(self) -> str:
        """Flattened verifier/state text (status + body + eval values)."""
        if not isinstance(self.state, dict):
            return ""
        st = self.state
        parts = [str(st.get("status") or ""), str(st.get("title") or ""), str(st.get("text") or "")]
        ev = st.get("eval")
        if isinstance(ev, dict):
            parts.append(json.dumps(ev, ensure_ascii=False, sort_keys=True))
        return normalize_text(" ".join(parts), 8000)

    def visible_text(self) -> str:
        """All text the agent can currently see (elements + state lines + state + raw obs text)."""
        parts = []
        for _, _, t, _, _, v, _ in self.elements:
            if t:
                parts.append(t)
            if v:
                parts.append(v)
        parts.extend(self.texts)
        st = self.state_text()
        if st:
            parts.append(st)
        if self.text:
            parts.append(normalize_observation_text(self.text))
        return normalize_text(" ".join(parts), 12000)

    def element_labels(self) -> list[tuple[Any, str, str]]:
        return [(eid, role, text) for eid, role, text, *_ in self.elements if text]


# --------------------------------------------------------------------------- state signature
def state_signature(obs: Observation | dict | str | None) -> str:
    """Stable hash of the observable UI state.

    Ignores volatile tokens (timestamps, "N minutes ago", URL query strings) and element ids
    (which renumber across DOM updates) so that a real progress step is required to change it.
    """
    if obs is None:
        return ""
    if isinstance(obs, str):
        return hashlib.sha1(normalize_observation_text(obs).encode("utf-8", "ignore")).hexdigest()[:16]
    if isinstance(obs, dict):
        obs = Observation.from_obs_obj(obs)
    if not isinstance(obs, Observation):
        return ""
    if obs.sig:
        return str(obs.sig)
    has_info = bool(obs.front or obs.url or obs.state or obs.elements or obs.texts or obs.text)
    if not has_info:
        return ""
    parts = [f"front={canonical_app(obs.front)}", f"url={normalize_url(obs.url)}"]
    if isinstance(obs.state, dict):
        st = obs.state
        ev = st.get("eval")
        try:
            ev_s = json.dumps(ev, sort_keys=True, ensure_ascii=False) if isinstance(ev, dict) else ""
        except Exception:  # noqa: BLE001
            ev_s = ""
        parts.append("state=" + "|".join([
            normalize_url(st.get("url") or ""),
            normalize_text(st.get("title") or "", 120),
            normalize_text(st.get("status") or "", 200),
            ev_s[:800],
            normalize_text(st.get("text") or "", 1200),
        ]))
    if obs.elements:
        parts.append("els=" + "|".join(
            f"{role}:{text[:90]}:{int(sel)}{int(chk)}:{value[:50]}"
            for _, role, text, sel, chk, value, _ in obs.elements
        ))
    if obs.texts:
        parts.append("texts=" + "|".join(x[:160] for x in obs.texts[:12]))
    if not obs.elements and not obs.texts and not obs.state and obs.text:
        parts.append("text=" + normalize_observation_text(obs.text))
    return hashlib.sha1("\n".join(parts).encode("utf-8", "ignore")).hexdigest()[:16]


# --------------------------------------------------------------------------- action normalisation
def canon_id(v: Any) -> Any:
    try:
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return int(v)
        s = str(v).strip()
        if re.fullmatch(r"-?\d+", s):
            return int(s)
        return s
    except Exception:  # noqa: BLE001
        return v


@dataclass
class NormalizedAction:
    kind: str = "unknown"
    key: str = "unknown"
    target: str = ""
    text: str = ""
    key_name: str = ""
    dy: float | None = None
    el_id: Any = None
    app: str = ""
    raw: dict = field(default_factory=dict)


def normalize_action(action: Any) -> NormalizedAction:
    """Normalise a model/controller action dict into (kind, stable repetition key, fields)."""
    if isinstance(action, NormalizedAction):
        return action
    if not isinstance(action, dict) or not action:
        return NormalizedAction()
    a = dict(action)
    kind = str(a.get("action") or "").strip().lower()
    if not kind and ("x" in a and "y" in a):
        kind = "click"
    if kind == "click":
        eid = a.get("id", a.get("element_id"))
        if eid is not None:
            cid = canon_id(eid)
            return NormalizedAction(kind="click", key=f"click:id={cid}", el_id=cid,
                                    target=str(a.get("target") or ""), raw=a)
        try:
            x = round(float(a.get("x", 0)) / 10.0) * 10
            y = round(float(a.get("y", 0)) / 10.0) * 10
        except Exception:  # noqa: BLE001
            x = y = 0.0
        return NormalizedAction(kind="click", key=f"click:xy={x:.0f},{y:.0f}", target=str(a.get("target") or ""), raw=a)
    if kind == "vision_click":
        tgt = str(a.get("target") or "")
        return NormalizedAction(kind="vision_click", key=f"vision_click:{tgt[:60]}", target=tgt, raw=a)
    if kind == "type":
        txt = str(a.get("text") if a.get("text") is not None else (a.get("value") or ""))
        return NormalizedAction(kind="type", key=f"type:{txt[:80]}", text=txt, target=str(a.get("target") or ""), raw=a)
    if kind == "key":
        k = str(a.get("key") if a.get("key") is not None else (a.get("value") or "")).strip().lower()
        return NormalizedAction(kind="key", key=f"key:{k}", key_name=k, raw=a)
    if kind == "scroll":
        try:
            dy = float(a.get("dy", -600))
        except Exception:  # noqa: BLE001
            dy = -600.0
        direction = "down" if dy < 0 else ("up" if dy > 0 else "flat")
        return NormalizedAction(kind="scroll", key=f"scroll:{direction}:{abs(dy):.0f}", dy=dy, raw=a)
    if kind == "app":
        app = canonical_app(a.get("name") or a.get("app") or a.get("target") or "")
        return NormalizedAction(kind="app", key=f"app:{app}", app=app, raw=a)
    if kind == "menu":
        tgt = str(a.get("text") or "")
        return NormalizedAction(kind="menu", key=f"menu:{tgt[:60]}", target=tgt, raw=a)
    if kind == "done":
        return NormalizedAction(kind="done", key="done", raw=a)
    return NormalizedAction(kind=kind or "unknown", key=f"{kind}:{json.dumps(a, sort_keys=True, ensure_ascii=False)[:60]}", raw=a)


def detect_cycle(keys: list[str], max_period: int = 4, min_reps: int = 2) -> tuple[int, list[str]] | None:
    """Return (period, block) if the tail of ``keys`` is a periodic cycle with >= min_reps repeats.

    A period block must contain at least two distinct actions (pure repeats are handled as
    consecutive-identical loops, not cycles)."""
    n = len(keys)
    if n < 4:
        return None
    best: tuple[int, int, list[str]] | None = None
    for p in range(2, max_period + 1):
        if n < p * min_reps:
            continue
        tail = keys[n - p * min_reps:]
        block = tail[:p]
        if len(set(block)) < 2:
            continue
        reps = len(tail) // p
        ok = all(tail[i] == block[i % p] for i in range(len(tail)))
        if ok:
            # extend backwards to count additional full repetitions
            start = n - len(tail)
            while start - p >= 0 and keys[start - p:start] == block:
                start -= p
                reps += 1
            if best is None or reps > best[0] or (reps == best[0] and p < best[1]):
                best = (reps, p, block)
    if best is None:
        return None
    return best[1], best[2]


# --------------------------------------------------------------------------- entity extraction
_ENTITY_PATTERNS = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("url", re.compile(r"https?://[^\s\"'<>]+")),
    ("code", re.compile(r"\b[A-Z]{2,6}[-_]\d{3,6}\b")),
    ("alnum_code", re.compile(r"\b[A-Z]{2,5}\d{3,6}\b")),
    ("money", re.compile(r"\b\d+(?:[.,]\d+)?\s?(?:USD|EUR|GBP|CNY|RMB|元)\b")),
    ("quoted", re.compile(r"[\"“'‘]([^\"”'’]{2,80})[\"”'’]")),
    ("number", re.compile(r"(?<![\w.-])\d{3,6}(?![\w.-])")),
]


def extract_entities(text: Any) -> list[tuple[str, str]]:
    """Extract remembered-entity candidates (codes, emails, amounts, URLs, quoted strings, numbers)."""
    s = str(text or "")
    if not s:
        return []
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, value: str):
        v = normalize_text(value, 120)
        if not v or len(v) < 2:
            return
        k = (kind, v)
        if k in seen:
            return
        seen.add(k)
        found.append(k)

    for kind, pat in _ENTITY_PATTERNS:
        for m in pat.finditer(s):
            if kind == "quoted":
                add(kind, m.group(1))
            else:
                add(kind, m.group(0))
    return found


# --------------------------------------------------------------------------- goal requirements
_ARITH_OPS = r"[×xX*÷/+\-−]"
_ARITH_EXPR = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?(?:\s*" + _ARITH_OPS + r"\s*\d+(?:\.\d+)?){1,8})(?![\w.])"
)
_CALC_CUE = re.compile(r"\b(calculate|compute|evaluate|what is|result of)\b", re.I)


def _eval_arith(expr: str) -> float | None:
    tr = expr.replace("×", "*").replace("÷", "/").replace("−", "-").replace("x", "*").replace("X", "*")
    tr = re.sub(r"\s+", "", tr)
    # bare '-' between digits is a minus only when spaced in source; the regex already required an op
    if not re.fullmatch(r"[0-9+\-*/.()]+", tr):
        return None
    try:
        node = ast.parse(tr, mode="eval")
    except Exception:  # noqa: BLE001
        return None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = ev(n.operand)
            return v if isinstance(n.op, ast.UAdd) else -v
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if b == 0:
                raise ZeroDivisionError
            return a / b
        raise ValueError("unsupported node")

    try:
        val = ev(node)
    except Exception:  # noqa: BLE001
        return None
    return val


def _fmt_number(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.4f}".rstrip("0").rstrip(".")


def extract_arithmetic(goal: str) -> dict | None:
    """Extract a simple arithmetic expression the goal asks the agent to compute (generic)."""
    g = str(goal or "")
    if not g:
        return None
    for m in _ARITH_EXPR.finditer(g):
        expr = m.group(1).strip()
        # need either a calculation cue, or a strong operator (× or ÷) to avoid dates/codes
        if not (_CALC_CUE.search(g) or ("×" in expr) or ("÷" in expr)):
            continue
        if re.fullmatch(r"\d{4}\s*[-−]\s*\d{2}", expr):  # date-like
            continue
        val = _eval_arith(expr)
        if val is None:
            continue
        return {"expr": expr, "value": val, "display": _fmt_number(val)}
    return None


@dataclass
class GoalRequirements:
    """Generic requirement cues parsed from the natural-language goal."""

    raw: str = ""
    exact_text: str | None = None
    exact_is_template: bool = False
    must_replace: bool = False
    requires_save: bool = False
    requires_submit: bool = False
    submit_cues: tuple = ()
    arithmetic: dict | None = None
    expected_entities: tuple = ()
    code_entities: tuple = ()
    mentions_wait: bool = False
    expected_status: str | None = None


_SUBMIT_CUE_WORDS = (
    "submit", "confirm", "post", "approve", "send", "finish", "create", "apply", "export",
    "acknowledge", "place order", "checkout", "check out", "continue", "next", "save",
    "press enter", "click go", "click search", "reset", "sign in", "log in", "export selected",
    "complete", "log in", "search",
)
_SUBMIT_RE = re.compile(
    r"(submit|confirm|post|approve|send|finish|create|apply|export|acknowledge|escalate|add to|"
    r"place order|checkout|check out|continue|next|save|press enter|click go|\bgo!|search|reset|"
    r"sign in|log in|complete|equals|等于|提交|确定|完成)",
    re.I,
)
_SUCCESS_MARKERS = re.compile(
    r"\b(submitted|posted|approved|saved|completed|complete|success|successfully|acknowledged|"
    r"confirmed|sent|done|finished|created|updated|exported|welcome|signed in|logged in|"
    r"adjustment posted|request submitted|code sent|reset code)\b",
    re.I,
)
_ERROR_MARKERS = re.compile(
    r"(?:status\s*:\s*error|^\s*error\b|\berror:|\binvalid\b|\brequired\b|\bnot found\b|\bfailed\b|"
    r"\bmissing\b|\bplease (?:enter|select|check|choose|fill)\b|\bcannot\b|\bdenied\b|\btry again\b|"
    r"\bincorrect\b|\bwrong\b)",
    re.I,
)


_EXAMPLE_PAREN = re.compile(r"\((?:for example|e\.g\.|such as|for instance)[^)]*\)", re.I)
_EXAMPLE_TAIL = re.compile(r"\s*(?:—|--|;)\s*(?:for example|e\.g\.|such as|for instance)\b.*$", re.I | re.S)


def strip_example_clauses(goal: str) -> str:
    """Remove illustrative example clauses from a goal (they mention placeholder codes)."""
    core = _EXAMPLE_PAREN.sub(" ", str(goal or ""))
    core = _EXAMPLE_TAIL.sub(" ", core)
    return core
_EXACT_PATS = [
    re.compile(r"exactly\s*[:：]\s*[\"“'‘`]?([^\"”'’`\n]+?)[\"”'’`]?\s*(?:\.\s|\.$|\n|$)", re.I),
    re.compile(r"exactly\s+[\"“'‘`]([^\"”'’`\n]+)[\"”'’`]", re.I),
    re.compile(r"replace\s+(?:all\s+)?(?:existing\s+)?text\s+with\s+[\"“'‘`]?([^\"”'’`\n]+?)[\"”'’`]?\s*(?:\.\s|\.$|\n|$)", re.I),
]


def _clean_exact(val: str) -> str | None:
    val = str(val or "")
    val = re.split(r"\s*\((?:for example|e\.g\.|such as|for instance)", val, flags=re.I)[0]
    val = val.strip().strip("\"'“”‘’`").strip()
    val = re.sub(r"\s+", " ", val).rstrip(".,;:")
    return val if 2 <= len(val) <= 160 else None


def _extract_exact_text(goal: str) -> str | None:
    g = str(goal or "")
    if not g:
        return None
    for pat in _EXACT_PATS:
        m = pat.search(g)
        if m:
            val = _clean_exact(m.group(1))
            if val:
                return val
    return None


def _is_template_exact(exact: str | None) -> bool:
    if not exact:
        return False
    return bool(re.search(r"<[^>]{2,40}>|\{[a-zA-Z_][a-zA-Z0-9_]*\}", exact))


def exact_text_pattern(exact: str) -> re.Pattern:
    """Turn an exact-text template like 'BOOKING <that code> CONFIRMED' into a fullmatch regex."""
    pieces = re.split(r"(<[^>]{2,40}>|\{[a-zA-Z_][a-zA-Z0-9_]*\})", exact)
    out = []
    for p in pieces:
        if not p:
            continue
        if re.fullmatch(r"<[^>]{2,40}>|\{[a-zA-Z_][a-zA-Z0-9_]*\}", p):
            out.append(".+?")
        else:
            out.append(re.escape(p))
    return re.compile("^" + "".join(out) + "$")


def _extract_expected_status(goal: str) -> str | None:
    """Generic extractor for 'STATUS: <UPPER CASE STATUS WORDS> ...' goal specs."""
    m = re.search(r"STATUS:\s*([^\n]{1,100})", str(goal or ""))
    if not m:
        return None
    cap = m.group(1).strip().strip("\"“'‘`")
    words = re.findall(r"[A-Za-z0-9<>{}_\-]+", cap)
    out: list[str] = []
    for w in words:
        if re.fullmatch(r"[A-Z][A-Z_]{3,}", w):  # all-caps words >=4 chars, no digits
            out.append(w)
            if len(out) >= 2:
                break
        else:
            break
    return " ".join(out) if out else None


def parse_goal_requirements(goal: str) -> GoalRequirements:
    g = str(goal or "")
    low = g.lower()
    core = strip_example_clauses(g)  # drop "(for example ...)" / "— for example: ..." distractors
    exact = _extract_exact_text(g)
    must_replace = bool(re.search(r"\b(replace all|replace existing|replace the (?:existing )?text|overwrite|clear all)\b", low))
    requires_save = bool(
        re.search(r"\b(cmd\s*\+\s*s|command\s*[- ]\s*s|press (?:command|cmd)[- ]s)\b", low)
        or ("save" in low and any(w in low for w in ("document", "file", "note", "memo", "press", "cmd", "command")))
    )
    cues = tuple(w for w in _SUBMIT_CUE_WORDS if w in low)
    requires_submit = bool(cues) or bool(_SUBMIT_RE.search(g))
    ents = tuple(extract_entities(core))
    codes = [(kind, val) for kind, val in ents if kind in ("code", "alnum_code")]
    arith = extract_arithmetic(g)
    mentions_wait = bool(re.search(r"\bwait (?:until|for)\b", low))
    return GoalRequirements(
        raw=g, exact_text=exact, exact_is_template=_is_template_exact(exact),
        must_replace=must_replace, requires_save=requires_save,
        requires_submit=requires_submit, submit_cues=cues, arithmetic=arith,
        expected_entities=ents, code_entities=tuple(codes), mentions_wait=mentions_wait,
        expected_status=_extract_expected_status(g),
    )


def _contains_number(text: str, display: str) -> bool:
    if not display:
        return False
    pat = r"(?<![\d.])" + re.escape(display) + r"(?:\.0+)?(?![\d.])"
    return bool(re.search(pat, str(text or "")))


# --------------------------------------------------------------------------- config
@dataclass
class GuardConfig:
    """Tunable, general guard thresholds. All defaults are domain-agnostic."""

    # loop breaker
    no_new_state_window: int = 4          # stagnant steps before hints/replan pressure
    no_new_state_limit: int = 7           # stagnant steps before only untried actions are allowed
    no_new_state_hard_limit: int = 12     # stagnant steps before escalate/abort recommendation
    cycle_min_reps: int = 2               # ABAB / ABCABC detection
    scroll_same_dir_limit: int = 2        # consecutive same-direction no-op scrolls before blocking
    app_already_front_block: bool = True
    absolute_action_cap: int = 10         # same action total attempts in one episode (non-scroll)
    scroll_absolute_cap: int = 14
    escalate_after_blocks: int = 3        # consecutive guard blocks of one action => escalate
    # done heuristics
    done_fail_limit: int = 2              # rejected done -> force replan
    done_hard_limit: int = 3              # rejected done streak -> escalate
    done_streak_reset_on_new_state: bool = True
    # budget
    budget_soft_fraction: float = 0.7
    budget_finalize_fraction: float = 0.35
    plan_reserve_actions: int = 2
    # replay / debugging
    debug: bool = False


def guard_config_from_env(env: dict | None = None, **overrides) -> GuardConfig:
    env = os.environ if env is None else env
    cfg = GuardConfig()
    mapping = {
        "SKYDIVE_GUARDS_V6_NO_PROGRESS": ("no_new_state_window", int),
        "SKYDIVE_GUARDS_V6_NO_PROGRESS_LIMIT": ("no_new_state_limit", int),
        "SKYDIVE_GUARDS_V6_NO_PROGRESS_HARD": ("no_new_state_hard_limit", int),
        "SKYDIVE_GUARDS_V6_DONE_FAIL_LIMIT": ("done_fail_limit", int),
        "SKYDIVE_GUARDS_V6_DONE_HARD_LIMIT": ("done_hard_limit", int),
        "SKYDIVE_GUARDS_V6_ESCALATE_BLOCKS": ("escalate_after_blocks", int),
        "SKYDIVE_GUARDS_V6_ACTION_CAP": ("absolute_action_cap", int),
        "SKYDIVE_GUARDS_V6_SCROLL_CAP": ("scroll_absolute_cap", int),
        "SKYDIVE_GUARDS_V6_DEBUG": ("debug", lambda v: str(v).lower() in ("1", "true", "yes", "on")),
    }
    for k, (attr, conv) in mapping.items():
        v = env.get(k)
        if v is not None:
            try:
                setattr(cfg, attr, conv(v))
            except Exception:  # noqa: BLE001
                pass
    for k, v in overrides.items():
        if hasattr(cfg, k) and v is not None:
            setattr(cfg, k, v)
    return cfg


# --------------------------------------------------------------------------- context memory
@dataclass
class MemoryEntry:
    value: str
    kind: str
    first_step: int = 0
    last_step: int = 0
    app: str = ""
    count: int = 1


class ContextMemory:
    """Cross-app handoff + context memory: recent actions/outcomes, typed text, remembered entities."""

    def __init__(self, goal: str = "", capacity: int = 16):
        self.goal = str(goal or "")
        self.current_app = ""
        self.app_history: list[tuple[int, str, str]] = []
        self.entities: dict[str, MemoryEntry] = {}
        self.actions: collections.deque = collections.deque(maxlen=capacity)
        self.typed: list[tuple[int, str, str]] = []
        self.notes: collections.deque = collections.deque(maxlen=8)
        self._handoff_pending: str = ""

    # ---- app tracking -----------------------------------------------------
    def set_app(self, app: str, step: int = 0) -> str:
        """Record the current front app; returns a handoff brief when the app changed."""
        new = canonical_app(app)
        if not new:
            return ""
        prev = self.current_app
        if new != prev:
            if prev:
                self.app_history.append((step, prev, new))
                self._handoff_pending = self.handoff_brief(prev, new, step=step)
            self.current_app = new
        return self._handoff_pending if (prev and prev != new) else ""

    def take_handoff(self) -> str:
        h = self._handoff_pending
        self._handoff_pending = ""
        return h

    def handoff_brief(self, from_app: str, to_app: str, step: int = 0, max_chars: int = 260) -> str:
        ents = self.entities_for_app(from_app)
        acts = [a for a in self.actions if canonical_app(a.get("app", "")) == canonical_app(from_app)][-4:]
        bits = [f"Handoff {from_app} -> {to_app} (step {step})."]
        if ents:
            bits.append("Remembered from " + from_app + ": " + ", ".join(ents[:6]) + ".")
        if acts:
            bits.append("Recent: " + "; ".join(
                f"{a.get('key')}({'ok' if a.get('executed') else 'err'})" for a in acts) + ".")
        if self.goal:
            bits.append("Goal: " + normalize_text(self.goal, 140))
        return normalize_text(" ".join(bits), max_chars)

    def entities_for_app(self, app: str) -> list[str]:
        ca = canonical_app(app)
        vals = [e.value for e in self.entities.values() if (not e.app or not ca or canonical_app(e.app) == ca)]
        # most recent first
        vals.sort(key=lambda v: -self.entities[v].last_step)
        return vals

    # ---- entities ---------------------------------------------------------
    def remember_entity(self, value: str, kind: str = "explicit", step: int = 0, app: str = "") -> None:
        v = normalize_text(value, 120)
        if not v or len(v) < 2:
            return
        app_c = canonical_app(app) or self.current_app
        ent = self.entities.get(v)
        if ent is None:
            self.entities[v] = MemoryEntry(value=v, kind=kind, first_step=step, last_step=step, app=app_c)
        else:
            ent.last_step = step
            ent.count += 1
            if app_c:
                ent.app = app_c
        if len(self.entities) > 64:
            oldest = min(self.entities.values(), key=lambda e: e.last_step)
            self.entities.pop(oldest.value, None)

    def remember_from_text(self, text: str, step: int = 0, app: str = "") -> list[tuple[str, str]]:
        ents = extract_entities(text)
        for kind, val in ents:
            # numbers only remembered from state/eval/typed text, not from long free prose
            if kind == "number" and len(str(text or "")) > 600:
                continue
            self.remember_entity(val, kind=kind, step=step, app=app)
        return ents

    def remember_typed(self, text: str, step: int = 0, app: str = "") -> None:
        t = normalize_text(text, 200)
        if t:
            self.typed.append((step, t, canonical_app(app) or self.current_app))
            self.remember_from_text(t, step=step, app=app)
            if len(self.typed) > 40:
                self.typed = self.typed[-40:]

    def remember_action(self, na: NormalizedAction, outcome: dict | None = None, step: int = 0, app: str = "") -> None:
        outcome = outcome or {}
        self.actions.append({
            "step": step,
            "kind": na.kind,
            "key": na.key,
            "target": na.target,
            "executed": bool(outcome.get("executed", True)),
            "blocked": bool(outcome.get("blocked", False)),
            "verify_ok": outcome.get("verify_ok"),
            "error": str(outcome.get("error") or "")[:80],
            "app": canonical_app(app) or self.current_app,
        })

    # ---- compact context for prompts -------------------------------------
    def context_brief(self, max_chars: int = 380) -> str:
        parts = []
        if self.current_app:
            parts.append(f"App={self.current_app}")
        if self.entities:
            recent = sorted(self.entities.values(), key=lambda e: -e.last_step)[:6]
            parts.append("Known: " + ", ".join(e.value for e in recent))
        if self.actions:
            last = list(self.actions)[-3:]
            parts.append("Recent: " + "; ".join(f"{a['key']}:{'ok' if a['executed'] else (a['error'] or 'fail')}" for a in last))
        return normalize_text(" | ".join(parts), max_chars)


# --------------------------------------------------------------------------- decision records
@dataclass
class ActionDecision:
    allow: bool = True
    block: bool = False
    reason: str = ""
    hints: list[str] = field(default_factory=list)
    suggested_actions: list[dict] = field(default_factory=list)
    variation: dict | None = None
    replan: bool = False
    force_vision: bool = False
    escalate: bool = False
    abort_reason: str | None = None
    step: int = 0
    budget: "BudgetPlan | None" = None

    @property
    def should_vary(self) -> bool:
        return bool(self.block and self.variation)


@dataclass
class DoneDecision:
    accept: bool = False
    block: bool = False
    reasons: list[str] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)
    next_actions: list[dict] = field(default_factory=list)
    force_replan: bool = False
    escalate: bool = False
    done_streak: int = 0
    heuristic_ok: bool = False


@dataclass
class BudgetPlan:
    steps_used: int = 0
    steps_left: int = 0
    total: int = 0
    fraction_used: float = 0.0
    phase: str = "explore"       # explore | finalize | recovery
    directives: list[str] = field(default_factory=list)
    allow_done: bool = True
    replan_recommended: bool = False


@dataclass
class Attempt:
    step: int
    key: str
    kind: str
    target: str = ""
    key_name: str = ""
    sig_before: str = ""
    sig_after: str | None = None
    executed: bool = True
    blocked: bool = False
    guard_blocked: bool = False
    error: str = ""
    verify_ok: bool | None = None
    front: str = ""


# --------------------------------------------------------------------------- main guard engine
class AgentGuardsV6:
    """Progress-aware guard / recovery engine for one GUI task episode."""

    def __init__(self, goal: str = "", max_steps: int = 20, mode: str = "",
                 config: GuardConfig | None = None, runner: str = ""):
        self.goal = str(goal or "")
        self.max_steps = int(max_steps) if max_steps and int(max_steps) > 0 else 100
        self.mode = str(mode or "")
        self.runner = str(runner or "")
        self.cfg = config or GuardConfig()
        self.reqs = parse_goal_requirements(self.goal)
        self.memory = ContextMemory(goal=self.goal)

        self.step_count = 0
        self.attempts: list[Attempt] = []
        self.blocked: list[dict] = []
        self.events: list[dict] = []
        self.current_obs: Observation | None = None
        self.current_sig: str = ""
        self._seen_sigs: dict[str, int] = {}
        self._pending_progress = False
        self.steps_since_new_state = 0
        self.last_novel_step = 0
        self._block_streak_by_key: collections.Counter = collections.Counter()
        self._replans = 0
        self.abort_reason: str | None = None
        self.force_replan_next = False
        self.done_attempts = 0
        self.done_rejections = 0
        self.done_fail_streak = 0
        self.accepted_done = False
        self.actions_since_done_reject = 0
        self.invalid_id_streak = 0
        self.invalid_id_total = 0
        self._last_blocked_hint = ""
        self._last_blocked_step = -99
        # typed-text / replace tracking (generic done heuristics)
        self.typed_app = ""
        self.typed_buffer = ""
        self.selection_active = False
        self.had_selection_before_type = False
        self.last_type_step: int | None = None
        self.save_steps: list[int] = []

    # ------------------------------------------------------------------ state / progress
    def observe(self, obs: Observation | dict | str | None) -> dict:
        """Register the current screen state. Safe to call more than once per step."""
        if obs is None:
            return self.progress_info()
        if isinstance(obs, dict):
            obs = Observation.from_obs_obj(obs)
        elif isinstance(obs, str):
            obs = Observation.from_text(obs)
        sig = state_signature(obs)
        self.current_obs = obs
        self.current_sig = sig
        if sig:
            if self._pending_progress:
                self._apply_progress(sig)
                self._pending_progress = False
                if self.attempts and self.attempts[-1].sig_after is None:
                    self.attempts[-1].sig_after = sig
            elif not self._seen_sigs:
                self._seen_sigs[sig] = 0
        else:
            self._pending_progress = False
        if obs.front:
            front = canonical_app(obs.front)
            if front and front != self.memory.current_app:
                self.memory.set_app(front, step=self.step_count)
            if front and front != self.typed_app:
                self._reset_typed(app=front)
        self.memory.remember_from_text(obs.state_text(), step=self.step_count, app=obs.front)
        if obs.texts:
            self.memory.remember_from_text(" ".join(obs.texts[:6]), step=self.step_count, app=obs.front)
        return self.progress_info()

    def _apply_progress(self, sig: str) -> bool:
        if not sig:
            return False
        novel = sig not in self._seen_sigs
        if novel:
            self._seen_sigs[sig] = self.step_count
            self.steps_since_new_state = 0
            self.last_novel_step = self.step_count
            if self.cfg.done_streak_reset_on_new_state and self.done_fail_streak:
                self.done_fail_streak = 0
        else:
            self.steps_since_new_state += 1
        return novel

    def progress_info(self) -> dict:
        return {
            "step": self.step_count,
            "sig": self.current_sig,
            "seen_states": len(self._seen_sigs),
            "steps_since_new_state": self.steps_since_new_state,
            "last_novel_step": self.last_novel_step,
            "stagnant": self.steps_since_new_state >= self.cfg.no_new_state_window,
        }

    def _reset_typed(self, app: str = "") -> None:
        self.typed_app = app
        self.typed_buffer = ""
        self.selection_active = False
        self.had_selection_before_type = False
        self.last_type_step = None

    # ------------------------------------------------------------------ budget / recovery hooks
    def budget_plan(self, step_index: int | None = None, obs: Observation | None = None,
                    last_error: str = "") -> BudgetPlan:
        used = self.step_count if step_index is None else max(0, int(step_index))
        total = max(1, self.max_steps)
        left = max(0, total - used)
        frac = round(used / float(total), 3)
        recovery = (
            self.abort_reason is not None
            or self.done_fail_streak >= self.cfg.done_fail_limit
            or self.steps_since_new_state >= self.cfg.no_new_state_window
            or self._recent_block_streak() >= 2
            or self.invalid_id_streak >= 2
        )
        finalize = frac >= self.cfg.budget_soft_fraction or left <= max(2, int(round(total * 0.2)))
        if recovery:
            phase = "recovery"
        elif finalize:
            phase = "finalize"
        else:
            phase = "explore"
        directives: list[str] = []
        if left <= 0:
            directives.append("No steps remain: stop and report current state.")
        elif left <= 2:
            directives.append(
                f"Only {left} step(s) left: take the single action that completes the goal "
                "(submit/save/confirm) instead of exploring.")
        elif phase == "finalize":
            directives.append(f"{left} steps left: prioritize completing and submitting the current task.")
        if phase == "recovery":
            if self.steps_since_new_state >= self.cfg.no_new_state_window:
                last = self.attempts[-1].key if self.attempts else "?"
                directives.append(
                    f"Screen unchanged for {self.steps_since_new_state} steps; do not repeat {last}; "
                    "re-read the Screen and try a different control.")
            if self.done_fail_streak >= 1:
                directives.append(
                    f"done was rejected {self.done_fail_streak} time(s); do not reply done until the screen changes.")
            if self.invalid_id_streak >= 2:
                directives.append("Element ids changed; choose an id from the CURRENT Screen list.")
            if last_error and "invalid_id" in str(last_error):
                directives.append("Previous id was invalid; pick a fresh id from the current Screen.")
        allow_done = bool(
            self.done_fail_streak < self.cfg.done_fail_limit
            and self.steps_since_new_state < self.cfg.no_new_state_window
            and not (self.done_rejections and self.steps_since_new_state >= 1)
        )
        return BudgetPlan(
            steps_used=used, steps_left=left, total=total, fraction_used=frac, phase=phase,
            directives=directives, allow_done=allow_done,
            replan_recommended=bool(phase == "recovery" or self.force_replan_next),
        )

    def recovery_directives(self, obs: Observation | None = None) -> list[str]:
        """Concrete recovery planner hooks: what to change when the run is stuck."""
        if obs is not None:
            self.observe(obs)
        out: list[str] = []
        last = self.attempts[-1] if self.attempts else None
        if self.steps_since_new_state >= self.cfg.no_new_state_window:
            tried = []
            for a in reversed(self.attempts):
                if a.key not in tried:
                    tried.append(a.key)
                if len(tried) >= 3:
                    break
            out.append("No new screen state for %d steps; avoid %s; choose an untried control."
                       % (self.steps_since_new_state, ", ".join(tried) or "the last action"))
        if last is not None and last.kind == "scroll":
            out.append("If the page did not move: dy<0 scrolls DOWN; try dy=-600 or the PageDown/End key.")
        if self.invalid_id_streak >= 1:
            out.append("Element ids may have changed: re-read the current Screen ids before clicking.")
        if self.done_fail_streak >= 1:
            out.append("A done claim was rejected: identify the unmet requirement (field/value/save/submit) and act.")
        left = max(0, self.max_steps - self.step_count)
        if left <= 3:
            out.append(f"{left} step(s) left: finish the goal (submit/save/confirm) now.")
        return out

    def action_budget(self, step_index: int | None = None, reserve: int | None = None) -> int:
        """Number of actions a sub-planner may still take (reserves budget for recovery)."""
        used = self.step_count if step_index is None else max(0, int(step_index))
        left = max(0, self.max_steps - used)
        if left <= 1:
            return left
        r = self.cfg.plan_reserve_actions if reserve is None else max(0, int(reserve))
        return max(1, left - min(r, left - 1))

    def replan_decision(self, used_replans: int, max_replans: int,
                        obs: Observation | None = None, step_index: int | None = None) -> dict:
        """Planner hook: should the controller allow another replan?

        Fixes the v5 plan_once failure mode where a 2-replan budget consumed by target misses
        ended the run immediately even when the plan was still making progress or budget remained.
        """
        if obs is not None:
            self.observe(obs)
        used = self.step_count if step_index is None else max(0, int(step_index))
        left = max(0, self.max_steps - used)
        if left <= 1:
            return {"allow": False, "reason": "no_budget_left", "steps_left": left}
        if used_replans < max_replans:
            return {"allow": True, "reason": "within_budget", "steps_left": left}
        # exhausted base budget: allow a recovery replan if progress is fresh or budget is ample
        if self.steps_since_new_state <= 1 and left >= 4:
            return {"allow": True, "reason": "progress_reset", "steps_left": left}
        if left >= max(6, self.max_steps // 3) and used_replans < max_replans + 2:
            return {"allow": True, "reason": "recovery_replan", "steps_left": left}
        return {"allow": False, "reason": "replan_budget_exhausted", "steps_left": left}

    def validate_plan(self, plan: list[dict] | None, obs: Observation | None = None,
                      step_index: int | None = None) -> dict:
        """Planner hook: de-duplicate, resolve-check, and cap a semantic plan to the real budget."""
        if obs is not None:
            self.observe(obs)
        budget = self.action_budget(step_index)
        notes: list[str] = []
        revised: list[dict] = []
        unresolved: list[str] = []
        labels = [normalize_text(t).lower() for _, _, t in (obs.element_labels() if obs else [])]
        prev_key = None
        for st in list(plan or []):
            if not isinstance(st, dict):
                continue
            action = str(st.get("action") or "").lower()
            target = str(st.get("target") or st.get("text") or "")
            txt = str(st.get("text") or "")
            key = f"{action}:{normalize_text(target).lower()}:{normalize_text(txt)[:60]}"
            if key == prev_key:
                notes.append(f"dropped consecutive duplicate plan step {action}({target[:32]})")
                continue
            prev_key = key
            if labels and action in ("click", "type") and target:
                t = re.sub(r'^(?:checkbox|radiobutton|button|textfield|link|label|option)\s+', "", target.strip().strip('"“”'), flags=re.I)
                t = normalize_text(t).strip('"“”').lower()
                if t and not any(t in lab or lab in t for lab in labels if lab):
                    unresolved.append(target[:48])
                    notes.append(f"target not visible now: {target[:40]}")
            revised.append(dict(st))
            if len(revised) >= max(0, budget):
                notes.append(f"plan capped to remaining action budget {budget}")
                break
        if budget <= 0:
            notes.append("no action budget left for this plan")
        return {"steps": revised, "notes": notes, "unresolved": unresolved, "budget_left": budget}

    # ------------------------------------------------------------------ typed-text tracking
    def _track_typed(self, na: NormalizedAction, front: str) -> None:
        app = canonical_app(front) or self.typed_app
        if app and self.typed_app and app != self.typed_app:
            self._reset_typed(app=app)
        elif app and not self.typed_app:
            self.typed_app = app
        if na.kind == "key":
            k = na.key_name
            if k in ("cmd+a", "command+a", "select all", "cmd+shift+a"):
                self.selection_active = True
            elif k in ("cmd+s", "command+s", "cmd+shift+s"):
                self.save_steps.append(self.step_count)
                self.selection_active = False
            elif k in ("backspace", "delete", "cmd+x", "command+x"):
                if k in ("cmd+x", "command+x"):
                    self.typed_buffer = ""
                else:
                    self.typed_buffer = self.typed_buffer[:-1]
                self.selection_active = False
        elif na.kind == "type":
            txt = na.text
            if self.selection_active:
                self.typed_buffer = txt
                self.selection_active = False
                self.had_selection_before_type = True
            else:
                self.typed_buffer += txt
            self.last_type_step = self.step_count
            self.memory.remember_typed(txt, step=self.step_count, app=app)
            self.memory.remember_from_text(txt, step=self.step_count, app=app)
        elif na.kind == "click":
            # clicking a Save button also counts as a save attempt
            if _SUBMIT_RE.search(na.target or "") and "save" in (na.target or "").lower():
                self.save_steps.append(self.step_count)

    def _saved_after_last_edit(self) -> bool:
        if self.last_type_step is None:
            return bool(self.save_steps)
        return any(s >= self.last_type_step for s in self.save_steps)

    # ------------------------------------------------------------------ prompt hints
    def prompt_hints(self, obs: Observation | None = None, max_hints: int = 4) -> list[str]:
        if obs is not None:
            self.observe(obs)
        hints: list[str] = []
        bp = self.budget_plan(step_index=None)
        hints.extend(bp.directives[:2])
        if self.steps_since_new_state >= self.cfg.no_new_state_window:
            last = self.attempts[-1].key if self.attempts else "?"
            hints.append(f"No screen change for {self.steps_since_new_state} steps; do not repeat {last}; try a different control.")
        if self._last_blocked_hint and (self.step_count - self._last_blocked_step) <= 2:
            hints.append(self._last_blocked_hint)
        if self.invalid_id_streak >= 1:
            hints.append("Previous element id was invalid: choose an id from the current Screen list.")
        if self.done_fail_streak >= 1:
            hints.append(f"done was rejected {self.done_fail_streak}x: do not reply done until the screen changes; fix the unmet requirement first.")
        handoff = self.memory.take_handoff()
        if handoff and handoff not in hints:
            hints.append(handoff)
        # dedupe / trim
        out: list[str] = []
        for h in hints:
            h = normalize_text(h, 240)
            if h and h not in out:
                out.append(h)
            if len(out) >= max_hints:
                break
        return out

    # ------------------------------------------------------------------ loop breaker
    def _recent_block_streak(self) -> int:
        if not self.blocked:
            return 0
        last_step = self.blocked[-1]["step"]
        n = 0
        for b in reversed(self.blocked):
            if b["step"] >= last_step - 2:
                n += 1
            else:
                break
        return n

    def _keys_since_novel(self) -> set[str]:
        out: set[str] = set()
        for a in reversed(self.attempts):
            if a.step <= self.last_novel_step:
                break
            out.add(a.key)
        return out

    def _tail_same_key_streak(self, key: str) -> int:
        n = 0
        for a in reversed(self.attempts):
            if a.key == key:
                n += 1
            else:
                break
        return n

    def _next_variation(self, na: NormalizedAction) -> tuple[dict | None, list[dict], str]:
        """Hard-coded safe action variations only where semantics are unambiguous."""
        sugg: list[dict] = []
        hint = ""
        if na.kind == "scroll":
            dy = na.dy if na.dy is not None else -600.0
            if dy > 0:
                inv = -abs(dy) if dy else -600.0
                if abs(inv - round(inv)) < 1e-9:
                    inv = int(round(inv))
                var = {"action": "scroll", "dy": inv}
                sugg.append(var)
                sugg.append({"action": "key", "key": "pagedown"})
                hint = "scroll dy>0 moves up; use negative dy to scroll down (or PageDown)."
            else:
                var = {"action": "key", "key": "pagedown"}
                sugg.append(var)
                sugg.append({"action": "key", "key": "end"})
                hint = "Scrolling did not change the page; try PageDown/End or scroll the opposite way."
            return sugg[0], sugg, hint
        if na.kind == "app":
            hint = f"Front app is already {na.app or 'that app'}; act with click/type/key inside it instead of app again."
        elif na.kind == "click":
            hint = "That click did not change the screen; choose a different control or re-observe."
        elif na.kind == "type":
            hint = "That text is already entered; move to the next field or submit."
        elif na.kind == "key":
            hint = f"key {na.key_name} did not change the screen; choose a different action."
        return None, sugg, hint

    def decide(self, action: Any, obs: Observation | dict | str | None = None,
               step_index: int | None = None) -> ActionDecision:
        """Pre-action guard: allow or block (+ hints / variations / replan / escalation)."""
        if obs is not None:
            self.observe(obs)
        k_idx = self.step_count if step_index is None else max(0, int(step_index))
        na = normalize_action(action)
        bp = self.budget_plan(step_index=k_idx, obs=None)
        if na.kind in ("unknown", ""):
            return ActionDecision(allow=True, block=False, hints=self.prompt_hints(max_hints=4), step=k_idx, budget=bp)
        if na.kind == "done":
            # done acceptance is decided by done(); here only expose hints
            return ActionDecision(allow=True, block=False, hints=self.prompt_hints(max_hints=4), step=k_idx, budget=bp)

        block = False
        reason = ""
        hints: list[str] = []
        sugg: list[dict] = []
        replan = False
        force_vision = False
        escalate = False
        stale = self.steps_since_new_state
        unknown_state = (self.current_sig == "")
        last = self.attempts[-1] if self.attempts else None
        same_as_last = last is not None and last.key == na.key
        streak = self._tail_same_key_streak(na.key) + 1
        total_same = sum(1 for a in self.attempts if a.key == na.key)
        block_streak = self._block_streak_by_key.get(na.key, 0)

        # 0) hard budget
        if bp.steps_left <= 0:
            block, reason, escalate = True, "budget_exhausted", True
            self.abort_reason = self.abort_reason or "max_steps_exhausted"
            hints.append("No steps left in the budget.")
        # 1) app action that targets the app already in front (pure no-op)
        elif na.kind == "app" and self.cfg.app_already_front_block and na.app \
                and self.current_obs is not None and canonical_app(self.current_obs.front) == na.app:
            block, reason = True, "app_already_front"
            _, sugg, hint = self._next_variation(na)
            hints.append(f"Already in {na.app}. " + (hint or "Use a control inside the app."))
            replan = True
        # 2) same action repeated with no new state reached since the previous attempt
        elif same_as_last and last is not None and ("invalid_id" in last.error):
            block, reason = True, "invalid_id_repeat"
            replan = True
            hints.append("That element id is no longer valid; choose an id from the current Screen list.")
            _, sugg, _hint = self._next_variation(na)
        elif same_as_last and last is not None and (stale >= 1 or unknown_state):
            if na.kind == "scroll":
                block, reason = True, "scroll_no_progress"
                var, sugg, hint = self._next_variation(na)
                hints.append(hint)
                replan = stale >= 2
            elif na.kind == "app":
                block, reason = True, "repeat_app_no_progress"
                hints.append(f"Switching to {na.app} again did not change anything; act inside the current app.")
                replan = stale >= 2
            else:
                block, reason = True, f"repeat_{na.kind}_no_progress"
                var, sugg, hint = self._next_variation(na)
                if hint:
                    hints.append(hint)
                replan = stale >= 2
        # 3) scroll same-direction no-op accumulation (even if last action differed)
        elif na.kind == "scroll" and self._scroll_same_dir_no_progress(na) >= self.cfg.scroll_same_dir_limit:
            block, reason = True, "scroll_no_progress"
            var, sugg, hint = self._next_variation(na)
            hints.append(hint)
            replan = True
        # 4) periodic action cycle (ABAB / ABCABC ...) with no new state
        elif self.attempts:
            tail_keys = [a.key for a in self.attempts[-8:]] + [na.key]
            cyc = detect_cycle(tail_keys, max_period=4, min_reps=self.cfg.cycle_min_reps)
            if cyc and (stale >= 1 or unknown_state):
                period, block_keys = cyc
                block, reason = True, "action_cycle_no_progress"
                replan = True
                hints.append(
                    "You are repeating a %d-step action cycle (%s) without new screen state; break the cycle "
                    "and choose a different control or re-read the Goal." % (period, " -> ".join(block_keys)))
        # 5) invalid id after a different action: keep going but require fresh ids
        if not block and self.invalid_id_streak >= self.cfg.no_new_state_window:
            replan = True
            hints.append("Several invalid element ids in a row; re-read the current Screen ids before acting.")
        # 6) stagnation: only untried actions may run; a hard limit escalates
        if not block and stale >= self.cfg.no_new_state_limit:
            tried = self._keys_since_novel()
            if na.key in tried or na.kind == "scroll":
                block, reason = True, "stagnation_repeat"
                replan = True
                hints.append(
                    f"No new screen state for {stale} steps and this action was already tried; "
                    "re-observe and choose an untried control.")
            else:
                hints.append(f"Screen unchanged for {stale} steps; try a genuinely different control.")
                replan = True
        if not block and stale >= self.cfg.no_new_state_hard_limit:
            block, reason, escalate = True, "no_progress_limit", True
            hints.append(f"No progress for {stale} steps; stopping repetition and requesting recovery.")
        # 7) absolute per-action cap (catches state-changing but pointless repetition)
        if not block:
            cap = self.cfg.scroll_absolute_cap if na.kind == "scroll" else self.cfg.absolute_action_cap
            if total_same >= cap:
                block, reason = True, "action_total_cap"
                replan = True
                hints.append(f"You have already tried this action {total_same}x; try a different approach.")
        # 8) budget near-end hint (advisory even when allowed)
        if not block and bp.steps_left <= 2:
            hints.append(bp.directives[0] if bp.directives else f"Only {bp.steps_left} step(s) left.")
        # escalation bookkeeping
        if block:
            block_streak += 1
            self._block_streak_by_key[na.key] = block_streak
            self.blocked.append({"step": k_idx, "key": na.key, "reason": reason, "step_count": self.step_count})
            self._last_blocked_hint = hints[0] if hints else f"Blocked {na.key}: {reason}"
            self._last_blocked_step = self.step_count
            self.events.append({"t": "block", "step": k_idx, "key": na.key, "reason": reason})
            if block_streak >= self.cfg.escalate_after_blocks or streak >= self.cfg.absolute_action_cap + 1:
                escalate = True
                self.abort_reason = self.abort_reason or "loop_no_progress"
            if escalate and not self.abort_reason:
                self.abort_reason = "loop_no_progress"
            if replan:
                self._replans += 1
                self.force_replan_next = True
                self.events.append({"t": "replan", "step": k_idx, "reason": reason})
            if self.mode == "hybrid" or self.runner.endswith("hybrid"):
                force_vision = True
        variation = sugg[0] if (block and sugg) else None
        # merge in active memory / budget hints conservatively
        for h in self.prompt_hints(max_hints=3):
            if h not in hints:
                hints.append(h)
        hints = [normalize_text(h, 240) for h in hints if str(h).strip()][:5]
        if self.cfg.debug and block:
            self.events.append({"t": "debug_block", "step": k_idx, "key": na.key, "reason": reason, "hints": hints})
        return ActionDecision(
            allow=not block, block=block, reason=reason, hints=hints, suggested_actions=sugg,
            variation=variation, replan=replan, force_vision=force_vision, escalate=escalate,
            abort_reason=(self.abort_reason if escalate else None), step=k_idx, budget=bp,
        )

    def _scroll_same_dir_no_progress(self, na: NormalizedAction) -> int:
        if na.dy is None:
            return 0
        direction = "down" if na.dy < 0 else ("up" if na.dy > 0 else "flat")
        n = 0
        for a in reversed(self.attempts):
            if a.kind != "scroll":
                break
            # stop counting at any scroll that demonstrably moved to another state
            if a.sig_after is not None and a.sig_after != a.sig_before:
                break
            d = a.key.split(":")[1] if a.key.count(":") >= 2 else ""
            if d == direction:
                n += 1
            else:
                break
        return n + 1

    # ------------------------------------------------------------------ recording outcomes
    def record(self, action: Any, outcome: dict | None = None, obs_after: Observation | dict | str | None = None,
               step_index: int | None = None) -> dict:
        """Record the executed (or blocked) action and update progress/memory/typed state."""
        outcome = outcome or {}
        na = normalize_action(action)
        self.step_count += 1
        sig_before = self.current_sig
        blocked = bool(outcome.get("blocked", False))
        executed = bool(outcome.get("executed", not blocked))
        error = str(outcome.get("error") or "")
        verify_ok = outcome.get("verify_ok")
        if obs_after is not None:
            if isinstance(obs_after, dict):
                obs_after = Observation.from_obs_obj(obs_after)
            elif isinstance(obs_after, str):
                obs_after = Observation.from_text(obs_after)
            sig_after = state_signature(obs_after)
            front_after = canonical_app(obs_after.front)
        else:
            sig_after = None
            front_after = canonical_app(outcome.get("front_after") or "")
        front_before = canonical_app(self.current_obs.front if self.current_obs else "")
        front = front_after or front_before
        target_text = na.target
        if not target_text and na.kind == "click" and na.el_id is not None and self.current_obs is not None:
            for eid, _role, text, *_ in self.current_obs.elements:
                try:
                    if eid is not None and canon_id(eid) == na.el_id:
                        target_text = text or ""
                        break
                except Exception:  # noqa: BLE001
                    pass
        att = Attempt(
            step=self.step_count, key=na.key, kind=na.kind, target=target_text, key_name=na.key_name,
            sig_before=sig_before, sig_after=sig_after, executed=executed, blocked=blocked,
            guard_blocked=bool(outcome.get("guard_blocked", False)), error=error,
            verify_ok=verify_ok, front=front,
        )
        self.attempts.append(att)
        if na.kind != "done":
            self.actions_since_done_reject += 1
        novel = False
        if sig_after is not None:
            self.current_sig = sig_after
            self.current_obs = obs_after
            novel = self._apply_progress(sig_after)
            self._pending_progress = False
        elif not executed or blocked:
            # blocked / failed actions cannot change the screen: count as a stale step now
            if sig_before:
                novel = self._apply_progress(sig_before)
            self._pending_progress = False
        else:
            self._pending_progress = bool(sig_before)

        if "invalid_id" in error:
            self.invalid_id_streak += 1
            self.invalid_id_total += 1
        elif executed and not blocked and not error:
            self.invalid_id_streak = 0
        if executed and not blocked and not error:
            self._block_streak_by_key[na.key] = 0

        app_for_mem = front
        self.memory.remember_action(na, {"executed": executed, "blocked": blocked, "error": error,
                                         "verify_ok": verify_ok}, step=self.step_count, app=app_for_mem)
        self._track_typed(na, app_for_mem)
        if obs_after is not None:
            if front_after:
                self.memory.set_app(front_after, step=self.step_count)
            self.memory.remember_from_text(obs_after.state_text(), step=self.step_count, app=front_after or app_for_mem)
            if obs_after.texts:
                self.memory.remember_from_text(" ".join(obs_after.texts[:6]), step=self.step_count, app=front_after or app_for_mem)
        if na.kind == "type" and na.text:
            pass  # remember_typed already called in _track_typed
        return {
            "step": self.step_count, "key": na.key, "executed": executed, "blocked": blocked,
            "novel_state": novel, "steps_since_new_state": self.steps_since_new_state,
            "seen_states": len(self._seen_sigs), "invalid_id_streak": self.invalid_id_streak,
            "handoff": self.memory._handoff_pending,
        }

    def record_blocked(self, action: Any, decision: ActionDecision | None = None,
                       step_index: int | None = None) -> dict:
        """Record a guard-blocked attempt (a consumed step with no execution)."""
        if decision is None:
            reason = "guard_blocked"
        else:
            reason = getattr(decision, "reason", "") or ",".join(getattr(decision, "reasons", []) or []) or "guard_blocked"
        if decision is None or getattr(decision, "replan", False) or getattr(decision, "block", False):
            self._replans += 1
        return self.record(action, outcome={"executed": False, "blocked": True, "guard_blocked": True,
                                            "error": f"guard_blocked:{reason}"}, obs_after=None, step_index=step_index)

    # ------------------------------------------------------------------ done verification
    def _extract_status_visible(self, obs: Observation | None, extra_text: str = "") -> str:
        """Best-effort extraction of the visible STATUS line (state.status / State: lines / OCR)."""
        if obs is not None and isinstance(obs.state, dict):
            st = str(obs.state.get("status") or "").strip()
            if st:
                return normalize_text(st, 240).upper()
        chunks: list[str] = []
        if obs is not None:
            chunks.extend(str(t or "") for t in obs.texts)
            chunks.extend(str(ln) for ln in (obs.text or "").splitlines())
        if extra_text:
            chunks.extend(str(ln) for ln in str(extra_text).splitlines())
        for ch in chunks:
            m = re.search(r"STATUS\s*[:：]\s*([^|\n]{1,100})", str(ch), re.I)
            if m:
                return normalize_text(m.group(1), 200).upper()
        return ""

    def _assess_done(self, obs: Observation | None, extra_text: str = "") -> tuple[bool, list[str], list[str], list[dict]]:
        reqs = self.reqs
        reasons: list[str] = []
        hints: list[str] = []
        next_actions: list[dict] = []
        state = obs.state if (obs is not None and isinstance(obs.state, dict)) else None
        visible = ""
        if obs is not None:
            visible += " " + obs.visible_text()
        if extra_text:
            visible += " " + normalize_text(extra_text, 6000)
        visible = normalize_text(visible, 12000)
        status_visible = self._extract_status_visible(obs, extra_text=extra_text)

        # 0) rejected-done memory: don't let done repeat without a state change or corrective action
        if self.done_fail_streak > 0 and self.steps_since_new_state >= 1 and self.actions_since_done_reject == 0:
            reasons.append("state_unchanged_since_rejected_done")
            hints.append("The screen has not changed since the last rejected done.")
        if self.attempts and self.attempts[-1].kind == "done" and self.steps_since_new_state >= 1:
            if "state_unchanged_since_rejected_done" not in reasons:
                reasons.append("previous_done_not_verified")
            hints.append("The previous done was not verified; take a real action first.")

        # 1) explicit error markers in the status line / explicit error lines of the state
        if state is not None:
            status_line = normalize_text(str(state.get("status") or ""), 240)
            err_lines = " ".join(
                ln for ln in str(state.get("text") or "").splitlines()
                if re.match(r"\s*(?:error|invalid|required|failed)\b", ln, re.I)
            )
            if (status_line and _ERROR_MARKERS.search(status_line)) or (err_lines and _ERROR_MARKERS.search(err_lines)):
                reasons.append("state_has_error_marker")
                hints.append("The screen currently shows an error/required message; fix it before done.")

        # 2) arithmetic goal: the computed result must be visible
        if reqs.arithmetic:
            disp = reqs.arithmetic["display"]
            if visible and not _contains_number(visible, disp):
                reasons.append("arithmetic_result_not_visible")
                hints.append(f"The goal asks to compute {reqs.arithmetic['expr']} = {disp}, but {disp} is not visible.")

        # 3) exact text / replace-all goals
        exact = reqs.exact_text
        buf = self.typed_buffer.strip()
        if exact:
            is_tpl = reqs.exact_is_template
            pat = exact_text_pattern(exact) if is_tpl else None
            buf_ok = False
            if buf:
                buf_ok = bool(pat.fullmatch(buf)) if is_tpl else (buf == exact)
                if not buf_ok:
                    reasons.append("typed_text_mismatch")
                    hints.append(f"Typed text {buf[:60]!r} does not match the required exact text {exact[:60]!r}.")
                if reqs.must_replace and not self.had_selection_before_type:
                    reasons.append("replace_all_not_performed")
                    hints.append("Goal requires replacing all existing text: select all (cmd+a) before typing the exact text.")
                    if {"action": "key", "key": "cmd+a"} not in next_actions:
                        next_actions.append({"action": "key", "key": "cmd+a"})
            else:
                if is_tpl:
                    # template target (e.g. "BOOKING <code> CONFIRMED"): accept any visible text matching the shape
                    vis_ok = bool(re.search(pat.pattern.strip("^$"), visible))
                else:
                    vis_ok = exact.lower() in visible.lower()
                if not vis_ok:
                    reasons.append("exact_text_not_visible")
                    hints.append(f"Required exact text {exact[:60]!r} is not visible in the current state.")
                if reqs.must_replace and not self.had_selection_before_type:
                    reasons.append("replace_all_not_performed")
                    hints.append("Goal requires replacing all existing text: select all (cmd+a) before typing.")
                    next_actions.append({"action": "key", "key": "cmd+a"})
        elif reqs.must_replace and not self.had_selection_before_type:
            reasons.append("replace_all_not_performed")
            hints.append("Goal requires replacing all existing text: select all before typing.")

        # 4) save requirement
        if reqs.requires_save and not self._saved_after_last_edit():
            reasons.append("missing_save")
            hints.append("The goal requires saving the document: press Command-S (cmd+s) after the last edit.")
            next_actions.append({"action": "key", "key": "cmd+s"})

        # 5) expected STATUS banner from the goal (generic local-app/state spec)
        if reqs.expected_status and status_visible:
            if reqs.expected_status.upper() not in status_visible:
                reasons.append("expected_status_not_visible")
                hints.append(f"Expected the status to show '{reqs.expected_status}', but it shows '{status_visible[:60]}'.")

        # 6) submit / confirm requirement
        if reqs.requires_submit:
            marker = bool(_SUCCESS_MARKERS.search(visible))
            acted = self._recent_submit_action()
            if not marker and not acted:
                reasons.append("missing_submit")
                hints.append("No submit/confirm/save action was observed and the state shows no completion marker.")
                cand = self._find_submit_control(obs)
                if cand:
                    next_actions.append(cand)
                    hints.append(f"Click the visible {cand.get('_label', 'submit')} control to complete the task.")
                elif "press enter" in reqs.raw.lower() or "enter" in reqs.raw.lower():
                    next_actions.append({"action": "key", "key": "enter"})

        # 7) wait-until requirement / expected code entities visible (only when state is observable)
        if reqs.mentions_wait and reqs.code_entities and state is not None:
            if not any(val.lower() in visible.lower() for _, val in reqs.code_entities):
                reasons.append("wait_target_not_visible")
                hints.append("Goal says to wait until the expected value appears; it is not visible yet.")
        if reqs.code_entities and visible:
            # Codes stated in the goal (e.g. EXP-4107, TK-5814, BKG7041) should be visible at done time.
            # Native OCR claims pass OCR text via extra_text; other runners pass state/obs text.
            if state is not None or extra_text:
                if not any(val.lower() in visible.lower() for _, val in reqs.code_entities):
                    reasons.append("expected_code_not_visible")
                    hints.append("Expected code " + "/".join(v for _, v in reqs.code_entities[:2])
                                  + " is not visible in the current state.")

        # Hard vs soft: without a structured state (fast_safari text observation) or OCR text, a
        # navigation-style goal may be satisfied without an observable submit action, so those signals
        # must not block a legitimate done; the controller's own verifier still decides.
        soft: set[str] = set()
        if state is None and not extra_text:
            if "missing_submit" in reasons and not reqs.expected_status:
                soft.add("missing_submit")
            if "exact_text_not_visible" in reasons:
                soft.add("exact_text_not_visible")
        hard = [r for r in reasons if r not in soft]
        safe = not hard
        return safe, reasons, hints, next_actions

    def _recent_submit_action(self, lookback: int = 4) -> bool:
        for a in reversed(self.attempts[-lookback:]):
            if a.kind == "done":
                continue
            if a.kind == "key" and a.key_name in ("enter", "return", "cmd+s", "command+s", "cmd+return"):
                return True
            if a.kind in ("click", "vision_click", "menu") and a.target and _SUBMIT_RE.search(a.target):
                return True
        return False

    def _find_submit_control(self, obs: Observation | None) -> dict | None:
        if obs is None:
            return None
        default_cues = ("submit", "confirm", "save", "continue", "next", "approve", "send", "finish",
                        "create", "apply", "post", "export", "acknowledge", "escalate", "add to",
                        "sign in", "log in", "reset", "search", "go")
        cue_words = list(self.reqs.submit_cues) if self.reqs.submit_cues else list(default_cues)
        # always allow generic forward controls as fallback suggestions
        for w in default_cues:
            if w not in cue_words:
                cue_words.append(w)
        best = None
        for eid, role, text, *_ in obs.elements:
            if eid is None or role not in ("button", "link", "menuitem", "checkbox", "radio", "radiobutton"):
                continue
            tl = text.lower()
            hits = [w for w in cue_words if w in tl]
            if hits:
                score = len(hits)
                if best is None or score > best[0]:
                    best = (score, {"action": "click", "id": canon_id(eid), "_label": text})
        return best[1] if best else None

    def done(self, independent_ok: bool | None = None, obs: Observation | dict | str | None = None,
             step_index: int | None = None, extra_text: str = "") -> DoneDecision:
        """Evaluate a done claim: independent verifier wins; otherwise generic heuristics decide."""
        if obs is not None:
            self.observe(obs)
        heuristic_safe, reasons, hints, next_actions = self._assess_done(self.current_obs, extra_text=extra_text)
        if independent_ok is True:
            self.accepted_done = True
            self.done_attempts += 1
            self.done_fail_streak = 0
            self.events.append({"t": "done_accepted", "step": self.step_count, "by": "independent"})
            return DoneDecision(accept=True, block=False, reasons=["independent_verifier_ok"],
                                hints=[], next_actions=[], done_streak=0, heuristic_ok=heuristic_safe)
        if independent_ok is False:
            self.done_attempts += 1
            self.done_rejections += 1
            self.done_fail_streak += 1
            self.actions_since_done_reject = 0
            rs = ["independent_verifier_rejected"] + [r for r in reasons if r not in ("state_unchanged_since_rejected_done",)]
            hs = ["done was rejected by the goal verifier: the goal is NOT yet achieved."]
            if done_hint := next((h for h in hints if h), ""):
                hs.append(done_hint)
            if not next_actions:
                hs.append("Compare the Goal with the current Screen and fix the one missing requirement before done.")
            force_replan = self.done_fail_streak >= self.cfg.done_fail_limit
            escalate = self.done_fail_streak >= self.cfg.done_hard_limit
            if force_replan:
                hs.append("Before acting again, re-read the Goal and list the missing field/value/button/save.")
            if escalate:
                self.abort_reason = self.abort_reason or "done_loop_no_state_change"
            self.events.append({"t": "done_rejected", "step": self.step_count, "force_replan": force_replan,
                                "escalate": escalate, "reasons": rs})
            return DoneDecision(accept=False, block=True, reasons=rs, hints=hs, next_actions=next_actions,
                                force_replan=force_replan, escalate=escalate,
                                done_streak=self.done_fail_streak, heuristic_ok=heuristic_safe)
        # independent_ok is None -> heuristics only
        self.done_attempts += 1
        if heuristic_safe:
            self.accepted_done = True
            self.done_fail_streak = 0
            self.actions_since_done_reject = 0
            self.events.append({"t": "done_accepted", "step": self.step_count, "by": "heuristic"})
            return DoneDecision(accept=True, block=False, reasons=["heuristic_ok"], hints=[],
                                next_actions=[], done_streak=0, heuristic_ok=True)
        self.done_rejections += 1
        self.done_fail_streak += 1
        self.actions_since_done_reject = 0
        hs = ["Do NOT reply done yet: " + (hints[0] if hints else "the goal is not visibly complete.")]
        for h in hints[1:2]:
            hs.append(h)
        force_replan = self.done_fail_streak >= self.cfg.done_fail_limit
        escalate = self.done_fail_streak >= self.cfg.done_hard_limit
        if force_replan:
            hs.append("Re-read the Goal and current Screen; identify and fix the single missing requirement.")
        if escalate:
            self.abort_reason = self.abort_reason or "done_loop_no_state_change"
        self.events.append({"t": "done_rejected", "step": self.step_count, "force_replan": force_replan,
                            "escalate": escalate, "reasons": reasons})
        return DoneDecision(accept=False, block=True, reasons=reasons, hints=hs, next_actions=next_actions,
                            force_replan=force_replan, escalate=escalate,
                            done_streak=self.done_fail_streak, heuristic_ok=False)

    def verify_internal_claim(self, obs: Observation | dict | str | None = None, ocr_texts: Iterable[str] | None = None,
                              state_text: str = "") -> DoneDecision:
        """Called when an app's internal OCR/substring verifier reports success: apply the same generic
        heuristics so an early substring match (before save / replace-all / submit) is not accepted."""
        extra = " ".join(str(x) for x in (ocr_texts or []) if str(x).strip())
        if state_text:
            extra = (extra + " " + str(state_text)).strip()
        return self.done(independent_ok=None, obs=obs, extra_text=extra)

    def note_done_result(self, independent_ok: bool, obs: Observation | dict | str | None = None) -> DoneDecision:
        """Record the outcome of a done verification performed by the harness/controller."""
        return self.done(independent_ok=independent_ok, obs=obs)

    def resume_after_verifier_failure(self, verifier_details: Any = None) -> dict:
        """Convert a ground-truth verifier failure into resume/recovery guidance (false-positive fix)."""
        failed: list[str] = []
        if isinstance(verifier_details, dict):
            d = verifier_details
            for _ in range(3):
                if isinstance(d, dict) and isinstance(d.get("details"), dict):
                    d = d["details"]
                else:
                    break
            er = d.get("eval_result") if isinstance(d, dict) else None
            if isinstance(er, dict):
                if isinstance(er.get("checks"), list):
                    failed += [str(c.get("detail"))[:140] for c in er["checks"] if isinstance(c, dict) and not c.get("ok")]
                if isinstance(er.get("groups"), list):
                    for g in er["groups"]:
                        if isinstance(g, dict) and not g.get("ok"):
                            failed += [str(c.get("detail"))[:140] for c in g.get("checks", [])
                                       if isinstance(c, dict) and not c.get("ok")]
            if isinstance(d, dict) and isinstance(d.get("checks"), dict):
                failed += [f"{k}={v}" for k, v in d["checks"].items() if v is False]
            if isinstance(d, dict) and isinstance(d.get("error"), str):
                failed.append(d["error"][:140])
        elif isinstance(verifier_details, (list, tuple)):
            failed = [str(x)[:140] for x in verifier_details]
        elif isinstance(verifier_details, str):
            failed = [verifier_details[:140]]
        failed = [f for f in failed if f][:5]
        self.done_rejections += 1
        self.done_fail_streak += 1
        self.force_replan_next = True
        self.events.append({"t": "final_verifier_failed", "step": self.step_count, "failed": failed})
        hint = ("Ground-truth verification failed after the agent reported success"
                + (": " + "; ".join(failed[:3]) if failed else "")
                + ". Resume and fix the unmet requirement before finishing.")
        return {
            "resume": True,
            "replan": True,
            "reasons": failed,
            "hints": [hint, self._done_resume_hint()],
            "next_actions": self._done_resume_actions(),
        }

    def _done_resume_hint(self) -> str:
        if "missing_save" in self.events[-1].get("reasons", []) if self.events else False:
            return "Press Command-S after the last edit."
        return "Check the ground-truth checks above against the current screen before replying done again."

    def _done_resume_actions(self) -> list[dict]:
        out: list[dict] = []
        if self.reqs.requires_save and not self._saved_after_last_edit():
            out.append({"action": "key", "key": "cmd+s"})
        cand = self._find_submit_control(self.current_obs)
        if self.reqs.requires_submit and cand:
            out.append(cand)
        return out[:3]

    # ------------------------------------------------------------------ summary / abort
    def should_abort(self) -> tuple[bool, str | None]:
        if self.abort_reason:
            return True, self.abort_reason
        if self.steps_since_new_state >= self.cfg.no_new_state_hard_limit:
            self.abort_reason = "no_progress_limit"
            return True, self.abort_reason
        return False, None

    def summary(self) -> dict:
        reasons = collections.Counter(b["reason"] for b in self.blocked)
        return {
            "steps": self.step_count,
            "attempts": len(self.attempts),
            "blocks": len(self.blocked),
            "block_reasons": dict(reasons),
            "replans": self._replans,
            "done_attempts": self.done_attempts,
            "done_rejections": self.done_rejections,
            "done_fail_streak": self.done_fail_streak,
            "accepted_done": self.accepted_done,
            "seen_states": len(self._seen_sigs),
            "steps_since_new_state": self.steps_since_new_state,
            "invalid_id_total": self.invalid_id_total,
            "abort_reason": self.abort_reason,
            "budget_phase": self.budget_plan().phase,
            "apps": [list(x) for x in self.memory.app_history],
            "entities": [e.value for e in sorted(self.memory.entities.values(), key=lambda e: -e.last_step)[:8]],
            "typed_buffer": self.typed_buffer[:120],
            "had_selection_before_type": self.had_selection_before_type,
            "events": self.events[-30:],
        }