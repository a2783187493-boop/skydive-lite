#!/usr/bin/env python3
"""Final blind evaluation harness for Skydive Live (blind_final_v1).

Evaluates the frozen, never-trained-on blind set in pipeline/blind_final/tasks.json against the
real Mac (Safari fixtures, native Calculator/TextEdit/Notes, cross-app chains, public websites).

Design:
  * Reuses pipeline/eval_real_tasks.py by import (in-process monkeypatch of TASKS_PATH,
    FIXTURES_DIR, HELDOUT_DIR, MEMO_DEFAULT_NAMES). eval_real_tasks.py is NEVER edited here.
  * Every run: clean reset -> baseline verifier must be false (ert.run_single enforces it) ->
    agent -> independent ground-truth verifier -> cleanup -> raw JSONL + prediction row.
  * Writes manifest.json (frozen hashes, fixture hashes, disjointness vs held-out/train),
    raw/<run_id>.jsonl, predictions.jsonl, metrics.json (with Wilson 95% CI) and SUMMARY.md.
  * Refuses to run a suite if FROZEN.sha256 does not match the current blind tasks/fixtures
    (unless --allow-modified-blind-set is passed for debugging; never for reported results).

Examples:
  .venv/bin/python eval_blind.py --list-tasks
  .venv/bin/python eval_blind.py --list-backends
  .venv/bin/python eval_blind.py --static-validate
  .venv/bin/python eval_blind.py --plan --backends local_2b,local_4b,online,online_deepseek --repeats 4
  .venv/bin/python eval_blind.py --check-setup
  .venv/bin/python eval_blind.py --check-backends --backends online_deepseek
  .venv/bin/python eval_blind.py --backends online,local_2b,local_4b,online_deepseek --repeats 4
  .venv/bin/python eval_blind.py --tasks bl_ticket_filters,bl_calc_add_mul --backends local_2b --repeats 2

NOTE: this file only builds/validates the blind harness; it does not drive the Mac UI by itself.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
SCR = PIPELINE_DIR.parent
BLIND_DIR = PIPELINE_DIR / "blind_final"
BLIND_FIXTURES_DIR = BLIND_DIR / "fixtures"
BLIND_TASKS_PATH = BLIND_DIR / "tasks.json"
FROZEN_PATH = BLIND_DIR / "FROZEN.sha256"
HELDOUT_TASKS_PATH = PIPELINE_DIR / "heldout_tasks.json"
HELDOUT_FIXTURES_DIR = PIPELINE_DIR / "heldout" / "fixtures"
TRAIN_DIR = PIPELINE_DIR / "train"
BLIND_SET_ID = "blind_final_v1"
BLIND_MEMO_NAMES = ["blind_memo.txt", "blind_safari_memo.txt"]

ALLOWED_RUNNERS = {
    "safari", "native_calc", "native_textedit", "native_notes",
    "cross_calc_form", "cross_safari_textedit",
}
RUNNER_RESET_KINDS = {
    "safari": {"safari_open"},
    "native_calc": {"calculator_clear"},
    "native_textedit": {"textedit_open_memo"},
    "native_notes": {"notes_edit_note"},
    "cross_calc_form": {"cross_calc_form"},
    "cross_safari_textedit": {"cross_safari_textedit"},
}
ALLOWED_RESET_KINDS = set().union(*RUNNER_RESET_KINDS.values())
ALLOWED_CATEGORIES = {"local_fixture", "native_office", "cross_app", "public_web"}
VERIFIER_KINDS = {"safari_state", "calculator_ax", "textedit_doc", "notes_folder"}
CHECK_TYPES = {"url_regex", "title_regex", "status_regex", "text_regex", "eval_equals"}
BUILTIN_PLACEHOLDERS = {"fixtures_path", "run_dir", "seed", "scratch", "pipeline"}
REGEX_KEYS = (
    "status_regex", "url_regex", "title_regex", "text_regex", "result_regex",
    "doc_regex", "doc_not_regex", "file_regex", "file_not_regex", "body_regex", "not_regex",
)
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?:api[_-]?key|secret|token)\s*[:=]\s*[\"'][A-Za-z0-9_\-]{24,}[\"']", re.I),
]
_PH_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


# --------------------------------------------------------------------------- small utilities
def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tasks_file(path: Path = BLIND_TASKS_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def add_task_indices(data: dict) -> list[dict]:
    tasks = data["tasks"]
    for i, t in enumerate(tasks):
        t["_task_index"] = i
    return tasks


# --------------------------------------------------------------------------- template resolution (pure)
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


def resolve_task_pure(raw_task: dict, seed: int, run_dir: Path,
                      fixtures_dir: Path = BLIND_FIXTURES_DIR,
                      pipeline_dir: Path = PIPELINE_DIR,
                      scratch_dir: Path = SCR) -> dict:
    """Standalone mirror of eval_real_tasks.resolve_task (used by static validation & tests)."""
    run_dir = Path(run_dir).resolve()
    variants = raw_task.get("variants") or [{}]
    vi = seed % len(variants) if len(variants) > 1 else 0
    variant = variants[vi] or {}
    values = {
        "fixtures_path": str(fixtures_dir),
        "run_dir": str(run_dir),
        "seed": seed,
        "scratch": str(scratch_dir),
        "pipeline": str(pipeline_dir),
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


def seed_for_variant_index(vi: int, n: int, base: int = 1000) -> int:
    """Smallest seed >= base such that seed % n == vi (n <= 1 -> base)."""
    if n <= 1:
        return base
    return base + ((vi - base) % n)


# --------------------------------------------------------------------------- freeze / hashes
def blind_content_files() -> list[Path]:
    files = [BLIND_TASKS_PATH]
    if BLIND_FIXTURES_DIR.exists():
        files += sorted(p for p in BLIND_FIXTURES_DIR.iterdir() if p.is_file())
    return [p for p in files if p.exists()]


def current_blind_hashes() -> dict[str, str]:
    out = {}
    for p in blind_content_files():
        out[str(p.relative_to(BLIND_DIR))] = sha256_file(p)
    return out


def write_freeze() -> dict[str, str]:
    hashes = current_blind_hashes()
    lines = [f"{hashes[k]}  {k}" for k in sorted(hashes)]
    FROZEN_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hashes


def check_frozen() -> dict:
    res = {"ok": False, "error": None, "mismatches": [], "missing": [], "extra": [], "hashes": {}}
    if not FROZEN_PATH.exists():
        res["error"] = f"freeze file missing: {FROZEN_PATH}"
        return res
    expected = {}
    for line in FROZEN_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            res["error"] = f"malformed FROZEN.sha256 line: {line[:80]}"
            return res
        expected[parts[1].strip()] = parts[0].strip()
    actual = current_blind_hashes()
    res["hashes"] = actual
    for k in sorted(set(expected) | set(actual)):
        if k not in actual:
            res["missing"].append(k)
        elif k not in expected:
            res["extra"].append(k)
        elif expected[k] != actual[k]:
            res["mismatches"].append({"file": k, "frozen": expected[k], "actual": actual[k]})
    res["ok"] = not res["mismatches"] and not res["missing"] and not res["extra"]
    if not res["ok"]:
        bits = []
        if res["mismatches"]:
            bits.append(f"modified={[m['file'] for m in res['mismatches']]}")
        if res["missing"]:
            bits.append(f"missing={res['missing']}")
        if res["extra"]:
            bits.append(f"extra={res['extra']}")
        res["error"] = "blind set differs from FROZEN.sha256: " + "; ".join(bits)
    return res


# --------------------------------------------------------------------------- static validation
def _iter_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for x in obj:
            yield from _iter_strings(x)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)


def _norm_ws(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def _fixture_name_from_url(url: str | None) -> str | None:
    if not url:
        return None
    m = re.match(r"^file://\{fixtures_path\}/([^?#]+)", str(url))
    return m.group(1) if m else None


def _http_host(url: str | None) -> str | None:
    if not url or not str(url).startswith(("http://", "https://")):
        return None
    return urllib.parse.urlparse(str(url)).netloc.lower()


def _extract_scripts(html: str) -> list[str]:
    return re.findall(r"<script\b([^>]*)>(.*?)</script\s*>", html, flags=re.I | re.S)


def _node_check_js(code: str, node_bin: str) -> str | None:
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
            f.write(code)
            tmp = f.name
        p = subprocess.run([node_bin, "--check", tmp], capture_output=True, text=True, timeout=20)
        os.unlink(tmp)
        if p.returncode != 0:
            return (p.stderr or p.stdout or "node --check failed").strip()[:500]
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def static_validate(verbose: bool = True, check_freeze_file: bool = True,
                    allow_modified: bool = False) -> dict:
    """Pure static validation of tasks.json + fixtures + disjointness + freeze. No macOS UI, no ert import."""
    errors: list[str] = []
    warnings: list[str] = []
    info: dict = {}

    def err(msg: str):
        errors.append(msg)

    def warn(msg: str):
        warnings.append(msg)

    if not BLIND_TASKS_PATH.exists():
        err(f"tasks file missing: {BLIND_TASKS_PATH}")
        return {"ok": False, "errors": errors, "warnings": warnings, "info": info}
    try:
        data = load_tasks_file()
    except Exception as e:  # noqa: BLE001
        err(f"tasks.json not valid JSON: {type(e).__name__}: {e}")
        return {"ok": False, "errors": errors, "warnings": warnings, "info": info}

    for key in ("version", "name", "created", "blind_policy", "tasks"):
        if key not in data:
            err(f"top-level missing key: {key}")
    tasks = data.get("tasks") or []
    if not isinstance(tasks, list) or not tasks:
        err("tasks[] missing or empty")
        return {"ok": False, "errors": errors, "warnings": warnings, "info": info}
    info["n_tasks"] = len(tasks)
    if not (10 <= len(tasks) <= 14):
        err(f"blind set must contain 10-14 tasks, found {len(tasks)}")

    ids = [t.get("id") for t in tasks]
    if len(set(ids)) != len(ids):
        err(f"duplicate task ids: {[k for k, v in collections.Counter(ids).items() if v > 1]}")
    for tid in ids:
        if not isinstance(tid, str) or not tid.startswith("bl_"):
            err(f"task id must be a bl_* string: {tid!r}")

    fixtures_dir = BLIND_FIXTURES_DIR
    used_fixtures: set[str] = set()
    n_variants_total = 0
    categories = collections.Counter()
    task_summaries = []

    for raw in tasks:
        tid = str(raw.get("id"))
        cat = raw.get("category")
        runner = raw.get("runner")
        categories[cat] += 1
        if cat not in ALLOWED_CATEGORIES:
            err(f"{tid}: category {cat!r} not in {sorted(ALLOWED_CATEGORIES)}")
        if runner not in ALLOWED_RUNNERS:
            err(f"{tid}: runner {runner!r} not supported by ert adapters {sorted(ALLOWED_RUNNERS)}")
        for k in ("title", "goal_template", "verifier", "reset", "timeout_s", "max_steps",
                  "network_dependent", "risk", "tags", "variants"):
            if k not in raw:
                err(f"{tid}: missing required key {k!r}")
        if not isinstance(raw.get("risk"), str) or len(str(raw.get("risk", ""))) < 10:
            err(f"{tid}: risk note missing/too short")
        if not isinstance(raw.get("tags"), list) or not raw.get("tags"):
            err(f"{tid}: tags must be a non-empty list")
        try:
            if not (30 <= float(raw.get("timeout_s", 0)) <= 400):
                err(f"{tid}: timeout_s out of range 30..400: {raw.get('timeout_s')}")
            if not (4 <= int(raw.get("max_steps", 0)) <= 40):
                err(f"{tid}: max_steps out of range 4..40: {raw.get('max_steps')}")
        except Exception:
            err(f"{tid}: timeout_s/max_steps must be numeric")
        if "long_horizon" in (raw.get("tags") or []) and int(raw.get("max_steps", 0)) < 12:
            err(f"{tid}: long_horizon task needs max_steps >= 12")
        if not isinstance(raw.get("network_dependent"), bool):
            err(f"{tid}: network_dependent must be bool")
        if cat == "public_web" and raw.get("network_dependent") is not True:
            err(f"{tid}: public_web task must set network_dependent=true")
        if cat != "public_web" and raw.get("network_dependent") is not False:
            err(f"{tid}: non-web task must set network_dependent=false")

        variants = raw.get("variants")
        if not isinstance(variants, list) or len(variants) < 3:
            err(f"{tid}: needs at least 3 variants, found {len(variants) if isinstance(variants, list) else variants!r}")
            variants = variants if isinstance(variants, list) else []
        n_variants_total += len(variants)
        for vi, v in enumerate(variants):
            if not isinstance(v, dict):
                err(f"{tid}: variant {vi} must be an object")

        # placeholders in template fields (everything except variants)
        tpl_obj = {k: val for k, val in raw.items() if k != "variants"}
        phs = set()
        for s in _iter_strings(tpl_obj):
            phs.update(_PH_RE.findall(s))
        custom_phs = phs - BUILTIN_PLACEHOLDERS
        for vi, v in enumerate(variants):
            if not isinstance(v, dict):
                continue
            missing = sorted(custom_phs - set(v.keys()))
            if missing:
                err(f"{tid}: variant {vi} missing variant keys {missing}")
        for k in sorted(custom_phs):
            used = any(k in s or ("{" + k + "}") in s for s in _iter_strings(tpl_obj))
            if not used:
                warn(f"{tid}: variant key {k!r} is never substituted (dead key)")

        reset = raw.get("reset") or {}
        rkind = reset.get("kind")
        if rkind not in ALLOWED_RESET_KINDS:
            err(f"{tid}: reset.kind {rkind!r} unknown")
        if runner in RUNNER_RESET_KINDS and rkind not in RUNNER_RESET_KINDS[runner]:
            err(f"{tid}: runner {runner!r} requires reset kind in {sorted(RUNNER_RESET_KINDS[runner])}, got {rkind!r}")

        verifier = raw.get("verifier") or {}
        vkind = verifier.get("kind")
        if vkind not in VERIFIER_KINDS:
            err(f"{tid}: verifier.kind {vkind!r} not in {sorted(VERIFIER_KINDS)}")
        if runner == "safari" and vkind != "safari_state":
            err(f"{tid}: safari runner should use safari_state verifier (got {vkind})")
        if runner == "native_calc" and vkind != "calculator_ax":
            err(f"{tid}: native_calc runner requires calculator_ax verifier")
        if runner in ("native_textedit", "cross_safari_textedit") and vkind != "textedit_doc":
            err(f"{tid}: {runner} requires textedit_doc verifier")
        if runner == "native_notes" and vkind != "notes_folder":
            err(f"{tid}: native_notes requires notes_folder verifier")
        if runner == "cross_calc_form" and vkind != "safari_state":
            err(f"{tid}: cross_calc_form requires safari_state verifier")

        # resolve + validate every variant
        for vi, v in enumerate(variants):
            if not isinstance(v, dict):
                continue
            seed = seed_for_variant_index(vi, len(variants))
            if len(variants) > 1 and seed % len(variants) != vi:
                err(f"{tid}: internal seed_for_variant_index bug for vi={vi}")
            run_dir = (Path(tempfile.gettempdir()) / "skydive_blind_static" / "runs_data" / "run").resolve()
            try:
                t = resolve_task_pure(raw, seed, run_dir, fixtures_dir)
            except Exception as e:  # noqa: BLE001
                err(f"{tid}[v{vi}]: resolve failed: {type(e).__name__}: {e}")
                continue
            # unresolved placeholders in resolved strings (identifier-style only)
            for s in _iter_strings({k: t.get(k) for k in ("goal", "url", "verifier", "agent_expect", "reset", "expect_re", "expect_url_any")}):
                left = _PH_RE.findall(str(s))
                if left:
                    err(f"{tid}[v{vi}]: unresolved placeholders {left} in {str(s)[:120]!r}")
            # url / fixture checks
            url = t.get("url")
            if runner in ("safari", "cross_calc_form", "cross_safari_textedit"):
                if not url:
                    err(f"{tid}[v{vi}]: missing resolved url")
                fname = _fixture_name_from_url(raw.get("url_template"))
                if fname:
                    used_fixtures.add(fname)
                    fp = fixtures_dir / fname
                    if not fp.exists():
                        err(f"{tid}[v{vi}]: fixture missing on disk: {fp}")
                    else:
                        if not t["url"].startswith("file://" + str(fixtures_dir) + "/"):
                            err(f"{tid}[v{vi}]: resolved file url does not point into {fixtures_dir}: {t['url'][:120]}")
                        if "?" in t["url"]:
                            q = urllib.parse.parse_qs(urllib.parse.urlparse(t["url"]).query)
                            if "seed" not in q:
                                warn(f"{tid}[v{vi}]: fixture url has no seed param")
                elif url and not url.startswith("http"):
                    err(f"{tid}[v{vi}]: unexpected url template: {url[:100]}")
            # reset url/path checks
            r = t.get("reset") or {}
            if rkind in ("textedit_open_memo", "cross_safari_textedit"):
                rf = r.get("file")
                if not rf:
                    err(f"{tid}[v{vi}]: reset.file missing")
                else:
                    rp = Path(rf)
                    if rp.name not in BLIND_MEMO_NAMES:
                        err(f"{tid}[v{vi}]: memo file {rp.name!r} not in BLIND_MEMO_NAMES {BLIND_MEMO_NAMES}")
                    if not str(rp).startswith(str(run_dir)):
                        err(f"{tid}[v{vi}]: reset.file must live under run_dir: {rf}")
                    if not str(r.get("content", "")).strip():
                        err(f"{tid}[v{vi}]: reset.content empty")
                    if "ORIGINAL" not in str(r.get("content", "")):
                        err(f"{tid}[v{vi}]: reset.content must contain 'ORIGINAL' (eval_real_tasks.reset_textedit_open_memo ok-check contract)")
            if rkind == "cross_safari_textedit":
                if not r.get("url_template"):
                    err(f"{tid}[v{vi}]: cross_safari_textedit reset.url_template missing")
                else:
                    rfname = _fixture_name_from_url(r.get("url_template"))
                    if rfname:
                        used_fixtures.add(rfname)
                        if not (fixtures_dir / rfname).exists():
                            err(f"{tid}[v{vi}]: reset fixture missing: {rfname}")
            if rkind == "cross_calc_form":
                if not r.get("url_template"):
                    err(f"{tid}[v{vi}]: cross_calc_form reset.url_template missing")
                else:
                    rfname = _fixture_name_from_url(r.get("url_template"))
                    if rfname:
                        used_fixtures.add(rfname)
                        if not (fixtures_dir / rfname).exists():
                            err(f"{tid}[v{vi}]: reset fixture missing: {rfname}")
            if rkind == "notes_edit_note":
                folder = r.get("folder")
                if not folder or not str(folder).startswith("SkydiveBlind"):
                    err(f"{tid}[v{vi}]: notes reset.folder should be a dedicated SkydiveBlind* folder, got {folder!r}")
                if folder == "SkydiveHeldout":
                    err(f"{tid}[v{vi}]: notes folder must not reuse heldout folder")
                if not str(r.get("placeholder_body", "")).strip():
                    err(f"{tid}[v{vi}]: notes reset.placeholder_body missing")
                elif "ORIGINAL NOTE" not in str(r.get("placeholder_body", "")):
                    err(f"{tid}[v{vi}]: notes reset.placeholder_body must contain 'ORIGINAL NOTE' "
                        f"(eval_real_tasks.reset_notes_edit_note ok-check contract)")

            # agent_expect
            ae = t.get("agent_expect") or {}
            if ae.get("expect_re"):
                try:
                    re.compile(ae["expect_re"])
                except re.error as e:
                    err(f"{tid}[v{vi}]: agent_expect.expect_re does not compile: {e}")
            if not ae.get("expect_re") and not ae.get("expect_url_any"):
                err(f"{tid}[v{vi}]: agent_expect needs expect_re or expect_url_any")
            if ae.get("expect_url_any") and not all(isinstance(x, str) and x for x in ae["expect_url_any"]):
                err(f"{tid}[v{vi}]: expect_url_any entries must be non-empty strings")

            # verifier structure + regex compile
            ver = t.get("verifier") or {}
            vk = ver.get("kind")
            compiled_any = False

            def _check_group(group, path):
                nonlocal compiled_any
                mode = str(group.get("mode", "all")).lower()
                if mode not in ("all", "any"):
                    err(f"{tid}[v{vi}]: verifier group {path} bad mode {mode!r}")
                if group.get("groups"):
                    for gi, g in enumerate(group["groups"]):
                        _check_group(g, f"{path}.groups[{gi}]")
                    return
                checks = group.get("checks") or []
                if not isinstance(checks, list) or not checks:
                    err(f"{tid}[v{vi}]: verifier group {path} has no checks")
                    return
                for ci, chk in enumerate(checks):
                    ct = chk.get("type")
                    if ct not in CHECK_TYPES:
                        err(f"{tid}[v{vi}]: verifier check {path}[{ci}] unknown type {ct!r}")
                        continue
                    if "regex" in chk:
                        try:
                            re.compile(chk["regex"])
                            compiled_any = True
                        except re.error as e:
                            err(f"{tid}[v{vi}]: verifier regex {path}[{ci}] bad: {e}")
                    elif ct.endswith("_regex"):
                        err(f"{tid}[v{vi}]: verifier check {path}[{ci}] missing regex")
                    if ct == "eval_equals":
                        if not chk.get("path"):
                            err(f"{tid}[v{vi}]: eval_equals missing path at {path}[{ci}]")
                        if "value" not in chk:
                            err(f"{tid}[v{vi}]: eval_equals missing value at {path}[{ci}]")

            if vk == "safari_state":
                _check_group(ver, "verifier")
                if not compiled_any:
                    warn(f"{tid}[v{vi}]: safari_state verifier has no regex checks (only eval_equals)")
            else:
                for rk in REGEX_KEYS:
                    if rk in ver:
                        try:
                            re.compile(ver[rk])
                        except re.error as e:
                            err(f"{tid}[v{vi}]: verifier.{rk} does not compile: {e}")
                if vk == "calculator_ax" and not ver.get("result_regex"):
                    err(f"{tid}[v{vi}]: calculator_ax verifier missing result_regex")
                if vk == "textedit_doc":
                    rf = ver.get("file")
                    if not rf:
                        err(f"{tid}[v{vi}]: textedit_doc verifier missing file")
                    else:
                        rp = Path(rf)
                        if rp.name not in BLIND_MEMO_NAMES:
                            err(f"{tid}[v{vi}]: textedit_doc file {rp.name!r} not in BLIND_MEMO_NAMES")
                        if not str(rp).startswith(str(run_dir)):
                            err(f"{tid}[v{vi}]: textedit_doc file must live under run_dir: {rf}")
                    if not (ver.get("doc_regex") or ver.get("file_regex")):
                        err(f"{tid}[v{vi}]: textedit_doc verifier needs doc_regex or file_regex")
                if vk == "notes_folder":
                    if not ver.get("folder"):
                        err(f"{tid}[v{vi}]: notes_folder verifier missing folder")
                    if not (ver.get("body_regex") or ver.get("not_regex")):
                        err(f"{tid}[v{vi}]: notes_folder verifier needs body_regex or not_regex")

            # arithmetic sanity for calculator-style variants (a × b + c)
            if runner in ("native_calc", "cross_calc_form") and all(k in v for k in ("a", "b", "c", "result")):
                try:
                    if int(v["a"]) * int(v["b"]) + int(v["c"]) != int(v["result"]):
                        err(f"{tid}[v{vi}]: arithmetic mismatch {v['a']}*{v['b']}+{v['c']} != {v['result']}")
                except Exception:
                    err(f"{tid}[v{vi}]: non-integer calc variant values")

        task_summaries.append({
            "id": tid, "category": cat, "runner": runner, "variants": len(variants),
            "max_steps": raw.get("max_steps"), "timeout_s": raw.get("timeout_s"),
            "network_dependent": raw.get("network_dependent"), "tags": raw.get("tags") or [],
        })

    info["n_variants"] = n_variants_total
    info["categories"] = dict(categories)
    info["task_summaries"] = task_summaries

    # fixture directory checks
    if not fixtures_dir.exists():
        err(f"fixtures dir missing: {fixtures_dir}")
    else:
        disk = {p.name for p in fixtures_dir.iterdir() if p.is_file()}
        orphan = sorted(disk - used_fixtures - {"blind.css"})
        if orphan:
            err(f"unreferenced fixture files: {orphan}")
        extra_used = sorted(used_fixtures - disk)
        if extra_used:
            err(f"referenced fixtures missing: {extra_used}")
        info["fixtures"] = sorted(disk)
        # per-fixture static checks
        fixture_variant_counts: dict[str, int] = {}
        for raw in tasks:
            fn = _fixture_name_from_url(raw.get("url_template")) or _fixture_name_from_url((raw.get("reset") or {}).get("url_template"))
            if fn and fn not in fixture_variant_counts:
                fixture_variant_counts[fn] = len(raw.get("variants") or [])
        node_bin = shutil.which("node")
        js_checks = {}
        required_hooks = ["id=\"status\"", "__heldoutState"]
        for name in sorted(used_fixtures):
            fp = fixtures_dir / name
            if not fp.exists():
                continue
            html = fp.read_text(encoding="utf-8", errors="ignore")
            if len(html) < 800:
                err(f"fixture {name}: suspiciously small ({len(html)} bytes)")
            for hook in required_hooks:
                if hook not in html:
                    err(f"fixture {name}: missing required hook {hook!r}")
            # fixtures that derive seed-indexed values must match the task's variant count
            for arr_m in re.finditer(r"var\s+(CODES|EMAILS)\s*=\s*\[([^\]]*)\]", html):
                items = re.findall(r'"([^"]*)"', arr_m.group(2))
                nvar = fixture_variant_counts.get(name)
                if nvar is not None and len(items) != nvar:
                    err(f"fixture {name}: {arr_m.group(1)} has {len(items)} entries but task has {nvar} variants "
                        f"(seed % n mapping must match)")
            if "blind.css" in html and not (fixtures_dir / "blind.css").exists():
                err(f"fixture {name}: references blind.css but it is missing")
            scripts = _extract_scripts(html)
            inline = [code for attrs, code in scripts if "src=" not in attrs.lower()]
            external = [attrs for attrs, _ in scripts if "src=" in attrs.lower()]
            if external:
                err(f"fixture {name}: external <script src=...> not allowed (offline + DOM-sim requirement): {external}")
            if not inline:
                err(f"fixture {name}: no inline <script>")
            if node_bin:
                errs = []
                for i, code in enumerate(inline):
                    e = _node_check_js(code, node_bin)
                    if e:
                        errs.append(f"script[{i}]: {e}")
                js_checks[name] = errs
            if ("https://" in html or "http://" in html) and name not in ("booking_lookup.html",):
                warn(f"fixture {name}: contains http(s) text/links — blind fixtures should be offline")
        info["js_syntax"] = {"node": node_bin or None,
                             "checked": len(js_checks), "errors": {k: v for k, v in js_checks.items() if v}}
        if not node_bin:
            warn("node not available: HTML/JS syntax check skipped")

    # disjointness vs held-out set (read-only)
    disjoint = {"heldout_present": HELDOUT_TASKS_PATH.exists(), "id_overlap": [], "fixture_overlap": [],
                "host_overlap": [], "goal_overlap": [], "variant_value_overlap": []}
    if HELDOUT_TASKS_PATH.exists():
        try:
            hdata = json.loads(HELDOUT_TASKS_PATH.read_text(encoding="utf-8"))
            htasks = hdata.get("tasks") or []
            h_ids = {t.get("id") for t in htasks}
            disjoint["id_overlap"] = sorted(set(ids) & h_ids)
            h_fixtures = set()
            h_hosts = set()
            for t in htasks:
                fn = _fixture_name_from_url(t.get("url_template"))
                if fn:
                    h_fixtures.add(fn)
                hh = _http_host(t.get("url_template"))
                if hh:
                    h_hosts.add(hh)
            b_fixtures = set(used_fixtures)
            b_hosts = set()
            for t in tasks:
                hh = _http_host(t.get("url_template"))
                if hh:
                    b_hosts.add(hh)
            disjoint["fixture_overlap"] = sorted(b_fixtures & h_fixtures)
            disjoint["host_overlap"] = sorted(b_hosts & h_hosts)
            # held-out fixture content similarity (filenames + normalized text)
            def _strip_tags(s):
                s = re.sub(r"<script.*?</script>", " ", s, flags=re.S | re.I)
                s = re.sub(r"<style.*?</style>", " ", s, flags=re.S | re.I)
                return _norm_ws(re.sub(r"<[^>]+>", " ", s)).lower()
            h_texts = {}
            if HELDOUT_FIXTURES_DIR.exists():
                for p in HELDOUT_FIXTURES_DIR.glob("*.html"):
                    try:
                        h_texts[p.name] = set(_strip_tags(p.read_text(encoding="utf-8", errors="ignore")).split())
                    except Exception:
                        pass
            text_overlaps = []
            for name in sorted(used_fixtures):
                fp = fixtures_dir / name
                if not fp.exists():
                    continue
                bt = set(_strip_tags(fp.read_text(encoding="utf-8", errors="ignore")).split())
                if not bt:
                    continue
                for hn, ht in h_texts.items():
                    if not ht:
                        continue
                    j = len(bt & ht) / float(len(bt | ht))
                    if j >= 0.55:
                        text_overlaps.append({"blind": name, "heldout": hn, "jaccard": round(j, 3)})
            disjoint["fixture_text_similarity"] = text_overlaps
            if text_overlaps:
                err(f"blind fixture text too similar to held-out fixture (jaccard>=0.55): {text_overlaps}")
            # goal template similarity
            from difflib import SequenceMatcher
            goal_overlaps = []
            for t in tasks:
                for ht in htasks:
                    a = _norm_ws(t.get("goal_template", "")).lower()
                    b = _norm_ws(ht.get("goal_template", "")).lower()
                    r = SequenceMatcher(None, a, b).ratio()
                    if r >= 0.72:
                        goal_overlaps.append({"blind": t.get("id"), "heldout": ht.get("id"), "ratio": round(r, 3)})
            disjoint["goal_overlap"] = sorted(goal_overlaps, key=lambda x: -x["ratio"])[:20]
            if goal_overlaps:
                err(f"blind goal_template too similar to held-out goal_template (ratio>=0.72): {goal_overlaps[:5]}")
            # variant value overlap (distinctive values)
            def _variant_values(ts):
                vals = {}
                for t in ts:
                    for v in t.get("variants") or []:
                        if isinstance(v, dict):
                            for k, val in v.items():
                                s = str(val).strip()
                                if len(s) >= 5 or any(ch.isdigit() for ch in s):
                                    vals.setdefault(s.lower(), set()).add(t.get("id"))
                return vals
            hv = _variant_values(htasks)
            bv = _variant_values(tasks)
            shared = {k: {"blind": sorted(bv[k]), "heldout": sorted(hv[k])}
                      for k in set(bv) & set(hv) if not k.isdigit()}
            disjoint["variant_value_overlap"] = shared
            if shared:
                warn(f"variant values shared with held-out set (benign unless task-specific): {sorted(shared)[:12]}")
            # report distinctive overlap counts
            info["disjointness"] = disjoint
            for k in ("id_overlap", "fixture_overlap", "host_overlap"):
                if disjoint[k]:
                    err(f"blind set overlaps held-out set on {k}: {disjoint[k]}")
        except Exception as e:  # noqa: BLE001
            err(f"failed to compare against held-out tasks: {type(e).__name__}: {e}")
    else:
        warn(f"held-out tasks file not found ({HELDOUT_TASKS_PATH}); disjointness check skipped")

    # training-data contamination check (read-only; optional)
    train_hits = {}
    if TRAIN_DIR.exists():
        train_files = sorted(p for p in TRAIN_DIR.glob("*.jsonl") if p.is_file()) + \
                      sorted(p for p in (TRAIN_DIR / "data").glob("*.jsonl")) if (TRAIN_DIR / "data").exists() else \
                      sorted(p for p in TRAIN_DIR.glob("*.jsonl") if p.is_file())
        needles = set(ids) | set(used_fixtures)
        # fixture names without .html extension as well, plus distinctive variant values
        needles |= {n.replace(".html", "") for n in used_fixtures}
        for t in tasks:
            for v in t.get("variants") or []:
                if isinstance(v, dict):
                    for val in v.values():
                        s = str(val).strip()
                        if len(s) >= 8:
                            needles.add(s)
        for fp in train_files:
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for nd in needles:
                if nd and nd in text:
                    train_hits.setdefault(str(fp.relative_to(PIPELINE_DIR)), []).append(nd)
        for tf, hits in train_hits.items():
            hard = [h for h in hits if h in ids or h in used_fixtures or h.replace(".html", "") in {n.replace(".html", "") for n in used_fixtures}]
            if hard:
                err(f"blind identifiers found in training data {tf}: {sorted(hard)[:8]}")
            else:
                warn(f"blind variant value strings found in {tf} (check context): {sorted(hits)[:8]}")
        info["train_scan"] = {"files": [str(p.relative_to(PIPELINE_DIR)) for p in train_files],
                              "hits": {k: sorted(set(v))[:12] for k, v in train_hits.items()}}
    else:
        info["train_scan"] = {"skipped": f"no train dir at {TRAIN_DIR}"}

    # secret scan across blind_final + eval_blind.py
    secret_hits = []
    scan_files = [PIPELINE_DIR / "eval_blind.py"] + [p for p in BLIND_DIR.rglob("*") if p.is_file() and "runs" not in p.parts and "__pycache__" not in p.parts]
    for fp in scan_files:
        if fp.suffix not in (".py", ".json", ".md", ".html", ".css", ".js", ".sha256", ".txt"):
            continue
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pat in SECRET_PATTERNS:
            if pat.search(txt):
                secret_hits.append(str(fp.relative_to(PIPELINE_DIR)))
                break
    if secret_hits:
        err(f"possible secret/token pattern found in files: {sorted(set(secret_hits))}")

    # freeze check
    if check_freeze_file:
        fr = check_frozen()
        info["frozen"] = {"ok": fr["ok"], "error": fr["error"]}
        if not fr["ok"]:
            if allow_modified:
                warn(f"FROZEN.sha256 mismatch ignored via --allow-modified-blind-set: {fr['error']}")
            elif FROZEN_PATH.exists():
                err(fr["error"] + " (re-run --freeze only if this is a new blind version; prior results are invalidated)")
            else:
                err(f"{fr['error']} (run --freeze once after the blind set is final)")

    ok = not errors
    if verbose:
        print(f"BLIND STATIC VALIDATION: {'OK' if ok else 'FAILED'}")
        print(f"  tasks={len(tasks)} variants={n_variants_total} categories={dict(categories)} fixtures={len(used_fixtures)}")
        if info.get("js_syntax", {}).get("node"):
            js = info["js_syntax"]
            print(f"  node syntax check: {js['checked']} fixture(s) checked, errors={js['errors'] or 'none'}")
        if "disjointness" in info:
            d = info["disjointness"]
            print(f"  disjoint vs heldout: id={d['id_overlap']} fixture={d['fixture_overlap']} host={d['host_overlap']} "
                  f"goal_sim={len(d['goal_overlap'])} variant_shared={len(d['variant_value_overlap'])}")
        if "train_scan" in info and "files" in info["train_scan"]:
            th = info["train_scan"]["hits"]
            print(f"  train scan: {len(info['train_scan']['files'])} jsonl files, hits={ {k: len(v) for k, v in th.items()} or 'none'}")
        for w in warnings:
            print(f"  WARN: {w}")
        for e in errors:
            print(f"  ERROR: {e}")
    return {"ok": ok, "errors": errors, "warnings": warnings, "info": info}


# --------------------------------------------------------------------------- eval_real_tasks import + patch
def import_ert():
    """Import the held-out harness and redirect its module globals to the blind set (no file edits)."""
    if str(PIPELINE_DIR) not in sys.path:
        sys.path.insert(0, str(PIPELINE_DIR))
    if str(PIPELINE_DIR / "src") not in sys.path:
        sys.path.insert(0, str(PIPELINE_DIR / "src"))
    import eval_real_tasks as ert
    ert.HELDOUT_DIR = BLIND_DIR
    ert.FIXTURES_DIR = BLIND_FIXTURES_DIR
    ert.TASKS_PATH = BLIND_TASKS_PATH
    ert.MEMO_DEFAULT_NAMES = list(BLIND_MEMO_NAMES)
    return ert


# --------------------------------------------------------------------------- metrics / CI
def wilson_ci(successes: int, n: int, z: float = 1.96) -> list[float] | None:
    if not n:
        return None
    p = successes / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def decorate_metrics(m: dict) -> dict:
    """Add Wilson 95% CIs to every subset summary in-place; return m."""
    if isinstance(m, dict):
        if "successes" in m and "applicable" in m:
            m["success_rate_ci95_wilson"] = wilson_ci(int(m["successes"]), int(m["applicable"]))
        for v in m.values():
            decorate_metrics(v)
    elif isinstance(m, list):
        for v in m:
            decorate_metrics(v)
    return m


def write_blind_summary_md(path: Path, metrics: dict, manifest: dict):
    lines = []
    lines.append(f"# Final blind evaluation (blind_final_v1) — run `{manifest['suite_run_id']}`\n")
    lines.append(f"- Started: {manifest.get('started_at')} · Finished: {manifest.get('finished_at')}")
    lines.append(f"- Host: {manifest.get('host', {}).get('macos', '')} / {manifest.get('host', {}).get('machine', '')} / Python {manifest.get('host', {}).get('python', '')}")
    plan = manifest["plan"]
    lines.append(f"- Blind tasks: {len(plan['tasks'])} · Backends: {', '.join(plan['backends'])} · Repeats: {plan['repeats']} · "
                 f"Seeds: {plan.get('seeds') if plan.get('seeds') else 'seed_base=' + str(plan.get('seed_base'))} · cold_runs: {plan.get('cold_runs')}")
    lines.append(f"- Blind set frozen: {manifest.get('frozen', {}).get('ok')} · tasks sha256: `{manifest.get('tasks_sha256')}`")
    lines.append(f"- Disjoint vs held-out: id_overlap={manifest.get('disjointness', {}).get('id_overlap')} "
                 f"fixture_overlap={manifest.get('disjointness', {}).get('fixture_overlap')} host_overlap={manifest.get('disjointness', {}).get('host_overlap')}")
    lines.append("")
    ov = metrics["overall"]
    lines.append("## Overall (all backends pooled)\n")
    lines.append(f"- Applicable runs: {ov['applicable']} (not applicable: {ov['not_applicable']}, preempted excluded: {ov['environment_preempted_excluded']})")
    lines.append(f"- Success: {ov['successes']}/{ov['applicable']} = {ov['success_rate']} · Wilson 95% CI {ov.get('success_rate_ci95_wilson')}")
    lines.append(f"- Recovery: {ov['recovery']['recovered']}/{ov['recovery']['runs_with_recovery_events']} runs with recovery events succeeded (rate {ov['recovery']['recovery_rate']})")
    lines.append("")
    lines.append("## Per backend\n")
    lines.append("| backend | success (95% CI) | recovery | wall p50/p90/p95 (s) | step p50/p90/p95 (ms) | VLM p50/p90/p95 (ms) | OCR p50/p90/p95 (ms) | failure types |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for b, m in metrics["by_backend"].items():
        lat = m["latency"]

        def trio(st):
            return f"{st['p50']}/{st['p90']}/{st['p95']}" if st["n"] else "—"

        rec = (f"{m['recovery']['recovered']}/{m['recovery']['runs_with_recovery_events']} ({m['recovery']['recovery_rate']})"
               if m["recovery"]["runs_with_recovery_events"] else "—")
        ft = ", ".join(f"{k}={v}" for k, v in sorted(m["failure_taxonomy"].items())) or "—"
        lines.append(f"| {b} | {m['successes']}/{m['applicable']} = {m['success_rate']} CI {m.get('success_rate_ci95_wilson')} | {rec} | "
                     f"{trio(lat['wall_s'])} | {trio(lat['step_ms'])} | {trio(lat['vlm_ms'])} | {trio(lat['ocr_ms'])} | {ft} |")
    lines.append("")
    lines.append("## Cold vs warm tags\n")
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
    cats = {t["id"]: t["category"] for t in load_tasks_file()["tasks"]}
    lines.append("| task | category | " + " | ".join(backs) + " |")
    lines.append("|---|---|" + "|".join(["---"] * len(backs)) + "|")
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
    lines.append("- `cold` = first `cold_runs` run(s) of each backend in this suite; `warm` = later runs. Order: repeat -> task -> backend -> seed.")
    lines.append("- Latency percentiles: linear interpolation over pooled step samples (VLM/OCR/step) and over runs (wall_s); see metrics.json for per-run lists.")
    lines.append("- Success rate 95% CI is the Wilson score interval over applicable runs (excludes not_applicable / environment_preempted).")
    lines.append("- Raw per-run JSONL: `raw/<run_id>.jsonl`; predictions: `predictions.jsonl`; task/seed/fixture/freeze manifest: `manifest.json`.")
    lines.append("- This suite is the final untouched blind set (blind_final_v1). Do not use it for training, tuning or model selection.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- backend / manifest helpers
def _backend_manifest_info(ert, b: str) -> dict:
    spec = dict(ert.BACKENDS[b])
    mh = ""
    if spec.get("model_rel"):
        mp = SCR / "models" / spec["model_rel"]
        mh = ert.dir_model_hash(mp)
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
        mh = f"composite:{ert.dir_model_hash(SCR / 'models' / 'qwen3.5-2b-4bit')}+remote:basalt:qwen4"
    else:
        mh = str(spec.get("model_hash") or "")
    spec["model_hash"] = mh
    return spec


def _deepseek_runtime(ert) -> dict | None:
    try:
        import deepseek_client as _ds
        return {
            "endpoint_host": _ds.endpoint_host(), "model": _ds.model_name(),
            "reasoning_effort": _ds.reasoning_effort(), "max_tokens": _ds.max_tokens_default(),
            "timeout_s": _ds.timeout_default(), "retries": _ds.retries_default(),
            "response_format_json_object": _ds.json_mode_default(),
            "enable_thinking_false": not _ds.enable_thinking_default(),
            "key_source": _ds.key_source(),
        }
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def build_blind_manifest(ert, args, tasks: list[dict], backends: list[str], suite_id: str,
                         suite_dir: Path, seeds_explicit: list[int] | None) -> dict:
    try:
        sw = subprocess.run(["sw_vers"], capture_output=True, text=True, timeout=3).stdout.strip().replace("\n", "; ")
    except Exception:
        sw = platform.platform()
    fixtures = {}
    for f in sorted(BLIND_FIXTURES_DIR.glob("*")):
        if f.is_file():
            fixtures[f.name] = {"bytes": f.stat().st_size, "sha256": sha256_file(f)}
    b_info = {b: _backend_manifest_info(ert, b) for b in backends}
    try:
        A = ert.load_agents()
        stream = A["va"].get_stream_status()
    except Exception as e:  # noqa: BLE001
        stream = {"error": f"{type(e).__name__}: {e}"}
    fr = check_frozen()
    sv = static_validate(verbose=False, check_freeze_file=False)
    return {
        "suite_run_id": suite_id,
        "started_at": now_iso(),
        "timestamp": time.time(),
        "blind_set": BLIND_SET_ID,
        "harness": "pipeline/eval_blind.py",
        "harness_sha256": sha256_file(Path(__file__)),
        "engine": "pipeline/eval_real_tasks.py (imported, monkeypatched in-process; not edited)",
        "engine_sha256": sha256_file(PIPELINE_DIR / "eval_real_tasks.py"),
        "blind_tasks": str(BLIND_TASKS_PATH),
        "tasks_sha256": sha256_file(BLIND_TASKS_PATH),
        "blind_tasks_version": load_tasks_file()["version"],
        "blind_policy": load_tasks_file().get("blind_policy"),
        "frozen": {"file": str(FROZEN_PATH), "ok": fr["ok"], "error": fr["error"], "hashes": fr["hashes"]},
        "fixtures": fixtures,
        "disjointness": (sv.get("info") or {}).get("disjointness") or {},
        "static_validation": {"ok": sv["ok"], "errors": sv["errors"], "warnings": sv["warnings"]},
        "host": {"platform": platform.platform(), "macos": sw, "machine": platform.machine(),
                 "python": sys.version.split()[0], "executable": sys.executable, "cwd": os.getcwd()},
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "plan": {
            "suite_dir": str(suite_dir),
            "repeats": int(getattr(args, "_resolved_repeats", args.repeats or 1)),
            "seeds": seeds_explicit,
            "seed_base": int(args.seed_base),
            "cold_runs": int(args.cold_runs),
            "tasks": [t["id"] for t in tasks],
            "backends": backends,
            "order": "repeat -> task -> backend -> seed",
        },
        "backends": b_info,
        "runtime": {
            "live_stream": {k: stream.get(k) for k in ("ok", "seq", "fps", "width", "height", "frame_age_ms", "clients") if isinstance(stream, dict)},
            "ports": {"basalt": getattr(args, "port", None), "local_2b": getattr(args, "local_2b_port", None),
                      "local_4b": getattr(args, "local_4b_port", None), "vision_ports": getattr(args, "vision_ports", None)},
            "local_health_start": {str(p): ert.LocalServerManager.health(p) for p in (args.local_2b_port, args.local_4b_port)},
            "deepseek_api": _deepseek_runtime(ert) if "online_deepseek" in backends else None,
        },
    }


# --------------------------------------------------------------------------- selection
def select_tasks_pure(all_tasks: list[dict], spec: str | None) -> list[dict]:
    if spec in (None, "", "all"):
        return list(all_tasks)
    wanted = [x.strip() for x in spec.split(",") if x.strip()]
    by_id = {t["id"]: t for t in all_tasks}
    out = []
    for w in wanted:
        if w not in by_id:
            raise SystemExit(f"unknown blind task id {w!r}; available: {', '.join(by_id)}")
        out.append(by_id[w])
    return out


def select_backends(ert, spec: str | None, default: str = "online,local_2b,local_4b,online_deepseek") -> list[str]:
    if spec in (None, ""):
        spec = default
    if str(spec).strip().lower() == "all":
        return list(ert.BACKEND_ORDER)
    out = []
    for tok in [x.strip() for x in str(spec).split(",") if x.strip()]:
        key = ert.BACKEND_ALIASES.get(tok.lower())
        if not key or key not in ert.BACKENDS:
            raise SystemExit(f"unknown backend {tok!r}; available: {', '.join(ert.BACKEND_ORDER)}")
        if key not in out:
            out.append(key)
    return out


def resolve_seeds(args) -> list[int] | None:
    if not args.seeds:
        return None
    out = []
    for tok in str(args.seeds).split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = int(tok)
        if v not in out:
            out.append(v)
    if not out:
        raise SystemExit("--seeds gave no valid integers")
    return out


def build_plan_rows(tasks: list[dict], backends: list[str], repeats: int, seeds_explicit: list[int] | None,
                    seed_base: int, cold_runs: int) -> list[dict]:
    rows = []
    backend_counts: collections.Counter = collections.Counter()
    run_index = 0
    for rep in range(repeats):
        for raw in tasks:
            nvar = len(raw.get("variants") or [{}])
            for b in backends:
                seeds_for = seeds_explicit if seeds_explicit else [seed_base + int(raw.get("_task_index", 0)) * 100 + rep]
                for seed in seeds_for:
                    bidx = backend_counts[b]
                    backend_counts[b] += 1
                    cw = "cold" if bidx < cold_runs else "warm"
                    run_index += 1
                    vi = seed % nvar if nvar > 1 else 0
                    rows.append({
                        "run_index": run_index, "repeat": rep, "task_id": raw["id"], "category": raw.get("category"),
                        "backend": b, "seed": seed, "variant_index": vi, "variant": (raw.get("variants") or [{}])[vi],
                        "cold_warm": cw, "backend_run_index": bidx,
                    })
    return rows


# --------------------------------------------------------------------------- check-setup / check-backends
def cmd_check_setup(args) -> int:
    ert = import_ert()
    data, all_tasks = ert.load_task_defs()
    tasks = select_tasks_pure(all_tasks, args.tasks)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else (BLIND_DIR / "runs" / f"setupcheck_{ts}")
    out_dir = out_dir.resolve()
    print(f"BLIND SETUP CHECK dir={out_dir} tasks={len(tasks)}", flush=True)
    return int(ert.check_setup(tasks, args, out_dir))


def _probe_deepseek() -> dict:
    """Check DeepSeek config + key availability + GET /models (no generation tokens, key never logged)."""
    out = {"ok": False, "config": {}, "key": {}, "models": {}}
    try:
        import deepseek_client as dsc
    except Exception as e:  # noqa: BLE001
        out["error"] = f"deepseek_client import failed: {type(e).__name__}: {e}"
        return out
    try:
        out["config"] = {
            "endpoint_host": dsc.endpoint_host(), "model": dsc.model_name(),
            "reasoning_effort": dsc.reasoning_effort(), "max_tokens": dsc.max_tokens_default(),
            "timeout_s": dsc.timeout_default(), "retries": dsc.retries_default(),
        }
    except Exception as e:  # noqa: BLE001
        out["config"] = {"error": f"{type(e).__name__}: {e}"}
    key = None
    try:
        kp = dsc.key_file()
        st = kp.stat() if kp.exists() else None
        out["key"] = {"file": str(kp), "exists": bool(st), "mode": (oct(st.st_mode & 0o777) if st else None),
                      "source": dsc.key_source(), "perm_ok": bool(st and not (st.st_mode & 0o077))}
        key = dsc.load_api_key()
        out["key"]["loaded"] = bool(key)
    except Exception as e:  # noqa: BLE001
        out["key"]["error"] = dsc.redact(f"{type(e).__name__}: {e}", key)
        return out
    base = dsc.base_url().rstrip("/")
    url = base + "/models"
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers={"Authorization": "Bearer " + key, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=12.0) as r:
            body = r.read().decode("utf-8", "ignore")
            status = int(getattr(r, "status", 200))
        out["models"] = {"http_status": status, "latency_ms": round((time.time() - t0) * 1000.0, 1)}
        model = dsc.model_name()
        present = model in body
        out["models"]["configured_model_present"] = present
        try:
            j = json.loads(body)
            ids = [str(m.get("id")) for m in (j.get("data") or []) if isinstance(m, dict)]
            out["models"]["n_models"] = len(ids)
            if not present and ids:
                out["models"]["sample_ids"] = ids[:8]
        except Exception:
            pass
        out["ok"] = status == 200
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", "ignore")[:400]
        except Exception:
            pass
        out["models"] = {"http_status": int(e.code), "latency_ms": round((time.time() - t0) * 1000.0, 1),
                         "error": dsc.redact(body or str(e), key)}
    except Exception as e:  # noqa: BLE001
        out["models"] = {"latency_ms": round((time.time() - t0) * 1000.0, 1),
                         "error": dsc.redact(f"{type(e).__name__}: {e}", key)}
    return out


def cmd_check_backends(args) -> int:
    ert = import_ert()
    backends = select_backends(ert, args.backends, default="online,local_2b,local_4b,online_deepseek")
    rows = []
    all_ok = True
    for b in backends:
        spec = ert.BACKENDS[b]
        kind, prov = spec.get("kind"), spec.get("provider")
        row = {"backend": b, "kind": kind, "provider": prov, "model": spec.get("model")}
        ok = True
        detail = ""
        if prov == "local_mlx":
            mp = SCR / "models" / str(spec.get("model_rel", ""))
            pref = args.local_2b_port if b == "local_2b" else args.local_4b_port
            h = ert.LocalServerManager.health(pref, timeout=1.0)
            row.update({"model_path": str(mp), "model_exists": mp.exists(), "health_port": pref,
                        "health": (h or {}).get("status"), "health_model": (h or {}).get("model")})
            ok = mp.exists()
            detail = "model dir exists" if ok else "model dir missing"
            if ok and h and h.get("status") == "ok" and str(spec.get("model_rel", "")) in str(h.get("model", "")):
                detail += " · server warm"
        elif prov == "deepseek":
            pr = _probe_deepseek()
            row.update(pr)
            ok = bool(pr.get("ok"))
            detail = (f"GET /models -> {pr.get('models', {}).get('http_status')} "
                      f"({pr.get('models', {}).get('latency_ms')} ms)") if ok else (pr.get("models", {}).get("error") or pr.get("error") or "unavailable")
        elif prov == "basalt":
            h = ert.LocalServerManager.health(args.port, timeout=1.0)
            row.update({"port": args.port, "health": (h or {}).get("status"), "health_model": (h or {}).get("model")})
            ok = bool(h and h.get("status") == "ok")
            detail = "basalt health ok" if ok else "basalt health unavailable on port"
        elif prov == "splash":
            h = ert.LocalServerManager.health(8080, timeout=1.0)
            row.update({"port": 8080, "health": (h or {}).get("status")})
            ok = bool(h)
            detail = "splash health ok" if ok else "splash health unavailable on :8080"
        else:
            detail = "no lightweight probe for this provider (registry entry only)"
        row["ok"] = ok
        row["detail"] = detail
        all_ok = all_ok and ok
        rows.append(row)
        print(f"[backend] {b:<22} ok={ok}  {detail}", flush=True)
        if b == "online_deepseek":
            print(f"          config={row.get('config')} key={ {k: v for k, v in (row.get('key') or {}).items() if k != 'error'} }", flush=True)
    out = {"ts": now_iso(), "ok": all_ok, "rows": rows}
    if args.out_dir:
        p = Path(args.out_dir) / "check_backends.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"CHECK_BACKENDS -> {p}", flush=True)
    return 0 if all_ok else 2


# --------------------------------------------------------------------------- suite run
def run_suite(args) -> int:
    ert = import_ert()
    sv = static_validate(verbose=False, check_freeze_file=True, allow_modified=args.allow_modified_blind_set)
    if not sv["ok"]:
        print("BLIND SET STATIC VALIDATION FAILED — refusing to run:", flush=True)
        for e in sv["errors"]:
            print(f"  ERROR: {e}", flush=True)
        return 2
    if (not args.verify_baseline) and not args.allow_unverified_baseline:
        print("Refusing --no-verify-baseline: blind evaluation requires reset -> baseline-false -> agent -> verify. "
              "Pass --allow-unverified-baseline to override for debugging only.", flush=True)
        return 2
    data, all_tasks = ert.load_task_defs()
    tasks = select_tasks_pure(all_tasks, args.tasks)
    backends = select_backends(ert, args.backends)
    seeds_explicit = resolve_seeds(args)
    repeats = max(1, int(args.repeats)) if args.repeats is not None else 1
    args._resolved_repeats = repeats
    tag = args.tag or "blind_suite"
    ts = time.strftime("%Y%m%d_%H%M%S")
    suite_id = f"{tag}_{ts}"
    suite_dir = Path(args.out_dir).resolve() if args.out_dir else (BLIND_DIR / "runs" / suite_id)
    (suite_dir / "raw").mkdir(parents=True, exist_ok=True)
    (suite_dir / "runs_data").mkdir(parents=True, exist_ok=True)
    (suite_dir / "artifacts").mkdir(parents=True, exist_ok=True)

    manifest = build_blind_manifest(ert, args, tasks, backends, suite_id, suite_dir, seeds_explicit)
    (suite_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    lsm = ert.LocalServerManager(suite_dir)
    holo_was_running = bool((ert.LocalServerManager.health(18100, timeout=1.0) or {}).get("model_ready"))
    print(f"BLIND SUITE {suite_id} set={BLIND_SET_ID} dir={suite_dir}", flush=True)
    print(f"tasks={len(tasks)} backends={','.join(backends)} repeats={repeats} "
          f"seeds={seeds_explicit if seeds_explicit else 'seed_base=' + str(args.seed_base)} cold_runs={args.cold_runs}", flush=True)
    print(f"frozen_ok={manifest['frozen']['ok']} tasks_sha256={manifest['tasks_sha256']}", flush=True)

    preds_path = suite_dir / "predictions.jsonl"
    preds: list[dict] = []
    backend_counts: collections.Counter = collections.Counter()
    run_index = 0
    pred_f = open(preds_path, "a", encoding="utf-8")

    def emit_pred(p: dict):
        preds.append(p)
        pred_f.write(json.dumps(p, ensure_ascii=False, default=str) + "\n")
        pred_f.flush()

    def refresh_metrics():
        try:
            m = decorate_metrics(ert.aggregate_predictions(preds, manifest))
            m["blind_set"] = BLIND_SET_ID
            (suite_dir / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:
            pass

    abort = False
    try:
        for rep in range(repeats):
            for raw in tasks:
                nvar = len(raw.get("variants") or [{}])
                for b in backends:
                    if abort:
                        break
                    seeds_for = seeds_explicit if seeds_explicit else [int(args.seed_base) + int(raw.get("_task_index", 0)) * 100 + rep]
                    for seed in seeds_for:
                        if abort:
                            break
                        bidx = backend_counts[b]
                        backend_counts[b] += 1
                        cw = "cold" if bidx < int(args.cold_runs) else "warm"
                        run_index += 1
                        vi = seed % nvar if nvar > 1 else 0
                        if not args.json_only:
                            print(f"[run {run_index}] backend={b} task={raw['id']} repeat={rep} seed={seed} variant={vi} cold_warm={cw} ...", flush=True)
                        attempt = 0
                        while True:
                            try:
                                pred = ert.run_single(raw, b, rep, seed, run_index, args, suite_dir, suite_id, bidx,
                                                      (cw if attempt == 0 else "warm"), manifest, attempt=attempt, lsm=lsm)
                            except KeyboardInterrupt:
                                print("[interrupt] stopping after current run", flush=True)
                                abort = True
                                break
                            pred["blind_set"] = BLIND_SET_ID
                            if seeds_explicit:
                                pred["seed_plan"] = "explicit"
                            emit_pred(pred)
                            if not args.json_only:
                                print(f"    -> success={pred.get('success')} baseline_ok={pred.get('baseline_ok')} steps={pred.get('steps')} "
                                      f"wall={pred.get('wall_s')}s failure={pred.get('failure_type')} "
                                      f"recovery={pred.get('recovery_event_counts')} verified_at={pred.get('verified_at')}", flush=True)
                            if pred.get("environment_preempted") and attempt < int(args.retry_preempted) and not abort:
                                attempt += 1
                                print(f"    !! Safari externally preempted ({pred.get('preempt_reason')}); retry attempt {attempt}", flush=True)
                                continue
                            break
                        if abort:
                            break
                        refresh_metrics()
                    if abort:
                        break
                if abort:
                    break
            if abort:
                break
    finally:
        pred_f.close()
        if not args.keep_local_servers:
            lsm.stop_started()
        use_holo = any(ert.BACKENDS[b]["kind"] == "holo" for b in backends)
        if use_holo and not holo_was_running and os.environ.get("SKYDIVE_KEEP_HOLO", "0") != "1":
            try:
                subprocess.run(["bash", str(PIPELINE_DIR / "holo_vlm_server.sh"), "stop"], capture_output=True, timeout=10)
            except Exception:
                pass

    metrics = decorate_metrics(ert.aggregate_predictions(preds, manifest))
    metrics["blind_set"] = BLIND_SET_ID
    manifest["finished_at"] = now_iso()
    manifest["local_servers_started"] = lsm.started_info
    (suite_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (suite_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    write_blind_summary_md(suite_dir / "SUMMARY.md", metrics, manifest)
    try:
        (BLIND_DIR / "LATEST_RUN.txt").write_text(str(suite_dir) + "\n", encoding="utf-8")
    except Exception:
        pass

    ov = metrics["overall"]
    print("", flush=True)
    print(f"BLIND SUITE DONE dir={suite_dir}", flush=True)
    print(f"OVERALL success={ov['successes']}/{ov['applicable']} ({ov['success_rate']}) CI={ov.get('success_rate_ci95_wilson')} "
          f"not_applicable={ov['not_applicable']} recovery={ov['recovery']['recovered']}/{ov['recovery']['runs_with_recovery_events']}", flush=True)
    for b, m in metrics["by_backend"].items():
        lat = m["latency"]
        print(f"BACKEND {b:<22} success={m['successes']}/{m['applicable']} ({m['success_rate']}) CI={m.get('success_rate_ci95_wilson')} "
              f"wall_p50/p90/p95={lat['wall_s']['p50']}/{lat['wall_s']['p90']}/{lat['wall_s']['p95']}s "
              f"step_p50/p90/p95={lat['step_ms']['p50']}/{lat['step_ms']['p90']}/{lat['step_ms']['p95']}ms "
              f"vlm_p50/p90/p95={lat['vlm_ms']['p50']}/{lat['vlm_ms']['p90']}/{lat['vlm_ms']['p95']}ms "
              f"failures={m['failure_taxonomy']}", flush=True)
    for p in preds:
        print(f"PRED {p['backend']} {p['task_id']} r{p['repeat']} seed={p['seed']} variant={p.get('variant_index')} "
              f"cold_warm={p['cold_warm']} success={p['success']} agent_success={p.get('agent_reported_success')} "
              f"baseline_ok={p.get('baseline_ok')} steps={p.get('steps')} wall_s={p.get('wall_s')} "
              f"failure={p.get('failure_type')} recovery={p.get('recovery_event_counts')}", flush=True)
    print(f"PREDICTIONS {preds_path}", flush=True)
    print(f"METRICS {suite_dir / 'metrics.json'}", flush=True)
    print(f"SUMMARY {suite_dir / 'SUMMARY.md'}", flush=True)
    if abort:
        return 130
    return 0 if (ov["applicable"] > 0 and ov["success_rate"] == 1.0) else 2


# --------------------------------------------------------------------------- CLI
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Final blind evaluation harness (blind_final_v1) for Skydive Live — separate untouched blind set",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--tasks", default=None, help="all | comma-separated blind task ids (default: all)")
    ap.add_argument("--backends", default=None, help="comma-separated backend ids/aliases; default online,local_2b,local_4b,online_deepseek; 'all' = every registered backend")
    ap.add_argument("--repeats", type=int, default=None, help="runs per (task, backend) per seed (default 1; use 4 to cover all 4-variant tasks)")
    ap.add_argument("--seeds", default=None, help="comma-separated explicit seeds; each seed is run repeats times per (task, backend). Default: seed_base + task_index*100 + repeat")
    ap.add_argument("--seed-base", type=int, default=1000, help="seed base when --seeds is not given")
    ap.add_argument("--cold-runs", type=int, default=1, help="first N runs of each backend are tagged cold")
    ap.add_argument("--out-dir", default=None, help="suite output dir (default blind_final/runs/<tag>_<ts>)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--port", type=int, default=18084, help="primary Basalt text port")
    ap.add_argument("--local-2b-port", type=int, default=18099)
    ap.add_argument("--local-4b-port", type=int, default=18102)
    ap.add_argument("--local-2b-alt-port", type=int, default=18101)
    ap.add_argument("--local-4b-alt-port", type=int, default=18103)
    ap.add_argument("--keep-local-servers", action="store_true", help="do not stop local MLX servers started by this harness")
    ap.add_argument("--vision-ports", default="18084,18088,18089,18085,18086,18090")
    ap.add_argument("--vision-timeout", type=float, default=20.0)
    ap.add_argument("--plan-ports", default="18084,18086,18089,18088,18090,18085")
    ap.add_argument("--plan-vision-backend", default="basalt")
    ap.add_argument("--plan-max-replans", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help="override task max_steps (0 = per-task value)")
    ap.add_argument("--retry-preempted", type=int, default=1, help="retry a run once if Safari was externally navigated away")
    ap.add_argument("--verify-baseline", dest="verify_baseline", action="store_true", default=True)
    ap.add_argument("--no-verify-baseline", dest="verify_baseline", action="store_false")
    ap.add_argument("--allow-unverified-baseline", action="store_true", help="DEBUG ONLY: allow --no-verify-baseline")
    ap.add_argument("--allow-modified-blind-set", action="store_true", help="DEBUG ONLY: run even if FROZEN.sha256 does not match")
    ap.add_argument("--json-only", action="store_true", help="suppress per-run progress lines")
    ap.add_argument("--list-tasks", action="store_true")
    ap.add_argument("--list-backends", action="store_true")
    ap.add_argument("--static-validate", action="store_true", help="validate tasks.json/fixtures/disjointness/freeze (no Mac UI)")
    ap.add_argument("--freeze", action="store_true", help="(re)write FROZEN.sha256 for the current tasks.json + fixtures (only when finalizing a blind version)")
    ap.add_argument("--check-frozen", action="store_true", help="only compare current blind files with FROZEN.sha256")
    ap.add_argument("--check-setup", action="store_true", help="reset + baseline-false verification + cleanup for each task (no agent)")
    ap.add_argument("--check-backends", action="store_true", help="lightweight availability check for selected backends (no agent, no generation tokens)")
    ap.add_argument("--plan", action="store_true", help="print the exact run matrix (task/seed/variant/cold-warm) without executing")
    # DeepSeek V4.1 Flash 1214 convenience passthrough (consumed by deepseek_client.py env vars; key never read here)
    ap.add_argument("--deepseek-base-url", default=None, help="sets SKYDIVE_DEEPSEEK_URL for online_deepseek")
    ap.add_argument("--deepseek-model", default=None, help="sets SKYDIVE_DEEPSEEK_MODEL (default deepseek-v4.1-flash-1214)")
    ap.add_argument("--deepseek-key-file", default=None, help="sets SKYDIVE_DEEPSEEK_KEY_FILE (0600 file; read in-process only)")
    ap.add_argument("--deepseek-reasoning-effort", default=None, help="sets SKYDIVE_DEEPSEEK_REASONING_EFFORT (default none)")
    ap.add_argument("--deepseek-max-tokens", type=int, default=None, help="sets SKYDIVE_DEEPSEEK_MAX_TOKENS (default 64)")
    ap.add_argument("--deepseek-timeout", type=float, default=None, help="sets SKYDIVE_DEEPSEEK_TIMEOUT (default 12)")
    ap.add_argument("--deepseek-retries", type=int, default=None, help="sets SKYDIVE_DEEPSEEK_RETRIES (default 1)")
    return ap


def apply_deepseek_env(args):
    mapping = {
        "SKYDIVE_DEEPSEEK_URL": args.deepseek_base_url,
        "SKYDIVE_DEEPSEEK_MODEL": args.deepseek_model,
        "SKYDIVE_DEEPSEEK_KEY_FILE": args.deepseek_key_file,
        "SKYDIVE_DEEPSEEK_REASONING_EFFORT": args.deepseek_reasoning_effort,
        "SKYDIVE_DEEPSEEK_MAX_TOKENS": args.deepseek_max_tokens,
        "SKYDIVE_DEEPSEEK_TIMEOUT": args.deepseek_timeout,
        "SKYDIVE_DEEPSEEK_RETRIES": args.deepseek_retries,
    }
    for k, v in mapping.items():
        if v is not None and str(v) != "":
            os.environ[k] = str(v)


def cmd_list_tasks() -> int:
    data = load_tasks_file()
    print(f"{BLIND_SET_ID} — {data.get('name')} (version {data.get('version')}, created {data.get('created')})")
    print(f"{'id':<26} {'category':<13} {'runner':<22} {'variants':<8} {'max_steps':<9} {'timeout':<7} {'net':<5} tags")
    for t in data["tasks"]:
        print(f"{t['id']:<26} {t['category']:<13} {t['runner']:<22} {len(t.get('variants') or []):<8} "
              f"{str(t.get('max_steps')):<9} {str(t.get('timeout_s')):<7} {str(t.get('network_dependent')):<5} {','.join(t.get('tags') or [])}")
    print(f"total: {len(data['tasks'])} tasks, {sum(len(t.get('variants') or []) for t in data['tasks'])} variants")
    return 0


def cmd_list_backends() -> int:
    try:
        ert = import_ert()
    except Exception as e:  # noqa: BLE001
        print(f"could not import eval_real_tasks for backend registry: {type(e).__name__}: {e}")
        print("expected backends: online, online_deepseek, local_2b, local_4b, online_vision, vision_splash, vision_holo, hybrid_plan, hybrid_local_vision")
        return 2
    for b in ert.BACKEND_ORDER:
        spec = ert.BACKENDS[b]
        print(f"{b:<22} {spec.get('kind', ''):<14} {spec.get('provider', ''):<14} {spec.get('label', '')}")
    aliases = {k: v for k, v in ert.BACKEND_ALIASES.items() if k != v}
    print("aliases:", ", ".join(f"{k}->{v}" for k, v in sorted(aliases.items())))
    return 0


def cmd_plan(args) -> int:
    data = load_tasks_file()
    all_tasks = add_task_indices(data)
    tasks = select_tasks_pure(all_tasks, args.tasks)
    ert = import_ert()
    backends = select_backends(ert, args.backends)
    seeds_explicit = resolve_seeds(args)
    repeats = max(1, int(args.repeats)) if args.repeats is not None else 1
    rows = build_plan_rows(tasks, backends, repeats, seeds_explicit, args.seed_base, args.cold_runs)
    print(f"BLIND PLAN: {len(rows)} runs = tasks {len(tasks)} x backends {len(backends)} x repeats {repeats}"
          + (f" x seeds {len(seeds_explicit)}" if seeds_explicit else ""))
    print(f"{'#':>4} {'r':>2} {'backend':<22} {'task':<26} {'seed':>6} {'var':>3} {'cold_warm':<9} variant")
    for r in rows:
        print(f"{r['run_index']:>4} {r['repeat']:>2} {r['backend']:<22} {r['task_id']:<26} {r['seed']:>6} {r['variant_index']:>3} {r['cold_warm']:<9} {json.dumps(r['variant'], ensure_ascii=False)}")
    # variant coverage summary per task
    print("\nvariant coverage (per task, across repeats/seeds):")
    for raw in tasks:
        nvar = len(raw.get("variants") or [{}])
        cov = collections.Counter(r["variant_index"] for r in rows if r["task_id"] == raw["id"] and r["backend"] == backends[0])
        missing = [i for i in range(nvar) if cov.get(i, 0) == 0]
        flag = "OK" if not missing else f"MISSING variants {missing}"
        print(f"  {raw['id']:<26} variants={nvar} covered={dict(sorted(cov.items()))} {flag}")
    return 0


def main(argv=None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    apply_deepseek_env(args)

    if args.freeze:
        if FROZEN_PATH.exists() and not args.allow_modified_blind_set:
            fr = check_frozen()
            if fr["ok"]:
                print(f"FROZEN already up to date: {FROZEN_PATH}")
                return 0
            print(f"Refusing to overwrite existing FROZEN.sha256 — {fr['error']}")
            print("A modified blind set is a NEW blind version: never re-freeze blind_final_v1 after any evaluation. "
                  "Create blind_final_v2, or pass --allow-modified-blind-set only if the set has not been used yet.")
            return 2
        hashes = write_freeze()
        print(f"FROZEN written: {FROZEN_PATH} ({len(hashes)} files)")
        for k in sorted(hashes):
            print(f"  {hashes[k][:16]}…  {k}")
        return 0
    if args.check_frozen:
        fr = check_frozen()
        print(f"FROZEN {'OK' if fr['ok'] else 'MISMATCH'}: {FROZEN_PATH}" + ("" if fr["ok"] else f" — {fr['error']}"))
        return 0 if fr["ok"] else 2
    if args.list_tasks:
        return cmd_list_tasks()
    if args.list_backends:
        return cmd_list_backends()
    if args.static_validate:
        res = static_validate(verbose=True, allow_modified=args.allow_modified_blind_set)
        return 0 if res["ok"] else 2
    if args.plan:
        return cmd_plan(args)
    if args.check_backends:
        return cmd_check_backends(args)
    if args.check_setup:
        return cmd_check_setup(args)
    return run_suite(args)


if __name__ == "__main__":
    sys.exit(main())
