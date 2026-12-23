#!/usr/bin/env python3
"""T1 PURE MODEL E2E evaluation runner for the frozen blind_final suite.

Usage:
  PYTHONPATH=src .venv/bin/python pure_eval.py --suite blind_final --tasks all \
      --backends online_deepseek --obs screenshot+ocr --repeats 2 --seed-base 1000 --cold-runs 1 \
      --tag pure_blind_online_deepseek_r2 --out-dir blind_final/runs/pure_blind_online_deepseek_r2

No AX/DOM/fusion/hints/guards/skills/pre-plan; verifier runs once after the run only (plus the
pre-run baseline contamination check). See EVAL_LAYERS_V7.md and pure_eval_plan.md.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))
if str(PIPELINE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR / "src"))

import eval_blind as eb  # noqa: E402
import pure_agent  # noqa: E402
import pure_backends  # noqa: E402

ALLOWED_BACKENDS = {"online_deepseek", "local_2b"}
BACKEND_ALIAS = {"online_deepseek": "online_deepseek", "deepseek": "online_deepseek",
                 "local_2b": "local_2b", "local": "local_2b", "local2b": "local_2b"}



def idle_seconds() -> float:
    try:
        out = subprocess.run(["ioreg", "-c", "IOHIDSystem"], capture_output=True, text=True, timeout=2).stdout
        for line in out.splitlines():
            if "HIDIdleTime" in line:
                return int(line.split()[-1]) / 1e9
    except Exception:
        pass
    return -1.0


def parse_backends(spec: str) -> list[str]:
    out = []
    for tok in [x.strip() for x in str(spec or "").split(",") if x.strip()]:
        b = BACKEND_ALIAS.get(tok.lower())
        if b not in ALLOWED_BACKENDS:
            raise SystemExit(f"unsupported pure backend {tok!r}; allowed: online_deepseek, local_2b")
        if b not in out:
            out.append(b)
    if not out:
        raise SystemExit("no backends selected")
    return out


def purity_violations(pa: dict) -> list[str]:
    v = []
    if not isinstance(pa, dict):
        return ["missing_purity_audit"]
    if pa.get("layer") != "T1_PURE":
        v.append("layer_not_T1")
    if pa.get("obs") not in ("screenshot+ocr", "screenshot", "ocr"):
        v.append("bad_obs")
    for k in ("ax_reads_for_model", "dom_reads_for_model", "hints", "guard_interventions", "skills_used",
              "preplan", "calibration", "exec_fallbacks", "in_loop_verifier_calls"):
        if int(pa.get(k) or 0) != 0:
            v.append(f"{k}={pa.get(k)}")
    if pa.get("guards"):
        v.append("guards_present")
    if pa.get("fusion") or pa.get("exp_memory_ctx") or pa.get("video_ctx"):
        v.append("forbidden_context")
    if pa.get("verified_at") not in ("after_run", None):
        v.append("bad_verified_at")
    return v


def summarize(preds: list[dict]) -> dict:
    app = [p for p in preds if p.get("applicable", True) and not p.get("environment_preempted")]
    n = len(app)
    succ = [p for p in app if p.get("success")]
    fails = collections.Counter(p.get("failure_type") or "unknown" for p in app if not p.get("success"))
    pooled_steps = [x for p in app for x in (p.get("step_ms_list") or [])]
    pooled_vlm = [x for p in app for x in (p.get("vlm_ms_list") or [])]
    pooled_ttft = [x for p in app for x in (p.get("ttft_ms_list") or [])]
    pooled_ocr = [x for p in app for x in (p.get("ocr_ms_list") or [])]
    wall = [p.get("wall_s") for p in app if isinstance(p.get("wall_s"), (int, float))]
    firsts = [p.get("first_step_ms") for p in app if isinstance(p.get("first_step_ms"), (int, float))]
    t1 = [p for p in app if p.get("layer") == "T1_PURE"]

    def lstats(xs):
        if not xs:
            return {"n": 0, "p50": None, "p90": None, "p95": None, "mean": None}
        s = sorted(float(x) for x in xs)
        import statistics
        def pct(q):
            if len(s) == 1:
                return round(s[0], 1)
            i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
            return round(s[i], 1)
        return {"n": len(s), "p50": pct(0.5), "p90": pct(0.9), "p95": pct(0.95), "mean": round(statistics.mean(s), 1)}

    return {
        "layer": "T1_PURE", "runs": len(preds), "applicable": n,
        "environment_preempted_excluded": len(preds) - n,
        "t1_clean_runs": len(t1), "successes": len(succ),
        "success_rate": round(len(succ) / n, 4) if n else None,
        "success_rate_ci95_wilson": eb.wilson_ci(len(succ), n) if n else None,
        "failure_taxonomy": dict(fails),
        "parse_fails_total": int(sum(p.get("parse_fails") or 0 for p in app)),
        "action_errors_total": int(sum(p.get("action_errors") or 0 for p in app)),
        "latency": {"wall_s": lstats(wall), "step_ms": lstats(pooled_steps), "vlm_ms": lstats(pooled_vlm),
                    "ttft_ms": lstats(pooled_ttft), "ocr_ms": lstats(pooled_ocr), "first_step_ms": lstats(firsts)},
    }


def compute_metrics(preds: list[dict], manifest: dict) -> dict:
    by_backend = {}
    for b in manifest["plan"]["backends"]:
        sub = [p for p in preds if p["backend"] == b]
        if sub:
            by_backend[b] = summarize(sub)
    by_bc = {}
    for b in by_backend:
        for cw in ("cold", "warm"):
            sub = [p for p in preds if p["backend"] == b and p.get("cold_warm") == cw]
            if sub:
                by_bc[f"{b}::{cw}"] = summarize(sub)
    by_bcat = {}
    for b in by_backend:
        for c in sorted({p.get("category") for p in preds if p["backend"] == b}):
            sub = [p for p in preds if p["backend"] == b and p.get("category") == c]
            if sub:
                by_bcat[f"{b}::{c}"] = summarize(sub)
    by_task = {}
    for p in preds:
        by_task.setdefault(p["task_id"], []).append(p)
    by_task = {t: summarize(v) for t, v in by_task.items()}
    all_pa = [p.get("purity_audit") or {} for p in preds]
    audit_summary = {
        "runs": len(preds),
        "runs_clean_t1": sum(1 for p in preds if p.get("layer") == "T1_PURE" and not p.get("purity_violations")),
        "forbidden_totals": {
            k: int(sum(int(pa.get(k) or 0) for pa in all_pa))
            for k in ("ax_reads_for_model", "dom_reads_for_model", "hints", "guard_interventions",
                      "skills_used", "preplan", "calibration", "exec_fallbacks", "in_loop_verifier_calls",
                      "baseline_verifier_calls", "final_verifier_calls")
        },
        "verified_at_after_run_runs": sum(1 for pa in all_pa if pa.get("verified_at") == "after_run"),
    }
    return {"layer": "T1_PURE", "blind_set": manifest.get("blind_set"), "overall": summarize(preds),
            "by_backend": by_backend, "by_backend_cold_warm": by_bc, "by_backend_category": by_bcat,
            "by_task": by_task, "purity_audit_summary": audit_summary}


def write_summary_md(path: Path, metrics: dict, manifest: dict):
    L = []
    L.append(f"# T1 PURE MODEL E2E — blind_final ({manifest['suite_run_id']})")
    L.append("")
    L.append("**Layer: T1_PURE (main capability metric).** Observation = live screen screenshot and/or raw "
             "visible OCR lines; generic JSON action schema; fixed CGEvent input; no guards/hints/skills/"
             "pre-plan; verifier runs once after the run (baseline contamination check before).")
    L.append("")
    L.append(f"- Started: {manifest.get('started_at')}  Finished: {manifest.get('finished_at')}")
    L.append(f"- Tasks: {manifest['plan']['n_tasks']} · Backends: {', '.join(manifest['plan']['backends'])} · "
             f"Repeats: {manifest['plan']['repeats']} · seed_base: {manifest['plan']['seed_base']} · "
             f"cold_runs: {manifest['plan']['cold_runs']} · obs: {manifest['plan']['obs']}")
    L.append("")
    L.append("## Overall")
    ov = metrics["overall"]
    L.append(f"- success: **{ov['successes']}/{ov['applicable']} = {ov['success_rate']}** "
             f"Wilson95={ov.get('success_rate_ci95_wilson')} · t1_clean_runs={ov['t1_clean_runs']} · "
             f"preempted_excluded={ov['environment_preempted_excluded']}")
    L.append(f"- failure taxonomy: {ov['failure_taxonomy']}")
    L.append("")
    L.append("## By backend")
    L.append("| backend | success | rate | Wilson95 | clean | failures | wall p50/p90/p95 (s) | step p50/p90/p95 (ms) | vlm p50/p90/p95 (ms) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for b, m in metrics["by_backend"].items():
        lat = m["latency"]
        L.append(f"| {b} | {m['successes']}/{m['applicable']} | {m['success_rate']} | {m.get('success_rate_ci95_wilson')} | "
                 f"{m['t1_clean_runs']}/{m['applicable']} | {m['failure_taxonomy']} | "
                 f"{lat['wall_s']['p50']}/{lat['wall_s']['p90']}/{lat['wall_s']['p95']} | "
                 f"{lat['step_ms']['p50']}/{lat['step_ms']['p90']}/{lat['step_ms']['p95']} | "
                 f"{lat['vlm_ms']['p50']}/{lat['vlm_ms']['p90']}/{lat['vlm_ms']['p95']} |")
    L.append("")
    L.append("## Purity audit")
    pa = metrics["purity_audit_summary"]
    L.append(f"- runs_clean_t1: {pa['runs_clean_t1']}/{pa['runs']} · verified_at_after_run: {pa['verified_at_after_run_runs']}")
    L.append(f"- forbidden totals: {pa['forbidden_totals']}")
    L.append("")
    L.append("## Per task")
    L.append("| task | n | success | failures |")
    L.append("|---|---|---|---|")
    for t, m in metrics["by_task"].items():
        L.append(f"| {t} | {m['applicable']} | {m['successes']}/{m['applicable']} | {m['failure_taxonomy']} |")
    L.append("")
    L.append("Raw logs: `raw/<run_id>.jsonl`; per-step model inputs `runs_data/<run_id>/obs/step_*.jpg`; "
             "predictions: `predictions.jsonl`.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T1 PURE MODEL E2E runner (blind_final)")
    ap.add_argument("--suite", default="blind_final", choices=["blind_final"])
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--backends", default="online_deepseek,local_2b")
    ap.add_argument("--obs", default="auto", choices=["auto", "screenshot+ocr", "screenshot", "ocr"])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--cold-runs", type=int, default=1)
    ap.add_argument("--max-steps", default="task", help="must be 'task' for reported runs")
    ap.add_argument("--timeout", default="task", help="must be 'task' for reported runs")
    ap.add_argument("--verifier", default="after-run", choices=["after-run"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--settle-ms", type=float, default=100.0)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--api-timeout", type=float, default=20.0)
    ap.add_argument("--local-port", type=int, default=18099)
    ap.add_argument("--require-idle-sec", type=float, default=0.0,
                    help="environment pacing: before each run wait until the Mac user has been idle >= N s")
    ap.add_argument("--idle-wait-max", type=float, default=900.0,
                    help="max seconds to wait for the user to go idle before stopping the suite early")
    ap.add_argument("--allow-budget-override", action="store_true",
                    help="debug/smoke only: allows non-'task' max-steps/timeout (never for reported runs)")
    return ap


def main(argv=None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.max_steps != "task" or args.timeout != "task":
        if not args.allow_budget_override:
            print("Refusing non-'task' max-steps/timeout for T1 reported runs (use --allow-budget-override for smoke only)")
            return 2
        print("WARNING: budget override active -> run is NOT a T1 reported row", flush=True)
    backends = parse_backends(args.backends)
    data, all_tasks = eb.load_tasks_file(), None
    data = eb.load_tasks_file()
    tasks = eb.add_task_indices(data)
    tasks = eb.select_tasks_pure(tasks, args.tasks)
    frozen = eb.check_frozen()
    sv = eb.static_validate(verbose=False, check_freeze_file=True)
    if not frozen.get("ok") or not sv.get("ok"):
        print("FROZEN/STATIC VALIDATION FAILED — refusing to run")
        print(json.dumps({"frozen": frozen, "static_errors": sv.get("errors")}, ensure_ascii=False, indent=1)[:2500])
        return 2
    obs_map = {b: pure_agent.resolve_obs(args.obs, b) for b in backends}
    if args.repeats < 1:
        print("--repeats must be >= 1")
        return 2
    rows = eb.build_plan_rows(tasks, backends, args.repeats, None, args.seed_base, args.cold_runs)
    tag = args.tag or "pure_blind"
    suite_dir = Path(args.out_dir).resolve() if args.out_dir else (eb.BLIND_DIR / "runs" / tag)
    if args.dry_run:
        print(json.dumps({
            "layer": "T1_PURE", "suite": args.suite, "tag": tag, "out_dir": str(suite_dir),
            "tasks": len(tasks), "backends": backends, "obs_map": obs_map, "repeats": args.repeats,
            "seed_base": args.seed_base, "cold_runs": args.cold_runs, "n_runs": len(rows),
            "verifier": "after-run only (baseline + final)", "frozen_ok": True, "static_ok": True,
            "action_schema": ["click", "type", "key", "scroll", "app", "done"],
            "purity_contract": {"ax_reads_for_model": 0, "dom_reads_for_model": 0, "fusion": False,
                                "hints": 0, "guards": [], "skills_used": 0, "preplan": 0, "calibration": 0,
                                "exec_fallbacks": 0, "in_loop_verifier_calls": 0},
            "plan_preview": rows[:4],
        }, ensure_ascii=False, indent=1))
        return 0
    suite_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("raw", "runs_data", "artifacts"):
        (suite_dir / sub).mkdir(parents=True, exist_ok=True)
    # backend preflight
    begun = {}
    for b in backends:
        be = pure_backends.make_backend(b, timeout=args.api_timeout)
        if b == "local_2b":
            try:
                be.port = args.local_port
            except Exception:
                pass
        h = be.health()
        begun[b] = h
        print(f"[backend {b}] health={json.dumps(h, ensure_ascii=False)}", flush=True)
        if b == "local_2b":
            exp = (pure_backends.os.environ.get("SKYDIVE_LOCAL_ADAPTER") or "").strip()
            got = str(h.get("adapter") or "")
            if exp and got and exp.rstrip("/") != got.rstrip("/"):
                print(f"WARNING: local server adapter mismatch: health={got} env={exp}", flush=True)
    manifest = {
        "schema": "skydive.pure_eval.manifest.v1", "layer": "T1_PURE", "suite_run_id": tag,
        "blind_set": eb.BLIND_SET_ID, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tasks_sha256": frozen.get("hashes", {}).get("tasks.json"),
        "frozen": {"ok": True, "hashes": frozen.get("hashes", {})},
        "static_validate": {"ok": True, "warnings": sv.get("warnings", [])},
        "plan": {"tasks": [t["id"] for t in tasks], "n_tasks": len(tasks), "backends": backends,
                 "repeats": args.repeats, "seed_base": args.seed_base, "cold_runs": args.cold_runs,
                 "obs": args.obs, "obs_map": obs_map, "verifier": "after-run",
                 "budget_override": bool(args.max_steps != "task" or args.timeout != "task")},
        "config": {"settle_ms": args.settle_ms, "max_tokens": args.max_tokens, "api_timeout": args.api_timeout,
                   "capture": "live_stream_frame_jpeg_1280x720", "history_len": 8,
                   "action_schema": ["click", "type", "key", "scroll", "app", "done"],
                   "local_port": args.local_port},
        "backends": {"health": begun, "obs_map": obs_map},
        "purity_contract": {"layer": "T1_PURE", "verifier_calls": "baseline(1)+final(1) after run",
                            "no_ax_for_model": True, "no_dom_for_model": True, "no_fusion_memory_video": True,
                            "no_guards_hints_skills_preplan": True, "fixed_cg_event_input": True},
    }
    (suite_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"T1 PURE SUITE {tag} dir={suite_dir} n_runs={len(rows)} backends={backends} obs={obs_map}", flush=True)
    preds = []
    pred_f = open(suite_dir / "predictions.jsonl", "a", encoding="utf-8")
    backends_obj = {}
    for b in backends:
        be = pure_backends.make_backend(b, timeout=args.api_timeout)
        if b == "local_2b":
            be.port = args.local_port
        backends_obj[b] = be
    bcount = collections.Counter()
    seen_keys = set()
    abort = False
    try:
        for i, row in enumerate(rows):
            if args.require_idle_sec > 0:
                waited = 0.0
                while idle_seconds() < args.require_idle_sec:
                    if waited >= args.idle_wait_max:
                        print(f"[idle-gate] user active for {waited:.0f}s wait; stopping suite early (partial results kept)", flush=True)
                        abort = True
                        break
                    time.sleep(5.0)
                    waited += 5.0
                if abort:
                    break
            b = row["backend"]
            bcount[b] += 1
            bidx = bcount[b] - 1
            cw = "cold" if bidx < args.cold_runs else "warm"
            cfg = {"obs": obs_map[b], "settle_ms": args.settle_ms, "max_tokens": args.max_tokens,
                   "max_steps_override": (None if args.max_steps == "task" else int(args.max_steps)),
                   "timeout_override": (None if args.timeout == "task" else float(args.timeout))}
            task_raw = next(t for t in tasks if t["id"] == row["task_id"])
            print(f"[{i+1}/{len(rows)}] backend={b} task={row['task_id']} repeat={row['repeat']} seed={row['seed']} "
                  f"variant={row['variant_index']} {cw} obs={obs_map[b]}", flush=True)
            pred = pure_agent.run_episode(task_raw, b, backends_obj[b], cfg, suite_dir, row["repeat"],
                                          row["seed"], cw, bidx, row["run_index"])
            pred["suite_run_id"] = tag
            pred["blind_set"] = eb.BLIND_SET_ID
            vio = purity_violations(pred.get("purity_audit"))
            pred["purity_violations"] = vio
            if vio:
                pred["layer"] = "T2_VIOLATION"
            preds.append(pred)
            pred_f.write(json.dumps(pred, ensure_ascii=False, default=str) + "\n")
            pred_f.flush()
            m = compute_metrics(preds, manifest)
            (suite_dir / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"    -> success={pred['success']} layer={pred['layer']} steps={pred['steps']} "
                  f"wall={pred['wall_s']}s failure={pred['failure_type']} verified_at={pred['verified_at']} "
                  f"purity_violations={vio}", flush=True)
    finally:
        pred_f.close()
    manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (suite_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    metrics = compute_metrics(preds, manifest)
    (suite_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    write_summary_md(suite_dir / "SUMMARY.md", metrics, manifest)
    ov = metrics["overall"]
    print("", flush=True)
    print(f"T1 PURE SUITE DONE dir={suite_dir}")
    print(f"OVERALL layer=T1_PURE success={ov['successes']}/{ov['applicable']} ({ov['success_rate']}) "
          f"CI={ov.get('success_rate_ci95_wilson')} clean={ov['t1_clean_runs']}/{ov['applicable']}")
    for b, m in metrics["by_backend"].items():
        print(f"BACKEND {b}: success={m['successes']}/{m['applicable']} ({m['success_rate']}) CI={m.get('success_rate_ci95_wilson')} "
              f"failures={m['failure_taxonomy']} wall_p50={m['latency']['wall_s']['p50']}s step_p50={m['latency']['step_ms']['p50']}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())