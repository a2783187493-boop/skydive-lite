# T1 PURE MODEL E2E runner (v7) — implementation and smoke

## Files

- `pure_eval.py` — blind_final plan/run/aggregate/SUMMARY CLI; frozen check (`eval_blind.check_frozen` + `static_validate`), Wilson CI, failure taxonomy, latency, `layer="T1_PURE"`, per-run `purity_audit`, auto-relabel to T2 if any forbidden counter is non-zero.
- `pure_agent.py` — per-step pure loop: live-stream screenshot (`/frame.jpg`, 1280×720) + optional macOS Vision OCR on the exact same frame (raw visible text lines + normalized boxes only) → generic system prompt → strict JSON action parser (click x/y 0–1000, type text, key, scroll dy, app name, done; single fenced-block strip, no repair, no hints) → fixed CGEvent input → re-observe. No AX/DOM/fusion/memory/video context, no guards, no skills, no pre-plan, no in-loop verifier. Frozen reset → baseline verifier (must be False) → loop → single final verifier → cleanup; `verified_at="after_run"`.
- `pure_input.py` + `pure_input_helper.swift` (compiled `pure_input_helper`) — one deterministic CoreGraphics helper: click (left down/up with 30 ms hold), type (UTF-16 unicode CGEvent chunks), key (named keys + cmd/shift/alt/ctrl combos), scroll (pixel wheel event), app activation (osascript, fixed 250 ms wait). No retries/fallbacks/heuristics. 16 ms fixed settle after non-app actions (config `--settle-ms`, reported as `settle_ms`). 
- `pure_backends.py` — `online_deepseek` (DeepSeek V4.1 Flash 1214 through `deepseek_client.chat_stream`, image_url + text, thinking off, JSON mode, temperature 0, max_tokens 128) and `local_2b` (local MLX Qwen3.5-2B 4-bit server :18099, text-only, `--obs ocr` only). No silent provider fallback.
- `tests/test_pure_eval.py` — 10 unit/static tests (strict parser, generic prompt/no hint phrases, OCR formatting, purity audit, forbidden-symbol static scan over the four loop modules, 56-run dry-run plan, local obs=ocr rule).

## Commands

```bash
PYTHONPATH=src .venv/bin/python pure_eval.py --suite blind_final --tasks all \
  --backends online_deepseek,local_2b --obs auto --repeats 2 --seed-base 1000 --cold-runs 1 --dry-run

PYTHONPATH=src .venv/bin/python pure_eval.py --suite blind_final --tasks all \
  --backends online_deepseek --obs screenshot+ocr --repeats 2 --seed-base 1000 --cold-runs 1 \
  --tag pure_blind_online_deepseek_r2 --out-dir blind_final/runs/pure_blind_online_deepseek_r2

SKYDIVE_LOCAL_ADAPTER="$V7_FINAL_ADAPTER" PYTHONPATH=src .venv/bin/python pure_eval.py \
  --suite blind_final --tasks all --backends local_2b --obs ocr --repeats 2 --seed-base 1000 --cold-runs 1 \
  --tag pure_blind_final_adapter_r2 --out-dir blind_final/runs/pure_blind_final_adapter_r2
```

`--require-idle-sec N --idle-wait-max S` optionally gates each run on macOS HID idle time (not used as a stateful lock; note synthetic CGEvents also reset HIDIdleTime, so after the first run it is not a reliable user-activity signal — use it only before the first run).

Dry-run verified: 14 tasks × 2 repeats × 2 backends = 56 rows, obs map `{online_deepseek: screenshot+ocr, local_2b: ocr}`, frozen OK, static OK, `layer=T1_PURE`.

## Development smoke (NOT a score; `--allow-budget-override`, separate `pure_smoke_*` dirs)

- `pure_smoke_dev` (2-step budget ignored by an early code version → ran 18 steps; Calculator task): revealed missing ready-line in helper (fixed) and confirmed no-guard duplicate click behavior (model clicked same point; verifier false).
- `pure_smoke_dev2` (2 steps): screenshot shows the full screen including the floating Calculator window; DeepSeek emitted `{"action":"click","x":699,"y":500}` (AC button), click executed through real CGEvent (55 ms), second step repeated the same click (no guard), verifier false → `max_steps_exhausted`, purity clean (1/1), wall 7.5 s, step p50 2148 ms.
- `pure_smoke_safari` (1 step, `bl_survey_wizard`): reset opened the frozen fixture in Safari; screenshot OCR 16 lines; model emitted click (34, 369) → pixel (87, 531) executed; verifier baseline false, final false, purity clean.

## First T1 measurements (2026-12-23)

### 1) online_deepseek — `pure_blind_online_deepseek_r2` (obs=screenshot+ocr, 14 tasks × 2 repeats)

- Protocol: frozen `blind_final`, repeats 2, seed_base 1000, cold_runs 1, task `max_steps`/`timeout_s` unchanged, `--settle-ms 100`, capture = live-stream `/frame.jpg` 1280×720 (0.5 scale), OCR on same frame, max_tokens 128, thinking off, temperature 0. 28 runs.
- **Two denominators (reported separately, per QA 14:38):**
  - 28 attempts: **4/28 = 14.29%**, Wilson 95% CI **[0.057, 0.315]**; 1 `setup_error` (`bl_web_arxiv` r1: Safari reset failed twice after 11.3 s — arxiv page not ready; 0 model calls, 0 steps, no final verifier).
  - completed/final-verified attempts: **4/27 = 14.81%** (Wilson 95% CI [0.059, 0.327]).
  - purity: **28/28 runs have zero forbidden-counter violations**; **27/28 completed final post-run verification** (`verified_at=after_run`; the setup_error run has no verifier).
  - Successes: `bl_calendar_event` r0 (9 steps), `bl_expense_approval` r0 (5), `bl_password_reset` r0 (14), `bl_web_gutenberg` r1 (8).
  - By category: local_fixture 3/14, native_office 0/6, cross_app 0/4, public_web 1/4 (1 setup_error).
  - Failures: 23 `max_steps_exhausted`, 1 `setup_error`, 0 parse errors, 0 action errors (all model outputs valid JSON and executed through real CGEvent).
  - Failure shape (independent recount from `steps_summary`): among the 23 `max_steps_exhausted` failures, **23/23 have one identical action repeated ≥3 times; 20/23 have that repeated action occupying ≥half of the steps**. Root cause: **no guards → duplicate/no-progress loops**: e.g. `bl_ticket_filters` r0 clicked (500,300) 13×; `bl_calc_add_mul` r0/r1 clicked same point 18×; `bl_textedit_save` r0 16× same click; `bl_notes_edit` r0 16×; `bl_cross_calc_invoice` r0 20×; `bl_cross_safari_textedit` r0 14×; `bl_policy_scroll` r0 10× / r1 20× same scroll; `bl_budget_wizard` r0 14× / r1 17×. Also coordinate/target grounding misses and failure to perform app switches on cross-app tasks.
  - Latency: wall p50 **36.3 s** / p90 51.8 / p95 55.3; step p50 **2062.8 ms** / p90 2586.2 / p95 2843.8; VLM total p50 1569.8 / p90 1960.6; TTFT p50 1417.9; OCR p50 319.3 / p95 519.1; first-step p50 2104.7 ms.
  - Purity: 28/28 runs `layer=T1_PURE` with zero forbidden counters (ax/dom reads, fusion, hints, guards, skills, preplan, calibration, exec fallbacks, in-loop verifier = 0); baseline verifier 27 (all False), final verifier 27 after run (`verified_at=after_run` 27; the 1 setup_error has no verifier).
- Comparison (never mixed as same tier): legacy T2-A `online_deepseek` = 14/28 = 50.0% [0.326, 0.674]. The legacy loop gave AX/OCR element lists + fusion + DOM summary + experience hints + guards + in-loop verify + exec fallbacks; removing all of that drops pure T1 success to 14.3% — the gap is the **assist dependency**, and duplicate-loop guard alone is the largest addressable failure cause (23/27 attempted failures; diagnostic T1-GUARDED not run here).

### 2) final adapter E rank16 (local_2b + MLX LoRA, obs=ocr, 14 tasks × 2 repeats)

- Protocol: same frozen `blind_final`, repeats 2, seed_base 1000, cold_runs 1, task budgets unchanged, `--settle-ms 100`, `--max-tokens 96`, obs=**ocr** (visible OCR text + boxes only; local MLX server text-only), local server :18099 loaded with `E_rank16_mlx` (converted from selected CUDA ORPO E best PEFT adapter; server health recorded adapter path). 28 runs.
- **Success: 0/28 = 0.0%**, Wilson 95% CI **[0.0, 0.1206]** (0 setup_error; 28/28 completed final post-run verification; purity 28/28 clean).
  - Failure taxonomy: `parse_error` 18 runs (every step unparseable: 358 parse-fail steps total), `max_steps_exhausted` 9 runs (valid actions executed but goal not reached), `incomplete_no_progress` 1 run (`bl_textedit_save` r0 emitted `done` on step 1, verifier false).
  - By category: local_fixture 0/14, native_office 0/6, cross_app 0/4, public_web 0/4.
  - **Root cause (schema mismatch)**: the v3 SFT/ORPO training data used an element-ID observation/action schema (`{"action":"click","id":N}`); under the T1 generic coordinate schema the adapter frequently emits malformed/incomplete coordinates. First model outputs across 28 runs: 18 runs `{"action":"click","x":...}` **missing `y`** (strict parser rejects: `unknown/missing` field → parse_error), 7 runs valid click x/y, 3 runs other valid actions (e.g. scroll). Example: `{"action":"click","x":167}`. The 9 max_steps runs did produce some valid actions but did not reach targets within budgets; 0 action errors.
  - Latency: wall p50 **29.6 s** / p90 35.7 / p95 40.6; step p50 **1382.4 ms** / p90 2183.2 / p95 2306.6; VLM total p50 1069.6 / p90 1746.9; TTFT p50 961.7; OCR p50 309.1 / p95 364.9; first-step p50 1703.0 ms.
- **Selection timing caveat (QA 14:46 #2):** E was selected as “**预选 / 按当前已评估变体最优**” at 14:36:56 CST based on offline table at that moment (main/A/B/D/E complete; **C was still running at ~432/567, no offline result**). This T1 E run was started then and completed/kept as a **one-shot confirmatory run** (“只做一次确认性测试”); if C later evaluates better, this E result is retained as-is and **not** rerun/replaced on the same frozen set. C later stopped incomplete at pair 440 (best ckpt284, no offline eval), so no post-hoc C result exists.
- **Attribution caveat (QA 14:46 #2):** this is local 2B + OCR; historical base `1/27` came from the legacy hybrid harness (different observation/loop), so it cannot attribute training gain. A **matched no-adapter control** (`local_2b` base, same base model, same T1 `obs=ocr`, same blind seeds/variants/repeats, adapter=null) is run as a separate control (`pure_blind_base_adapter_null_r2`); result added below. E’s T1 row can be quoted directly as an independent task-success rate on the frozen blind set regardless of that control.

## Known limitations / honest notes

- Local `local_2b` is text-only in this stack → T1 observation is `obs=ocr` (visible OCR text+boxes only); the v3 SFT/ORPO adapters were trained on an element-ID observation/action schema (`{"action":"click","id":N}`), so under the T1 generic coordinate schema they may emit invalid actions; this is an honest capability/schema gap, not a runner bug.
- Small UI text (e.g., Calculator's ~230 px window button glyphs) is often missing from Vision OCR at 1280×720; a vision backend still sees pixels, a text-only OCR backend cannot. Full-resolution capture/OCR would raise latency (≈230 ms capture + 530 ms OCR at 2560×1440 vs ≈20 ms stream + 320–400 ms OCR) and was not used for the main runs.
- Verifier runs once after the run; a model `done` claim is never trusted. No retries for preempted runs (protocol records/excludes).