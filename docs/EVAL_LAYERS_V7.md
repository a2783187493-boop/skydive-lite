# EVAL_LAYERS_V7 — Three-tier evaluation definitions (v7)

Status: v7 specification, 2026-12-23 (staged under `public_release_v7/`, main reviews and applies).

> **v7 UPDATE (2026-12-23):** The Tier 1 pure runner is now **implemented and included**: `pure_eval.py`,
> `pure_agent.py`, `pure_input.py`, `pure_backends.py`, Swift `pure_input_helper` (blind_final T1) and
> `hard_tests/pure_model/pure_{mario,rhythm,drawing}.py` (pure game runners). First T1 measurements are in
> [`PURE_EVAL_V7.md`](PURE_EVAL_V7.md) and [`RESULTS_V7.md`](RESULTS_V7.md). All legacy T2/T3 rows stay T2/T3;
> nothing below is promoted retroactively.

Authority: user requirements of 2026-12-23 12:55 CST, item C («评测要“真实体验”口径»), plus item A
(test-scope simplification, see `TEST_SCOPE_V7.md`).
Applies to: every number, table, README, report, slide, dataset card and release note in v7.

This document fixes **what counts as a model score** and what does not. Three layers are defined and kept
strictly separate:

| Layer | Name | Role | Primary use |
|---|---|---|---|
| **T1** | **PURE MODEL E2E** | capability, **main metric** | headline claims; `blind_final` 14×2 |
| **T2** | **HYBRID FRONTEND** | engineering reference / upper bound | reference only; never replaces T1 |
| **T3** | **PROCEDURAL BOT** | harness self-test only | environment / verifier / plumbing self-test |

Everything that is not T1/T2/T3 is a **non-tier line** (offline training exact-match, voice/acoustic
subsystem, latency subsystem, packaging/evidence verification, build validation) and must never be placed in a
capability table or averaged with task success.

---

## 0. TL;DR (normative)

1. **The headline metric is Tier 1 PURE MODEL E2E on the frozen `blind_final` set (14 tasks × 2 repeats = 28
   runs per backend)**, reported per backend with success rate + Wilson 95% CI + failure taxonomy + latency.
   The two primary rows are the **online text reference** (`online_deepseek`, DeepSeek V4.1 Flash 1214) and
   the **final selected small-model adapter** (`local_2b` + final `SKYDIVE_LOCAL_ADAPTER`). Base numbers come
   from the historical record and are not re-run.
2. **No existing v4–v6 run is a certified Tier 1 result yet.** Every current `blind_final` / `heldout` /
   `unseen_v1` / hard-test number ran through a legacy harness with hand-written observation enrichment,
   guards/hints, hand-written executors, pre-plan timing tables or in-loop verification. They are **Tier 2**
   (with one "T1-near, not certified" sub-case, §5.1/§5.2). A no-guard bare-model runner must be built and
   run before a Tier 1 number exists (`pure_eval_plan.md`).
3. **Never mix layers.** Do not pool, average, ratio or substitute T2/T3 numbers for T1. A hybrid/bot result
   is engineering reference only and does not count as reaching the goal.
4. **Do not make the test easier to protect the score.** No relaxed judgment windows, no simplified maps or
   tasks, no pre-plan / hand-written executor / built-in skills / slow-motion modes as scores. A low or zero
   pure-model score is reported honestly with root cause and optimization direction.
5. After every behaviour-changing fix, re-test on tasks that were **not** used to design the fix. `blind_final`
   is report-only and must not be tuned on; `eval_expansion` is frozen for the final exam only.

---

## 1. Tier 1 — PURE MODEL E2E (`T1`, main capability metric)

### 1.1 One-line definition

> Each step, the model is given only the screen (full-screen screenshot plus optional visible OCR text read
> from that same screenshot) and the goal → the model itself outputs the next action → the action is applied
> through real OS input (CGEvent and/or AX primitives) → the screen is observed again. No hand-written CV, no
> pre-planned timetable/schedule, no built-in skills, no guards. The independent ground-truth verifier reads
> state **only after the run ends**.

This is the user's "纯模型端到端 Skydive 档 = 主口径".

### 1.2 Observation contract (every step)

Allowed inputs to the model:

| Input | Allowed | Notes |
|---|---|---|
| Full-screen screenshot | yes (primary) | real display/live-stream frame pixels; JPEG/PNG encoded; any downscale is a fixed, logged constant identical across tasks/backends |
| Visible OCR text | optional | macOS Vision (or equivalent) run on the **same screenshot**; raw visible lines only (no filtering, ranking, role labels, element IDs, or task-state parsing) |
| Goal text | yes | frozen task goal string, identical to the one in the frozen suite |
| Previous actions / step index | yes | the model's own action history and step counter only |

Forbidden observations (any one of these disqualifies the run from T1):

* AX / accessibility tree dumps, element lists, element IDs, roles, `selected/checked/value/focused` flags;
* Safari DOM reads, `__heldoutState`, page JS state, URL/title/status scraped by the harness *for the model*;
* `perception_fusion`, SoM/SoA element marking, `build_elements`, template/colour/geometry CV, button/box
  detectors, hand-written screen parsers, `video_semantic_daemon` context, `experience_memory` hints,
  `dom_summary`, `_local_order_override`, task-specific "Note/Guard" text;
* task metadata leaked into the model (`holo_targets`, mission step lists, chart note arrays, etc.).

The screenshot is a capture of the real screen, and OCR is text visible on that screen; nothing read from app
internals may enter the prompt. If a backend is text-only, the observation is **visible OCR text only** and the
run is labelled `obs=ocr` (still T1: the user explicitly allows "截图 + 可选可见 OCR 文字").

### 1.3 Action contract

A single fixed general JSON schema, identical for all tasks and backends:

```json
{"action":"click","x":0-1000,"y":0-1000}
{"action":"type","text":"..."}
{"action":"key","key":"enter|escape|tab|cmd+a|cmd+s|pagedown|..."}
{"action":"scroll","dy":-600}
{"action":"app","name":"Safari|Calculator|TextEdit|Notes"}
{"action":"done"}
```

* Coordinates are normalised to the full screen: `x=0` left edge / `x=1000` right edge, `y=0` top / `y=1000`
  bottom (the same convention as the existing `VISION_SYS` prompt). Clicking an element **id** is not part of
  T1 because element lists are not in the observation; the model targets coordinates/text it can see.
* The model may only choose among the declared actions; an unparseable reply is an invalid step (it consumes
  a step and is logged as `parse_error`) — **no corrective hint** is sent back.
* `done` ends the episode immediately. There is no "done was not verified, try again" message.

### 1.4 Execution contract (real OS input)

* Real input only: CGEvent mouse move/click/drag and keyboard events, and/or AX execution primitives
  (activate app, set value / type text, press a coordinate or focused control). No simulated clicks.
* One fixed, deterministic input layer identical for every task/model. It may focus/activate the target app
  before sending a coordinate click or key (a fixed plumbing step, not a task heuristic).
* Forbidden in the T1 execution layer: `reliable_click_point` "UI unchanged → System Events click-at" retry,
  AX re-dump/re-press retry, "Safari + Enter → press the submit button" heuristic, `axd` scroll → PageDown
  fallback, DOM `pressed` checks, any per-task or per-screen special case, and any adaptive pacing.
  (All of these belong to T2.)
* Every execution fallback/special case that fires is recorded; if any fired, the run is not T1.

### 1.5 Control policy — no guards, no skills, no pre-plan

Forbidden in T1:

* **Guards**: duplicate-action blocking (all variants, including the legacy `last_guard`/`last_click_guard`
  checks), `SKYDIVE_AGENT_GUARDS_V6`, invalid-id hints, parse-error hints, guard messages appended to the
  prompt or history, scroll reversal, done→cmd+s/cmd+a hints, `focus_clear`, any post-hoc monkeypatch adapter;
* **Built-in skills / rules**: `LOCAL_RULES`, `APP_LOCAL_RULES`, `UNIFIED_LOCAL_RULES`, `_local_order_override`,
  `VISION_SYS` task rules beyond the generic action description, experience memory, cache/warm hints;
* **Pre-plan / timetable**: a schedule generated before the run and executed open-loop (rhythm pre-plan
  schedule, Mario multi-step skill plan executed by hand-written CV, drawing stroke plan generated in one
  call and replayed), offline lead calibration carried between runs from previous verifier errors;
* **In-loop verification**: `verify_poll` after each action, `va.verify(...)` at the top of each step, `done`
  verification inside the loop, or any harness use of ground-truth state to decide stop/continue/hint.
  (The pre-run baseline contamination check is still performed and is not agent feedback.)
* Models themselves may keep their own conversation history of their own actions/observations; that is not a
  guard.

### 1.6 Verification contract — independent, after run only

* Protocol per run: `reset → baseline verifier (must be False) → agent loop → ground-truth verifier (once)
  → cleanup`. Success is the ground-truth verifier's result; the model's own "done" claim is never trusted.
* The verifier reads URL/title/status text/eval state/Calculator AX/TextEdit doc+file/Notes folder (tasks) or
  `__gameState`/`__rhythmState`/exported PNG (games) **once after the agent has stopped**. It must not be
  consulted during the loop.
* The record must contain `verified_at = "after_run"` and `in_loop_verifier_calls = 0`.
* Fixtures, verifiers, reset/cleanup and timeouts are the frozen ones from `blind_final/tasks.json`
  (`FROZEN.sha256` must verify). Baseline must be False before every run; a contaminated baseline is a setup
  error, not a model failure.

### 1.7 Budgets and protocol

* Budgets (`max_steps`, `timeout_s`) are the frozen per-task values in the task set (blind: 10–24 steps,
  100–180 s). No relaxed `max_steps`/timeout, no extra retries, no `--retry-preempted` silent retries
  (a pre-empted environment run is recorded and excluded per protocol; never counted as success).
* Seeds/repeats: `blind_final` 14 tasks × 2 repeats, `seed_base=1000`, `cold_runs=1`, `repeat → task → backend`
  order, variant index `seed % len(variants)` as in the frozen suite.
* Failures are never excluded except `not_applicable` (backend cannot attempt) and `environment_preempted`
  (external navigation with zero agent actions); both are reported separately.

### 1.8 Primary metrics and reporting

Per backend (at minimum `online_deepseek` and the final small-model adapter):

* success rate `k/n` + **Wilson 95% CI** (same formula as `eval_blind.py:wilson_ci`);
* failure taxonomy counts (`max_steps_exhausted`, `incomplete_no_progress`, `parse_error`, `action_error`,
  `wrong_navigation`, `timeout`, `false_positive_agent_verify`, `duplicate_action_loop`* …) — note that with
  no guards there is no duplicate blocking, so repeated actions simply consume steps;
* wall p50/p90/p95, step p50/p90/p95, first-step latency; cold/warm tags disclosed;
* `purity_audit` block per run (§1.10) and the raw JSONL.

`*` in a T1 run `duplicate_action_loop` is not a guard hit; classify repeated no-progress as
`incomplete_no_progress`/`max_steps_exhausted`.

### 1.9 Games under Tier 1 (Mario / rhythm / drawing)

The same pure loop applies to the three front-end games; they are reported as their own rows (never pooled
with blind tasks), with the same honesty:

* **Mario** (single map, e.g. ch1): per step screenshot (+ optional visible OCR of the mission card) → model
  outputs one next input action (`key` tap/hold, `wait`, …) → real CGEvent key → re-observe. No CV short-horizon
  skills, no hand-written executor, no `plan_source=model` + CV executor, no pre-plan skill list. If the model
  crawls at 0.3–1.5 s/step against a 60 Hz game, the score will be low or 0 — report it honestly.
* **Rhythm** (standard chart, 40 notes, min gap 270 ms, native windows ±55/±110/±170 ms): per step screenshot →
  model outputs `key D/F/J/K` (or `wait`) → real CGEvent → re-observe. No pre-plan schedule/timetable, no
  offline lead calibration, no relaxed window, no chart parsing into a note list, no reactive CV bot.
* **Drawing** (house, cat, …): per step screenshot (+ optional visible OCR of the task card) → model outputs
  one next action (palette/size click, Finish, or one stroke as model-given points) → real CGEvent → re-observe.
  No procedural planner, no hand-written stroke/background skills, no adaptive pacing; any fixed inter-point
  interval must be a single pre-registered input-layer constant and disclosed (default 0 ms; OS coalescing
  losses and delivery ratio are reported, not hidden by slowing down the input).
* Honest expectation: with 0.3–1.5 s per VLM step and ±55 ms / 60 Hz requirements, zero/low scores are
  expected and are valid results. **Do not reduce the game difficulty, windows or speed to improve them.**

### 1.10 Eligibility checklist and purity audit

A run is T1 only if **all** are true (record these in every run's `purity_audit`):

| Check | Required |
|---|---|
| `observation` | `screenshot`, `screenshot+ocr`, or `ocr` (visible OCR only); no AX/DOM/fusion/memory/video context |
| `action_space` | general JSON (normalised coordinates / text / keys / scroll / app / done), no element IDs |
| `exec_layer` | fixed CGEvent/AX primitives; `exec_fallbacks=0` |
| `guards` | none; `guard_interventions=0`; `hints=0` |
| `skills` / `preplan` | none; `skills_used=0`; `preplan=0`; `calibration=0` |
| `in_loop_verifier_calls` | 0 |
| `verifier_calls` | 2 total, both outside the agent loop: 1 baseline (must be False) + 1 final (post-run); `verified_at="after_run"` |
| `layer` | `"T1_PURE"` |

`purity_audit` is written to the run record and predictions row. Any non-zero forbidden counter ⇒ the run is
re-labelled T2 and cannot be quoted as T1.

### 1.11 Sub-variant: `T1-GUARDED` (diagnostic only)

The user allows "无 guards（或另报无 guard 版）". If a run keeps the exact T1 observation/action/execution
interface and only adds explicitly listed guards/hints (e.g. `SKYDIVE_AGENT_GUARDS_V6=1`), it may be reported
as **`T1-GUARDED` (diagnostic)** in a separate row with the guard list, never as the main T1 number. Current
v4–v6 runs do **not** qualify for T1-GUARDED either, because their observation and execution differ from T1
(AX/DOM/fusion hints, hand-written rules, exec fallbacks, in-loop verify). They are T2 (§5).

---

## 2. Tier 2 — HYBRID FRONTEND (`T2`, reference / engineering upper bound)

**Definition**: at least one part of the capability is hand-written, or the model is only used to produce a
plan/schedule that a hand-written executor replays, or the loop contains hand-written guards / observation
enrichment / execution skills. Two sub-labels are used:

* **T2-A — assisted end-to-end loop**: per-step model controller inside the legacy harness
  (`eval_real_tasks.run_unified_loop` text/vision, `real_mac_live_agent_fast.run_task`,
  `real_app_fast_agent.run_app_task`). The harness supplies one or more of: AX/DOM/OCR element lists and
  state text, perception fusion, DOM summary, video semantic context, experience-memory hints, task/action
  rules (`LOCAL_RULES`, `UNIFIED_LOCAL_RULES`, `_local_order_override`), duplicate/done guards, hint
  messages, in-loop verification (`verify_poll`, `va.verify`), execution fallbacks (`reliable_click_point`,
  AX re-press retry, Enter→submit heuristic), legacy `SKYDIVE_AGENT_GUARDS_V6`.
* **T2-B — model planning + hand-written executor**: the model plans (semantic targets, game skill list,
  rhythm note schedule, drawing stroke geometry) and a hand-written executor performs the actions
  (`hybrid_plan` / `plan_once_agent`, `hybrid_local_vision`'s vision fallback, Mario `mario_frontend.py`
  with CV short-horizon skills, rhythm `preplan` with timed schedule + offline lead calibration, drawing
  `draw_runner.py` with palette/drag/pacing executor).

Required disclosures for every T2 row (in the same table or footnote):

* that it is T2, and which sub-type;
* hand-written components: CV skills / executor / timetable / calibration / guards / observation enrichment;
* single map / single chart / number of prompts; whether the task card gives steps or reduced hints;
* pacing/drag-gap/calibration values and any slow mode;
* that it **cannot replace the pure tier** and is not "goal reached".

T2 is useful as an engineering upper bound, an ablation/diagnostic and a harness regression (see
`TEST_SCOPE_V7.md`), but never as the main capability score.

---

## 3. Tier 3 — PROCEDURAL BOT (`T3`, harness self-test only)

**Definition**: no model decides the task; behaviour comes from hand-written code, built-in plans, JS-state
readers, pixel CV controllers or scripted step lists. Used only to validate the environment, input path,
verifier, fixtures and plumbing.

Examples: `hard_tests/mario_rhythm/` real runs (builtin plan / JS-state-reading procedural bots),
`hard_tests/drawing/results/runs_real/` procedural drawer, rhythm `reactive` fast-path CV controller
(`rhythm_runner.py --tier reactive`, `stability_real_reactive*`), `vision_holo` (grounding-only controller
fed a task-provided target sequence), synthetic demo tasks in `verify_skydive*.sh`, `packaging/cold_test.py`
and `independent_verify` self-checks, `full_duplex_ws_test.py` protocol test, `mock`/headless runs.

T3 numbers (e.g. "40/40 Perfect", "7/7 pass", "120/120") are **not model scores**, are never compared with
T1/T2, and are not cited as capability evidence. They live in a "self-test" section only.

---

## 4. Non-tier result classes (separate lines, never in capability tables)

| Class | Examples | Rule |
|---|---|---|
| **Offline training exact-match** | `train/v2/analysis/*`, `train/v3/analysis/*` (`valid_legacy` 38, `test_legacy` 54, `train_probe` 24 from ORPO logs), teacher label/probe (270/58) | training signal only; single-step greedy exact match on frozen prompt data; not task success; never called E2E |
| **Voice / acoustic subsystem** | `results/aec_*`, `aec_v6_*`, `full_duplex_ws_*`, `webrtc_voice_test.json`, `v3_full_duplex_*` | separate line; product path uses local controller + hand AX actions; far-field/noise/reverb are labelled surrogates; never a visual capability score |
| **Latency subsystem** | `results/latency/*` (`latency_bench.py`) | cold/warm latency only; run through the legacy fast agent (T2-A), not capability; never claim native 0.3 s-class |
| **Continuous video / state reliability prototypes** | `continuous_video_v6_bench.json`, `state_reliability_v6_metrics.json` | prototype/mock/unit/micro-bench; not integrated capability scores |
| **Packaging / evidence / integrity** | `packaging/cold_test.py` 120/120, `independent_verify/verify_independent.py`, `evidence/latest/manifest.json`, `build_evidence.py` | verification of artifacts/hashes; not capability |
| **Build validation** | headless/CDP, `--dry-run*`, sim, mock-model, `kiosk_pixel_validation`, `full7_headless_mock`, `stability_sim_*` | proves wiring only; never a score |
| **External reference** | third-party OpenSkydive OSWorld Holdout-60 40% (self-reported) | read-only context, own denominator, never mixed/computed as ratio with our numbers |
| **Legacy smoke/telemetry** | `results/live_screen_agent*`, `offline_*`, `quick_*`, `opt_*`, `fusion_*`, `plan_once_*`, `v3_*`, `real_mac_e2e_*`, `synthetic_*` | iteration artifacts; archive; not scores |

---

## 5. Mapping every existing v4–v6 result to its correct layer

Source of numbers: `blind_final/BLIND_RESULTS.md`, `heldout/MATRIX_RESULTS.md`, `unseen_v1/UNSEEN_RESULTS.md`,
`hard_tests/skydive_frontend/FRONTEND_RESULTS.md`, `V6_TAILS_RESULTS.md`, `ACOUSTICS_V6.md`,
`CONTINUOUS_VIDEO_V6_REPORT.md`, `STATE_RELIABILITY_V6.md`, `REPRO_GUIDE_V6.md`, `FINAL_REPORT_V6.md`,
`eval_expansion/REPORT_EVAL_EXPANSION.md`. Numbers are reproduced here only to attach the correct layer.

### 5.1 `blind_final` (14 tasks × 2 repeats; frozen 2026-12-22 23:32)

All rows ran through `eval_blind.py → eval_real_tasks.py` legacy loops. **None is T1.**

| Suite / row | Reported | What actually ran (harness) | Correct layer | Disposition |
|---|---|---|---|---|
| `blind_deepseek_r2` (`online_deepseek`) | 14/28 = 0.500 [0.326, 0.674] | `fast_safari` (AX+OCR+perception fusion + DOM summary + experience-memory hints + video ctx; dup guard; done-verify re-ask; invalid-id/parse hints; AX re-press fallback; per-step internal verify) / `native_app` (AX+OCR + per-step OCR verify + dup-note hint) / `unified_text` (AX/OCR elements + dup guard + done re-ask + per-step `verify_poll` + Enter→submit heuristic) | **T2-A** | relabel; re-run under T1 pure runner |
| `blind_deepseek_guarded_r1` (+guards v6, post-hoc) | 17/28 = 0.607 [0.424, 0.764] | as above + `SKYDIVE_AGENT_GUARDS_V6=1` adapter (post-hoc; blind logs observed) | **T2-A diagnostic** | relabel; not headline; not pre-registered |
| `blind_online_basalt_r2` (`online`) | 14/28 = 0.500 [0.326, 0.674] | legacy `fast_safari`/`native_app`/`unified_text` with Basalt text | **T2-A** | archive; Basalt endpoint off |
| `blind_online_vision_r2` (`online_vision`) | 14/28 = 0.500 [0.326, 0.674] | screenshot + goal + own-action history in `run_unified_loop(mode="vision")`; **but** loop still runs `build_observation` (AX/OCR) every step, `verify_poll` after every action with early success exit, in-loop `run_verifier` on `done`/final, `reliable_click_point` retry, AX setvalue/paste, Enter→AX-submit heuristic, `axd` scroll fallback | **T1-near (legacy loop), not certified** | relabel "screenshot-only model in legacy harness"; re-run under T1 pure runner |
| `blind_local2b_base_r2` | 1/27 = 0.037 [0.007, 0.183] | `fast_safari` / `native_app` / `unified_text`: AX-only elements + `LOCAL_RULES`/`UNIFIED_LOCAL_RULES` + `_local_order_override` + dup guard + done-verify re-ask + per-step verify | **T2-A** (historical base) | keep as historical base row; not re-run |
| `blind_local2b_adapter_r2` (v1) | 0/28 = 0 [0, 0.121] | same assisted local loop, v1 adapter | **T2-A** | archive |
| `blind_local2b_sftv2a_r2` | 2/28 = 0.071 [0.020, 0.227] | same assisted local loop, v2 SFT A adapter | **T2-A** | archive |
| `blind_local2b_sftv3_r2` | 1/28 = 0.036 [0.006, 0.177] | same assisted local loop, v3 SFT adapter | **T2-A** | archive; cannot claim "adapter generalization" |
| `blind_local4b_r2` (`local_4b`) | 6/28 = 0.214 [0.102, 0.395] | legacy text loop (AX/OCR elements, local rules) | **T2-A** | archive (retired backend) |
| `blind_hybrid_plan_r2b` (`hybrid_plan`) | 6/28 = 0.214 [0.102, 0.395] | `plan_once`: model plan → hand-written AX/vision executor | **T2-B** | archive (retired) |
| `blind_hybrid_plan_r2` | aborted | harness error (missing wrapper) | **not a result** | exclude; keep raw for audit |
| `blind_hybrid_local_vision_r2` | 2/28 = 0.071 [0.020, 0.227] | `unified_hybrid`: local 2B text + Basalt vision fallback, hand executor | **T2-B** | archive (retired) |
| `blind_vision_splash_subset` | 0/1 | Qwen4-35B vision through legacy vision loop, 1 task | **T1-near (n=1, not a rate)** | archive; Splash stopped |
| `blind_smoke`, `blind_setupcheck` | — | harness checks | **validation** | not a score |

### 5.2 `heldout` matrix, `unseen_v1`, `eval_expansion`

| Suite / row | Reported | Harness | Correct layer | Disposition |
|---|---|---|---|---|
| `heldout` `online` | 22/28 = 0.786 [0.605, 0.898] | legacy text loop | **T2-A** | archive; heldout retired |
| `heldout` `online_deepseek` | 21/28 = 0.750 [0.566, 0.873] | legacy text loop | **T2-A** | archive; heldout retired |
| `heldout` `online_vision` | 17/28 = 0.607 [0.424, 0.764] | legacy vision loop | **T1-near (legacy loop)** | archive; retired |
| `heldout` `local_4b` | 9/28 = 0.321 [0.179, 0.507] | legacy text loop | **T2-A** | archive; retired |
| `heldout` `hybrid_plan` | 9/28 = 0.321 [0.179, 0.507] | plan + hand executor | **T2-B** | archive; retired |
| `heldout` `local_2b` | 7/28 = 0.250 [0.127, 0.434] | legacy local text loop | **T2-A** | archive; retired |
| `heldout` `hybrid_local_vision` | 2/28 = 0.071 [0.020, 0.227] | hybrid text+vision fallback | **T2-B** | archive; retired |
| `heldout` `vision_holo` (2 click-only tasks) | 2/4 | grounding-only controller fed task target sequence | **T3** (scripted grounding) | archive; retired |
| `heldout` `vision_splash` (1 task subset) | 1/1 | Qwen4 vision via legacy loop, 1 task | **T1-near (n=1)** | archive; retired |
| `unseen_v1` unguarded (`online_deepseek`) | 5/16 = 0.3125 [0.142, 0.556] | legacy text loop (no v6 adapter; legacy guards/hints still present) | **T2-A baseline** | archive/optional post-fix unseen retest; not "pure no-guard" |
| `unseen_v1` guards v6 (`online_deepseek`) | 8/16 = 0.500 [0.280, 0.720] | legacy text loop + guards v6 | **T2-A diagnostic** | same; paired wins 3/losses 0, p=0.25 |
| `eval_expansion` | no UI run | static validate + pure-Node DOM sim only (14 tasks / 51 variants / 11 fixtures) | **no tier (no score)** | frozen final exam only; `needs_ui_run=true` |

### 5.3 Hard tests (`hard_tests/skydive_frontend/` and legacy `hard_tests/`)

**Mario**

| Run(s) | Reported | What actually ran | Correct layer | Disposition |
|---|---|---|---|---|
| `mario_real_deepseek_{baseline,optimized}`; `mario_real_local_qwen4_{baseline,optimized}` | completed 4/4 (18.45–18.52 s, 0 deaths, 40–42/47 coins, cp3, hasKey) | runtime model reads visible mission card (+OCR) → outputs 6-step skill plan → hand-written CV short-horizon skill executor → real CGEvent → verifier after run. Single map ch1; mission card lists steps in order; CV skills hand-designed for the map class | **T2-B** | relabel; keep as reference; **not pure model** |
| `mario_real_ch2_deepseek_optimized`, `ch3` | 20.97 s / 20.23 s, 0 deaths, 43/52, 44/55 coins | same CV executor; single maps ch2/ch3; reduced (unordered) field notes | **T2-B tails** | retired; archive |
| `headless_*`, `dryrun_*`, `kiosk_pixel_validation*`, `multimap_headless_*` | — | headless/mock/dry-run validation | **validation** | not scores |
| `hard_tests/mario_rhythm/results/mario_real*.json` | old | builtin plan / JS-state-reading procedural bot | **T3** | retired; harness/verifier self-test only |

**Rhythm**

| Run(s) | Reported | What actually ran | Correct layer | Disposition |
|---|---|---|---|---|
| `rhythm_preplan_deepseek_{vlm,opt,opt2}`; `rhythm_preplan_qwen4_{vlm,opt,opt2}` | schedule 100% exact; calibrated opt2 deepseek 40/40 Perfect (meanAbs 37.4 ms), qwen4 40/40 (3.9 ms) | model reads visible sheet (VLM or OCR text) → returns 40-note schedule → hand-written timed executor fires real CGEvent keys/mouse; offline lead calibration from previous verifier error (clamp widened to ±220 ms) corrects OS→page anchor −94…−170 ms | **T2-B** (pre-plan timetable + hand executor + calibration) | relabel; reference only; **not pure model** |
| `stability_real_preplan_deepseek` | primary **1/4**; relaxed 4/4 | same pre-plan + sequential calibration across 2 chart seeds × 2 repeats | **T2-B tails** | retired; archive; relaxed is secondary only and never a pass score |
| `rhythm_reactive_cv`, `_cal`; `stability_real_reactive(_lowmem)` | 40/40 (8.4 ms); stability 1/3 | fast-path pixel CV controller, no VLM in loop | **T3** (procedural bot) | retired; archive; not model |
| `hard_tests/mario_rhythm/results/rhythm_real*.json` | old | bot self-tests | **T3** | retired |
| `build_validation/`, `dry_run_validation.json`, `headless_sheet_validation.json`, `stability_sim_*` | — | dry-run/headless/sim validation | **validation** | not scores |

**Drawing**

| Run(s) | Reported | What actually ran | Correct layer | Disposition |
|---|---|---|---|---|
| `runs/house_seed0_deepseek_text_{base,opt,gap10,gap18,gap30}`; `..._qwen4_text_{base,opt}`; `sailboat_seed2_*`; `cat_seed1_deepseek_vision_base_gap30`; `cat_seed1_*_vision_opt_gap30` | e.g. house Qwen4 100.0; house DeepSeek 56.88/80.8; sailboat 79.3/86.5; cat DeepSeek vision base 57.93; cat vision opt plan_failed (truncation) | model outputs stroke-geometry JSON → hand-written palette/size click + drag executor with fixed gap (0–30 ms) → verifier exports PNG → deterministic heuristic rubric (VLM off) | **T2-B** | relabel; reference only |
| `runs_full7/*` (7 prompts first pass 1/7) and rerun dirs `*_adaptive_vlm2`, `car_seed3_fixed30_vlm`, `sailboat_seed2_opt_adaptive_vlm2`, `rocket_seed6_*` | house 58.51/VLM 88; car 86.0/65.0; cat 70.7/82.0; flower 68.95/22.0; dog 75.2/48.0; sailboat exec_failed; rocket plan_failed | same hand executor + adaptive drag pacing + VLM judge auto; failures honest (no fallback drawing) | **T2-B tails** | retired; archive; adaptive pacing & VLM real judge retired from routine |
| `runs_vlm_on_probe/` | heuristic 100 / VLM 92 | judge-wiring probe on headless mock house | **validation (judge self-test)** | not a drawing score |
| `headless_*`, `validation_headless/`, `full7_headless_mock/`, `runs_vlm_on_probe` mock plan | — | headless/mock validation | **validation** | not scores |
| `hard_tests/drawing/results/runs_real/`, `runs_bad/`, `comparison.*` | old | procedural drawer / bot self-tests | **T3** | retired; harness/verifier self-test only |

### 5.4 Subsystem, offline, packaging and legacy smoke results

| Result family | Correct class | Notes / disposition |
|---|---|---|
| `results/aec_real_acoustic.json`, `aec_real_full_duplex.json`, `aec_real_long_tts.json`, `aec_real_extended.json`, `aec_selftest.json`; `aec_v6_{farfield,farfield_e2e,snr,long_tts,doubletalk,webrtc,summary}.json` | **Voice/acoustic subsystem** | real mic + speaker loopback; far-field/SNR/RIR are labelled surrogates; product path = local controller + hand AX actions; never a T1/T2 capability score; T1–T4 extended repeats/far-field/reverb retired from routine (keep 3 small tests) |
| `full_duplex_ws_{offline,auto}.json`, `webrtc_voice_test.json`, `v3_full_duplex_*`, `live_voice_agent_v*.json`, `voice_agent_events.jsonl` | **Voice subsystem / protocol validation** | WebSocket/WebRTC protocol tests, synthetic audio; not visual capability |
| `results/latency/*` (`order_bench`, `final_v4`, `final_v4_voice_fix`, `smoke`) | **Latency subsystem** | cold/warm p50/p90/p95 through legacy fast agent; order_2_express cold/warm is the only retained routine test; not capability |
| `results/continuous_video_v6_bench.json`, `CONTINUOUS_VIDEO_V6_REPORT.md` | **Prototype bench** | read-only live stream, mock/cached slow VLM, no real action execution; retired from routine; not a score |
| `results/state_reliability_v6_metrics.json`, `reliability_test.json` | **Module unit/micro-benchmark** | offline module, not wired into product; not a score |
| `train/v2/analysis/*`, `train/v3/analysis/*`, `train/v3/teacher_*_metrics.json`, `train/v3/out/*/{metrics_history.jsonl,run.log}` | **Offline training exact-match** | valid_legacy 38 / test_legacy 54 / train_probe 24; v3 SFT valid 24/38, test 29→30/54, teacher label 236/270, probe 53/58; never E2E |
| `verify_skydive.sh`, `verify_skydive_offline.sh`, `verify_skydive_v3.sh`, `verify_skydive_v4.sh` outputs (7/7, 5/5, 10/10) | **T3 harness/system self-test** | synthetic demo tasks + scripted flows; `verify_skydive_v4.sh` file retained as ops check, not a score |
| `packaging/cold_test.py` (120/120), `independent_verify/` (PASS 27), `evidence/latest/*`, `PACK.sha256` | **Packaging / evidence verification** | integrity + install checks; not capability |
| `results/qwen4_direct_*`, `deepseek_api_probe.json`, `holo_osworld_g_subset.json`, `SOM`/grounding probes | **Backend probes / research** | not task scores; external benchmark refs use their own denominator |
| `results/soak/*` | **Cancelled** | 24 h soak cancelled; historical partial run is not a pass |
| `results/live_screen_agent*`, `offline_*`, `quick_*`, `opt_*`, `fusion_*`, `plan_once_*`, `v3_form_react.json`, `v3_plan_once_*`, `real_mac_e2e_*`, `synthetic_*`, `telemetry_*`, `bench_*`, `stream_opt_*`, `live_stream_probe_*` | **Legacy smoke / telemetry / micro-bench** | iteration artifacts; archive; not scores |
| `heldout/MATRIX_RESULTS.md`, `results/v5_matrix_ci.json` | derived summary of §5.2 | archive; relabel T2/T3 |

---

## 6. Current mislabels (must be corrected before v7 publication)

| ID | Where | Current wording / implication | Correct label / fix |
|---|---|---|---|
| M1 | `blind_final/BLIND_RESULTS.md`; `FINAL_REPORT_V6.md` §2, §7; `REPRO_GUIDE_V6.md` §5.2; `SKYDIVE_LIVE_README.md` v5 bullet | "online_deepseek 14/28 = 50%", local adapters, etc. presented as end-to-end model task success without stating the harness's AX/DOM/fusion/experience hints, guards, in-loop verify and exec fallbacks | Add column "layer = T2-A (legacy assisted harness)" and a one-line harness disclosure; never call these pure-model scores |
| M2 | `BLIND_RESULTS.md` row "online_vision (Basalt pure vision)" | "pure vision" suggests T1 | Relabel "screenshot-only model inside legacy loop (in-loop verify_poll + early exit + reliable_click_point fallback + AX submit heuristic); T1-near, not certified — needs T1 runner" |
| M3 | `BLIND_RESULTS.md`, `FINAL_REPORT_V6.md` §3, `TEACHER_DISTILL_REPORT.md` | "local adapter blind 1/28 / 2/28" quoted as small-model generalization | Add: local backend fed AX-only element lists + `LOCAL_RULES` + `_local_order_override` + dup guard + done-verify re-ask; T2-A assisted; no pure small-model claim |
| M4 | `FINAL_REPORT_V6.md` §2 table header "unguarded" | implies no guards | Rename "legacy baseline (no v6 adapter)"; legacy guards/hints are present; "unguarded" is reserved for T1/PURE |
| M5 | `heldout/MATRIX_RESULTS.md`, `REPRO_GUIDE_V6.md` §5.1, README | 75%/78.6%/60.7% shown as model scores | Add T2/T3 column + archive marker; don't compare with T1 blind |
| M6 | `unseen_v1/UNSEEN_RESULTS.md`, `FINAL_REPORT_V6.md` §2, README | "unguarded 5/16 vs guarded 8/16" | Both arms are legacy assisted harness (T2-A); "unguarded" means only no v6 adapter; relabel |
| M7 | `hard_tests/skydive_frontend/FRONTEND_RESULTS.md` bottom line; README v5 hard-test bullet | "Mario 4/4 通关 / 音游 40/40 Perfect / 绘画 100.0" read as model capability | Relabel T2-B HYBRID FRONTEND: model plan + hand-written CV/timed/palette executor, single map, mission card steps, offline lead calibration, pacing; not pure model |
| M8 | `V6_TAILS_RESULTS.md`; README v6 hard-test bullet | "relaxed 40/40 (4/4)" appears next to primary 1/4 | Keep primary stable 1/4 in front; label relaxed "secondary sensitivity only, not a pass score, prohibited as a result"; mark reactive as T3 bot |
| M9 | `FRONTEND_RESULTS.md` §2 "reactive fast-path CV" and §5 table | mixed with model rows | Separate T3 section; reactive is a procedural CV controller, not a model |
| M10 | `eval_expansion/README.md` / `REPORT_EVAL_EXPANSION.md` | "14 new tasks" may read as evaluated | Add prominent "0 UI runs; no score; static+DOM only; frozen final exam only" |
| M11 | `ACOUSTICS_V6.md`, `CONTINUOUS_VIDEO_V6_REPORT.md`, `STATE_RELIABILITY_V6.md`, README | numbers (40 dB suppression, 0.13 ms decision, 84 tests) sit beside task results | Move to separate subsystem/prototype sections; never in task-success tables; add surrogate/no-product-wiring caveats again |
| M12 | `REPRO_GUIDE_V6.md` §4.4 / §5, `SKYDIVE_LIVE_README.md` Verification | `verify_skydive*.sh` 7/7, 5/5, 10/10 presented under "Verification" | Label T3 harness/system self-test (synthetic demo tasks), not capability |
| M13 | `train/v3/TEACHER_DISTILL_REPORT.md`, `FINAL_REPORT_V6.md` §3 | "valid 24/38 (63.2%)", "test 30/54" read as success | Label offline exact-match training signal; not E2E; no generalization claim |
| M14 | `SKYDIVE_LIVE_README.md` v5/v6 bullets + "Key measurements" | mixes v3/v4 smoke latencies, full-duplex, grounding subset with eval numbers | Split into: T2 reference / subsystem / T3 self-test / offline / validation sections |
| M15 | Any table in v7 docs/dataset cards | rows without layer/CI/n/harness | Require the §8 fields; missing layer ⇒ do not publish the row |
| M16 | `blind_final/BLIND_RESULTS.md` "recovery rate" column | "recovery" includes harness guards/fallbacks (dup block, vision fallback, replan, axd retries) | Rename "harness recovery events (T2)"; in T1 recovery means model self-recovery under no guards (usually 0) |

---

## 7. Prohibited practices (hard bans)

### 7.1 Timing / judgment-window relaxation

* Rhythm keeps the native judgment: **Perfect ±55 ms, Great ±110 ms, Good ±170 ms**, note minimum gap
  **270 ms**, 40 notes, standard chart. Do **not** change these, do not shrink the chart, do not slow the
  song, do not remove notes.
* `--window-tier relaxed` / `--relaxed-window-ms` / `action_post` error basis / `--window-tier both` may
  exist only as a clearly labelled secondary sensitivity diagnostic in Tier 2 archives; never a pass score,
  never in a headline, never "4/4".
* No relaxed `max_steps` / `timeout_s` / drag pacing / "slow mode" as a capability score.

### 7.2 Shrinking or simplifying maps / tasks

* Do not remove steps, fields, validations or obstacles from `blind_final` or any retained task set; do not
  shorten goals; do not make fixtures easier; do not reduce variants; do not change seeds to easier ones.
* Do not shrink maps (Mario) or prompts/charts (rhythm/drawing) to raise scores. Single-map routine
  regression is a cost decision for T2 reference runs — not a redefinition of the game task.
* Do not tune `blind_final`, `eval_expansion`, or any frozen suite on; after every fix, re-test on an unseen
  task set (e.g. frozen `unseen_v1` or a newly frozen unseen set) and report it separately.

### 7.3 Pre-plan, hand executor, built-in skills, slow modes as scores

* No pre-plan timetable / schedule (rhythm pre-plan) counted as model playing the game.
* No hand-written CV short-horizon skill executor (Mario) counted as pure-model game skill.
* No procedural planner or hand-written drawing executor/pacing counted as pure-model drawing ability.
* No built-in task rules (`LOCAL_RULES`, `_local_order_override`, Enter→submit heuristic, etc.) counted as
  model reasoning; no guards/hints counted as model capability (they are T2 or T1-GUARDED diagnostics only).
* No "hybrid/bot achieved X%" used to replace the pure tier or to declare the goal reached.

### 7.4 Tier mixing / substitution

* Never pool, average, ratio or compare raw across T1/T2/T3, across suites, or across subsystems.
* Never substitute a T2 hybrid result when a T1 pure result is missing/zero; report T1 as pending/zero.
* Never put subsystem numbers (acoustics, latency, continuous video, state reliability) in a task-success
  table or claim native Skydive parity/0.3 s-class from them.
* Never cite the external OpenSkydive OSWorld Holdout-60 number in our tables or compute ratios with it.

### 7.5 Hidden state, in-loop verification, self-verification

* T1 planning/control must not read `__gameState`/`__rhythmState`/`__drawState`/`__heldoutState`, AX/DOM,
  or any verifier result. Verifier only after run.
* Never accept the agent's own success claim as success; always use the independent verifier.
* Never exclude failures beyond the defined `not_applicable` / `environment_preempted` rules; always report
  denominators, exclusions and failure taxonomy.

### 7.6 Misc

* No surrogate presented as real (far-field/SNR/RIR/say-TTS are surrogates; WebRTC loopback has no network
  loss; Qwen4 teacher is not a stronger external teacher).
* No unverified claim ("no second clean Mac", "notarization unavailable", "eval_expansion not UI-run",
  "guards not wired into product", "no 30 fps token stream").
* No post-hoc blind run presented as pre-registered (guards v6 on blind is post-hoc).

---

## 8. Required reporting fields (every result row)

1. **Layer** (`T1_PURE` / `T1-near` / `T1-GUARDED diagnostic` / `T2-A` / `T2-B` / `T3` / subsystem / offline /
   validation) and status (`active` / `archived`).
2. **Suite / task set + version/frozen hash**; variant/repeat count; `seed_base`; `cold_runs`.
3. **Backend / model** (id + version + local hash or remote label; adapter path for local).
4. **Observation** (`screenshot`, `screenshot+ocr`, `ocr`, `AX+OCR+fusion`, …) and **action space**.
5. **Harness mode** and guards/skills/preplan/calibration/pacing flags (or "none").
6. **Verifier timing** (`after_run` vs `in-loop`), baseline check result.
7. `k/n`, success rate, **Wilson 95% CI**, failure taxonomy counts, exclusions (`not_applicable`,
   `environment_preempted`).
8. Latency: wall p50/p90/p95, step p50/p90/p95, first-step; cold/warm.
9. Raw-log pointer (`runs/<suite>/raw/…`) and `purity_audit` for T1.
10. Paired comparisons: exact McNemar + paired bootstrap CI, and whether pre-registered or post-hoc.

---

## 9. Quick classification decision tree

1. Does the number measure a real task/game outcome on a real Mac? No → subsystem / offline / validation /
   packaging / external reference.
2. Is there a model that chooses the actions? No → **T3** (bot/self-test).
3. Is the model fed only screenshot / visible OCR text, with a generic action schema, a fixed OS-input
   layer, no guards, no skills, no pre-plan, no in-loop verifier, and is the verifier read only after the
   run? Yes → **T1** (check `purity_audit` all zero on the forbidden counters).
4. Otherwise → **T2** (T2-A if per-step model inside an assisted loop; T2-B if model plans and a hand-written
   executor acts; disclose every hand-written component).