# RESULTS_V7 — layer-labelled result snapshot (2026-12-23)

This is the canonical place to cite numbers from this repository. Every row carries a **layer**
per `docs/EVAL_LAYERS_V7.md` (T1 PURE MODEL E2E / T1-near / T2-A legacy assisted / T2-B hybrid
frontend / T3 procedural bot / non-tier) and a status (`active` / `archived` / `diagnostic`).
A row without a layer must not be published.

Legend: **T1** = pure-model end-to-end (headline capability metric); **T1-near** = screenshot-only
model inside the legacy loop, not certified; **T2-A** = legacy assisted harness; **T2-B** = hybrid
frontend (model plan + hand-written executor); **T3** = procedural bot / harness self-test;
non-tier = offline / subsystem / validation / evidence (never a capability score).

> **Bottom line.** **No third-party-certified Tier 1 PURE MODEL E2E result exists yet**, but the
> pure runner is now included and produced first **self-reported** T1 rows on frozen `blind_final`
> 14×2 (`docs/PURE_EVAL_V7.md`): `online_deepseek` (screenshot+OCR) **4/28 = 14.29%**; selected
> ORPO-E adapter (`local_2b`+OCR) **0/28 = 0%**; matched no-adapter control is reported separately
> in §1. Every v4–v6 result below remains T1-near, T2-A, T2-B, T3 or non-tier. There is **no native
> Skydive same-task comparison** and no claim of native parity.

---

## 1. Tier 1 PURE MODEL E2E — first self-reported rows (runner included)

| Layer | backend / obs | suite | success | Wilson 95% CI | failure taxonomy | status / note |
|---|---|---|---:|---|---|---|
| T1_PURE | `online_deepseek` · screenshot+ocr | blind_final 14×2 | **4/28 = 14.29%** (final-verified 4/27 = 14.81%; 1 setup_error) | [0.057, 0.315] | max_steps_exhausted 23, setup_error 1 | active self-reported; 28/28 purity clean; 27/28 final-verified; 23/23 max_steps failures have same action ≥3× repeats (20/23 ≥ half steps) |
| T1_PURE | ORPO-E rank16 adapter · `local_2b` · ocr | blind_final 14×2 | **0/28 = 0.0%** | [0.0, 0.1206] | parse_error 18, max_steps_exhausted 9, incomplete_no_progress 1 | confirmatory once; E pre-selected while C still training; schema mismatch (18/28 first outputs missing `y`) |
| T1_PURE diagnostic | matched no-adapter control · `local_2b` · ocr | blind_final 14×2 | see `docs/PURE_EVAL_V7.md` §2 (control row) | — | — | same base model / OCR / seeds / repeats; for training-gain attribution only |

| T1-near (not certified) | blind_final v1 `online_vision` | 14/28 | archived | screenshot-only model **inside the legacy loop** (in-loop `verify_poll` + early exit, `reliable_click_point` retry, AX setvalue/paste, Enter→AX-submit heuristic, `axd` scroll fallback); needs T1 runner |
| T1-near (not certified) | `vision_splash` subset | 0/1 | archived | n=1, not a rate; Splash stopped |
| T1-near (not certified) | heldout `online_vision` | 17/28 | archived | same legacy vision loop |

---

## 2. Tier 2-A — legacy assisted harness on `blind_final` v1

Suite: frozen `blind_final/tasks.json` (14 tasks / 51 variants; categories local_fixture 7,
native_office 3, cross_app 2, public_web 2; `tasks.json` sha256
`6e2d9f399cf71363b0b681c5ebc395fd0a3a6a9aa6a73f3f6c5cbfd3718f74de`). Protocol: 2 repeats,
`seed_base=1000`, `cold_runs=1`, repeat→task→backend, per-run reset → baseline verifier False →
agent → ground-truth verifier → cleanup; Wilson 95% CI; excludes not_applicable/environment_preempted.
Raw evidence: `evidence/raw_logs_public_v5.tar.gz` (redacted copies) and `evidence/results_v6/`.

**Harness disclosure (why these are T2-A, not T1).** All rows below ran through the legacy
`eval_blind.py → eval_real_tasks.py` loops, which assist the model in ways a T1 run forbids:
`fast_safari` feeds AX/OCR elements + `perception_fusion` + DOM summary + `experience_memory`
hints + video context, a duplicate guard, done-verify re-ask, invalid-id/parse hints, an AX
re-press fallback and per-step internal verification; `native_app` feeds AX+OCR with per-step OCR
verify and a duplicate note hint; `unified_text` feeds AX/OCR elements with dup guard, done
re-ask, per-step `verify_poll` and an Enter→submit heuristic; the local loop adds AX-only
elements + `LOCAL_RULES` + `_local_order_override`; the vision loop still reads AX/OCR, polls
the verifier after every action and can stop early on success. "Recovery" therefore means
**harness** recovery events (T2), not model self-recovery.

| backend | obs / mode | harness | valid | success | Wilson 95% CI | layer | status |
|---|---|---|---:|---:|---|---|---|
| `online_deepseek` (DeepSeek V4.1 Flash 1214) | AX+OCR+fusion (text picker) | `fast_safari` / `native_app` / `unified_text` | 28 | **14/28 = 0.500** | [0.326, 0.674] | T2-A | active legacy reference |
| `online_deepseek` + guards v6 (`SKYDIVE_AGENT_GUARDS_V6=1`) | same + opt-in guards | post-hoc A/B (blind logs observed during failure analysis) | 28 | 17/28 = 0.607 | [0.424, 0.764] | T2-A diagnostic | post-hoc, not pre-registered; paired wins 4 / losses 1; McNemar p=0.375 |
| `online` (Basalt text, endpoint now off) | AX+OCR+fusion | legacy text loop | 28 | 14/28 = 0.500 | [0.326, 0.674] | T2-A | archived |
| `online_vision` (Basalt pure vision) | screenshot+goal+history | legacy vision loop (see §1) | 28 | 14/28 = 0.500 | [0.326, 0.674] | T1-near, not certified | archived |
| `local_2b` base (Qwen3.5-2B-4bit) | AX elements + LOCAL_RULES | legacy local loop | 27 | 1/27 = 0.037 | [0.007, 0.183] | T2-A | historical base row (not re-run) |
| `local_2b` + v1 adapter | AX elements + LOCAL_RULES | legacy local loop | 28 | 0/28 = 0.000 | [0, 0.121] | T2-A | archived |
| `local_2b` + v2 SFT-A adapter (ckpt265) | AX elements + LOCAL_RULES | legacy local loop | 28 | 2/28 = 0.071 | [0.020, 0.227] | T2-A | archived |
| `local_2b` + v3 SFT teacher-distill adapter (ckpt290) | AX elements + LOCAL_RULES | legacy local loop | 28 | 1/28 = 0.036 | [0.006, 0.177] | T2-A | archived |
| `local_4b` (Qwen3-4B-4bit) | AX+OCR elements | legacy text loop | 28 | 6/28 = 0.214 | [0.102, 0.395] | T2-A | archived (retired backend) |
| `hybrid_plan` (plan-once + hand executor) | plan + AX/vision executor | `plan_once_agent` | 28 | 6/28 = 0.214 | [0.102, 0.395] | T2-B | archived (retired) |
| `hybrid_local_vision` (2B text + vision fallback) | AX elements + vision fallback | unified hybrid, hand executor | 28 | 2/28 = 0.071 | [0.020, 0.227] | T2-B | archived (retired) |
| `vision_splash` subset (1 task) | screenshot | legacy vision loop | 1 | 0/1 | — | T1-near (n=1) | archived |

Failure taxonomy (primary row): `max_steps_exhausted` 10, `false_positive_agent_verify` 2,
`duplicate_action_loop` 2. Latency (primary row): wall p50/p90/p95 21.9/45.7/58.2 s; step
p50/p90/p95 1471/2307/2643 ms; VLM 1150/1736/2125 ms. Full tables: `docs/BLIND_RESULTS.md`
(archived-labelled); per-run raw logs: `blind_final/runs/*/raw/` in the internal archive and
`evidence/raw_logs_public_v5.tar.gz`.

**What may not be claimed from these rows.** No "pure small-model generalization": the local
adapter is T2-A assisted; v3 SFT blind 1/28 ≈ base 1/27 (no gain). `online_vision 14/28` is not a
T1 score. The guarded 17/28 is a post-hoc diagnostic with CI overlap and p>0.05.

---

## 3. Tier 2-A / T1-near — `heldout` matrix (archived; retired from routine)

Held-out set: 14 tasks / 44 variants (frozen archive; do not re-run). Source: `heldout/MATRIX_RESULTS.md`.

| backend | valid | success | layer | status |
|---|---:|---:|---|---|
| `online` (Basalt text) | 28 | 22/28 = 0.786 [0.605, 0.898] | T2-A | archived |
| `online_deepseek` | 28 | 21/28 = 0.750 [0.566, 0.873] | T2-A | archived |
| `online_vision` | 28 | 17/28 = 0.607 [0.424, 0.764] | T1-near (legacy loop) | archived |
| `local_4b` | 28 | 9/28 = 0.321 [0.179, 0.507] | T2-A | archived |
| `hybrid_plan` | 28 | 9/28 = 0.321 [0.179, 0.507] | T2-B | archived |
| `local_2b` | 28 | 7/28 = 0.250 [0.127, 0.434] | T2-A | archived |
| `hybrid_local_vision` | 28 | 2/28 = 0.071 [0.020, 0.227] | T2-B | archived |
| `vision_holo` (2 click-only tasks) | 4 | 2/4 | T3 (scripted grounding) | archived |
| `vision_splash` (1 task) | 1 | 1/1 | T1-near (n=1) | archived |

---

## 4. Tier 2-A diagnostic — `unseen_v1` guards A/B (no 5th "pure" reading)

New frozen unseen suite (8 tasks / 29 variants; 0 overlap with blind/heldout; `FROZEN` in
`unseen_v1/`). Both arms are legacy assisted (T2-A); "baseline" means **no v6 adapter** — legacy
guards/hints are still present. "Unguarded" is reserved for T1.

| arm | valid | success | Wilson 95% CI | wall p50/p90/p95 s | layer |
|---|---:|---:|---|---|---|
| legacy baseline (no v6 adapter) | 16 | 5/16 = 31.25% | [0.142, 0.556] | 25.2/54.8/69.0 | T2-A baseline |
| + guards v6 (`SKYDIVE_AGENT_GUARDS_V6=1`) | 16 | 8/16 = 50.0% | [0.280, 0.720] | 29.5/58.1/78.6 | T2-A diagnostic |

Paired: guards wins 3 (approval_inbox r0, textedit_replace_save r0/r1), losses 0; exact McNemar
p=0.25 (small n). Blind post-hoc guarded 17/28 vs 14/28 (paired wins 4 / losses 1, p=0.375; CI
overlap). Guards are opt-in (`SKYDIVE_AGENT_GUARDS_V6=1`), not wired into the default loop, and
the blind log was observed during failure analysis. **Not statistically significant; no pure
claim.** Source: `docs/UNSEEN_RESULTS.md` (archived-labelled).

---

## 5. Tier 2-B — hard tests (strict Skydive-frontend protocol, real screen)

Protocol: observe screen pixels/live-stream frame (+ optional Vision OCR of visible text) →
runtime model emits a JSON plan/schedule/stroke geometry → **hand-written executor** (CV
short-horizon skills / timed CGEvent keys / palette+drag) → real CGEvent via `hard_input serve` →
**independent verifier reads state only after the run**. No internal JS state in planning or
control. All runs T2-B (model planning + hand-written executor), **not pure model**. Sources:
`docs/FRONTEND_RESULTS.md`, `docs/V6_TAILS_RESULTS.md` (both archived-labelled).

### 5.1 Mario (single hand-built maps; mission card lists steps; hand-written CV skills)

| run | model | observation | outcome | layer |
|---|---|---|---|---|
| `mario_real_deepseek_{baseline,optimized}` | DeepSeek V4.1 Flash 1214 | mission card (img) or cropped card + OCR | completed_clean 2/2: 18.45 s / 18.52 s, 0 deaths, 42/47 and 41/47 coins, cp3, hasKey | T2-B |
| `mario_real_local_qwen4_{baseline,optimized}` | local Qwen4-35B-A3B (`:8080`) | same | completed_clean 2/2: 18.52 s, 0 deaths, 40/47 coins | T2-B |
| `mario_real_ch2/ch3_deepseek_optimized` (tails) | DeepSeek | unordered field notes + OCR | ch2 20.97 s 43/52 coins; ch3 20.23 s 44/55 coins; 0 deaths; `completed_clean` | T2-B tails (archived) |

Optimized observation: crop 624×438 JPEG q70 + concise prompt → image bytes −60%, prompt tokens
−54% (DeepSeek) / −57% (Qwen4), Qwen4 model call 8657→2719 ms. Limits: single maps, mission
card/field notes list the needed skills, CV short-horizon executor is hand-designed for this map
class, **not general game-playing**.

### 5.2 Rhythm (pre-plan schedule + hand-written timed executor + offline lead calibration)

Game: 40 notes (29 click, 8 slide, 3 hold), Perfect ±55 / Great ±110 / Good ±170 ms.

| run | tier | model | observation | schedule | result | layer |
|---|---|---|---|---|---|---|
| `rhythm_preplan_deepseek_opt2` | preplan | DeepSeek | OCR→text, `--lead-limit-ms 220` | 40/40 exact | 40/40 Perfect, 100%, meanAbs 37.4 ms | T2-B |
| `rhythm_preplan_qwen4_opt2` | preplan | local Qwen4 | OCR→text, `--lead-limit-ms 220` | 40/40 exact | 40/40 Perfect, 100%, meanAbs 3.9 ms | T2-B |
| `stability_real_preplan_deepseek` (4 runs, 2 seeds × 2 repeats) | preplan | DeepSeek | OCR→text, sequential calibration | not separately reported in the stability summary | **primary 1/4** (stable hits 0/40, 37/40, 40/40, 31/40; meanAbs 9.58–130.92 ms; relaxed ±220 ms 4/4 — secondary only, never a pass score) | T2-B tails (archived) |
| `rhythm_reactive_cv(_cal)`, `stability_real_reactive_lowmem` | reactive | none (pixel CV controller) | live frames | — | 40/40 Perfect (8.4 ms); repeats 1/3 | **T3** procedural bot (archived) |

Measured root cause: OS→page anchor offset −94…−170 ms made uncalibrated presses early; widening
the offline calibration clamp fixed single runs, but repeat stability is **not** reliable
(anchor jitter −129…−260 ms; reactive frame/detection loss). `--window-tier relaxed` is a
secondary sensitivity only and is prohibited as a score.

### 5.3 Drawing (model stroke JSON + hand-written palette/drag executor + deterministic heuristic)

Heuristic scoring (base 50 + prompt rubric 50 + speed), VLM judge off unless noted.

| run | backend / input | pacing | heuristic | VLM judge | layer |
|---|---|---|---:|---:|---|
| `house_seed0_qwen4_text_opt` | Qwen4 text optimized | gap 30 ms | **100.0** | — | T2-B |
| `house_seed0_deepseek_text_opt_gap18` | DeepSeek text optimized | gap 18 ms | 80.8 | — | T2-B |
| `house_seed0_deepseek_text_opt_gap30` | DeepSeek text optimized | gap 30 ms | 56.88 | — | T2-B |
| `sailboat_seed2_qwen4_text_opt_gap30` / `..._deepseek_...` | text optimized | gap 30 ms | 86.5 / 79.3 | — | T2-B |
| `cat_seed1_deepseek_vision_base_gap30` | DeepSeek vision baseline | gap 30 ms | 57.93 | — | T2-B |
| `cat_seed1_{deepseek,qwen4}_vision_opt_gap30` | vision optimized | gap 30 ms | — | — | plan_failed (token truncation; nothing drawn) |
| `runs_full7` + rerun (`--drag-pacing adaptive --vlm auto`) | DeepSeek text optimized | adaptive 15→24.6–60 ms | house 58.51; car 86.0; cat 70.7; flower 68.95; dog 75.2; sailboat 56.2 (exec_failed); rocket plan_failed | 88.0 / 65.0 / 82.0 / 22.0 / 48.0 / 68.0 / — | T2-B tails (archived) |

Measured root cause: macOS CGEvent pointer coalescing delivered only 15–18% of drag points at
≤1 ms gap; 30 ms pacing → 98–99.6% delivered. Heuristic and VLM scores disagree strongly
(e.g. flower 68.95 vs 22.0). No claim of consistent 90+.

---

## 6. Non-tier — offline training exact-match (never E2E)

Legacy splits: `valid_legacy` 38 states, `test_legacy` 54 states (`train/v2/*.jsonl`), greedy
strict-JSON exact match, identical normaliser. See `docs/TEACHER_DISTILL_REPORT.md`.

| row | valid_legacy | test_legacy | paired test | layer |
|---|---|---|---|---|
| base Qwen3.5-2B-4bit | 18/38 | 29/54 | — | offline |
| v3 SFT teacher-distill (ckpt290) | 24/38 (+15.8 pp; McNemar p=0.18; CI [−0.026, 0.342]) | 30/54 (+1.9 pp; wins/losses 7/6; p=1.0; CI [−0.111, 0.148]) | not significant | offline |
| v3 ORPO teacher-verified (ckpt142, early stop pair 568) | 17/38 (−2.6 pp; p=1.0; CI [−0.211, 0.158]) | 30/54 (+1.9 pp; wins/losses 9/8; p=1.0; CI [−0.130, 0.167]) | not significant | offline |
| teacher Qwen4-35B-A3B (v3 distill source) | label 236/270 = 87.4% exact; goal-valid 95.9% | probe 53/58 = 91.4% exact; goal-valid 100% | — | offline teacher quality |
| v1/v2/v3 adapters on `blind_final` | — | — | legacy T2-A: 0/28, 2/28, 1/28 vs base 1/27 | T2-A (no generalization claim) |

Honest: **no generalization gain** is demonstrated by teacher distillation, SFT v3 or ORPO v3;
gains are within noise and blind adapter rows are all ≤ base. The CUDA ORPO port
(`train/v3/cuda_orpo/`) aligns the same objective; compare CUDA-vs-CUDA and MLX-vs-MLX baselines
(NF4 quantization differs).

---

## 7. Non-tier — subsystem, prototype and validation lines

| family | key numbers (see source) | class / status |
|---|---|---|
| Continuous video v6 (`CONTINUOUS_VIDEO_V6_REPORT.md`) | 30.06 fps read-only live stream (static screen); decision p50 0.13 ms / p95 2.93 ms; cold frame 21.4 ms; content→action est. p50 45.2 ms; slow tier mock/cached; **no real action execution, not integrated** | prototype bench / validation |
| State reliability v6 (`STATE_RELIABILITY_V6.md`) | 84 module tests; AXObserver/DOM debounce/multi-window/scroll/rev binding/rollback ledger; **offline module, not wired to running services** | prototype / unit |
| Acoustics v6 (`ACOUSTICS_V6.md`) | real 3.5 mm loopback; far-field/SNR/RIR are labelled surrogates; 8-turn double-talk 8/8 product success but **only 4/8 semantically correct**; ZH long-TTS false VAD once; WebRTC loopback 0 loss | voice subsystem (surrogates) |
| Eval expansion (`eval_expansion/`) | 14 tasks / 51 variants static + pure-Node DOM sim only; **0 UI runs, no score**; frozen final exam only | validation / frozen |
| Evidence & independent verify | evidence bundle 1385 raw copies, hash-matched; independent verify PASS 27 / FAIL 0 / WARN 1 on build host only; **not run on a second clean Mac; no Developer ID notarization** | evidence / packaging |
| OpenSkydive OSWorld Holdout-60 40% (24/60, third-party self-reported) | external reference only — own denominator, never mixed or ratioed with our numbers | external reference |

---

## 8. Archive / retirement map

Retired from routine (evidence kept, not deleted): `heldout` re-runs, full local matrices,
`hybrid_*`, full `online_vision`, `vision_holo`, `vision_splash`, local Qwen4 full blind,
`eval_expansion` routine runs, hard-test tails (multi-map, 7-prompt drawing, repeat stability,
relaxed window, VLM real judge), extended acoustic sweeps, micro-benchmarks, old bot hard tests,
continuous-video bench, state-reliability metrics, legacy smoke/probes, 24 h soak (cancelled).
Exact lists and statuses: `docs/TEST_SCOPE_V7.md` §3 and `docs/EVAL_LAYERS_V7.md` §5.