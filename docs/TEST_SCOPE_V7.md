# TEST_SCOPE_V7 — Retained minimal regression suite and retired tests (v7)

Status: v7 specification, 2026-12-23 (staged under `public_release_v7/`, main reviews and applies).

> **v7 UPDATE (2026-12-23):** The Tier 1 pure runner is now **implemented and included**: `pure_eval.py`,
> `pure_agent.py`, `pure_input.py`, `pure_backends.py`, Swift `pure_input_helper` (blind_final T1) and
> `hard_tests/pure_model/pure_{mario,rhythm,drawing}.py` (pure game runners). First T1 measurements are in
> [`PURE_EVAL_V7.md`](PURE_EVAL_V7.md) and [`RESULTS_V7.md`](RESULTS_V7.md). All legacy T2/T3 rows stay T2/T3;
> nothing below is promoted retroactively.

Authority: user 12:55 CST (2026-12-23) item A ("精简测试类型") + item C ("评测要真实体验口径").
Companion documents: `EVAL_LAYERS_V7.md` (tier definitions), `run_regression_v7.sh` (executable command
list), `pure_eval_plan.md` (Tier-1 pure runner plan).

Principle: **small, frozen, reproducible, tier-labelled**. Routine runs are limited to the five sections
below; everything else is **retired from routine** (not deleted from disk — see §5 Archive). The headline
capability metric is Tier 1 PURE MODEL E2E on `blind_final` 14×2 (`EVAL_LAYERS_V7.md` §1). Until the pure
runner exists, the `main` commands below run through the legacy assisted harness and are labelled
**T2-A (legacy assisted), NOT T1**.

---

## 1. At a glance

| Section | Content | Runs | Tier | Est. wall | Script |
|---|---|---:|---|---|---|
| `main` | frozen `blind_final` 14 tasks × 2 repeats: `online_deepseek` + **final adapter** only | 28 + 28 | T1 once pure runner lands; today T2-A legacy | ~15–25 min + ~10–20 min | `run_regression_v7.sh --section main` |
| `hard` | Mario ch1 ×1; rhythm standard chart ×1; drawing house + cat ×2 | 1 + 1 + 2 | T2-B HYBRID FRONTEND reference | ~1 + 1 + 2 min | `--section hard` |
| `voice` | short FD order ×1; long-TTS AEC ×1; double-talk ×1 | 3 | voice subsystem line | ~4–8 min | `--section voice` |
| `latency` | `order_2_express` cold/warm only | 2×2×3 reps | latency subsystem line | ~5–10 min | `--section latency` |
| `offline` | training exact-match: `valid_legacy` 38 + `test_legacy` 54 | 2 evals | offline training signal | ~2 min | `--section offline` |

Everything is **sequential** (one UI / one model at a time). `run_regression_v7.sh` refuses to run without
explicit env guards and supports `--dry-run` (prints commands + expected outputs, executes nothing).

---

## 2. Retained suite — section details

### 2.1 `main` — frozen `blind_final` 14 tasks × 2 repeats

**What is retained**
* Task set: `blind_final/tasks.json` — 14 frozen tasks / 51 variants, categories local_fixture 7,
  native_office 3, cross_app 2, public_web 2; tasks: `bl_calendar_event`, `bl_expense_approval`,
  `bl_survey_wizard`, `bl_password_reset`, `bl_ticket_filters`, `bl_policy_scroll`, `bl_budget_wizard`,
  `bl_calc_add_mul`, `bl_textedit_save`, `bl_notes_edit`, `bl_cross_calc_invoice`,
  `bl_cross_safari_textedit`, `bl_web_gutenberg`, `bl_web_arxiv`.
* Protocol: 2 repeats, `seed_base=1000`, `cold_runs=1`, `repeat → task → backend`; per run
  `reset → baseline verifier False → agent → ground-truth verifier → cleanup`; `FROZEN.sha256` must match;
  `--check-frozen` + `--static-validate` pass before any run.
* Backends (only two rows):
  1. **online text reference** — `online_deepseek` (DeepSeek V4.1 Flash 1214 via the Token Plan API; key
     from `SKYDIVE_DEEPSEEK_API_KEY` (or the client's legacy env alias) or a key file configured by
     `SKYDIVE_DEEPSEEK_KEY_FILE`; no silent fallback). Basalt text `online` is **not** a default row — its
     endpoints are shut down; if Basalt is re-enabled it may be added as an optional online text reference.
  2. **final small-model adapter** — backend `local_2b` with `SKYDIVE_LOCAL_ADAPTER=$V7_FINAL_ADAPTER`
     (one final selected adapter only; adapter selected from the offline exact-match + unseen evaluation,
     not from blind). Base (`local_2b` without adapter) uses the historical number (1/27 = 3.7%, v5 legacy
     harness, archived) and is **not** re-run.
* Metrics: success rate `k/n`, Wilson 95% CI, failure taxonomy, recovery events, wall/step latency, raw
  JSONL (`metrics.json`, `predictions.jsonl`, `SUMMARY.md`, `manifest.json`, `raw/`).
* **Pure-tier path**: the official T1 main metric is produced by `pure_eval.py` (see `pure_eval_plan.md`)
  with `--obs screenshot+ocr` for `online_deepseek` and `--obs ocr` for the text-only local adapter (unless a
  local image-capable server is added). `run_regression_v7.sh --section main --pure` runs that command set
  as soon as `pure_eval.py` lands; until then the script runs the legacy `eval_blind.py` commands and prints
  `TIER: T2-A legacy assisted — not T1`.
* Only the **final** adapter is run on blind; running each training variant on blind as a selection signal is
  prohibited (the ORPO/SFT variant comparison uses `offline` exact-match + optional unseen set).

**Commands (legacy harness, T2-A — current retained regression)**

```bash
cd <pipeline>
PYTHONPATH=src .venv/bin/python eval_blind.py --check-frozen
PYTHONPATH=src .venv/bin/python eval_blind.py --static-validate
# 1) online text reference
PYTHONPATH=src .venv/bin/python eval_blind.py --backends online_deepseek \
    --repeats 2 --seed-base 1000 --cold-runs 1 \
    --tag v7_main_online_deepseek_r2 --out-dir blind_final/runs/v7_main_online_deepseek_r2
# 2) final adapter (only one final adapter; V7_FINAL_ADAPTER points at the selected adapter dir)
SKYDIVE_LOCAL_ADAPTER="$V7_FINAL_ADAPTER" PYTHONPATH=src .venv/bin/python eval_blind.py \
    --backends local_2b --repeats 2 --seed-base 1000 --cold-runs 1 \
    --tag v7_main_final_adapter_r2 --out-dir blind_final/runs/v7_main_final_adapter_r2
```

**Expected outputs**
* `blind_final/runs/v7_main_online_deepseek_r2/{metrics.json,predictions.jsonl,SUMMARY.md,manifest.json,raw/,runs_data/}`
* `blind_final/runs/v7_main_final_adapter_r2/{metrics.json,predictions.jsonl,SUMMARY.md,manifest.json,raw/,runs_data/}`
* `metrics.json` carries `success_rate_ci95_wilson`; `manifest.json` records frozen hashes, model ids/health,
  adapter (`health.adapter`), ports and suite config.
* Reference (legacy v5/v6, for sanity only): `online_deepseek` 14/28 = 0.500 [0.326, 0.674]; local 2B base
  1/27 = 0.037 [0.007, 0.183]. **A pure-tier number does not exist yet** — do not substitute the legacy one.

**Unseen retest rule (item C)**
* After any behaviour-changing fix (guards/model/prompt/executor), evaluate on tasks **not** used to design
  the fix; never tune on `blind_final` or `eval_expansion`.
* Optional frozen unseen retest: `unseen_v1` (8 tasks / 29 variants, frozen, `seed_base=3000`) — retired from
  routine, kept for post-fix unseen checks only (legacy harness = T2-A; same command shape in
  `unseen_v1/UNSEEN_RESULTS.md`). A future v7 unseen suite, if authored, must be frozen before use.

### 2.2 `hard` — small regression (T2-B HYBRID FRONTEND reference)

Retained: **Mario single map 1×, rhythm standard chart 1×, drawing house + cat (2)**. All are model
planning + hand-written executor (T2-B); none is a pure-model score. Run sequentially on a free display
(2560×1440 kiosk Chrome); `hard_input info` must report `ok` + `post_event_access=true`; live stream
`127.0.0.1:8898` up. Commands below are relative to `hard_tests/skydive_frontend/` unless a `cd` is shown
(`run_regression_v7.sh` uses absolute paths).

| Test | Command | Expected output | Tier / notes |
|---|---|---|---|
| Mario ch1 ×1 | `mario/mario_frontend.py --map ch1 --backend deepseek --optimized --tag v7_reg_mario_ch1_deepseek_optimized --out mario/results/v7_reg_mario_ch1_deepseek_optimized.json` | JSON result + `*_start.jpg`, `*_final.jpg`; `completed_clean`, 0 deaths expected (v6 ref 18.52 s, 41/47 coins) | T2-B: model plan from mission card + hand CV short-horizon skills; single map; mission card lists steps |
| Rhythm standard chart ×1 | `(cd rhythm && ../../../.venv/bin/python rhythm_runner.py --tier preplan --backend deepseek --optimized --lead-limit-ms 220 --tag v7_reg_rhythm_standard --out results/v7_reg_rhythm_standard.json)` | `results/v7_reg_rhythm_standard.json` + `_actions.jsonl`, `_steps.jsonl`, `_schedule_model.json`, `_final.jpg` | T2-B: model 40-note schedule + timed CGEvent executor + offline lead calibration; standard chart (default `rhythm_sheet.html`, default seed), `--window-tier stable` default only, 1 run |
| Drawing house ×1 | `drawing/draw_runner.py --task house --seed 0 --backend deepseek --input text --optimized --drag-gap-ms 30 --out results/runs/v7_reg_house_seed0` | `results/runs/v7_reg_house_seed0/{run.json,verify.json,canvas.png,...}`; heuristic score (VLM off) | T2-B: model stroke JSON + hand palette/drag executor; fixed 30 ms gap; v6 ref `house_seed0_deepseek_text_opt_gap30` = 56.88 |
| Drawing cat ×1 | `drawing/draw_runner.py --task cat --seed 1 --backend deepseek --input text --optimized --max-tokens 8192 --max-strokes 80 --max-points 1000 --drag-gap-ms 30 --out results/runs/v7_reg_cat_seed1` | `results/runs/v7_reg_cat_seed1/{run.json,verify.json,canvas.png,...}` | T2-B; larger plan budget from the v6 tails fix; **adaptive pacing and VLM judge retired** — re-baseline the heuristic score with fixed 30 ms gap |

Notes:
* Rhythm: `--lead-limit-ms 220` + the existing calibration file is the v6 calibrated configuration
  (`results/timing_calibration.json`); stable window is the only pass criterion. `--window-tier relaxed|both`
  and `stability_harness.py` are retired from routine.
* Drawing: `--vlm off` (default) — VLM real judge is retired from routine; heuristic score only, VLM scores
  stay archived. No `--drag-pacing adaptive`.
* Mario: ch2/ch3 and `run_multimap.py` are retired from routine.
* Headless/dry-run/sim validation commands are not part of the regression (see build tests in
  `REPRO_GUIDE_V6.md` §3.1 if needed).

### 2.3 `voice` — small regression (voice subsystem line)

Retained: **short full-duplex order 1 + long-TTS AEC 1 + double-talk 1**. Requires the physical 3.5 mm
headphone↔mic loopback and the resident product services (`skydive_app :8897`, `live_stream :8898`,
`voice_worker :18096/:18095`, `webrtc_server :18093`); run sequentially; each test restores output device 51.

| Test | Command | Expected output | Notes |
|---|---|---|---|
| Short full-duplex order ×1 | `.venv/bin/python real_acoustic_full_duplex_test.py` | `results/aec_real_full_duplex.json` | real mic+speaker, headless Chrome; phase A order_2_express success, phase B barge-in `tts_stop`, quiet-tail false triggers = 0 |
| Long-TTS AEC ×1 | `.venv/bin/python real_acoustic_long_tts_test.py` | `results/aec_real_long_tts.json` | 18 s loopback TTS, AEC+NS+AGC residual p50/p90/max, drift |
| Double-talk ×1 | `.venv/bin/python real_acoustic_v6.py doubletalk` | `results/aec_v6_doubletalk.json` | 8-turn multi-round context + barge-in at product TTS start; reports product success vs placed-order semantic match (v6: 8/8 product success, 4/8 semantics — report both) |

Retired from routine: `real_acoustic_aec_test.py` matrix, `real_acoustic_extended_test.py` (T1–T4 extended),
`real_acoustic_v6.py farfield_aec|farfield_e2e|snr|long_tts|webrtc|long_overlap|all`, repeated runs,
far-field/reverb surrogates, `full_duplex_ws_test.py`, `webrtc_voice_browser_test.py` (unless debugging).

### 2.4 `latency` — `order_2_express` cold/warm only

```bash
PYTHONPATH=src .venv/bin/python latency_bench.py --tasks order_2_express \
    --backends offline,deepseek --conditions cold,warm --repeats 3 \
    --out-dir results/latency/v7_order2_coldwarm
```

* `offline` = local MLX Qwen3.5-2B (cold = fresh local server + cleared KV cache; warm = same server);
  `deepseek` = online text reference (cold/warm = per-step prefix-cache semantics, `cached_tokens` kept).
* Basalt `auto` is not the default here because its endpoints are shut down; override with
  `V7_LATENCY_BACKENDS=offline,auto` if Basalt is restored.
* Expected outputs: `results/latency/v7_order2_coldwarm/{summary.json,REPORT.md,raw/}` and the symlink
  `results/latency/latest → v7_order2_coldwarm`. Report p50/p90/p95 + success; **not a capability score**
  (the fast agent is legacy T2-A).
* Retired: `form_submit`, `calc_7x8`, `voice_order`, `--smoke`, other task mixes.

### 2.5 `offline` — training exact-match signal

```bash
bash train/v3/run_v3_evals.sh "${V7_OFFLINE_ADAPTER:-base}" "${V7_OFFLINE_TAG:-v7_offline_base}"
```

* Evaluates an adapter (or `base`) on the unchanged legacy splits: `valid_legacy` (38 states,
  `train/v2/valid_v2.jsonl`) and `test_legacy` (54 states, `train/v2/test.jsonl`) with paired
  McNemar / paired bootstrap CI / per-action-type breakdown.
* Expected outputs under `train/v3/analysis/`:
  `eval_<tag>_valid_legacy.json`, `analysis_<tag>_valid_legacy.json`,
  `eval_<tag>_test_legacy.json`, `analysis_<tag>_test_legacy.json`
  (plus `eval_cache/base_*.json` for base).
* `train_probe` (24 fixed train pairs) is an ORPO/DPO **training-time** metric logged by
  `train/v2/train_pref_mlx.py` in `train/v3/out/<run>/metrics_history.jsonl` and `run.log`
  (`EVAL pair_step … train_probe={'n':24,'acc':…}`); there is no separate standalone probe command today —
  for ORPO variants read it from the run log/metrics, and report `valid_legacy`/`test_legacy` from
  `run_v3_evals.sh` alongside.
* Uses `.venv-mlx312` (MLX, ~2 GB); must not run while training is resident (`run_regression_v7.sh`
  refuses unless `V7_ALLOW_MLX=1` and no training process is detected).
* Offline signal is a **training** metric only — never an E2E score.

---

## 3. Retired / deleted from routine (do not run in routine regression)

"Deleted from routine" = removed from the default command set and documentation; raw evidence stays on disk
(§5). Each item keeps its archive path and tier label.

| Item | Where it lives | Status / reason | Archive pointer |
|---|---|---|---|
| `local_2b` / `local_4b` full matrix (all backends × blind/heldout) | `blind_final/runs/blind_local2b_*`, `blind_local4b_r2`, `heldout/runs/matrix_*` | retired; only final adapter on main; base = historical | `archive_v7/index.json → blind/legacy_backends` |
| `hybrid_plan` | `blind_hybrid_plan_r2b`, `heldout/runs/matrix_text_r2` (hybrid row) | retired; T2-B reference only | same |
| `hybrid_local_vision` | `blind_hybrid_local_vision_r2`, heldout matrix | retired; T2-B reference only | same |
| `online_vision` full (14×2) | `blind_online_vision_r2`, heldout `matrix_online_vision_r2` | retired; **max 4-task × 1-repeat smoke** allowed only as ingest sanity check (not a score; needs Basalt up) | same |
| `vision_holo` (2-task subset) | `heldout/runs/matrix_holo_r2` | retired; T3 scripted grounding | same |
| `vision_splash` (1-task subset) | `blind_vision_splash_subset`, `heldout/runs/matrix_splash_subset` | retired; Splash stopped | same |
| local Qwen4 full blind | never run in full (only 0/1 subset) | retired; do not run | — |
| `heldout` rerun (14 tasks / 44 variants matrix) | `heldout/`, `heldout/runs/matrix_*`, `heldout/MATRIX_RESULTS.md` | retired; frozen archive; do not re-run | `heldout/` (read-only) |
| `eval_expansion` regular runs | `eval_expansion/` (frozen 14 tasks / 51 variants) | **frozen final exam only** — one-time at final release if needed, never routine, never tune on it | `eval_expansion/` (read-only) |
| Hard-test tails: multi-map (Mario ch2/ch3, `run_multimap.py`) | `hard_tests/skydive_frontend/mario/` | retired from routine; archive | `archive_v7/.../mario_tails` |
| Hard-test tails: 7-prompt drawing (`run_full7.py`, `runs_full7/`, adaptive pacing, VLM real judge) | `hard_tests/skydive_frontend/drawing/` | retired from routine; keep house+cat fixed-gap only | `archive_v7/.../drawing_tails` |
| Hard-test tails: repeat stability (`stability_harness.py`, `stability_real_*`) | `hard_tests/skydive_frontend/rhythm/results/stability_*` | retired; real primary 1/4, relaxed secondary only | `archive_v7/.../rhythm_tails` |
| Hard-test tails: `--window-tier relaxed|both`, `--relaxed-window-ms` | rhythm runner option | **prohibited as a score**; secondary diagnostic only; keep default `stable` | code option stays; results archived |
| Acoustic T1–T4 extended repeats, far-field/reverb/SNR/WebRTC sweeps, `real_acoustic_extended_test.py`, `real_acoustic_v6.py` subcommands other than `doubletalk` | `results/aec_real_extended.json`, `results/aec_v6_*.json` | retired from routine; 3 small tests retained | `archive_v7/.../acoustic_tails` |
| micro-bench / `live_stream_vlm_probe.py` / STREAM_OPT / ACCEL | `results/live_stream_probe_*`, `results/stream_opt_*`, `results/bench_*`, `STREAM_OPT_*`, `ACCEL_REPORT.md` | retired; micro-bench only | `archive_v7/.../microbench` |
| Old bot hard tests | `hard_tests/mario_rhythm/results/*_real*.json`, `hard_tests/drawing/results/runs_real/` | retired; **T3 harness/verifier self-test only**; code imported read-only by the strict frontends | `archive_v7/.../bot_selftests` |
| continuous video v6 bench | `results/continuous_video_v6_bench.json`, `CONTINUOUS_VIDEO_V6_REPORT.md` | retired; prototype/mock; not a score | `archive_v7/.../prototypes` |
| state reliability v6 metrics | `results/state_reliability_v6_metrics.json` | module micro-bench; not a score | same |
| 24 h soak | `results/soak/` | cancelled by user; not a pass | keep `CANCELED_BY_USER.txt` |
| synthetic `verify_skydive*.sh` suites, `eval_holo_osworld_subset.py`, qwen4 direct probes, old `live_screen_agent_*` / `offline_*` / `quick_*` / `fusion_*` / `v3_*` smoke files | `results/` | legacy smoke/probes; not scores; `verify_skydive_v4.sh` file retained as ops check only | `archive_v7/.../legacy_smoke` |
| `--retry-preempted` / retries / relaxed budgets | eval options | excluded from T1; default protocol only | — |

**Allowed smoke-only exception**: `online_vision` ≤4 tasks × 1 repeat, `--out-dir blind_final/runs/v7_smoke_online_vision`,
labelled "ingest smoke, not a score", only when Basalt is available. Not part of `run_regression_v7.sh`.

---

## 4. What stays conceptually (even if not run in routine)

* `blind_final/` frozen task set + `FROZEN.sha256` — **the** main benchmark.
* `unseen_v1/` — frozen unseen set for post-fix re-validation (optional, not routine).
* `eval_expansion/` — frozen final exam; static validator/tests only until used once at release.
* `hard_tests/skydive_frontend/` — strict frontends; only the 4 small regression runs are routine; code and
  build tests stay.
* `verify_skydive_v4.sh` — kept as an ops/system self-test script (not a score; `real_acoustic_extended` etc.
  inside it predate v7 scope, so do not cite its expanded results).
* `evidence/latest/`, `independent_verify/`, `packaging/cold_test.py` — evidence/verification tooling;
  regenerate evidence only when main decides (see §5).
* `train/v3/run_v3_evals.sh` + `train/v3/analysis/` — offline training signal (routine `offline` section).

---

## 5. Archive policy — archive, do not delete raw evidence

**Rule: no raw evidence is deleted.** "Retired/deleted from routine" means removed from the default command
set and from headline tables, not removed from disk.

Why not delete:
* `evidence/latest/manifest.json` records `original`, `bytes`, `sha256_local`, `redacted`, `sha256_redacted`
  for **1385 raw-run copies**; moving/deleting files would invalidate the manifest and
  `independent_verify/verify_independent.py`.
* The frozen suites (`blind_final/`, `eval_expansion/`, `unseen_v1/`, `heldout/`) are sha256-pinned; raw logs
  are the audit trail for every reported number and for the post-hoc/mislabel corrections.
* Old numbers remain citable with a layer + archived label; deleting evidence would make the honesty
  corrections unverifiable.

What main should do when applying v7:

1. **Create the archive index** `pipeline/archive_v7/index.json` (+ `pipeline/archive_v7/README.md`) with one
   row per retired result family: `{family, paths[], tier_label, status:"archived_v7", reason,
   replaced_by, sha256?, bytes?}`. Include the tables in §3 (and the legacy rows in `EVAL_LAYERS_V7.md` §5).
2. **Do not move anything referenced by `evidence/latest/manifest.json`** unless you also rebuild the
   evidence bundle (`build_evidence.py --copy-raw`, then re-run `independent_verify`). Prefer *keep in place
   + index + status note* over copying.
3. **Mark superseded reports**: prepend a 3-line status header to archived docs/reports
   (`STATUS: ARCHIVED (v7) — Tier T2-A/T2-B/T3 legacy result, not T1; see EVAL_LAYERS_V7.md §5`) for
   `heldout/MATRIX_RESULTS.md`, `FRONTEND_RESULTS.md`, `V6_TAILS_RESULTS.md`, `unseen_v1/UNSEEN_RESULTS.md`,
   `ACOUSTICS_V6.md`, `CONTINUOUS_VIDEO_V6_REPORT.md`, `STATE_RELIABILITY_V6.md`, old README v3/v4 blocks,
   etc. Do not edit frozen task JSON/fixtures/FROZEN.sha256.
4. **If relocation is ever desired** (e.g. moving tails under `archive_v7/`): copy first, verify sha256
   against the manifest, update `archive_v7/index.json` + any report paths, rebuild evidence, run
   `independent_verify/verify_independent.py` and `verify_open_source_clean.py` before publishing. Never
   delete originals until the rebuild passes.
5. **Public release sanitisation**: any archived doc copied into `open_source/` or the HF dataset goes
   through the existing sanitiser (no absolute user-home paths, no external-volume paths, no personal
   username, no non-example emails, no LAN IPs, no internal host names, no internal harness traces, no
   tokens; only example/example.test/users.noreply-style addresses allowed) and
   `verify_open_source_clean.py`.
6. **Do not re-run retired commands as routine scores**; an audit re-run is allowed, must keep the
   `archived_v7` label, and must not overwrite archived results.

Checklist for main (apply):
- [ ] `EVAL_LAYERS_V7.md`, `TEST_SCOPE_V7.md`, `run_regression_v7.sh`, `pure_eval_plan.md` reviewed/copied.
- [ ] `archive_v7/index.json` created; retired families listed; nothing deleted.
- [ ] Status headers added to superseded reports (no edits to frozen sets).
- [ ] `run_regression_v7.sh --dry-run` output reviewed; `--section` defaults match this doc.
- [ ] Public docs/README updated to the 3-tier + retained-scope wording (M1–M16 fixed).
- [ ] `verify_open_source_clean.py` + `independent_verify` re-run after edits.

---

## 6. User requirement traceability (12:55 CST)

| Requirement | Where satisfied |
|---|---|
| "只留 1 主集（blind_final 14×2，在线文本参照 + 小模型 adapter；base 用历史数）" | §2.1, `run_regression_v7.sh --section main` |
| "硬测试小回归（Mario 单地图 1 次、音游标准谱 1 次、绘画 house+cat 2 题）" | §2.2, `--section hard` |
| "语音小回归（短全双工订单 1 + 长 TTS AEC 1 + 双讲 1）" | §2.3, `--section voice` |
| "latency_bench 只留 order_2_express 冷/热" | §2.4, `--section latency` |
| "小模型训练信号用便宜离线 exact-match" | §2.5, `--section offline` |
| "删：local_2b/4b 全矩阵、hybrid_plan、hybrid_local_vision、online_vision 全量（最多 4 题冒烟）、vision_holo、vision_splash、本地 Qwen4 全盲测、heldout 重跑、eval_expansion 常规（冻结终考一次）" | §3 |
| "硬测试尾巴（多地图、7 题全覆盖、自适应 pacing、重复稳定性、relaxed-window、VLM 真机评审）删" | §3 |
| "声学 T1–T4 extended 反复、远场/真人重叠/混响删" | §3 |
| "micro-bench/live_stream_vlm_probe/STREAM_OPT/ACCEL 不再单独跑；旧 bot 硬测试停用（仅 harness 自检）；verify v4 脚本保留" | §3, §4 |
| "不得因怕分低降低难度；禁止放宽窗口/简化任务/半预排手写执行器降速档当成绩/混合档替纯模型档" | `EVAL_LAYERS_V7.md` §7 |
| "每次修完都要在未见任务复测（不能拿旧 blind/eval_expansion 调参）" | §2.1 unseen retest rule |
| "盲测 14 题是主指标（需去 guard 裸模型版）" | `pure_eval_plan.md` |
| "三轮层分开列：纯模型 E2E / 混合前端 / 程序化 bot" | `EVAL_LAYERS_V7.md` §1–§3, §5 |
| "外部可复现" | `run_regression_v7.sh` + expected outputs + sanitised docs |