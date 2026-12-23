# REPRO_GUIDE_V7 — reproducing skydive-lite v7 from this single repository

This is the public, single-repo reproduction guide for the v7 snapshot. The longer historical
v6 guide (`docs/REPRO_GUIDE_V6.md`) is kept for protocol detail and is **archived-labelled**; use
this guide for paths, commands and tier labels. All paths below are relative to the repository
root (the directory containing `README.md`).

## 0. What can and cannot be reproduced from this repository

| Family | Reproducible here? | Requirements |
|---|---|---|
| Offline demo, frozen-hash, static validation, pure-Node DOM simulation, module unit tests, hard-test pure suites | **yes**, any OS | Python ≥ 3.10 + `numpy` + `Pillow`; Node ≥ 18 optional (DOM sim) |
| Blind / held-out legacy matrices (T2-A) | **yes**, with a real Mac UI and your own endpoints | macOS + Accessibility/Screen Recording; Safari, Calculator, TextEdit, Notes; live stream `:8898`; local MLX weights and/or API key (DeepSeek) or an OpenAI-compatible Qwen4 server; your numbers will differ from ours |
| Strict frontend hard tests (T2-B; reactive CV T3) | **yes**, sequentially on one display | 2560×1440 display, kiosk Chrome, `hard_input` with Input Monitoring/Accessibility, live stream `:8898`, DeepSeek key or local Qwen4 |
| Tier 1 PURE MODEL E2E | **yes** — runner included (`pure_eval.py`, `pure_agent.py`, `pure_input.py`, `pure_backends.py`, Swift helper; games `hard_tests/pure_model/`); needs macOS UI + live stream :8898 + DeepSeek key or local MLX adapter; first results in `docs/PURE_EVAL_V7.md` | macOS arm64 + permissions + UI free |
| MLX SFT / ORPO training (v3) | **yes** | Apple silicon, `.venv-mlx` (`requirements-mlx.txt`), `models/qwen3.5-2b-4bit`, ~16 GB free RAM |
| CUDA ORPO training (`train/v3/cuda_orpo/`) | **yes** | NVIDIA GPU ≥ 8 GB, `requirements-cuda-orpo.txt`, full `Qwen/Qwen3.5-2B` HF weights |
| Voice small regression (`voice` section) | **no** — voice stack and product services are not in this snapshot (archived `skydive-voice`) | 3.5 mm loopback + resident services |
| Latency subsystem (`order_2_express` cold/warm) | **yes** with live runtime + local MLX / online backends | `latency_bench.py` (T2-A fast agent; not a capability score) |
| Raw evidence hashes | **yes**, statically | `evidence/SHA256SUMS` (tar.gz bundles) |
| Second clean-Mac acceptance, notarization | **not done** | Apple Developer ID (owner action) |

## 1. Setup (~2 min)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
# optional MLX (Apple silicon): python3 -m venv .venv-mlx && .venv-mlx/bin/pip install -r requirements-mlx.txt
# optional Node for the DOM simulation: https://nodejs.org (tested v22)
```

Environment variables (never commit secrets; keys are read in-process):

| Variable | Meaning |
|---|---|
| `SKYDIVE_DEEPSEEK_API_KEY` / `SKYDIVE_DEEPSEEK_KEY_FILE` | DeepSeek V4.1 Flash 1214 API key or a `0600` file containing it (default key file `~/.config/skydive/deepseek_api_key.txt`) |
| `SKYDIVE_DEEPSEEK_URL`, `SKYDIVE_DEEPSEEK_MODEL` | override endpoint (default `https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1`, `deepseek-v4.1-flash-1214`) |
| `SKYDIVE_QWEN_URL`, `SKYDIVE_QWEN_MODEL` | OpenAI-compatible Qwen4 endpoint for legacy `online` / `vision_splash` (default `http://127.0.0.1:8080/v1`) |
| `SKYDIVE_QWEN_ENV` | optional env file with `QWEN4_API_KEY` / `QWEN4_HOST` / `QWEN4_PORT` (default `~/.config/skydive/qwen.env`) |
| `SKYDIVE_LOCAL_MODEL`, `SKYDIVE_LOCAL_PORT` | local MLX text model dir (default `models/qwen3.5-2b-4bit`) and port (`18099`) |
| `SKYDIVE_LOCAL_ADAPTER` | MLX LoRA adapter dir for `local_2b` (e.g. a v3 SFT/ORPO `best/`) |
| `SKYDIVE_HOLO_MODEL`, `SKYDIVE_HOLO_PORT` | Holo-3.1-0.8B-4bit dir (default `models/holo-3.1-0.8b-4bit`) / port `18100` |
| `SKYDIVE_AGENT_GUARDS_V6=1` | opt-in guards v6 in the legacy loops (default off) |
| `SKYDIVE_MLX_PY` | Python with mlx-lm for training/eval scripts (default `.venv-mlx/bin/python`) |

> **Sanitization changes vs the internal pipeline:** default key/env paths were moved to
> `~/.config/skydive/` (`deepseek_api_key.txt`, `qwen.env`); the old tool-specific env-file location → `~/.config/skydive/qwen.env`;
> the env filename `qwen.env`; `hard_tests/skydive_frontend/drawing/model_backends.py` renamed `read_deepseek_key` →
> `read_ds_key`; `blind_final/fixtures/account_recovery.html` normalizes one placeholder email
> domain (`company.test` → `example.test`) and `FROZEN.sha256` is regenerated for this copy
> (`tasks.json` unchanged, sha256 `6e2d9f39…`). See `docs/RELEASE_NOTES_V7.md`.

## 2. Step 0 — offline demo (no UI, no keys, ~40 s)

```bash
bash scripts/quickstart.sh            # == python3 scripts/demo_offline.py
```

Expected (11 steps, `DEMO OK: 11/11 steps passed, 0 failed`):

```
[PASS] blind-frozen               FROZEN OK: .../blind_final/FROZEN.sha256
[PASS] blind-static-validate      BLIND STATIC VALIDATION: OK — tasks=14 variants=51 ... fixtures=9
[PASS] blind-node-dom-sim         ok=True fixtures=9/9 variants=34 error_probes=8
[PASS] unit-guards-v6             Ran 42 tests ... OK
[PASS] unit-state-reliability-v6  Ran 84 tests ... OK (skipped=1)     # optional recorded-ledger replay
[PASS] unit-continuous-video-v6   Ran 36 tests ... OK
[PASS] unit-perception-fusion     [unit] PASS tests=25 failures=0 errors=0
[PASS] blind-test-suite           Ran 39 tests ... OK
[PASS] mario-pure                 Ran 63 tests ... OK
[PASS] rhythm-pure                UNIT TESTS: 7/7 ... | Ran 18 tests ... OK
[PASS] drawing-pure               Ran 37 ... / Ran 17 ... / Ran 3 ... / Ran 27 ... OK (1 skipped headless)
```

Manual equivalents: `python3 eval_blind.py --check-frozen`, `python3 eval_blind.py --static-validate`,
`node blind_final/simulate_fixtures.js blind_final/golden_paths.json blind_final/fixtures`,
`python3 -m unittest blind_final/test_blind.py`, and the pure test suites under
`hard_tests/skydive_frontend/`.

## 3. Step 1 — retained regression (macOS; preview first)

```bash
bash scripts/run_regression_v7.sh --dry-run        # prints 13 steps + expected outputs; executes nothing
bash scripts/start_mac_runtime.sh start            # perception daemon + live stream :8898 + AX daemon (+ local MLX)
bash scripts/start_mac_runtime.sh status
```

Real runs require explicit env guards (see `TEST_SCOPE_V7.md` §1 and the script header):
`V7_ALLOW_UI=1` for UI sections, `V7_ALLOW_MLX=1` for offline, `V7_ALLOW_VOICE=1` + `V7_ALLOW_UI=1`
for voice, `V7_FINAL_ADAPTER=<dir>` for the main adapter row. If you use a non-`.venv` interpreter,
set `V7_PYTHON=<python>`.

### 3.1 `main` — frozen `blind_final` 14 × 2 (T1 pure runner included; legacy T2-A reference commands below)

```bash
PYTHONPATH=src python3 eval_blind.py --check-frozen
PYTHONPATH=src python3 eval_blind.py --static-validate
# 1) online text reference
PYTHONPATH=src V7_ALLOW_UI=1 python3 eval_blind.py --backends online_deepseek \
  --repeats 2 --seed-base 1000 --cold-runs 1 \
  --tag v7_main_online_deepseek_r2 --out-dir blind_final/runs/v7_main_online_deepseek_r2
# 2) final adapter (one selected adapter only; never select on blind)
SKYDIVE_LOCAL_ADAPTER="$V7_FINAL_ADAPTER" PYTHONPATH=src V7_ALLOW_UI=1 python3 eval_blind.py \
  --backends local_2b --repeats 2 --seed-base 1000 --cold-runs 1 \
  --tag v7_main_final_adapter_r2 --out-dir blind_final/runs/v7_main_final_adapter_r2
```

Expected artifacts per suite: `metrics.json`, `predictions.jsonl`, `SUMMARY.md`, `manifest.json`,
`raw/<run>.jsonl`, `runs_data/`. `metrics.json` carries `successes`, `applicable`,
`success_rate` and `success_rate_ci95_wilson` per subset. Historical v6 legacy reference rows
(T2-A, not T1): `online_deepseek` 14/28 = 50.0% [0.326, 0.674]; +guards v6 post-hoc 17/28 =
60.7% [0.424, 0.764]; `local_2b` base 1/27, v1 adapter 0/28, v2 SFT-A 2/28, v3 SFT 1/28 — see
`docs/BLIND_RESULTS.md` and `docs/RESULTS_V7.md` §2.

### 3.2 `hard` — small T2-B reference (4 runs, sequential, exclusive kiosk)

```bash
cd hard_tests/skydive_frontend
python3 mario/mario_frontend.py --map ch1 --backend deepseek --optimized \
  --tag v7_reg_mario_ch1_deepseek_optimized \
  --out mario/results/v7_reg_mario_ch1_deepseek_optimized.json
(cd rhythm && ../../../.venv/bin/python rhythm_runner.py --tier preplan --backend deepseek --optimized \
  --lead-limit-ms 220 --tag v7_reg_rhythm_standard --out results/v7_reg_rhythm_standard.json)
python3 drawing/draw_runner.py --task house --seed 0 --backend deepseek --input text --optimized \
  --drag-gap-ms 30 --out results/runs/v7_reg_house_seed0
python3 drawing/draw_runner.py --task cat --seed 1 --backend deepseek --input text --optimized \
  --max-tokens 8192 --max-strokes 80 --max-points 1000 --drag-gap-ms 30 --out results/runs/v7_reg_cat_seed1
```

Expected: Mario JSON (`completed_clean`, 0 deaths expected — v6 ref 18.52 s, 41/47 coins) +
`*_start.jpg`/`*_final.jpg`; rhythm JSON + `_actions.jsonl`, `_steps.jsonl`, `_schedule_model.json`,
`_final.jpg` (stable window only; **relaxed is prohibited as a score**); drawing `run.json`,
`verify.json`, `canvas.png` (heuristic, VLM off). Prereqs: `hard_input info` reports
`post_event_access=true`, live stream `:8898` up, DeepSeek key. All are **T2-B** (model plan +
hand-written executor), not pure-model capability. Retired tails (ch2/ch3, 7-prompt full7,
adaptive pacing, VLM real judge, repeat stability) are documented in
`docs/FRONTEND_RESULTS.md` / `docs/V6_TAILS_RESULTS.md` (archived).

### 3.3 `offline` — training exact-match (non-tier)

```bash
# needs .venv-mlx (or SKYDIVE_MLX_PY) and models/qwen3.5-2b-4bit
bash train/v3/run_v3_evals.sh base v7_offline_base
bash train/v3/run_v3_evals.sh train/v3/out/sft_v3_teacher_distill_seed42/best v7_offline_sftv3
```

Expected: `train/v3/analysis/eval_cache/base_{valid,test}_legacy.json` for `base`; for an adapter
`eval_<tag>_*.json`, `analysis_<tag>_*.json` (paired McNemar, paired bootstrap CI, per-action-type
breakdown) and a printed summary (`valid_legacy`: base 18/38; `test_legacy`: base 29/54; SFT v3
24/38 and 30/54; ORPO v3 17/38 and 30/54). Offline signal is **not** E2E.

### 3.4 `latency` (non-tier) and `voice` (not bundled)

```bash
PYTHONPATH=src python3 latency_bench.py --tasks order_2_express --backends offline,deepseek \
  --conditions cold,warm --repeats 3 --out-dir results/latency/v7_order2_coldwarm
```

Expected: `results/latency/v7_order2_coldwarm/{summary.json,REPORT.md,raw/}`. The `voice` section
(`real_acoustic_full_duplex_test.py`, `real_acoustic_long_tts_test.py`,
`real_acoustic_v6.py doubletalk`) requires the archived voice stack + 3.5 mm loopback + resident
services and is not runnable from this snapshot.

## 4. Step 2 — training (optional; Apple silicon or NVIDIA)

**MLX v3 SFT / ORPO** (scripts adapted for this single-repo layout):

```bash
# dry-run plumbing (tokenizer only; creates no weights)
SKIP_PREFLIGHT=1 bash train/v3/run_v3_guarded.sh train/v3/configs/sft_v3_teacher_distill_1ep.yaml /tmp/v3_dryrun --dry-run
# full SFT (463 rows, 1 epoch; ~45-70 min on a quiet 32 GB Mac)
bash train/v3/run_v3_guarded.sh train/v3/configs/sft_v3_teacher_distill_1ep.yaml train/v3/out/sft_v3_teacher_distill_seed42
# ORPO (567 pairs x 2 epochs; see config comments for budget)
bash train/v3/run_v3_guarded.sh train/v3/configs/orpo_v3_teacher_verified.yaml train/v3/out/orpo_v3_teacher_verified_seed42 --trainer=pref
```

Configs expect `model: models/qwen3.5-2b-4bit` relative to the repo root. The product-port
health watchdog (`:18099`) is disabled unless `SKYDIVE_WATCH_HEALTH=1`.

**CUDA ORPO** — see `train/v3/cuda_orpo/README_CUDA_ORPO.md`; install
`requirements-cuda-orpo.txt`, pass `--model /path/to/Qwen3.5-2B`, `--pairs train/v3/preference_pairs_v3.jsonl`.
Compare CUDA variants against the CUDA base (`cuda_eval_exact.py`), MLX variants against the MLX base.

## 5. Step 3 — verify evidence bundles

```bash
cd evidence && sha256sum -c SHA256SUMS
tar -tzf raw_logs_public_v5.tar.gz | wc -l      # 1385 files (raw/...)
tar -tzf raw_logs_public_v6.tar.gz | wc -l      # 511 files (v6_raw/...)
```

Both bundles were rebuilt from sanitized copies and self-scanned before compression (0 forbidden
patterns). They contain redacted run logs, metrics, summaries and manifests — no model weights,
no keys. `evidence/results_v6/` holds the headline v6 summary JSON/MD files.

## 6. Metrics, confidence intervals, reporting rules

* **Unit:** one run = (task, variant/seed, backend) with reset → baseline verifier False → agent →
  ground-truth verifier → cleanup. Success = post-run ground-truth verifier pass.
* **Wilson 95% CI** for success rate `k/n` with `z=1.96`:
  `center = (p + z²/2n)/(1 + z²/n)`, `half = z·sqrt((p(1−p) + z²/4n)/n)/(1 + z²/n)`.
* **Exclusions:** only `not_applicable` and `environment_preempted` (external navigation with
  zero agent actions); both reported separately; never counted as success.
* **Latency:** wall / step / model-call p50, p90, p95; cold/warm tag per run; raw per-step rows kept.
* **Paired comparisons:** exact McNemar two-sided + paired bootstrap 95% CI; state whether
  pre-registered or post-hoc.
* **Every published row must carry** (EVAL_LAYERS_V7 §8): layer + status, suite + version/hash,
  backend/model id, observation + action space, harness mode + guards/skills/preplan flags,
  verifier timing, `k/n` + Wilson CI + failure taxonomy + exclusions, latency, raw-log pointer.
* **Never** pool T1/T2/T3; never substitute T2/T3 for T1; never report relaxed timing windows,
  simplified tasks, pre-plan/hand-executor or slow modes as pure-model scores.

## 7. Version notes (v6 → v7)

* Nine repositories consolidated into this main entry; grounder stays separate; HF dataset
  expanded. See `docs/RELEASE_NOTES_V7.md`.
* `docs/EVAL_LAYERS_V7.md`, `docs/TEST_SCOPE_V7.md`, `docs/RESULTS_V7.md`, `docs/pure_eval_plan.md`
  added; all v6 reports carry an explicit archived + tier notice.
* Paths: repo root is what the v6 guide called `<scratch>/pipeline`; removed internal hostnames,
  user paths, volumes, config traces and tokens; default key/env paths moved under
  `~/.config/skydive/`.
* `blind_final` sanitization: one placeholder email domain normalized; `FROZEN.sha256` regenerated;
  `tasks.json` unchanged.
* `train/v3/run_v3_guarded.sh`, `run_v3_evals.sh`, `local_vlm_server.sh`, `holo_vlm_server.sh` and
  `scripts/run_regression_v7.sh` are adapted for the single-repo layout (documented in each file).