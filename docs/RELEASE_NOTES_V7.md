# RELEASE_NOTES_V7 — consolidated public snapshot (2026-12-23)

## What changed in v7

1. **Nine repositories → one main entry + one grounder repo + one HF dataset.**
   This repository (`skydive-lite`) becomes the single entry and absorbs the externally useful,
   sanitized assets from the former `skydive-agent`, `skydive-peek`, `skydive-train`,
   `skydive-inference`, `skydive-voice` (reports only; voice stack archived) and
   `skydive-fleet` (internal ops retired). `skydive-grounder` stays as the one companion repo;
   `gui-style-drift` data moves to the Hugging Face dataset. Decisions and exact git commands
   are recorded in the maintainer release plan kept in the release staging workspace (not part of this repository).

2. **Tier-labelled evaluation is now normative.** `docs/EVAL_LAYERS_V7.md` defines
   T1 PURE MODEL E2E (headline metric), T2 HYBRID FRONTEND
   (T2-A legacy assisted / T2-B model plan + hand executor), T3 PROCEDURAL BOT, and non-tier
   lines. `docs/RESULTS_V7.md` re-labels every v4–v6 number accordingly; old "pure vision",
   "unguarded", hard-test "score" and "relaxed 40/40" readings are corrected. Every v6 report
   shipped under `docs/` carries an explicit `STATUS: ARCHIVED (v7)` header.

3. **Test scope simplified.** `docs/TEST_SCOPE_V7.md` + `scripts/run_regression_v7.sh` keep five
   routine sections (`main`, `hard`, `voice`, `latency`, `offline`) and retire everything else
   from routine (raw evidence stays archived, not deleted). The Tier 1 pure runner is implemented
   (`pure_eval.py` + `hard_tests/pure_model/`) with first self-reported T1 rows in
   `docs/PURE_EVAL_V7.md` (online_deepseek 4/28; ORPO-E adapter 0/28; matched no-adapter control
   separate; no third-party certification).

4. **Externally runnable core in one tree.** Added/absorbed: frozen `blind_final` set +
   `eval_blind.py` / `eval_real_tasks.py`; `unseen_v1`; strict `hard_tests/skydive_frontend`
   with shared fixtures; reliability modules (`agent_guards_v6`, `perception_fusion`,
   `continuous_video_v6`, `state_reliability_v6`, `deepseek_client`); minimal Mac runtime
   (perception daemon, live stream, AX daemon, fast agents, local MLX server, Swift helpers);
   v3 training data/configs/scripts + CUDA ORPO port; sanitized raw evidence bundles
   (`evidence/raw_logs_public_v5.tar.gz` 1,385 files; `raw_logs_public_v6.tar.gz` 511 files);
   `scripts/quickstart.sh` + `scripts/demo_offline.py` offline demo.

5. **Sanitized for publication.** All copied text passed a forbidden-pattern scan (user paths,
   volumes, username, private config / internal-tool traces, LAN/public IPs, internal hostnames, non-example
   emails, token-like strings): 0 findings in the staged tree; the scan report and staging manifest live in the release staging workspace.

## Behavioural / path adaptations for the public single-repo layout

| File(s) | Change | Why |
|---|---|---|
| `blind_final/fixtures/account_recovery.html` + `FROZEN.sha256` | placeholder email a placeholder address on a non-example `.test` domain → `example.test`; `FROZEN.sha256` regenerated | allow only `example*` / `users.noreply` addresses. `tasks.json` unchanged (sha256 `6e2d9f39…`); no task/verifier/golden semantics changed |
| `src/skydive_pipeline/config.py` | grounder default URLs a private LAN address → `127.0.0.1`; env file default the old tool-specific env-file location → `$SKYDIVE_QWEN_ENV` or `~/.config/skydive/qwen.env` | remove LAN IP + private config path |
| `deepseek_client.py`, `hard_tests/**/planner.py`, `hard_tests/skydive_frontend/drawing/model_backends.py`, `vlm_judge.py`, `common.py`, `llm_planner.py`, `eval_draw.py`, `run_teacher.py` | default key file the old private key-file path → `~/.config/skydive/deepseek_api_key.txt`; the env filename `qwen.env` | remove private config traces |
| `hard_tests/skydive_frontend/drawing/model_backends.py`, `tests/test_mock_model.py` | `read_deepseek_key` → `read_ds_key` | avoid a secret-assignment false positive in the public scanner |
| `hard_tests/skydive_frontend/drawing/tests/test_tails.py` | fake key sentinel renamed; `TestVlmJudge.setUp` now uses a temp key file | make the suite hermetic (was passing only because a real key file existed on the build host) |
| `hard_tests/skydive_frontend/mario/tests/test_frontend_mario.py` | fake-key sentinels renamed / shortened | avoid token-pattern false positives; tests unchanged in intent |
| `local_vlm_server.sh`, `holo_vlm_server.sh`, `live_stream_server.py`, `real_mac_live_agent_fast.py`, `perception_daemon/client.py` | paths resolved relative to the repo root (`PIPE`), venv name `.venv-mlx`/`.venv-vlm`, `perception_daemon` inside repo | single-repo layout |
| `train/v3/configs/*.yaml` | `pipeline/train/...` → `train/...` | single-repo layout |
| `train/v3/run_v3_guarded.sh`, `run_v3_evals.sh` | root detection from script path; `SKYDIVE_MLX_PY` (`.venv-mlx`); product-port health watchdog opt-in (`SKYDIVE_WATCH_HEALTH=1`); eval cache under repo | external users have no product services |
| `scripts/run_regression_v7.sh` | minimal adaptation: repo root = `PIPE` = `SCR`; `.venv-mlx` / `SKYDIVE_MLX_PY` accepted; `SCR=` grep relaxed | single-repo layout (v7 spec snapshot) |
| `hard_tests/skydive_frontend/drawing/run_tests.sh`, `rhythm/tests/run_all.sh`, `hard_tests/mario_rhythm/run_headless_validation.sh`, `run_full7.py`, `run_multimap.py` | default interpreter `python3` (or `$SKYDIVE_PY`); usage paths `<repo>` | remove user paths |
| `docs/REPRO_GUIDE_V6.md`, `docs/FINAL_REPORT_V6.md` | added archived-status + public-snapshot notes | tier labels + layout |
| all v6 reports under `docs/` and in-place (`hard_tests/skydive_frontend/*.md`, `blind_final/BLIND_RESULTS.md`, `unseen_v1/UNSEEN_RESULTS.md`, `heldout/MATRIX_RESULTS.md`, `train/v3/TEACHER_DISTILL_REPORT.md`) | `STATUS: ARCHIVED (v7) — legacy v6 report, NOT Tier 1` header | mislabel corrections M1–M16 |

## What is NOT in this snapshot

Model weights; voice stack (`voice_worker`, ASR/TTS weights, acoustic test scripts); product UI
(`skydive_app.py`), WebRTC server, video semantic daemon, soak runner, packaging/cold-install
DMG; private lab/fleet operations (former `skydive-fleet`, private); full unredacted raw evidence
  and screenshots (local only); voice stack / acoustic live tests.

## Evidence & verification

* `python3 scripts/demo_offline.py` → 11/11 steps, `DEMO OK` (~41 s).
* `python3 tools/scan_v7.py github/skydive-lite` → 0 findings (see staging `SCAN_REPORT_V7.md`).
* `verify_open_source_clean.py` on a temp git copy of the staged repo → PASS (hard = 0, soft hostname lines = 0).
* `python3 -m compileall` + `node --check` on staged sources → clean.
* `blind_final` freeze: `FROZEN OK`; `BLIND STATIC VALIDATION: OK` (14 tasks / 51 variants / 9 fixtures).
* Evidence tars: `sha256sum -c evidence/SHA256SUMS` OK; file counts 1385 + 511; self-scan 0 findings.