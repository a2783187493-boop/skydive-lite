# LIMITATIONS — honest limits of skydive-lite v7

Read this before citing any number. Tier labels (`docs/EVAL_LAYERS_V7.md`) and the layer-labelled
snapshot (`docs/RESULTS_V7.md`) are part of the claim.

## 1. Claims we do NOT make

* **No native Skydive parity / no same-task comparison.** No same-task native Skydive run exists;
  we do not claim to reach native Skydive performance, to be the "strongest open source", or a
  0.3 s-class turn latency.
* **No certified / third-party Tier 1 PURE MODEL E2E result.** The pure runner is now included and
  produced first **self-reported** T1 rows on frozen `blind_final` 14×2: `online_deepseek`
  (screenshot+OCR) **4/28 = 14.29%** [0.057, 0.315] (final-verified attempts 4/27 = 14.81%; 1
  setup_error); selected ORPO-E adapter (`local_2b`+OCR) **0/28 = 0%** [0, 0.1206] (parse_error 18,
  max_steps 9, incomplete 1); matched no-adapter control is in `docs/PURE_EVAL_V7.md` §2. All v4–v6
  numbers remain T1-near, T2-A, T2-B, T3 or non-tier; legacy T2-A blind 14/28 is NOT comparable.
* **No third-party reproduction yet.** Everything is self-reported; Grounder results (companion
  repo) are self-tuned on the same splits they report and are not official leaderboard rows.
* **No T1 generalization claim from training.** Offline exact-match moves: MLX v3 SFT 24/38 valid /
  30/54 test; MLX ORPO main 17/38 / 30/54; CUDA ORPO E rank16 **24/38 valid (+10.53 pp) / 35/54 test
  (+12.96 pp, McNemar p=0.039) / probe 23/24**, but under the T1 pure coordinate schema E adapter is
  **0/28** (training data used element-id actions; 18/28 first outputs missing `y`). No evidence yet
  that offline gains transfer to T1 blind; matched base control in `docs/PURE_EVAL_V7.md`.
* **No product-readiness claim.** This is research material and an evaluation kit.

## 2. Statistical limits

* `blind_final` is 14 tasks × 2 repeats = 28 runs per row; Wilson CIs are wide (e.g. 14/28
  [0.326, 0.674]) and overlap across backends. `unseen_v1` is n=16 per arm.
* The guards v6 A/B is **post-hoc** on blind (blind logs were observed during failure analysis);
  `unseen_v1` was authored after the guards were designed. Paired exact McNemar p=0.25 (unseen) /
  p=0.375 (blind) — not significant.
* `local_2b` base was 27 valid (one run not applicable); adapter comparisons are 28.
* Hard tests are single-run or few-run; rhythm repeat stability is poor (primary 1/4); drawing
  scores vary at temperature 0 across runs.

## 3. Harness assistance behind T2-A numbers

The legacy `eval_blind.py → eval_real_tasks.py` loops assist the model in ways T1 forbids:
AX/OCR element lists, `perception_fusion`, Safari DOM summary, `experience_memory` hints, video
context, `LOCAL_RULES` / `_local_order_override`, duplicate guards, done-verify re-asks, invalid-id
/ parse hints, AX re-press and submit heuristics, `reliable_click_point` retry, AX setvalue /
clipboard paste, scroll fallback, in-loop `verify_poll` with early exit. "Recovery" means harness
recovery events, not model self-recovery. `online_vision` is screenshot-only but still runs inside
that loop (T1-near, not certified).

## 4. Hard-test limits (T2-B / T3)

* **Mario**: three self-built maps; the mission card / field notes state the steps to perform;
  the CV short-horizon executor (platform / key / gate / stairs) is hand-designed for this map
  class; not general game-playing. Qwen4 was not run on ch2/ch3 (service stopped for training).
* **Rhythm**: pre-plan schedule + hand-written timed executor + offline lead calibration; the
  OS→page anchor offset jittered −94…−260 ms across runs; `relaxed` (±220 ms) is a secondary
  sensitivity only and is prohibited as a score; reactive CV is a procedural bot (T3).
* **Drawing**: hand-written palette/drag executor; macOS CGEvent coalescing dropped 82–85% of
  points until pacing; heuristic rubric and VLM judge disagree strongly; two optimized cat-vision
  runs failed by token truncation; sailboat verifier failed; rocket produced no image; no claim
  of consistent 90+.

## 5. Training and offline-signal limits

* Data are fixture/synthetic-heavy (train states from legacy traces + fixtures); real long-context
  and cross-app coverage is thin.
* Teacher (Qwen4-35B-A3B, text-only) is imperfect: 10 of 11 clearly invalid label actions are
  Calculator errors; verbalised confidence is uncalibrated (all ≥ 0.9).
* Offline exact-match is not end-to-end task success; closed-schema exact match on 38/54 states
  is noisy (1 example ≈ 1.85 pp).
* CUDA ORPO uses NF4 bitsandbytes quantization that is not byte-identical to MLX 4-bit; compare
  CUDA-vs-CUDA and MLX-vs-MLX baselines. The published MLX ORPO v3 run stopped early (pair 568).
* `v3` adapters were not selected on blind (blind is report-only).

## 6. Subsystem / prototype limits (non-tier)

* **Continuous video v6**: live benchmark ran on a static screen; changed-frame replay uses local
  fixtures; slow VLM is mock or an empty cached daemon; no real action execution; not a 30 fps
  token stream; not integrated.
* **State reliability v6**: offline module with 84 tests; not wired into the running fast agent or
  `skydive_axd`; real AX notification cadence, scroll routes, React-controlled fields and
  window-id reuse are untested end-to-end.
* **Acoustics v6**: far-field, EQ, RIR and SNR sweeps are synthetic surrogates, not a real room
  or far-field microphone; WebRTC Opus test is local loopback without network loss/jitter;
  8-turn double-talk reports 8/8 product success but only **4/8 semantically correct**; a Chinese
  long-TTS false VAD was reproduced; long TTS used macOS `say`, not the product voice.
* **eval_expansion**: 14 tasks / 51 variants validated statically + pure-Node DOM simulation only;
  **0 UI runs, no score**; frozen final-exam set only.
* **Evidence / independent verify**: hashes matched on the build host; the independent
  verification pack was **not** run on a second clean Mac; no Developer ID certificate →
  notarization unavailable; the cold-install DMG is not part of this snapshot.
* **24 h soak**: cancelled by the user (not a pass, not a gap).

## 7. Reproducibility and packaging limits

* Remote model endpoints (Qwen4-35B-A3B "Basalt"/"Splash" pools, DeepSeek V4.1 Flash 1214) are
  external services with their own weights/versions; numbers will differ with your endpoint.
  Record model ids/versions when reproducing.
* No model weights are bundled; local MLX runs need your own model directories; online runs need
  your own API key.
* The `voice` regression section and some product-runtime scripts are not in this snapshot (voice
  stack archived separately); some v6 report paths refer to the internal delivery (the v6 guide
  carries a snapshot note).
* One blind fixture placeholder email domain was normalized (`company.test` → `example.test`)
  during public sanitization; `tasks.json` is unchanged (`6e2d9f39…`) and `FROZEN.sha256` was
  regenerated for this copy (see `docs/RELEASE_NOTES_V7.md`).
* Third-party **OpenSkydive OSWorld Holdout-60 40%** (24/60, third-party self-reported) is an
  external reference with its own denominator — never mixed, ratioed or pooled with our numbers.

## 8. Safety / scope

* The scripts control the real mouse/keyboard and read the screen; run them only on a dedicated
  display/session you own. `hard_tests` expect exclusive kiosk Chrome on a 2560×1440 display.
* Loopback services (`:8898`, `:18099`, `:18100`) have no authentication; bind to `127.0.0.1` only.
* API keys must be supplied via environment or a `0600` file; never commit them (`deepseek_client.py`
  and the frontends read keys in-process and redact error bodies). The repo ships no keys.