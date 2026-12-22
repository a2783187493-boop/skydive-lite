# skydive-lite

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Repos](https://img.shields.io/badge/repos-8-2563eb.svg)](#the-8-repositories)
[![Status: research material](https://img.shields.io/badge/status-research%20material%20%C2%B7%20not%20product--ready-f59e0b.svg)](#product-readiness)
[![Self-reported](https://img.shields.io/badge/results-self--reported%20%C2%B7%20no%20third--party%20repro-6b7280.svg)](#product-readiness)

**An open-source, local-first GUI agent stack — a small-model answer to the "Skydive-style" experience:
see the screen → decide → click → talk, with 0.8B–2B grounders and a local Qwen4 planner.**

> **Status (2026-12-22): 研究素材阶段 — 未产品就绪。All numbers are self-reported with no third-party reproduction yet; Grounder figures are self-tuned on the same splits they report (not official-leaderboard SOTA). Real-environment multi-step evidence is OSWorld small39 9/39=23.1% (stop-loss); MockOS is a synthetic regression suite only. Stream real-arm validation is missing; the speculative voice pilot has action drift 3–4/7 on n=7 and must not be used for clicks/typing. Repos are reports + as-run scripts, not a turnkey package. See [Product readiness](#product-readiness).**

This is the umbrella repository: the map, the headline numbers, and links to all eight component repos
(five of them brand-new alongside this one). Everything is runnable on consumer hardware — a Mac Studio
and consumer GPUs — with no paid API required for the core loop.

![system](charts/system.svg)

## The 7 tracks → 8 repositories

| Track | Repository | What's inside | Headline |
|---|---|---|---|
| 1 · Grounder | **[skydive-grounder](https://github.com/a2783187493-boop/skydive-grounder)** | UI-Venus-1.5-2B recipe + Solfan 0.8B companion | Self-reported: 67.68% SS-Pro (gated, same-split tuning) · 93.95% SSv2 full · Solfan 0.8B 61.23% gated; **deployment side1920: UIV 46.81% / Solfan 40.67%** |
| 1 · Robustness study | **[gui-style-drift](https://github.com/a2783187493-boop/gui-style-drift)** | paraphrase dataset (HF) + findings | terse paraphrases cost **−9 to −11 pp**; nothing text-side fixes it |
| 2 · Data & training | **[skydive-train](https://github.com/a2783187493-boop/skydive-train)** | GP-relational data pipeline, LoRA trainers, preregs + verdicts | v1 SUCCESS → v2 PARTIAL → v3 STOP → UIV-LoRA NULL → **line closed** |
| 3 · Streaming pipeline | **[skydive-peek](https://github.com/a2783187493-boop/skydive-peek)** | ScreenCaptureKit frame cache, AX-first, wait_change, incremental OCR, CGEvent, voice bridge | see→click **59–125 ms** in-session · capture 4.3 ms |
| 4 · Multi-step agent | **[skydive-agent](https://github.com/a2783187493-boop/skydive-agent)** | MockOS, MockOS-Hard (16 tasks), OSWorld harness, guards | Synthetic only: MockOS 50/51 · Hard 16/16; **real OSWorld small39 9/39=23.1%** |
| 5 · Voice | **[skydive-voice](https://github.com/a2783187493-boop/skydive-voice)** | Silero VAD → SenseVoice-Small → Qwen4 → MeloTTS, speculative-prefill bench | cascade **1.05 s**; speculative pilot n=7 (action drift 3–4/7; not for side-effecting actions) |
| 6 · Inference & Qwen4 | **[skydive-inference](https://github.com/a2783187493-boop/skydive-inference)** | engine bench, Basalt batch scripts, Qwen4 sustained-load report | basalt 35B-A3B: 161 / 370–473 / 1088+ tok/s (5060Ti / 5070 / 5090) |
| 7 · Fleet & orchestration | **[skydive-fleet](https://github.com/a2783187493-boop/skydive-fleet)** | watchdog, realtime failover router, dashboard, autopilot cadence, audit | 9 endpoints configured; day gaps under 24h observation; audit 50% GPU-h day |

Each repo has its own **demo** (GIF / chart / screenshot) — start with:

- 🎬 [skydive-grounder demo GIF](https://github.com/a2783187493-boop/skydive-grounder#readme) (25 s, the recipe in motion)
- 🎬 [skydive-agent demo](https://github.com/a2783187493-boop/skydive-agent#readme) (MockOS-Hard 187→192)
- 🎬 [skydive-voice demo](https://github.com/a2783187493-boop/skydive-voice#readme) (voice cascade latency)
- 🖼 [skydive-fleet dashboard screenshot](https://github.com/a2783187493-boop/skydive-fleet#readme)
- 📈 [skydive-inference throughput chart](https://github.com/a2783187493-boop/skydive-inference#readme) · [skydive-train GP-rel ladder](https://github.com/a2783187493-boop/skydive-train#readme)

## How the stack fits together

1. **Intent** — text instruction, or speech through `skydive-voice` (VAD → ASR → Qwen4 → TTS, ~1.05 s).
2. **Perception** — `skydive-peek` keeps a warm ScreenCaptureKit frame cache, reads the accessibility
   tree first (258–351 ms vs 467–580 ms OCR), and only runs incremental OCR when the screen changes.
3. **Grounder** — the instruction + screenshot go to `skydive-grounder`: a 2B open-weight model
   plus a training-free recipe (full pass → zoom pass → winner-stays log-probability arbitration →
   refusal retry) → a single click point in 0–1000 coordinates.
4. **Agent loop** — `skydive-agent` runs multi-step tasks in MockOS (headless, 51 tasks) and the
   harder MockOS-Hard (16 cross-app / long-chain / recovery tasks), with verify-done and
   calc/cycle guards. OSWorld harness and its negative results are included.
5. **Fleet & training** — `skydive-fleet` orchestrates 7 Basalt Qwen4-35B-A3B endpoints on 8–12 GB
   consumer GPUs (ssh tunnels, watchdog, realtime router, dashboard, autopilot cadence) and
   `skydive-train` holds the GP-relational data pipeline with every prereg and verdict.

## Design principles (and what we report honestly)

- **Everything inference-time first.** Both grounder recipes need no fine-tuning — the base models are Apache-2.0.
- **Preregistered experiments with explicit stop-loss.** Every GPU experiment in `skydive-train` has a
  prereg file + verdict (including the ones that failed).
- **Negative results are shipped too** — `gui-style-drift/NOTHING_HELPS.md`, the OSWorld harness line,
  the GP-rel ladder (v1 → UIV-LoRA) — so others do not re-run the same dead ends.
- **Self-reported, full-split numbers.** Not submitted to official leaderboards; thresholds were chosen
  in-sample (see each repo's limitations section).

## Status

- `STATUS.md` — an auto-refreshed snapshot (updated nightly by the sync job).
- Overall progress snapshot (2026-12-21): grounder 95% · inference 96% · fleet 90% · data & training 62% ·
  streaming 60% · multi-step 52% · voice 45% — see [`STATUS.md`](STATUS.md).

## License

MIT for our code (see [LICENSE](LICENSE)); base models / datasets follow their own licenses
(UI-Venus-1.5-2B and Holo-3.1-0.8B-v1 are Apache-2.0; benchmark data follows the original benchmarks).

## Citation

```bibtex
@misc{skydive_lite_2026,
  title  = {skydive-lite: an open-source, local-first GUI agent stack},
  author = {a2783187493-boop},
  year   = {2026},
  howpublished = {\url{https://github.com/a2783187493-boop/skydive-lite}}
}
```