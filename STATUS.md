# skydive-lite — status snapshot

_Auto-refreshed 2026-12-21 16:24 (nightly sync)._

**Overall completeness (internal estimate): 52%**

| Track | Progress | State | Latest note |
|---|---:|---|---|
| 单步 Grounder 选型（阶段 1） | 95% | 已完成 | Solfan v1 95.51/96.11 · UI-Venus 67.68% SS-Pro / 93.95 SSv2 · 拒答 gate 线 STOP-LOSS（v7 RefAct 35.9%；v6p 仍 gate Overall 51.2；v3 部署 93.41/93.71；v6f deploy 93.71/94. |
| 数据 & 训练（阶段 2） | 62% | 进行中 | SFT 封档（用户 16:15）：sft_unified 135k / v2 343k / intent 713k 留档；Basalt 8 端 39× 改写；refusal 32,208 strict missing dedup + present 改写 5,488 指令→36,014 正例（00:50）；新方向 pr |
| 推理引擎 & 本机 Qwen4 | 96% | 进行中 | Splash-M1 1.8.2-m1→1.8.2-m1.1（prefill 291→394 tok/s、decode 79–93；1.9.0 仅 M3+）；Basalt 5060Ti 161 / 5070 370–473 / 5090 1088–1119 tok/s；OXIL/mote/Strata 不如 → 不换 |
| Skydive 式流式管线（阶段 3） | 60% | 进行中 | freefall 3 阶段完成；AX 文本优先省 80–90% grounder；增量 OCR+wait_change 进 session（see→click 207→59–125ms）；voice→pipeline 565ms；感知 daemon ~230ms/步 |
| 多步 Agent & 端到端评测 | 52% | 进行中 | OSWorld 跑通：修 planner（thinking off/JSON 抽取）后 pilot 1/1=1.00、4 步 36s；MockOS 51 题 N=9~98.5% + ROUND4 消融（verify-done +3.9pt） |
| 全模态 / 语音（阶段 4） | 45% | 进行中 | 语音级联完成：Silero VAD + SenseVoice-Small + Qwen4 + MeloTTS，话毕→首音 ≈1.05s 中位；麦克风输入待测 |
| 机队接入 / 算力利用 | 90% | 进行中 | 可控 12 台 + 8 台 Basalt 端点全满载；5090 转 probe 推理实验；5070a v6f/v6p 部署回归；Mac q4_worker 4,000 队列持续；Vectide pack4 等 10:00 配额 |

## Repositories

- [skydive-grounder](https://github.com/a2783187493-boop/skydive-grounder) — 2B grounder recipe
- [skydive-peek](https://github.com/a2783187493-boop/skydive-peek) — streaming perception layer (macOS)
- [gui-style-drift](https://github.com/a2783187493-boop/gui-style-drift) — paraphrase-drift dataset & findings
- [skydive-agent](https://github.com/a2783187493-boop/skydive-agent) — multi-step agent loop (MockOS / MockOS-Hard / OSWorld)
- [skydive-voice](https://github.com/a2783187493-boop/skydive-voice) — voice cascade + speculative-prefill bench
- [skydive-inference](https://github.com/a2783187493-boop/skydive-inference) — engine bench & local Qwen4 serving
- [skydive-fleet](https://github.com/a2783187493-boop/skydive-fleet) — fleet orchestration, watchdog, realtime failover router, dashboard
- [skydive-train](https://github.com/a2783187493-boop/skydive-train) — GP-relational data pipeline + verdicts
- [Hugging Face dataset: gui-style-drift](https://huggingface.co/datasets/super236985/gui-style-drift)

_Numbers are self-reported; see each repo for protocol and caveats._
