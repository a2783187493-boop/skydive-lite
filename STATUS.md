# skydive-lite — status snapshot

_Auto-refreshed 2026-12-22 00:00 (nightly sync)._

**Overall completeness (internal estimate): 56%**

| Track | Progress | State | Latest note |
|---|---:|---|---|
| 单步 Grounder 选型（阶段 1） | 96% | 已完成 | Solfan v1 SSv2 95.51/96.11 · UI-Venus 67.68% SS-Pro / 93.95 SSv2（开源 skydive-grounder）· 拒答/验证/仲裁 多条线封线（refusal SFT、probe、PACE、VLR、sspro_roll…） |
| 数据 & 训练（阶段 2） | 64% | 进行中 | GP-rel 线走完并封线：v1 pilot SUCCESS→v2 PARTIAL→v3f NULL→anchor NO-GAIN→v3 STOP→UIV-LoRA 边界 NULL → 全线关闭；改写 QA 94.2%；UIV 错例归因 2,600+（53% 选错干扰项）；SFT 135k/343k/713k |
| 推理引擎 & 本机 Qwen4 | 96% | 进行中 | Splash-M1 1.8.2-m1.1（prefill 394、decode 79–93 tok/s）；Basalt 5060Ti 161 / 5070 370–473 / 5090 1088+ tok/s；OXIL/mote/Strata 不如 → 不换 |
| Skydive 式流式管线（阶段 3） | 63% | 进行中 | freefall 3 阶段；AX-first 258–351ms vs OCR 467–580ms；增量 OCR + wait_change（see→click 59–125ms）；stream pick 分析 + clean bench（rule 163.8 / qwen 400.6 / cascade 286.6  |
| 多步 Agent & 端到端评测 | 58% | 进行中 | MockOS 51 题 50/51 (98%)；MockOS-Hard 16 题修 calc_verify guard 2 bug 后 192/192=100%（clean 51 306/306）；Qwen3.5-0.8B 0/16；OSWorld small39 9/39、fix1–3 1/26、vtplanner  |
| 全模态 / 语音（阶段 4） | 55% | 进行中 | 语音级联 1.05s；early-commit 投机 prefill 1076.8→470.7ms（2.29×，达标 ≤0.65s；14/14 commit）；Qwen4 偶发英文 CoT 泄漏待修；麦克风未测 |
| 机队接入 / 算力利用 | 95% | 进行中 | 7/7 Basalt 端点（pc6 修复）+ watchdog + vectide_router 实时切换 + 看板 tok/s/qwen-dashboard + 审计（GPU-h 有效 50%）；9 个开源仓 + 每晚 0 点自动同步 |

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
