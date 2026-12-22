# skydive-lite — status snapshot

_Auto-refreshed 2026-12-22 11:32._  **Self-reported; no third-party reproduction yet. Not a turnkey package.**

## Skydive parity progress (real-time measured KPI)

**35.8%** — Skydive 达成度 = 真实测量 KPI / 目标值（capped 0..1）按权重平均；缺数据=0；文件存在/报告数量/合成刷分不计分。目标是工程目标（非 Skydive 官方数字），每项都列出处与时间。

_Recomputed from result files at 2026-12-22 11:32:19; missing data counts as 0; reports/file counts/synthetic training sweeps are NOT scored._

| Pillar | Weight | Achieved | Measured → target |
|---|---:|---:|---|
| 单步定位（真实基准，部署口径） | 25% | **84.1%** | SS-Pro 1,581 side1920 live HTTP (best valid): 46.81 -> 60.0; SSv2 desktop-334 live HTTP: 95.81 -> 95.0; Atypical 1,000 side1920 (valid): 46.7 -> 60.0; PointerBench orig 1,500 (valid): 44.4 -> 55.0 |
| 真实环境端到端任务成功率 | 30% | **21.4%** | OSWorld small39 (real env): 25.64 -> 60.0; 真实 macOS 应用连续多步: no data -> 60.0 |
| 真实窗口端到端延迟上限内 | 20% | **18.6%** | real-window see→click p50: 1946.7 -> 300.0; real-window see→click p95: 3681.4 -> 800.0 |
| 语音安全可用 | 15% | **30.8%** | cascade 话停→首音 median: 1055.0 -> 650.0; 真实麦克风 + 写动作确认可用 (0/1): 0.0 -> 1.0 |
| 稳定交付（真实运行证据） | 10% | **0.0%** | 24h 无人机队验收通过 (0/1): 0.0 -> 1.0; 第三方独立复现 (0/1): 0.0 -> 1.0; 真实 macOS e2e 结果已产出 (0/1): 0.0 -> 1.0 |

## Product readiness

**Status: 研究素材阶段 — 未产品就绪（无单一百分比）**

> 只认真实场景成功率、独立复现、端到端 p50/p95、真实机队 SLO 与可运行交付；文件存在/预注册/负结果/报告数量不计入能力。

| Area | Real readings (protocol/caveats) | Status |
|---|---|---|
| 单步 Grounder（自测，未独立复现） | Solfan 0.8B SSv2 desktop-334 95.51/96.11（best-config 自测）；UI-Venus-2B ScreenSpot-Pro full 1,581 67.68%（gated 2-pass，同集选阈）；实际 side1920 部署口径：UIV 46.81% / Solfan 40.67%，atypical Solfan 46.70%，PointerBench-orig Solfan 44.40% / UIV 41.87% | **研究候选（未提交官方榜、无逐题预测公开）** |
| 真实环境多步端到端 | OSWorld small39：原跑 9/39=23.1%，fix1 后合并 **10/39=25.6%**（可运行 10/35=28.6%，4 题环境错误）；真实 macOS 应用连续多步成功率/p95：**尚无数据** | **未就绪（最高优先级下一步）** |
| 真实 macOS 窗口单步（pipeline，非端到端） | 20 题（TextEdit + Safari 真实窗口）：18/20 = 90% 正确；see→click p50 1946.7ms / p95 3681.4ms（2026-12-21 15:22，部分模拟点击）；真实窗口单步定位，不是多步端到端任务成功率 | **仅单步真实窗口；多步端到端未做** |
| 合成环境回归（仅回归测试） | MockOS clean-51 98.25%（N=28）；MockOS-Hard 16 题 100%（guard 修复后）；小 planner clean-51 5-fold 37/51=72.5%（n=51）；Planner Arm D：D1 PARTIAL/FLAT，D2 单次 8/9·16/16 → 同种子复现 6/9·16/16（in-domain Hard 16/16 稳定） | **仅回归，不代表真实泛化** |
| 流式端到端 p50/p95 | synthetic see→click 59–125ms（in-session）；stream_opt A/B 复测 NEGATIVE（cascade p50 363.5ms）；real 臂因锁屏 INVALID；无真实应用端到端 p50/p95 | **未接产品** |
| 语音 | cascade 话停→首音 median 1.05s；speculative early-commit n=7 无留出集、action 一致仅 3–4/7（漂移 3–4/7）；真实麦克风未测 | **不可用于有副作用动作（投机提交不得用于点击/输入）** |
| 机队 SLO / 交付 | 24h 无人值守稳定观察期未满（已完成 ~0.5h）；9 个公开仓为报告+as-run 脚本（非 turnkey）；无第三方复现、无自研权重发布；HF 数据集 0 like | **未交付** |

### Results by evidence level

- **Self-reported (this project only) vs third-party reproduced:** all numbers below are self-reported; there is no independent replication yet. Grounder numbers are self-tuned on the same splits they report (SS-Pro 67.68% gated 2-pass, SSv2 93.95%); do not read them as an official-leaderboard SOTA claim. Deployment-protocol numbers are lower (SS-Pro side1920: UIV 46.81%, Solfan 40.67%; Atypical: UIV 60.00% report-only, Solfan 46.70%; PointerBench-orig: Solfan 44.40%, UIV 41.87%).
- **Synthetic vs real environment:** MockOS / MockOS-Hard are synthetic regression suites (clean-51 98.25%, Hard 16/16 after guard fixes). Real-environment multi-step: OSWorld small39 baseline **9/39 = 23.1%** (later fix runs 1/26; line stopped). MockOS numbers are not evidence of real-app generalization.
- **Single-step vs end-to-end:** single-step grounder numbers above are not end-to-end task success. No real macOS application end-to-end success-rate/p50/p95 has been measured yet; streaming real-arm validation is missing (stream_opt A/B was NEGATIVE; cascade p50 363.5 ms).
- **Voice:** cascade median 1.05 s speech-end→first audio; speculative early-commit is a 7-utterance pilot with no held-out set and 3–4/7 action drift — **not safe for side-effecting actions** (clicks/typing); microphone untested.
- **Planner data scaling:** Arm D1 clean-only was FLAT/PARTIAL; D2 single run 8/9 held-out clean + 16/16 in-domain Hard, but a same-seed retrain gave 6/9 + 16/16 (PARTIAL) — no robust held-out gain claimed. Synthetic clean-wave generation was frozen 2026-12-22 pending a real-environment end-to-end loop.

## Internal bookkeeping

_Legacy internal milestone/activity scores are intentionally NOT shown here: they counted reports/scripts/negative results and are not product ability or Skydive parity. See the live KPI above for the only progress number we report._

## Fleet / delivery status

- 24h unattended-operation acceptance: see `skydive-fleet`; observation period is not complete — do not treat scheduler fixes as solved until it passes.
- Public repos are research reports + as-run scripts (not a turnkey package). No model weights released; Hugging Face dataset has 0 likes (as of 2026-12-22); GitHub repos have 0 stars/forks/issues (one day after publishing).

## Repositories

- [skydive-grounder](https://github.com/a2783187493-boop/skydive-grounder) — 2B grounder recipe (self-reported; same-split threshold selection)
- [skydive-peek](https://github.com/a2783187493-boop/skydive-peek) — streaming perception layer (macOS)
- [gui-style-drift](https://github.com/a2783187493-boop/gui-style-drift) — paraphrase-drift dataset & findings
- [skydive-agent](https://github.com/a2783187493-boop/skydive-agent) — synthetic MockOS harness + OSWorld negative result
- [skydive-voice](https://github.com/a2783187493-boop/skydive-voice) — voice cascade + speculative-prefill pilot (n=7, action drift caveat)
- [skydive-inference](https://github.com/a2783187493-boop/skydive-inference) — engine bench & local Qwen4 serving
- [skydive-fleet](https://github.com/a2783187493-boop/skydive-fleet) — fleet orchestration, watchdog, router, dashboard
- [skydive-train](https://github.com/a2783187493-boop/skydive-train) — GP-relational data pipeline + verdicts (line closed)
- [Hugging Face dataset: gui-style-drift](https://huggingface.co/datasets/super236985/gui-style-drift)

_Self-reported; see each repo for protocol and caveats. No official leaderboard submission._
