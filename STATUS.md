# skydive-lite — status snapshot

_Auto-refreshed 2026-12-22 11:31._  **Self-reported; no third-party reproduction yet. Not a turnkey package.**

## Skydive parity progress (real-time measured KPI)

**35.8%** — Skydive 达成度 = 真实测量 KPI / 目标值（capped 0..1）按权重平均；缺数据=0；文件存在/报告数量/合成刷分不计分。目标是工程目标（非 Skydive 官方数字），每项都列出处与时间。

_Recomputed from result files at 2026-12-22 11:31:17; missing data counts as 0; reports/file counts/synthetic training sweeps are NOT scored._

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
| 真实环境多步端到端 | OSWorld small39 baseline 9/39 = 23.1%（其后 fix 1/26，已止损）；真实 macOS 应用连续多步成功率/p95：**尚无数据** | **未就绪（最高优先级下一步）** |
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

## Internal research activity ledger (NOT product completeness)

_Legacy internal milestone-weighted activity score: 76 (auto, 自动核验 2026-12-22 11:31). It counts internal milestones/artifacts (including negative results and reports), not ability and NOT Skydive parity; kept only for project bookkeeping._

| Track | Activity score | Internal note |
|---|---:|---|
| 单步 Grounder 选型（阶段 1） | 97 | Solfan v1 SSv2 95.51/96.11 · UIV SSv2 full 1,272 · UIV SS-Pro 67.68% · UIV SS-Pro 1080p-side 46.81% · UIV SSv2-variants desktop 报告 · UIV SSv2-variants mobile+web VALID 92.11/96.48/91.47 · popupbench U |
| 数据 & 训练（阶段 2） | 92 | GP-rel 线封线（UIV-LoRA 边界 NULL） · Planner SFT Arm A clean51 50/51 · Hard 16/16 · Arm B held-out clean 7/9 · Hard 8/16 · Hard 4-fold CV 11/16 PARTIAL · clean 5-fold CV 37/51 GENERALIZES · clean 教师唯一轨迹 ≥45 |
| 推理引擎 & 本机 Qwen4 | 96 | Qwen4 35B abliterated 1M ctx + vision 上线 · Splash --max-context 1048576 · Qwen4 子智能体评测 · Wire 报告 · Accel 报告 · Pipeline 报告 · 解码确定性协议审计 · Basalt 自启/端点可靠性报告 ｜ 待办: Basalt 9 端全在线（等 node6 开机） |
| Skydive 式流式管线（阶段 3） | 63 | freefall 3 阶段 + AX-first 258–351ms + 增量 OCR · wait_change + stream pick 分析 · stream_opt 预注册 · stream_opt 复测 NEGATIVE（history-window 关线） ｜ 待办: 真机 real 臂（解锁屏后新 prereg）· see→click p50 ≤150ms · incrementa |
| 多步 Agent & 端到端评测 | 76 | MockOS-Hard 套件与 guard 修复 · hard n10 160 题 100%（r6） · planner SFT in-domain 98%/100% · planner held-out clean 7/9 · Hard 4-fold CV PARTIAL 11/16 · clean 5-fold CV GENERALIZES · hard r7_n10 160/160（累计 N |
| 全模态 / 语音（阶段 4） | 55 | 语音级联基线 1.05s · early-commit 预注册 · early-commit 1076.8→470.7ms (2.29×) 达标 ｜ 待办: Qwen4 英文 CoT 泄漏修复 · 真麦克风测试 · 端到端 p50 ≤0.65s |
| 机队接入 / 算力利用 | 96 | orchestrator 常驻调度 · jobq state 实时 · 看板 util 自检日志 · daily-audit 报告 · 审计告警清单 · 开源 nightly · 早安简报 · 调度系统整改方案 · 7 路审计报告 · 确定性 feeder · feeder 配置 ｜ 待办: node6 恢复 + Basalt 9 端在线 |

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
