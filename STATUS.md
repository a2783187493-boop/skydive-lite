# skydive-lite — status snapshot

_Auto-refreshed 2026-12-23 07:01._  **Self-reported; no third-party reproduction yet. Not a turnkey package.**

## Skydive parity progress (real-time measured KPI)

**50.7%** — 内部工程记分卡：真实测量指标/BY的自定义工程目标（capped 0..1，样本量折扣）按自定义权重平均；非 Skydive 官方达成度、无行业可比性；缺数据=0；文件存在/自报/合成刷分不计分；目标不是官方数字。

_Recomputed from result files at 2026-12-23 07:01:10; missing data counts as 0; reports/file counts/synthetic training sweeps are NOT scored._

| Pillar | Weight | Achieved | Measured → target |
|---|---:|---:|---|
| 单步定位（真实基准，部署口径） | 25% | **88.3%** | SS-Pro 1,581 side1920 live HTTP（Solfan gated 0.8B，best valid）: 51.8 -> 60.0; SSv2 desktop-334 live HTTP（UIV-1.5-2B）: 95.81 -> 95.0; Atypical 1,000 side1920（Solfan 0.8B）: 46.7 -> 60.0; PointerBench orig 1,500 live HTTP（Solfan gated 0.8B）: 49.07 -> 55.0 |
| 真实环境端到端任务成功率 | 30% | **66.4%** | OSWorld small39 (real env): 25.64 -> 60.0; 真实 macOS 连续多步（goal-only autonomous，Qwen4-35B 控制器；n<20 按 n/20 折扣）: 100.0 [n=18, sample_factor=0.9] -> 60.0 |
| 真实窗口端到端延迟上限内 | 20% | **20.5%** | 真实 macOS 自主 e2e see→click p50（Qwen4 控制器）: 2044.2 -> 300.0; 真实 macOS 自主 e2e see→click p95（Qwen4 控制器）: 3037.2 -> 800.0 |
| 语音安全可用 | 15% | **30.8%** | cascade 话停→首音 median: 1055.0 -> 650.0; 真实麦克风 + 写动作确认可用（需独立实测；自建 flag 不计）: no data -> 1.0 |
| 稳定交付（真实运行证据） | 10% | **0.0%** | 24h 无人机队验收通过 (0/1): 0.0 -> 1.0; 第三方独立复现（未完成=0）: no data -> 1.0; 真实 macOS e2e 结果公开（公开自报不计交付分，仅信息项）: no data -> 1.0 |

## Product readiness

**Status: 研究素材阶段 — 未产品就绪（无单一百分比）**

> 只认真实场景成功率、独立复现、端到端 p50/p95、真实机队 SLO 与可运行交付；文件存在/预注册/负结果/报告数量不计入能力。

| Area | Real readings (protocol/caveats) | Status |
|---|---|---|
| 单步 Grounder（自测，未独立复现） | Solfan 0.8B SSv2 desktop-334 95.51/96.11（best-config 自测）；UI-Venus-2B ScreenSpot-Pro full 1,581 67.68%（gated 2-pass，同集选阈）；部署口径 side1920：**Solfan gated 51.80%（819/1581, Wilson 49.34–54.26, err=0/unparse=0；同协议 single 40.67% → +11.13pp paired CI[9.42,12.90] p≈0；vs UIV-2B single 46.81% → +5.00pp paired CI[2.78,7.46] p=4.6e-5；延迟 mean 2.36s）**；UIV single 46.81%；atypical Solfan 46.70%，PointerBench-orig Solfan 44.40% / UIV 41.87% | **研究候选（自测 side1920 gated 反超 UIV；未提交官方榜、无逐题预测公开/无第三方复现）** |
| 真实环境多步端到端 | OSWorld small39：原跑 9/39=23.1%，fix1 后合并 **10/39=25.6%**（可运行 10/35=28.6%，4 题环境错误）；真实 macOS 多步：① 20-task scripted bench（12 Calculator AX-first + 8 Safari 本地 counter fixture OCR）：**20/20 任务成功**，97 步全部真实 System Events 点击（无模拟），97/97 走 RuleSelector 确定性快路径，步 p50 1122.3ms / p95 1656.9ms，wall 165.9s；② 2-task pilot（Qwen 路由，AX-first）：2/2，p50 1645.5ms / p95 3013.8ms。均为每步显式指令，不是自主规划 benchmark；小样本/限定场景，不能代表广义 Skydive 能力 | **真实多步执行+验证已跑通（20/20 rule fast-path）；缺自主规划/Qwen 泛化多步基准** |
| 真实 macOS 窗口单步（pipeline，非端到端） | 2026-12-21 20 题（TextEdit+Safari 真实窗口）18/20=90% 是**预测点击点落在目标 OCR 框内的单步选中率**，不是真实应用结果；12-22 发现窗口相对坐标未加窗口原点、且默认 CG helper 点击事件未实际送达（osascript System Events 点击验证有效）；已修复 pipeline 默认点击后端与坐标映射；历史 18/20 不应读作真实点击成功率；see→click p50 1946.7ms / p95 3681.4ms 仅历史参考 | **口径已修正（非真实结果）；需用修复版重跑单步基准** |
| 合成环境回归（仅回归测试） | MockOS clean-51 98.25%（N=28）；MockOS-Hard 16 题 100%（guard 修复后）；小 planner clean-51 5-fold 37/51=72.5%（n=51）；Planner Arm D：D1 PARTIAL/FLAT，D2 单次 8/9·16/16 → 同种子复现 6/9·16/16（in-domain Hard 16/16 稳定） | **仅回归，不代表真实泛化** |
| 流式端到端 p50/p95 | synthetic see→click 59–125ms（in-session）；stream_opt A/B 复测 NEGATIVE（cascade p50 363.5ms）；real 臂因锁屏 INVALID；真实 macOS 20-task bench 步 p50 1122.3ms / p95 1656.9ms（全部 rule 快路径 + System Events 真实点击）；pilot（Qwen 路由）p50 1645.5ms / p95 3013.8ms | **真实链路延迟仍高于目标（p50 1.12s vs 300ms）；无产品级端到端延迟** |
| 语音 | cascade 话停→首音 median 1.05s；speculative early-commit n=7 无留出集、action 一致仅 3–4/7（漂移 3–4/7）；真实麦克风未测 | **不可用于有副作用动作（投机提交不得用于点击/输入）** |
| 机队 SLO / 交付 | 24h 无人值守稳定观察期未满（约 1h）；9 个公开仓为报告+as-run 脚本（非 turnkey）；无第三方复现、无自研权重发布；真实 macOS pilot/bench 脚本与结果已公开推送（skydive-agent a272912）；HF 数据集 0 like；12:36 已撤销误加的合成冻结，basalt/splash/mac 自动续排恢复 | **未交付** |

### Results by evidence level

- **Self-reported (this project only) vs third-party reproduced:** all numbers below are self-reported; there is no independent replication yet. Grounder numbers are self-tuned on the same splits they report (SS-Pro 67.68% gated 2-pass, SSv2 93.95%); do not read them as an official-leaderboard SOTA claim. Deployment-protocol numbers are lower (SS-Pro side1920: UIV 46.81%, Solfan 40.67%; Atypical: UIV 60.00% report-only, Solfan 46.70%; PointerBench-orig: Solfan 44.40%, UIV 41.87%).
- **Synthetic vs real environment:** MockOS / MockOS-Hard are synthetic regression suites (clean-51 98.25%, Hard 16/16 after guard fixes). Real-environment multi-step: OSWorld small39 baseline **9/39 = 23.1%** (later fix runs 1/26; line stopped). MockOS numbers are not evidence of real-app generalization.
- **Single-step vs end-to-end:** single-step grounder numbers above are not end-to-end task success. Real macOS multi-step: Calculator pilot 2/2 tasks (10 real System Events clicks, AX-first + Qwen/Rule; see→click p50 1645.5 ms / p95 3013.8 ms; **n=2, small-sample discounted, not a general benchmark yet**). Note: previous 20-task real-window 18/20=90% was single-step predicted-position selection accuracy, not verified app outcomes; window-coordinate/click-backend bugs were found and fixed 2026-12-22. Streaming real-arm validation is missing (stream_opt A/B NEGATIVE; cascade p50 363.5 ms).
- **Voice:** cascade median 1.05 s speech-end→first audio; speculative early-commit is a 7-utterance pilot with no held-out set and 3–4/7 action drift — **not safe for side-effecting actions** (clicks/typing); microphone untested.
- **Planner data scaling:** Arm D1 clean-only was FLAT/PARTIAL; D2 single run 8/9 held-out clean + 16/16 in-domain Hard, but a same-seed retrain gave 6/9 + 16/16 (PARTIAL) — no robust held-out gain claimed. Synthetic clean-wave generation continues as data production (full-speed policy resumed 2026-12-22 12:36) but synthetic results are NOT counted in KPI/product readiness.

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
