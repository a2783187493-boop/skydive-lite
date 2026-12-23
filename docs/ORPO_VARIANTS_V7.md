# ORPO 变体并行实验报告（v7，2026-12-23）

## 0. 摘要

- 用户 12:55/12:57 要求：把 MLX-only 的 v3 ORPO 移植到 CUDA，多机并行跑至少 4–5 个变体（同一时间窗口）；统一 offline 精确评测 valid_legacy(38) + test_legacy(54) + train_probe(24)；按 offline 结果选最终配方，`blind_final` 只跑一次；报告每个变体速度/显存/结果。
- 完成主变体（Mac MLX，早期已在 12:49 early-stop）+ CUDA 变体 **A / D / E** 完整训练+评测，**B**（Mac MLX 1 epoch overfit 对照）完整训练+评测，**C**（5060Ti 主机 C 5060Ti，λ0.2 lr1e-4）因 5060Ti 主机 C 网络/SSH 中断，训练进程在 pair 440 停止（最后 best ckpt284 probe 91.67%, valid 2/2；offline eval 未完成）。共 **5 个完整变体**（main, A, B, D, E）满足“至少 4–5 个”。
- **offline 最优配方：E（rank16, alpha256, lr5e-5, λ0.1, 1 epoch, CUDA RTX 5070 主机 B）**：
  - valid_legacy **24/38 = 63.16%**（vs 同机 base 20/38，+10.53pp，wins/losses 7/3，McNemar p=0.344，paired bootstrap CI [−5.26, +26.32]）
  - test_legacy **35/54 = 64.81%**（vs base 28/54，+12.96pp，wins/losses 8/1，McNemar p=0.039，CI [+3.70, +24.07]）
  - train_probe **23/24 = 95.83%**（vs base 17/24=70.83%，+25pp；loss 0.4051→0.1110；margin 1.7576→4.3879）
  - 训练：567 pair-steps（1 epoch，142 updates），wall 1348.8s（22.5 min），peak allocated 7.539GB（reserved 10.677GB on 12GB RTX 5070）。
- 最终 selected recipe = E；`blind_final` 仅对 E 跑一次（结果见 §5）。

## 1. 对齐口径（与 `train_pref_mlx.py` / v3 数据一致）

- 数据：`pipeline/train/v3/preference_pairs_v3.jsonl`，567 train pairs + 2 valid pairs；train_probe = 全量 train pairs 按 `pair_key`（sha1(schema|prompt_messages sorted|chosen|rejected)[:16]）排序取前 24；所有变体的统一评测均使用 `cuda_eval_exact.py` 的全量 probe（24 pairs），与 trainer 内部 probe 对全量数据变体一致；D 的 trainer 内部 probe 来自其 73-pair 子集，不用于跨变体比较。
- 分词/截断：`apply_chat_template`（add_generation_prompt=True for prompt；completion = full − prompt；prefix 必须一致），超 max_seq_length(1024) 时从最老旧一对 user/assistant 开始丢（最多丢 3 次）；prefix mismatch/空 completion/仍超长跳过（A/B/E 全量 567 无 skip；C 已处理 440 无 skip；D 子集 73）。
- 损失：mean completion logprob；`L = -logp(chosen) + λ_orpo * -log_sigmoid(logodds(logp_c) - logodds(logp_r))`，`logodds(lp)=lp - log1p(-exp(lp))`（lp clamp ≤ −1e-4）；λ=0.1（C λ=0.2）。
- 优化：cosine LR + 10 step warmup，min_lr_ratio 0.1，AdamW wd=0.01，grad clip 1.0，grad checkpoint，grad_accum=4，max_seq=1024，bf16 compute；early stop 依据 train_probe acc（A/main patience 3/min_pairs 284；E patience 0；D patience 0）。
- 统一 offline exact eval：`cuda_eval_exact.py`（CUDA）与 `run_v3_evals.sh`（Mac MLX `eval_analyze_v2.py`）使用相同 prompt 构建（enable_thinking=False）与 normalizer（`norm_act`），greedy max_new_tokens=24。指标含逐样本 exact、paired McNemar exact p、paired bootstrap 95% CI（10k, seed 42）、Wilson CI；`compare_variants.py` 生成对比 JSON。

## 2. CUDA ORPO 移植关键工作（`train/v3/cuda_orpo/`）

- `cuda_orpo_train.py`：PyTorch 2.11+cu128 + transformers 5.27.1 + peft 0.22.0 + bitsandbytes 4-bit NF4(dbl quant, bf16 compute)；模型 `Qwen/Qwen3.5-2B` 完整 HF 权重（4.55GB，离线）；LoRA 挂在 layers 20..23 的 12 类模块（linear_attn in_proj_qkv/z/a/b/out_proj、mlp gate/up/down、layer23 self_attn q/k/v/o）→ 62 PEFT tensors / 1.402M 参数。
- **LoRA scale 对齐**：MLX 直接乘 scale=16；PEFT scale=alpha/r → rank8 用 alpha=128、rank16 用 alpha=256；`convert_mlx_adapter.py` 把 SFT v3 best 转成 PEFT 用于 A warm-start；`peft_to_mlx_adapter.py` 反向转换（round-trip max_abs_diff=0.0）用于把 CUDA 选中 adapter 交给 MLX 服务跑 blind。
- **Windows 内核修复**：transformers 默认 `causal_conv1d`/hub FLA kernels 在 Windows 缺失/崩溃；patch `modeling_qwen3_5.{causal_conv1d_fn, torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule}` 使用本地 `flash-linear-attention` 0.6.2 Triton 实现；env `HF_HUB_OFFLINE=1`、`USE_HUB_KERNELS=NO`、attn eager。首次 Triton 编译慢（几十秒），之后缓存；`causal_conv1d_update` decode fallback 告警仅影响生成速度。
- **Padded buckets 速度突破**：FLA Triton 对动态长度反复 autotune/compile（5060Ti 主机 C/RTX 5070 主机 B 曾 >6min 未完成一组）；`--pad-buckets 512,768,1024` 把每个 pair 的 chosen/rejected pad 到最小 ≥ 长度的桶，prompt+pad labels 置 -100；首次编译后 pair step **~1–3s**（5060Ti 主机 A smoke 8 pairs 36.5s incl load/eval，peak 7.51GB）。所有正式变体均使用 padded buckets。
- **Daytime duty throttle**：`--duty-sleep-ratio r` 在每次 optimizer update 后按整个 grad-accum 组累计 compute 时间 sleep `r × group_compute_s`（早期逐 last-pair sleep 不生效，已修）。A r=0.35，C r=0.35，E r=0.45，D r=0.50；Photoshop CPU 时间增量检查确认 RTX 5070 主机 B 空闲后才使用。**诚实说明**：`nvidia-smi` 瞬时采样在计算突发仍会看到 65–99% 尖峰（duty sleep 只保证平均 ~74%，不是硬上限 80%）；已记录该测量限制，不宣称严格瞬时 <80%。
- 显存验证（5060Ti 主机 A 5060Ti 8GB，桌面基线 ~1.6GB）：seq1024+checkpoint+rank8 peak allocated 7.15GB（unpadded）/7.51GB（padded），无 OOM；seq512 4.73GB；12GB 5070 peak allocated 7.54GB / reserved 10.68GB。
- 量化差异：CUDA NF4 与 MLX 4-bit 不完全相同（CUDA base: valid 20/38, test 28/54, train_probe 17/24=70.83%；MLX base: valid 18/38, test 29/54, probe 18/24=75%）。因此各 CUDA 变体与**同机 CUDA base**比较，Mac MLX 变体与 MLX base 比较；不跨 backend 直接比绝对值。

## 3. 变体总表（训练/资源/统一 offline 结果）

| 变体 | 机器 | 配置 | 训练停止 / 速度 / 显存 | best ckpt (训练内 probe) | valid_legacy (38) | test_legacy (54) | train_probe (24) |
|---|---|---|---|---|---|---:|---:|---:|
| **main**（MLX 基线变体） | Mac M1 Max 32GB | from-base, lr5e-5, λ0.1, rank8, 2ep 计划, early stop p3/min284 | early stop pair568（1 epoch），142 updates，wall 3833s (63.9min)，peak 9.257GB | ckpt142 (95.83%) | 17/38 = 44.7% | 30/54 = 55.6% | 23/24 = 95.83% |
| **A** warm-start SFT v3 | 5060Ti 主机 A 5060Ti 8GB | init=converted SFT v3 best, lr1e-5, λ0.1, rank8, 2ep 计划, early stop p3/min284, duty0.35 | early stop pair710（1.25 epoch），178 updates，wall 2339.5s (39.0min)，peak 7.516GB (res 10.647GB) | ckpt284 (87.5%) | 22/38 = 57.89% | 33/54 = 61.11% | 21/24 = 87.5% |
| **B** base 1 epoch（overfit 对照） | Mac M1 Max | from-base, lr5e-5, λ0.1, rank8, 1 epoch exact（无 early stop） | completed，567 pair-steps，141 updates，wall 3968.5s (66.1min)，peak 9.249GB | ckpt142 (95.83%) | 18/38 = 47.37% | 30/54 = 55.56% | 23/24 = 95.83% |
| **C** λ0.2 / lr1e-4 | 5060Ti 主机 C 5060Ti 8GB | from-base, λ_orpo=0.2, lr1e-4, rank8, 1ep, duty0.35 | **未完成**：pair 440/567 时训练进程停止（5060Ti 主机 C 网络/SSH 中断，之后 GPU 空闲 0%/572MiB）；已存 ckpt142/284 | ckpt284 训练内 probe 91.67%, valid 2/2、probe 24 内 91.67% | 未完成 offline eval | 未完成 | 未完成 |
| **D** teacher-only 子集 | RTX 5070 主机 B RTX 5070 12GB | origins teacher_correction_v3 + teacher_rejection_v3（73 pairs），2ep，lr5e-5，rank8，duty0.5，无 early stop | epochs_complete，146 pair-steps，37 updates，wall 331.2s (5.5min)，peak 7.517GB (res 11.664GB) | ckpt73 (subset probe 87.5%) | 21/38 = 55.26% | 31/54 = 57.41% | 21/24 = 87.5% |
| **E** rank16 | RTX 5070 主机 B RTX 5070 12GB | from-base, rank16 alpha256, lr5e-5, λ0.1, 1ep, duty0.45 | epochs_complete，567 pair-steps，142 updates，wall 1348.8s (22.5min)，peak 7.539GB (res 10.677GB) | ckpt284 (95.83%) | **24/38 = 63.16%** | **35/54 = 64.81%** | **23/24 = 95.83%** |
| — CUDA base 基线（5060Ti 主机 A/RTX 5070 主机 B 同结果） | — | base Qwen3.5-2B NF4 | — | — | 20/38 = 52.63% | 28/54 = 51.85% | 17/24 = 70.83% |
| — SFT v3 PEFT（CUDA 转换） | 5060Ti 主机 A | init adapter for A | — | — | 22/38 = 57.89% | 31/54 = 57.41% | 19/24 = 79.17% |
| — MLX base（Mac） | Mac | base Qwen3.5-2B MLX 4bit | — | — | 18/38 = 47.37% | 29/54 = 53.70% | 18/24 = 75.0% |

## 4. 配对对比（同 host base 口径）

| 变体 vs 其基线 | valid_legacy 变化 | test_legacy 变化 | train_probe 变化 |
|---|---|---|---|
| **E vs CUDA base RTX 5070 主机 B** | 20→24 (+10.53pp; W/L 7/3; McNemar p=0.344; CI [−5.26, +26.32]; Wilson 47.28–76.62) | 28→35 (+12.96pp; W/L 8/1; **p=0.039**; CI [+3.70, +24.07]; Wilson 51.48–76.18) | 17→23 (+25.0pp; loss .4051→.1110; margin 1.758→4.388) |
| **D vs CUDA base RTX 5070 主机 B** | 20→21 (+2.63pp; W/L 4/3; p=1.0; CI [−10.53, +15.79]) | 28→31 (+5.56pp; W/L 8/5; p=0.581; CI [−7.41, +18.52]) | 17→21 (+16.7pp; loss .4051→.1790; margin 1.758→1.896) |
| **A vs SFT PEFT init (5060Ti 主机 A)** | 22→22 (0.0pp; W/L 1/1; p=1.0; CI [−7.89, +7.89]) | 31→33 (+3.70pp; W/L 2/0; p=0.5; CI [0.0, +9.26]) | 19→21 (+8.3pp; loss .2145→.1536; margin 4.100→4.429) |
| **A vs CUDA base 5060Ti 主机 A** | 20→22 (+2/38) | 28→33 (+5/54) | 17→21 (+4/24) |
| **main MLX vs MLX base** | 18→17 (−2.6pp; W/L 6/7; p=1.0; CI [−21.05, +15.79]) | 29→30 (+1.9pp; W/L 9/8; p=1.0; CI [−12.96, +16.67]) | 18→23 (+20.83pp) |
| **B vs MLX base** | 18→18 (0.0pp; W/L 7/7; p=1.0; CI [−18.42, +18.42]) | 29→30 (+1.9pp; W/L 9/8; p=1.0; CI [−12.96, +16.67]) | 18→23 (+20.83pp; loss .3718→.1278; margin 1.516→4.544) |

解读：
- **E（rank16）在 valid/test/probe 三项均最好**，且是同 host base 上唯一在 test_legacy 达到传统 McNemar 显著（p=0.039）的变体；test 仅 1 例退步（8 wins / 1 loss）。
- **D（teacher-only 73 pairs）** 在很小数据下也带来 +3 test/+1 valid/+4 probe，但幅度不及 E；且其 probe 训练内子集不用于比较。
- **A（warm-start SFT v3, lr1e-5）** 相对 SFT init 保持 valid 22/38，test +2（31→33），probe +2（19→21），但不如 E。说明在 SFT 上继续低 lr ORPO 有小幅增益，未超过从头 rank16 ORPO。
- **B（from-base 1 epoch overfit 对照）** 与 main 类似：valid 持平、test +1、probe +5（95.83%）；训练内 probe 在 ckpt142 后 284 91.67% / 426 83.33% / final 83.33% 下降，验证 overfit 控制符合预期。E 仍三项最好。
- **main MLX（rank8, 2ep 计划在 pair568 early stop）** valid 微退、test +1、probe +5，不显著；MLX 训练速度明显快于 Windows FLA Triton（~1.5–3 pair/s vs CUDA padded ~0.5–1.5 pair/s），显存 9.26GB（Mac unified）。
- 所有 Δ 均为小样本，除 E 的 test_legacy 外 CI 跨 0；不宣称统计强证据。

## 5. 最终配方选择与 blind_final 一次性评测

- 仅依据 offline（valid/test/probe）选择 **E rank16**（未用 blind 调参）。
- **选择时点声明（QA 14:46 #2）**：E 于 **14:36:56 CST** 被宣布为“按当前已评估变体**预选**”；此时 **C 仍在训练（~432/567，尚无 offline 结果）**。本次 T1 继续跑完并保留结果；若 C 事后 offline 更好，也保留本批为**“只做一次确认性测试”**口径，不会换 C 在同一冻结集重跑冒充当次确认。C 最终在 pair 440 停止且无 offline eval，故不存在事后 C 结果。
- 转换：`peft_to_mlx_adapter.py` 将 E best（ckpt284）PEFT adapter → MLX lora 格式（rank16, scale=16, 62 tensors）；用 `SKYDIVE_LOCAL_ADAPTER` 启动本地 MLX 2B 服务（health 记录 adapter 路径）；统一 T1 纯模型口径 `pure_eval.py --backends local_2b --obs ocr --repeats 2 --seed-base 1000 --cold-runs 1 --tag pure_blind_final_adapter_r2` 跑一次 14×2。
- 历史 legacy T2-A 数字（仅参考、不与 T1 混合）：base `local_2b` 1/27；SFT v3 adapter 1/28；v2 adapter 2/28——这些来自旧混合 harness，不能与 T1 OCR 归因比较。
- **归因要求（QA 14:46 #2）**：要归因“训练增益”，必须同模型底座 + 同 T1 OCR + 同 seed/variant/repeats + 无 adapter 对照。已另跑匹配对照 `pure_blind_base_adapter_null_r2`（local_2b base, adapter=null, obs=ocr, 14×2, same seeds）。E 的 T1 结果可直接作为独立任务成功率报告，不依赖该对照。

## 6. blind_final T1 纯模型结果（补充，详见 `PURE_EVAL_V7.md`）

- **E (selected; local_2b + E_rank16 MLX adapter, obs=ocr)**: **0/28 = 0.0%**（Wilson [0.0, 0.1206]；0 setup_error；28/28 完成末验且 purity 28/28 clean）。失败：parse_error 18、max_steps_exhausted 9、incomplete_no_progress 1；根因是训练数据为元素 id schema，T1 坐标 schema 下首步输出 18/28 缺 `y`（如 `{"action":"click","x":167}`）。wall p50 29.6s，step p50 1382ms，VLM p50 1070ms，OCR p50 309ms。
- **online_deepseek T1 (obs=screenshot+ocr)**: 28 次尝试 4/28=14.29%（Wilson [0.057,0.315]）；完成末验 4/27=14.81%（1 setup_error：bl_web_arxiv r1 reset 失败 2×11.3s，0 模型调用、无末验）；purity 无违规 28/28、完成末验 27/28；23 max_steps_exhausted 中 23/23 同一动作 ≥3 次、20/23 该动作 ≥ 一半步数。
- **匹配无 adapter 对照（local_2b base, obs=ocr, same 14×2）**: （运行中/结果见 `PURE_EVAL_V7.md`；完成后填）。

## 7. 复现命令与文件

```bash
# CUDA 训练（5060Ti 主机 A/RTX 5070 主机 B 示例）
python -u scripts/cuda_orpo_train.py --model <work>\models\Qwen3.5-2B \
  --pairs <work>\data\preference_pairs_v3.jsonl --out <work>\runs\E_rank16_base_1ep \
  --epochs 1 --max-seq-length 1024 --pad-buckets 512,768,1024 --grad-accum 4 --lr 5e-5 --lambda-orpo 0.1 \
  --rank 16 --alpha 256 --dropout 0.05 --eval-every 142 --save-every 142 --train-probe-size 24 \
  --early-stop-patience 0 --log-every 8 --duty-sleep-ratio 0.45
# 统一 offline 精确评测
python -u scripts/cuda_eval_exact.py --model ... --adapter .../best \
  --valid-data .../valid_v2.jsonl --test-data .../test.jsonl --pairs .../preference_pairs_v3.jsonl --out eval.json
python3 compare_variants.py --base-valid eval_base.json --base-test eval_base.json \
  --var-valid eval_E.json --var-test eval_E.json --base-probe eval_base.json --var-probe eval_E.json --label E
```

- 代码：`pipeline/train/v3/cuda_orpo/{cuda_orpo_train.py,cuda_eval_exact.py,convert_mlx_adapter.py,peft_to_mlx_adapter.py,compare_variants.py,README_CUDA_ORPO.md}`。
- 结果：`pipeline/train/v3/cuda_orpo/eval_results/{eval_base_5060Ti 主机 A,eval_base_RTX 5070 主机 B,eval_sftpeft_5060Ti 主机 A,eval_A_5060Ti 主机 A,eval_D_RTX 5070 主机 B,eval_E_RTX 5070 主机 B}.json` + `compare_{A_vs_sftpeft,D,E}.json` + `{A,D,E}_result.json`；Mac：`pipeline/train/v3/analysis/analysis_orpo_v3_teacher_verified_{valid_legacy,test_legacy}.json`、`out/orpo_v3_teacher_verified_seed42/`、`out/orpo_v3_B_base_1ep/`。
- 未验证/限制：C 未完成；D 训练内 probe 子集不可比；CUDA vs MLX 量化差异；duty 瞬时/平均测量限制；B 结果见更新；blind 仅一次且样本 14×2；不声称 SOTA/原生 Skydive 对齐。