# v6 正式实验结果汇总（Qwen3.5-9B `adaptive_v6` 4 牌风陪玩 LoRA-SFT + Tinker 在线 PPO RL）

- **运行目录**：`adaptive_v6_20261203`
- **归档产物**：[`results/adaptive_v6_20261203/`](../results/adaptive_v6_20261203/)（含 35 个核心产物与 [`SHA256SUMS`](../results/adaptive_v6_20261203/SHA256SUMS)）
- **完成时间**：`2026-12-07T13:54:00Z`（`data` / `estimate` / `sft` / `rl` / `evaluate` / `figures` 为 `complete`，`sft_trial` 为 `trial_complete`，[`run_status.json`](../results/adaptive_v6_20261203/run_status.json) 另保留一条历史未闭环残留字段 `estimate_trial: running`；`real_experiments: complete`）
- **基座与平台**：`Qwen/Qwen3.5-9B`，Tinker LoRA（`r=16`, `train_attn=true`, `train_mlp=true`, `train_unembed=false`）
- **方法合同**：`liars_bar_research_v2` / `public_history_phase_profile_v6` / `calibrated_persona_posterior_continuation_v6` / `canonical_belief_coupled_persona_v6` / `canonical_mixed_equilibrium_weighted_v6`（`prompt_sha256: b462dbc01ec66b5d3fb4f77af89c90ac6cf426d369228769f954640b40a94118`）
- **全流程账本估算费用**：\$432.38 / \$5,000.00（基于 token 账本估算，不含服务商实扣账单）：
  - `sft_trial`（5 步闭环验证）：\$4.65
  - `sft`（3 epochs / 1,725 步）：\$315.04（与预估 \$315.04 一致）
  - `rl`（50 步在线 PPO）：\$71.91
  - 5 模型正式评测 + 16 盘 UI 人机/观战体验：\$40.78（另含 1 条中途服务端重启遗留的未释放预留 `0.000481 USD`，未计入已结算费用）
- **历史对照**：v3 归档见 [`formal_experiment_results.md`](formal_experiment_results.md)，v4 归档见 [`formal_experiment_results_v4.md`](formal_experiment_results_v4.md)，v5 归档见 [`results/adaptive_v5_20261130/`](../results/adaptive_v5_20261130/)。

---

## 1. 数据集、5 步小试闭环与 3-Epoch LoRA-SFT

### 1.1 数据集概况
由 1,000 局多牌风自博弈对局 + 1,200 条反事实训练样本（600 对）构成，严格按 `game_id` 划分（`shortfall = 0`，最大序列输入长度 `3,685` tokens，数据集指纹 `a1e271681f7217d0154a978b6d9bf2e790a6081a7e49971062c28a80872e42c0`）：
- `train`：9,200 action（含 1,200 反事实样本）+ 7,999 belief
- `val`：1,000 action + 1,000 belief
- `test`：1,000 action + 1,001 belief

### 1.2 5 步小试闭环验证（`sft_trial`）
- 状态：`trial_complete`，[`trial_verification.json`](../results/adaptive_v6_20261203/models/sft_trial/trial_verification.json) `status: "passed"`，确认训练权重更新与采样推理闭环一致，费用 \$4.65。

### 1.3 3-Epoch LoRA-SFT 训练曲线（1,725 步，耗时 14,234.5 s ≈ 3h 57m）
任务按状态 1:1 平衡（每逻辑批 16 action + 16 belief），选模指标为 `val_action_set_nll`：

| 节点 | `train_action` / `train_belief` | `val_action_set_nll` ↓ | `val_action_acc` ↑ | `val_norm_set_prob` ↑ | `val_regret` ↓ | `val_belief_loss` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Step 0（64 条诊断子集） | — | 5.7502 | 35.94% | 32.53% | 0.04519 | 0.7367 |
| Step 50（64 条诊断子集） | — | 3.2225 | 53.12% | 45.59% | 0.02473 | 0.6619 |
| Step 100（64 条诊断子集） | — | 3.2636 | 65.62% | 50.64% | 0.01987 | 0.6525 |
| Epoch 1（Step 575，全量 val n=1,000） | 0.1141 / 0.6358 | 1.8026 | 79.70% | 70.72% | 0.00779 | 0.6141 |
| Epoch 2（Step 1,150，全量 val n=1,000） | 0.0789 / 0.6052 | 1.4253 | **82.10%** | 68.32% | **0.00639** | 0.5969 |
| **Epoch 3（Step 1,725，已选）** | 0.0692 / 0.5915 | **1.3521** | 80.80% | **71.72%** | 0.00649 | **0.5932** |

- **副指标说明**：Epoch 3 在 `val_action_set_nll`（主选模指标）、候选归一概率和 `val_belief_loss` 上均最优，但合法候选 argmax 准确率略低于 Epoch 2（80.8% vs 82.1%）。

---

## 2. 50 步在线 Paired PPO 强化学习（`lora_rl`）与选模诊断

从 `sft-epoch-3` 热启动，执行 50 步 Tinker 原生 PPO（`clip_low=0.8`, `clip_high=1.28`, `lr=2e-5`, `T=0.80`, `top_p=0.95`；每步 4 组 × 4 座共享 `env_seed` 配对 rollout = 16 局；启用枪膛感知 AIVAT 降方差、MRTPO 掩码、Brier 信念路由，以及 `belief_aux_weight=0.25` 与 `action_aux_weight=0.15` 辅助锚定；总耗时 31,698.3 s ≈ 8h 48m，增量费用 \$71.91）。
- **训练期 rollout 概况**：50 步平均胜率 `34.63%`（平均 AIVAT `33.09%`，末 5 步胜率 `32.50%`），全程 `fallback_rate = 0.0%`，仅跳过 2 个 group。
- **周期验证结果**（每 10 步评估 8 个 4 座配对区块 = 32 局，4 牌风各 8 局）：

| RL Step | 门禁通过 | 综合分 | Val Win | Val AIVAT | 1v1 Win | Chal Hit | Truth Chal Hit | Multi Play | Hand Clears | Inline Brier / AUC | vs Clearer AUC | Persona Spread | `rem0` FCR | `rem2_c1` FCR（门禁 ≤35%） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Step 10 | 8/9 | 0.5566 | 40.6% | 38.6% | 61.9% (21g) | 68.1% | 73.6% (64/87) | 38.7% | 18 | 0.2290 / 0.6749 | 0.7908 | 0.8434 | 0.0% (n=17) | 46.2% (n=13) |
| Step 20 | 8/9 | 0.6359 | **53.1%** | 48.8% | **73.9%** (23g) | 73.8% | **80.2%** (65/81) | 36.8% | 11 | **0.2184 / 0.7104** | 0.8031 | 0.7224 | 0.0% (n=18) | 44.4% (n=9) |
| **Step 30（已选）** | **9/9** | 0.6203 | 50.0% | 47.4% | 72.7% (22g) | **74.8%** | 77.8% (63/81) | **39.2%** | 13 | 0.2317 / 0.6712 | **0.8167** | 0.7199 | 0.0% (n=18) | **30.0%** (n=10) |
| Step 40 | 8/9 | **0.6410** | **53.1%** | **50.5%** | **73.9%** (23g) | 73.2% | 79.5% (66/83) | 37.6% | 11 | 0.2260 / 0.6843 | 0.8078 | 0.7242 | 0.0% (n=18) | 46.2% (n=13) |
| Step 50 | 8/9 | 0.6386 | **53.1%** | 50.0% | **73.9%** (23g) | 72.2% | 77.4% (65/84) | 37.2% | 8 | 0.2264 / 0.6839 | 0.8094 | 0.7167 | 0.0% (n=16) | 61.5% (n=13) |

- **选模统计提示**：`_v6_val_selection_key` 要求全部 9 项门禁优先通过，Step 30 是唯一通过 `rem2_c1_truth_false_challenge_rate <= 0.35` 的检查点；但该子桶样本量极小（`n=9~13`），1~2 次波动即可翻转门禁，而 Step 40 的 AIVAT 胜率（`50.5%`）与综合分最高、Step 20 的 inline 校准（`Brier 0.2184` / `AUC 0.7104`）最优，Step 50 则出现 `rem2_c1` 误质疑升至 `61.5%` 与清牌数下降的漂移趋势。
- **全部已归档 Tinker Checkpoint**：
  - **v6 SFT Sampler（Epoch 3）**：`tinker://2e6199c3-b396-5959-836f-a561e3ae1f9e:train:0/sampler_weights/sft-best-epoch-3`
  - **v6 SFT State（Epoch 3）**：`tinker://2e6199c3-b396-5959-836f-a561e3ae1f9e:train:0/weights/sft-epoch-3`
  - **v6 RL Sampler（最佳，Step 30）**：`tinker://22891c2a-84ca-5a49-b282-55d3d23931a5:train:0/sampler_weights/rl-step-0030`
  - **v6 RL State（最佳，Step 30）**：`tinker://22891c2a-84ca-5a49-b282-55d3d23931a5:train:0/weights/rl-step-0030`
  - **v6 RL Final Sampler（Step 50）**：`tinker://22891c2a-84ca-5a49-b282-55d3d23931a5:train:0/sampler_weights/rl-final`
  - **v6 RL Final State（Step 50）**：`tinker://22891c2a-84ca-5a49-b282-55d3d23931a5:train:0/weights/rl-final`

---

## 3. 拟合参数模型权重全检

### 3.1 老师端信念校准器（[`v6_calibrated_posterior.json`](../results/adaptive_v6_20261203/models/v6_calibrated_posterior.json)）
- 26 维特征中，18 个共线/相位盲残差维度按设计严格保持 `0.000000`；8 个允许更新的正交维度（`V6_ACTIVE_BELIEF_WEIGHT_INDICES = (0, 8, 13, 18, 19, 23, 24, 25)`）学得结果为：
  - `w[0]`（`bias`）：`+0.062162`
  - `w[18]`（`is_penultimate_rem1`）：`+0.155793`
  - `w[24]`（`logit_bayes_posterior`）：**`+0.900000`（精确触及下界硬约束 `0.90`）**（`max(0.90, min(1.35, ...))`，表明无约束优化倾向对略微过自信的原始贝叶斯后验做温度软化）
  - `w[25]`（`posterior_confidence`）：`-0.040732`
  - `w[8]`（`claimer_empty_rem0 <= 0`）、`w[13]`（`recent_bluff_rate >= 0`）、`w[19]`（`phase_matched_bluff_rate >= 0`）、`w[23]`（`early_unchallenged_multi_signal >= 0`）：**4 项均被单调性符号投影（`monotonic_reveals=True`）截断为精确 `0.000000`**（并非平滑 L2 正则缩零，而是由于与 `logit_bayes_posterior` 存在信息重叠，无约束梯度指向相反符号而被投影到零边界）。整体看，8 个活跃权重中有 **5 个位于硬约束边界**，校准器主要表现为对贝叶斯后验的温度下界截断 + 倒数第 2 步小幅正向偏置。

### 3.2 小分类器基线权重（[`small_classifier_weights.json`](../results/adaptive_v6_20261203/models/small_classifier_weights.json)）
- 12 维特征在 `belief_train`（7,999 条）上 SGD 拟合（`final_bce_loss = 0.6209`，`challenge_prob_cutoff = 0.57`），完整 12 维权重如下：
  - 静态局内特征主导：`capacity_shortage_prior = +2.22723`、`claimer_empty_hand = -2.46039`、`step_count = +1.24243`、`claimed_count_norm = +0.75057`、`hand_len = -0.35049`、`own_truth_ratio = +0.13328`、`own_lethal_risk = +0.10738`、`round_id = -0.08927`；
  - 截距项存在完全共线性：`bias = -0.72943` 与 `has_claim = -0.72559`（因 `belief_train` 全部样本均满足 `has_claim == 1.0`，实际等效总截距约 `-1.455`）；
  - 跨局对手历史权重极弱：`claimer_hist_bluff_rate = +0.27152`、`claimer_reveal_sample_strength = -0.01746`。这使得该模型在 `unseen` 上虽然仍靠铁龟单出保住第 2 名胜率（`43.89%`，略高于 `lora_sft` 的 `42.78%`），但其冻结信念 ROC-AUC 从 `0.7215` 大幅跌至 `0.6153`。

---

## 4. 5 模型正式配对评测（每池 45 个 4 座配对区块 = 180 局）

LLM 评测按 4 牌风拉丁方排程（每牌风严格 45 局）；以下完整呈现主胜率与全部关键副指标：

| 对手池 | 模型 | 胜率（95% Bootstrap CI） | 质疑命中率（命中/主动） | 诈唬率 / 多出率 | 清牌数 | 回退率 | 对局信念 Brier / ECE | Inline Brier / AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `seen` | `zero_shot` | 18.33% `[12.78%, 23.89%]` | 66.27% (112/169) | 59.5% / 86.4% | 271 | 0.31% | 0.2561 / 0.1225 | 0.2890 / 0.6127 |
| `seen` | `rule_counter` | 38.33% `[33.33%, 43.33%]` | 57.91% (498/860) | 36.8% / 0.0% | 2 | 0.00% | 0.2623 / 0.2067 | — |
| `seen` | `lora_sft` | 52.22% `[45.56%, 58.89%]` | 72.15% (417/578) | 40.8% / 40.8% | 72 | 0.62% | 0.1708 / 0.0573 | 0.2033 / 0.7432 |
| `seen` | `lora_rl` | 61.67% `[54.44%, 68.89%]` | 76.52% (453/592) | 39.1% / 39.2% | 58 | 0.53% | **0.1681** / **0.0451** | **0.1972** / **0.7566** |
| `seen` | `small_classifier` | **62.78%** `[55.56%, 69.44%]` | **80.26%** (557/694) | 24.2% / 0.0% | 3 | 0.00% | 0.1953 / 0.0528 | — |
| `unseen` | `zero_shot` | 15.00% `[10.56%, 20.00%]` | 64.42% (134/208) | 60.5% / 88.5% | 261 | 0.22% | 0.3008 / 0.2027 | 0.3781 / 0.5941 |
| `unseen` | `rule_counter` | 22.22% `[17.78%, 26.11%]` | 60.57% (659/1088) | 35.9% / 0.0% | 4 | 0.00% | 0.2960 / 0.2183 | — |
| `unseen` | `lora_sft` | 42.78% `[36.11%, 49.44%]` | 75.00% (510/680) | 41.1% / 38.8% | 66 | 1.26% | 0.2069 / **0.0543** | 0.2270 / 0.6795 |
| `unseen` | `small_classifier` | 43.89% `[37.22%, 50.56%]` | 77.05% (658/854) | 25.3% / 0.0% | 0 | 0.00% | 0.2411 / 0.1297 | — |
| `unseen` | **`lora_rl`** | **51.67%** `[45.56%, 57.22%]` | **77.32%** (559/723) | 38.7% / 37.9% | 51 | 1.06% | **0.2001** / 0.0566 | **0.2160** / **0.7091** |

### 4.1 配对 Bootstrap 胜率差（45 区块，10,000 次重采样）
- **`seen` 池**：
  - `lora_sft - zero_shot`：**`+33.89 pp`** `[+26.11, +41.67]`（显著）
  - `lora_rl - lora_sft`：**`+9.44 pp`** `[+3.33, +16.11]`（**显著**）
  - `lora_rl - zero_shot`：**`+43.33 pp`** `[+35.56, +51.67]`（显著）
  - `lora_rl - small_classifier`：`-1.11 pp` `[-8.89, +6.67]`（统计持平；事后由归档 `block_records` 按 `seed=42, num_resamples=10000` 复算，见 [`frozen_belief_extended.json`](../results/adaptive_v6_20261203/validation/frozen_belief_extended.json)）
  - `small_classifier - rule_counter`：`+24.44 pp` `[+16.67, +32.22]`（显著）
- **`unseen` 池**：
  - `lora_sft - zero_shot`：**`+27.78 pp`** `[+20.56, +35.00]`（显著）
  - `lora_rl - lora_sft`：**`+8.89 pp`** `[+2.78, +15.56]`（**显著**）
  - `lora_rl - zero_shot`：**`+36.67 pp`** `[+30.56, +42.78]`（显著）
  - `lora_rl - small_classifier`：`+7.78 pp` `[-1.67, +16.67]`（点估计领先近 8 pp，但 95% CI 略跨 0；事后由归档 `block_records` 复算，见 [`frozen_belief_extended.json`](../results/adaptive_v6_20261203/validation/frozen_belief_extended.json)）
  - `small_classifier - rule_counter`：`+21.67 pp` `[+12.78, +30.56]`（显著）

### 4.2 4 牌风分项表现与可控性（每牌风 `n=45` 局）
| 对手池 / 模型 | `balanced_companion` | `tempo_clearer` | `adaptive_hunter` | `mixed_bluffer` | `multi_play` 牌风跨度 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `seen / zero_shot` | 20.0% (multi 86.3%) | 20.0% (multi 95.1%) | 28.9% (multi 83.8%) | 4.4% (multi 84.9%) | 0.1136 |
| `seen / lora_sft` | 60.0% (multi 61.6%) | 53.3% (multi 88.9%) | 44.4% (multi 7.6%) | 51.1% (multi 16.6%) | 0.8125 |
| **`seen / lora_rl`** | **68.9%** (multi 65.7%) | **68.9%** (multi 81.6%) | **55.6%** (multi 5.5%) | **53.3%** (multi 14.0%) | **0.7611** |
| `unseen / zero_shot` | 11.1% (multi 87.7%) | 8.9% (multi 96.4%) | 35.6% (multi 87.9%) | 4.4% (multi 89.0%) | 0.0871 |
| `unseen / lora_sft` | 55.6% (multi 67.8%) | 37.8% (multi 89.0%) | 46.7% (multi 6.5%) | 31.1% (multi 18.3%) | 0.8245 |
| **`unseen / lora_rl`** | **57.8%** (multi 71.1%) | **51.1%** (multi 85.0%) | **51.1%** (multi 3.6%) | **46.7%** (multi 16.6%) | **0.8142** |

- 所有 4 种牌风在 `seen` 与 `unseen` 上均较 `lora_sft` 全面提胜；单看 `balanced_companion`（`seen 68.9%`、`unseen 57.8%`）与 `tempo_clearer`（`seen 68.9%`），均高于 `small_classifier`（`seen 62.8%`、`unseen 43.9%`）。

### 4.3 分阶段残局误质疑诊断（FCR：面对真实牌却质疑的比例）
| 对手池 / 模型 | `rem0_all` FCR | `rem0_c3` FCR | `rem2_c1` FCR | `rem2_c3` FCR |
| :--- | :---: | :---: | :---: | :---: |
| `seen / small_classifier` | 0.0% (n=60) | 0.0% (n=59) | 6.25% (n=80) | **92.1%** (n=76) |
| `seen / lora_sft` | 0.0% (n=28) | 0.0% (n=22) | 23.3% (n=43) | 55.8% (n=77) |
| `seen / lora_rl` | 7.7% (n=39) | 9.7% (n=31) | 33.3% (n=45) | **40.9%** (n=66) |
| `unseen / small_classifier` | 2.0% (n=102) | 2.3% (n=86) | 1.6% (n=61) | **97.0%** (n=66) |
| `unseen / lora_sft` | 6.7% (n=60) | 14.8% (n=27) | 21.9% (n=32) | 39.4% (n=66) |
| `unseen / lora_rl` | 15.7% (n=70) | **29.7%** (n=37) | **42.1%** (n=38) | 46.8% (n=62) |

- **客观对比**：`small_classifier` 在 `rem2_c3` 上几乎无脑机械质疑（`seen 92.1%` / `unseen 97.0%` 误质疑），极易被针对；但 `lora_rl` 在 `unseen` 的 `rem0_c3`（`29.7%`）与 `rem2_c1`（`42.1%`）误质疑率显著高于 SFT，是下一轮重点改进项。

---

## 5. 冻结信念测试集校准（`seen` n=1,001, 正例率 48.4%；`unseen` n=1,000, 正例率 53.8%）

| 对手池 | 模型 | Brier ↓ | LogLoss ↓ | ECE ↓ | ROC-AUC ↑ | 均值预测 vs 真实率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `seen` | `zero_shot` | 0.2940 | 0.8273 | 0.1880 | 0.5459 | 0.369 vs 0.484 |
| `seen` | `rule_counter` | 0.2815 | 0.9162 | 0.1956 | 0.6540 | 0.679 vs 0.484 |
| `seen` | `small_classifier` | 0.2144 | 0.6180 | 0.0515 | 0.7215 | 0.432 vs 0.484 |
| `seen` | `lora_sft` | 0.1943 | 0.5721 | 0.0191 | 0.7683 | 0.477 vs 0.484 |
| `seen` | **`lora_rl`** | **0.1938** | **0.5713** | **0.0172** | **0.7705** | 0.478 vs 0.484 |
| `unseen` | `rule_counter` | 0.3169 | 0.9378 | 0.2561 | 0.5761 | 0.698 vs 0.538 |
| `unseen` | `zero_shot` | 0.3020 | 0.8717 | 0.2114 | 0.5916 | 0.390 vs 0.538 |
| `unseen` | `small_classifier` | 0.2485 | 0.6934 | 0.0910 | 0.6153 | 0.456 vs 0.538 |
| `unseen` | **`lora_sft`** | **0.2088** | **0.6036** | 0.0481 | **0.7396** | 0.505 vs 0.538 |
| `unseen` | **`lora_rl`** | 0.2107 | 0.6087 | **0.0455** | 0.7343 | 0.504 vs 0.538 |

- **成对校准检验（按局聚类 Bootstrap，`seed=42, num_resamples=10000`，负值更优；其中 ROC-AUC 与 `lora_rl vs small_classifier` 事后复算指标及逐条预测已归档至 [`frozen_belief_extended.json`](../results/adaptive_v6_20261203/validation/frozen_belief_extended.json) 与 [`frozen_belief_predictions.json.gz`](../results/adaptive_v6_20261203/evaluation/frozen_belief_predictions.json.gz)）**：
  - `lora_rl` vs `zero_shot`：`seen` Brier **`-0.1002 [-0.1186, -0.0819]`**、LogLoss **`-0.2560 [-0.3041, -0.2092]`**、ECE **`-0.1707 [-0.1959, -0.1267]`**；`unseen` Brier **`-0.0913 [-0.1097, -0.0723]`**、LogLoss **`-0.2630 [-0.3108, -0.2137]`**、ECE **`-0.1659 [-0.1878, -0.1278]`**；
  - `lora_rl` vs `small_classifier`：
    - `seen`：Brier **`-0.0206 [-0.0279, -0.0133]`**（显著）、LogLoss **`-0.0467 [-0.0646, -0.0291]`**（显著）、ECE `-0.0343 [-0.0476, +0.0070]`（95% CI 跨 0，未达 5% 严格显著）；
    - `unseen`：Brier **`-0.0378 [-0.0472, -0.0284]`**、LogLoss **`-0.0847 [-0.1065, -0.0626]`**、ECE **`-0.0455 [-0.0676, -0.0132]`**（三项均显著领先）；
  - **短板与分桶偏差**：在静态 `unseen` 冻结集上 `lora_rl` 较 `lora_sft` 微退（Brier `+0.0019 [+0.0009, +0.0029]`，LogLoss `+0.0052 [+0.0028, +0.0076]`，ECE `-0.0026 [-0.0117, +0.0076]`），尽管其对局内 inline 信念更优（`0.2160` vs `0.2270`，AUC `0.7091` vs `0.6795`）；此外，在 `unseen` `[0.2, 0.4)` 区间中 SFT（预测 `0.262` vs 实测 `0.384`, `n=305`）与 RL（预测 `0.257` vs 实测 `0.374`, `n=310`）均偏低估约 `0.12`。

---

## 6. 历史消融（`seen / lora_sft`，45 Blocks = 180 局）

| 历史条件 | 胜率（95% CI） | vs `full` 配对差（事后复算 95% CI） | 质疑命中率（主动质疑数） | 诈唬率 |
| :--- | :---: | :---: | :---: | :---: |
| `full` | 52.22% `[45.56%, 58.89%]` | 基线 | 72.15% (578) | 40.84% |
| `current_round_only` | **57.22%** `[51.11%, 63.33%]` | `+5.00 pp` `[-1.67, +11.67]` | **80.12%** (498) | 41.28% |
| `last_action_only` | 53.89% `[47.22%, 60.56%]` | `+1.67 pp` `[-6.67, +10.00]` | 79.18% (461) | 41.34% |

- **客观解读**：配对差由归档 `block_records` 事后复算（`num_resamples=10000, seed=42`，见 [`frozen_belief_extended.json`](../results/adaptive_v6_20261203/validation/frozen_belief_extended.json)）。SFT 在 `seen` 上截断跨回合历史后，胜率差未达 5% 统计显著，但主动质疑次数减少且命中率反升 `7~8 pp`，说明单纯模仿学习在长历史上仍存在噪声触发过度质疑的问题；`lora_rl` 在完整历史下已将胜率拉升至 `61.67%`（显著超越 SFT `full` `+9.44 pp`），但针对 `lora_rl` 本身的历史消融（尤其在含局中变脸对手的 `unseen` 池）仍待后续补充验证。

---

## 7. 公网 UI 实测与全新人机对局记录（2026-12-06 至 2026-12-07，共 16 盘）

全部 16 盘对局已无损压缩归档至 [`adaptive_v6_demo_20261206_20261207.jsonl.gz`](../results/adaptive_v6_20261203/human_eval/adaptive_v6_demo_20261206_20261207.jsonl.gz)，并经 `verify_replay_determinism(raise_on_error=True)` 16/16 独立复算通过（见 [`replay_verification.json`](../results/adaptive_v6_20261203/validation/replay_verification.json) 与 [`human_eval_summary.json`](../results/adaptive_v6_20261203/human_eval/human_eval_summary.json)）：

1. **全新真人对抗（12 盘，均为 1 真人 vs 3 个 `lora_rl` AI 座位；真人座次 S0:7 / S1:4 / S2:1）**：
   - **按座位归一化的胜负口径**：真人单座 **`4 / 12 = 33.33%`**（对比 4 人局单座随机基准 `25%`）；3 个 `lora_rl` AI 座位合计 **`8 / 12 = 66.67%`**（对比 3 座合计随机基准 `75%`），折合**单个 AI 座位均胜率 `8 / 36 = 22.22%`**（在 `n=12` 极小样本二项波动范围内略低于 25% 单座基准及真人表现，且阵容高度集中于 `balanced_companion` 与单一测试群体，不宜强外推）。
   - **对局内 `lora_rl` inline 信念全检（总计 `n=456`：Brier `0.2434`，LogLoss `0.6818`，ROC-AUC `0.6224`；拆分 `vs_human` 与 `vs_ai`）**：
     - **`vs_ai`（n=303）**：实测诈唬率 `26.40%`，预测均值 `47.95%`（存在 **`+21.55 pp` 明显向上偏移**），Brier `0.2193`，LogLoss `0.6268`，**ROC-AUC `0.6968`**；
     - **`vs_human`（n=153）**：实测诈唬率高达 **`76.47%`**，预测均值 `53.95%`，Brier `0.2912`，LogLoss `0.7908`，**ROC-AUC `0.3850`**（显著低于 0.50）。
     - **分桶根因诊断（`vs_human`）**：
       | 声称分桶 | 样本数 n | 真人实测诈唬率 | `lora_rl` 预测均值 |
       | :--- | :---: | :---: | :---: |
       | `c=1, rem>=1` | 37 | **89.19%** | 35.14% |
       | `c=2, rem>=1` | 91 | **82.42%** | 57.75% |
       | `c=3, rem>=1` | 19 | 47.37% | **75.00%** |
       | `c=2, rem=0`（清牌） | 1 | 0.00% | 30.00% |
       | `c=3, rem=0`（清牌） | 5 | 0.00% | 49.00% |
       该真人测试者采用了“前期 1~2 张极高频纯诈唬（82%~89%）、3 张/清牌高真率（0%~47%）”的**反向张数策略**，与模型从合成池学到的“张数越多越可能诈唬”单调先验直接反向，暴露出模型对极端反向人类习惯的局内快速翻转能力仍不足。
2. **纯 AI 观战混战（4 盘，独立统计，不混入真人局）**：
   - `#09`、`#10`（各 2 个 `small_classifier` 席位 [占桌 50%] vs 2× `rl_blind_box`）、`#11`（`rl` + `sft` + `small_classifier` + `rl_blind_box`）、`#13`（3× `balanced_companion` + 1× `small_classifier`，不含 `rl_blind_box`）共 4 盘，`small_classifier` 4/4 获胜（`n=4` 极小样本；回放显示其 0% 多出铁龟策略在 4 人局中吃到了其他模型前期多张纯诈唬与多 LLM 互啄的渔翁红利）。

---

## 8. 附带工程修复与已核验复现命令

- **UI 启动并发死锁修复**：修复了 Python 3.13 下 [`src/liars_agent/ui/app.py`](../src/liars_agent/ui/app.py) 中 `prewarm=True` 后台线程与 `gr.Blocks()` 并发导入 `pydantic.v1` 触发 `_ModuleLock` 死锁的问题，并在 [`tests/test_ui_sessions.py`](../tests/test_ui_sessions.py) 补齐离线冷启动与失败重试幂等性回归测试（13/13 通过，独立只读复核 `PASS`）。
- **已核验 CLI 命令**（已逐项对照 `--help` 与源码 `add_argument`）：
  ```bash
  # 1. 运行完整正式评估（自动复用缓存区块）
  .venv/bin/python scripts/run_full_pipeline.py \
    --config configs/sft_qwen35_9b_lora_v6_companion.yaml \
    --output-dir outputs/runs/adaptive_v6_20261203 \
    --stage evaluate

  # 2. 生成全套 4 张 SVG 图表（零 API 费用）
  .venv/bin/python scripts/run_full_pipeline.py \
    --config configs/sft_qwen35_9b_lora_v6_companion.yaml \
    --output-dir outputs/runs/adaptive_v6_20261203 \
    --stage figures

  # 3. 启动归档模型的人机对战 UI（使用仓库相对路径配置）
  .venv/bin/python -m liars_agent.ui.app \
    --host 0.0.0.0 --port 7860 \
    --model-config results/adaptive_v6_20261203/ui_models.yaml \
    --auth "user:pass"

  # 4. 校验归档产物完整性
  (cd results/adaptive_v6_20261203 && sha256sum -c SHA256SUMS)
  ```

---

## 9. 归档产物索引
- 汇总与状态：[`experiment_summary.json`](../results/adaptive_v6_20261203/experiment_summary.json)、[`training_summary.json`](../results/adaptive_v6_20261203/training_summary.json)、[`run_status.json`](../results/adaptive_v6_20261203/run_status.json)、[`ui_models.yaml`](../results/adaptive_v6_20261203/ui_models.yaml)、[`SHA256SUMS`](../results/adaptive_v6_20261203/SHA256SUMS)
- 图表：[`fig1_winrate_comparison.svg`](../results/adaptive_v6_20261203/figures/fig1_winrate_comparison.svg)、[`fig2_history_ablation.svg`](../results/adaptive_v6_20261203/figures/fig2_history_ablation.svg)、[`fig3_risk_hand_stratified.svg`](../results/adaptive_v6_20261203/figures/fig3_risk_hand_stratified.svg)、[`fig4_calibration_and_profile.svg`](../results/adaptive_v6_20261203/figures/fig4_calibration_and_profile.svg)
- 真人实测与校验：[`adaptive_v6_demo_20261206_20261207.jsonl.gz`](../results/adaptive_v6_20261203/human_eval/adaptive_v6_demo_20261206_20261207.jsonl.gz)、[`human_eval_summary.json`](../results/adaptive_v6_20261203/human_eval/human_eval_summary.json)、[`replay_verification.json`](../results/adaptive_v6_20261203/validation/replay_verification.json)、[`frozen_belief_extended.json`](../results/adaptive_v6_20261203/validation/frozen_belief_extended.json)、[`frozen_belief_predictions.json.gz`](../results/adaptive_v6_20261203/evaluation/frozen_belief_predictions.json.gz)
