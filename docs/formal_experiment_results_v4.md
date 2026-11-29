# v4 正式实验结果汇总（Qwen3.5-9B `adaptive_v4` LoRA-SFT + Tinker 在线 GRPO/PPO RL & RL v2 消融）

- **运行目录**：`adaptive_v4_20261124`
- **归档产物**：[`results/adaptive_v4_20261124/`](../results/adaptive_v4_20261124/)
- **完成时间**：2026-11-27T11:10:38Z（`sft_trial` / `sft` / `rl` / `rl_v2` / `evaluate` / `figures` 全部完成）
- **基座与平台**：`Qwen/Qwen3.5-9B`，Tinker LoRA（`r=16`, `train_attn=true`, `train_mlp=true`, `train_unembed=false`）
- **方法合同**：`liars_bar_research_v2` / `public_history_count_profile_v4` / `calibrated_posterior_continuation_v4` / `action_and_binary_belief_v2` / `empirical_all_answers_weighted_actions_v3`
- **本轮 v4 全流程账本估算费用**：\$595.47（含 5 步小试 + 3-Epoch SFT 约 \$400、30 步 RL v1 约 **\$26.5**、80 步 RL v2 消融约 **\$127.88**、6 模型全量评测约 \$41；共享账本累计 **\$1,057.42 / \$5,000.00**，`pending_requests = 0`）
- **历史对照**：v3 正式实验归档见 [`formal_experiment_results.md`](formal_experiment_results.md)

---

## 1. 零 API 本地验证（修复前 vs 修复后）

在投入收费训练前，通过 `scripts/validate_v4_adaptation.py` 完成零 API 验证（归档见 [`v4_local_validation.json`](../results/adaptive_v4_20261124/validation/v4_local_validation.json)）：

| 验证项 | 关键指标 | 初始 v4 | **修复后 v4（`ec8428c`）** |
| :--- | :--- | :---: | :---: |
| **[1/4] 跨局信念校准** | `unseen_mirror_tell` LogLoss ↓ / AUC ↑ | 0.6239 / 0.7032 | **0.5761 / 0.7385**（v3: 0.6682 / 0.5720） |
| **[1/4] 跨局信念校准** | `heldout_diverse_12` LogLoss ↓ / AUC ↑ | 0.5827 / 0.7263 | **0.5384 / 0.7231**（v3: 0.5632 / 0.6799） |
| **[2/4] 反事实历史敏感性** | `v4_posterior_teacher` 最优动作翻转率 | 16.7% (2/12) | **75.0% (9/12)**（`v2_teacher`: 16.7%，`dQ=+0.2810`） |
| **[3/4] 180 局历史消融** | `unseen_mirror_tell_pool` (`full - no_hist`) | -1.67% | **+2.77%**（75.6% → 78.3%） |
| **[3/4] 180 局历史消融** | `diverse_13_pool` (`full - no_hist`) | +0.00% | **+5.00%**（71.7% → 76.7%） |
| **[4/4] 直连教师策略 (48 局)** | `v2` → `v4_no_hist` → **`v4_full_hist`** | 77.1% / 72.9% / 72.9% | **60.4% → 70.8% → 83.3% (40/48)**（历史增益 **+12.5%**） |

---

## 2. 训练与 Checkpoint 汇总

### 2.1 数据集与 3-Epoch v4 LoRA-SFT（1,575 步）
数据集由 1,020 局对称多样化自博弈对局 + 400 条反事实历史对比样本构成（严格按 `game_id` 划分，`shortfall = 0`，最大输入长度 4,034 tokens）：
- `train`：8,397 action（含 400 反事实样本）+ 7,995 belief
- `val`：1,002 action + 1,003 belief
- `test`：1,001 action + 1,002 belief

| 阶段 / 节点 | `val_action_set_nll` ↓ | `val_action_acc` ↑ | `val_norm_set_prob` ↑ | `val_regret` ↓ | `val_belief_loss` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SFT Step 0（64 条诊断子集） | 7.9615 | 15.62% | 27.29% | 0.22041 | 0.9192 |
| SFT Step 50（64 条诊断子集） | 0.7399 | 62.50% | 51.73% | 0.02969 | 0.5603 |
| SFT Step 100（64 条诊断子集） | 0.7182 | 73.44% | 51.96% | 0.02769 | 0.6087 |
| SFT Epoch 1（Step 525，全量 val） | 0.5790 | 68.66% | 61.56% | 0.03273 | 0.6050 |
| SFT Epoch 2（Step 1050，全量 val） | 0.5118 | **79.14%** | 66.71% | **0.01114** | 0.5886 |
| **SFT Epoch 3（Step 1575，最佳）** | **0.4973** | 77.15% | **67.84%** | 0.01188 | **0.5855** |

### 2.2 30 步 Tinker 在线 Paired GRPO/PPO RL（`lora_rl` v1，推荐主模型）
从 `sft-epoch-3` 状态热启动，使用 Tinker 原生 `ppo` 损失执行 30 步在线 Paired GRPO（每步 4 组 × 4 局配对 rollout = 16 局，对手为 13 类 v4 原型 + 25% `PosteriorAdaptiveBot`，奖励为 `0.70 × 整局获胜 + 0.30 × 当小局存活 - 1.0 × 非法回退`），每步同步累积 8 条真实引擎标签的离线信念交叉熵锚定梯度（`weight = 0.25`）：
- **在线训练指标**：总耗时 16,480.6s，30 步平均在线胜率 **67.08%**（后 5 步 66.25%），增量费用仅 **约 \$26.5**。

### 2.3 80 步在线 RL v2 消融（`lora_rl_v2`：精细塑形 + On-Policy 信念锚定 + 困难对手池 + 验证选优）
同样从 `sft-epoch-3` 热启动，执行 80 步 × 20 局（1,600 局，`T=1.0, top_p=0.98, lr=3e-5`）在线 PPO，叠加回合折扣 `gamma=0.90`、成功质疑奖励 `+0.15`、持真牌主动诈唬被抓惩罚 `-0.20`、50% 在线引擎真值信念锚定、以及升级后的训练侧对手池（`25% PosteriorAdaptiveBot` + `15%` 训练侧 `MidGameSwitcherBot` + `10%` 冻结 SFT 自博弈 + `50% V4_TRAIN_ARCHETYPES`，零未见池泄露），每 10 步在固定训练侧困难验证集上运行 24 局轮换验证选优：
- **在线训练指标**：总耗时 27,109.2s（4 线程并发），困难验证集胜率由 Step 10 的 **41.7%** 单调提升至 Step 50 / Step 80 的 **75.0%**（最终自动选定 Step 80，`challenge_hit_rate=64.71%`，后半程 `0.0%` fallback），增量训练费用约 **\$127.88**。
- **全部 Checkpoint**：
  - **v4 SFT Sampler**：`tinker://07a161e2-828c-5b76-8e6f-4a658e024f7f:train:0/sampler_weights/sft-best-epoch-3`
  - **v4 SFT State**：`tinker://07a161e2-828c-5b76-8e6f-4a658e024f7f:train:0/weights/sft-epoch-3`
  - **v4 RL (v1) Sampler（综合最强）**：`tinker://46d1ff68-6083-5832-be54-14edf55179f0:train:0/sampler_weights/rl-final`
  - **v4 RL (v1) State**：`tinker://46d1ff68-6083-5832-be54-14edf55179f0:train:0/weights/rl-final`
  - **v4 RL v2 Sampler（消融）**：`tinker://6693ef0a-59a3-556c-87d2-1bce57c06d5d:train:0/sampler_weights/rl_v2-final`
  - **v4 RL v2 State**：`tinker://6693ef0a-59a3-556c-87d2-1bce57c06d5d:train:0/weights/rl_v2-final`

---

## 3. 主对战胜率与行为画像（座位轮换配对，每池 45 Blocks = 180 局）

| 模型 | `seen_pool` 胜率（95% CI） | `unseen_pool` 胜率（95% CI） | `seen` 质疑率 / 命中率 / 诈唬率 / 被抓率 | `unseen` 质疑率 / 命中率 / 诈唬率 / 被抓率 | 回退率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `zero_shot` | 4.44% `[1.67%, 7.22%]` | 13.33% `[8.33%, 18.33%]` | 92.92% / 25.80% / 6.67% / 19.51% | 92.71% / 33.96% / 8.07% / 37.50% | 0.00% |
| `rule_counter` | 13.33% `[8.89%, 18.33%]` | 17.78% `[11.67%, 23.89%]` | 29.18% / 14.29% / 34.28% / 25.65% | 25.65% / 23.09% / 35.47% / 27.16% | 0.00% |
| `small_classifier` | 43.33% `[36.67%, 49.44%]` | 44.44% `[37.78%, 51.11%]` | 10.68% / 29.51% / 18.73% / 53.22% | 11.79% / 40.78% / 21.09% / 37.59% | 0.00% |
| `lora_sft` | 87.22% `[82.78%, 91.67%]` | 74.44% `[68.33%, 80.56%]` | 1.87% / 20.00% / 33.79% / 20.26% | 8.43% / 41.13% / 30.11% / 24.95% | **0.00%** |
| **`lora_rl` (v1)** | **92.22%** `[88.89%, 95.56%]` | **76.67%** `[70.56%, 82.78%]` | 3.55% / **34.48%** / 27.53% / 10.41% | 9.56% / 40.97% / **24.92%** / 21.73% | **0.00%** |
| **`lora_rl_v2`** | 90.00% `[85.56%, 94.44%]` | **76.67%** `[70.00%, 82.78%]` | 4.00% / 20.93% / **27.15%** / **8.66%** | 9.57% / **51.53%** / 26.40% / **16.32%** | 0.02% |

### 配对 Bootstrap 胜率差（10,000 次 Block 重采样）
- **`seen`: `lora_rl - lora_sft` = `+5.00%` `[+1.11%, +9.44%]`**（统计显著，对比 v3 RS 的 `-2.22% [-5.00%, 0.00%]`）
- `seen`: `lora_rl_v2 - lora_sft` = `+2.78%` `[-2.78%, +8.89%]`；`lora_rl_v2 - lora_rl` = `-2.22%` `[-6.67%, +2.22%]`
- `seen`: `lora_rl - zero_shot` = **+87.78%** `[+82.78%, +92.22%]`；`lora_rl_v2 - zero_shot` = **+85.56%** `[+80.00%, +90.56%]`
- `seen`: `lora_sft - zero_shot` = **+82.78%** `[+76.11%, +88.89%]`
- `seen`: `small_classifier - rule_counter` = +30.00% `[+22.78%, +37.22%]`
- **`unseen`: `lora_rl - lora_sft` = `+2.22%` `[-1.11%, +5.56%]`**
- **`unseen`: `lora_rl_v2 - lora_sft` = `+2.22%` `[-3.33%, +7.78%]`**；`lora_rl_v2 - lora_rl` = `+0.00%` `[-5.56%, +5.56%]`
- `unseen`: `lora_rl - zero_shot` = **+63.33%** `[+56.67%, +70.00%]`；`lora_rl_v2 - zero_shot` = **+63.33%** `[+55.56%, +70.56%]`
- `unseen`: `lora_sft - zero_shot` = **+61.11%** `[+53.89%, +68.33%]`
- `unseen`: `small_classifier - rule_counter` = +26.67% `[+19.44%, +33.89%]`

### RL v1 vs RL v2 行为消融机制发现
1. **精度-节奏权衡（Precision vs. Tempo）**：RL v2 的 `caught_bluff_penalty=-0.20` 与 `gamma=0.90` 将 `unseen_pool` 主动质疑命中率大幅提升 **+10.5%（41.0% → 51.5%）**、诈唬被抓率降至 **16.32%**、对 `card_counter` 败局减少 **37.5%（16 → 10）**；但同时使单局平均决策步数增加 **+33%（1,772 → 2,365）**，更慢的保守出牌节奏给快节奏多张倾泻型对手（`single_tell_trapper` / `unseen_mirror_single_bluffer`）留下更多先清牌机会，抵消了质疑精度增益。
2. **纯结果奖励与无推理上限**：两版独立 RL 均在 `unseen_pool` 收敛至 **76.67%**，且评估期持真牌主动质疑均回落至 `0.00%`，表明直接动作输出范式在当前观测下已接近策略上限；进一步突破需转向推理时显式信念-动作耦合。

---

## 4. 冻结信念测试集校准（自然分布）

| 模型 | `seen`（n=1,002）LogLoss ↓ / Brier ↓ / ECE ↓ | `unseen`（n=1,000）LogLoss ↓ / Brier ↓ / ECE ↓ |
| :--- | :---: | :---: |
| `zero_shot` | 0.8560 / 0.3186 / 0.3115 | 0.8520 / 0.3191 / 0.2468 |
| `rule_counter` | 0.8164 / 0.2860 / 0.2538 | 0.9219 / 0.3337 / 0.2567 |
| `small_classifier` | 0.5880 / 0.1996 / 0.0933 | **0.7094** / **0.2560** / **0.1098** |
| `lora_sft` | **0.5790** / **0.1954** / 0.0254 | 0.7313 / 0.2645 / 0.1782 |
| **`lora_rl` (v1)** | **0.5793** / **0.1955** / **0.0242** | **0.7313 / 0.2645 / 0.1764** |
| **`lora_rl_v2`** | 0.5793 / **0.1954** / 0.0392 | 0.7440 / 0.2690 / 0.1924 |

- **离线 vs 在线信念锚定对比**：纯离线锚定（`lora_rl` v1）实现**严格零校准漂移**（`seen LL_diff = +0.0002 [-0.0019, +0.0024]`，`unseen LL_diff = +0.0000 [-0.0024, +0.0023]`）；而混入 50% on-policy 在线样本（`lora_rl_v2`）因在线对局基础诈唬率偏低，导致轻微先验偏移（`seen ECE +0.0138`，`unseen LL_diff = +0.0127 [+0.0090, +0.0165]`）。

---

## 5. 历史消融（`lora_sft` on `seen_pool`，45 Blocks）

| 历史条件 | 胜率（95% CI） | 诈唬率 | 质疑命中率 |
| :--- | :---: | :---: | :---: |
| `full` | 87.22% `[82.78%, 91.67%]` | 33.79% | 20.00% |
| `current_round_only` | 90.56% `[86.11%, 94.44%]` | 31.18% | 18.60% |
| `last_action_only` | 90.56% `[86.67%, 94.44%]` | 31.04% | 25.00% |

说明：在 `seen_pool` 默认阵容（含 `paranoid_sheriff`）上，`lora_sft` 主动质疑率仅 1.87%，单靠稳健出牌即逼近 90% 胜率，较长的全历史上下文（最多 4,034 tokens）未进一步提高 `seen` 胜率；跨局历史在更高质疑频次（8.4%~9.6%）的 `unseen_pool` 及 `lora_rl` 对照评测中值得进一步单独消融验证。

---

## 6. 归档图表与原始汇总文件

- [`experiment_summary.json`](../results/adaptive_v4_20261124/experiment_summary.json)
- [`run_status.json`](../results/adaptive_v4_20261124/run_status.json)
- [`ui_models.yaml`](../results/adaptive_v4_20261124/ui_models.yaml)
- [`v4_local_validation.json`](../results/adaptive_v4_20261124/validation/v4_local_validation.json)
- [`fig1_winrate_comparison.svg`](../results/adaptive_v4_20261124/figures/fig1_winrate_comparison.svg)
- [`fig2_history_ablation.svg`](../results/adaptive_v4_20261124/figures/fig2_history_ablation.svg)
- [`fig3_risk_hand_stratified.svg`](../results/adaptive_v4_20261124/figures/fig3_risk_hand_stratified.svg)
- [`fig4_calibration_and_profile.svg`](../results/adaptive_v4_20261124/figures/fig4_calibration_and_profile.svg)
- [`collaborator_demo_20261129.jsonl.gz`](../results/adaptive_v4_20261124/human_eval/collaborator_demo_20261129.jsonl.gz)（2026-11-29 真人对抗完整回放，15 局无损压缩）
- [`human_eval_summary.json`](../results/adaptive_v4_20261124/human_eval/human_eval_summary.json)（真人对抗结构化汇总统计）

---

## 7. 真人高压对抗实测（2026-11-29，15 局）

通过公网 Gradio 牌桌完成了 **15 局完整实测**（13 局真人 vs 3 个 v4 强模型高压桌 + 2 局纯 AI 观战桌；798 次大模型推理 `0.00%` 回退；总增量费用仅 **\$1.51**，累计账本 \$1,058.93 / \$5,000.00）：

| 玩家 / 模型 | 胜局 / 席次（胜率） | 总诈唬率 | 2~3 张占比 / 2~3 张诈唬率 | 主动质疑率 / 命中率 | 持真牌质疑 | 主要死因 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`human_player`（真人）** | **5 / 13 (38.5%)** | 58.1% | 68.8% / **66.4%** | 9.8% / 7.1% (1/14) | 8 / 127 | 诈唬被抓 5、质疑空 3 |
| **`lora_rl_v2`** | **6 / 18 (33.3%)** | 29.5% | **7.3%** / **0.0%** | **12.5%** / 17.6% (6/34) | 0 / 224 | 质疑空 6、被抓 4、强制 2 |
| **`lora_rl` (v1)** | 2 / 12 (16.7%) | 22.8% | 48.3% / **0.0%** | 30.7% / **36.0%** (18/50) | 0 / 110 | 质疑空 10 / 10 (100%) |
| **`lora_sft`** | 2 / 15 (13.3%) | 37.0% | 44.2% / **0.0%** | 28.9% / 30.2% (19/63) | 0 / 134 | 质疑空 12 / 13 (92%) |

**关键实战洞察**：
1. **RL 出牌伪装极强**：真人主动质疑 `lora_rl` (v1) `0/6`、质疑 `lora_rl_v2` `0/5`（合计 `0/11` 全空，仅对 `lora_sft` 命中 `1/3`）；反过来 `lora_sft`（`10/18 = 55.6%`，淘汰真人 5 次）与 `lora_rl` (v1)（`7/15 = 46.7%`，抓真人 2~3 张命中 `5/8 = 62.5%`）能高频抓包真人。
2. **三大模型共同盲区**：三版模型 185 次 2~3 张出牌的诈唬率均为 **0.0%**，且持真牌主动质疑均为 **0/468 (0.0%)**；真人利用 2~3 张高频诈唬（73 次中仅 15.1% 被质疑）抢先清牌，迫使快节奏的 `lora_rl` (v1) 和 `lora_sft` 在 0 真牌下自爆。
3. **高压混战桌下的风格反转**：离线 Bot 评测中略逊一筹的 `lora_rl_v2`（92.7% 单张慢节奏、低主动质疑 12.5%），在 3 强模型 + 激进真人的混战桌中反而成为最高胜率 AI（**33.3%**），说明单 AI 对规则池与多强模型自博弈环境的最优节奏存在显著差异。
4. **极速模式延迟实证**：跳过每步独立信念打分后，大模型单步中位延迟由 **7.03 s** 降至 **2.33 s**（提速 **3.01×**）。
