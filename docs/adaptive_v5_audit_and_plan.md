# `adaptive_v5` 问题复盘、全项目审阅与优化方案

> **分支**：`feat/adaptive-v5`  
> **日期**：2026-11-30  
> **状态**：`adaptive_v5` 最终完整解决方案（v3.1）已完成代码落地与零 API 全套验证（待付费数据生成 / Tinker 训练确认）。  
> **目的**：归档 15 局真人对战（v4）暴露的核心行为缺陷、`adaptive_v5` 完整架构与 10 项全项目审阅 + 论文调研修复明细、UI 旧版规则基线标注，以及零 API 本地验证结果。

---

## 一、15 局人机对战（v4）核心问题复盘

基于只读存档 `results/adaptive_v4_20261124/human_eval/collaborator_demo_20261129.jsonl.gz`（13 局真人对战 + 2 局 AI 观战）的逐局与逐决策统计：

- **总体战绩**：真人 `5/13 (38.5%)`，进入 1v1 残局胜率高达 `5/6 (83.3%)`；`lora_rl_v2` `6/18 (33.3%)`（对 AI 1v1 `5/7`，对真人 1v1 仅 `1/5`）；`lora_rl` `2/12 (16.7%)`；`lora_sft` `2/15 (13.3%)`；`honest_conservative` `0/7 (0%)`。
- **暴露出的 4 类严重策略缺陷**：
  1. **【头号缺陷】质疑行为几乎完全由“我自己有没有真牌”驱动，而非“上家是不是在骗”**：
     - 手持有真牌（`truth >= 1`）时：全部 LLM **468 次质疑机会中 0 次主动质疑（0.0%）**，即便面对人类连续多张甩废牌与清牌威胁也放行。
     - 手持无真牌（`truth == 0`）时：**74.8%** 的主动质疑发生在模型自己判断 `P(bluff) < 0.35` 的低疑场景下盲目送死（`lora_sft` 12/13 次、`lora_rl` 10/10 次淘汰均死于主动质疑失误）。
  2. **【节奏短板】零清牌、零多张诈唬**：
     - 15 局中全部 AI **645 次出牌 0 次清牌**（手剩 `<=3` 张全真牌也不一次性清光逼迫下家强制质疑），**185 次多张出牌 0 次诈唬**。
     - 人类则通过“首回合大胆甩 2~3 张纯废牌（手牌 `>=4` 时占比 59%）+ 次回合清光 `<=3` 张全真牌”共完成 34 次清牌并触发全部 6 次强制质疑陷阱。
  3. **【信念反转】面对强模型 / AI 互打时识破能力退化**：
     - AI 互打场景下信念头 AUC 反转至 `0.347`（因训练池对“多张全真、单张诈唬”的强模型风格覆盖不足）。
  4. **【基线退化】经典规则 Bot 盲撞多张真牌**：
     - `honest_conservative` 在观战局屡次垫底暴毙，根源在启发式打分对 2~3 张牌硬编码虚高（见第三节 P0-1）。

---

## 二、当前分支已落地的 `adaptive_v5` 基础框架

本分支已提交以下基础实现（严格隔离并向后兼容 `v2` 与 `adaptive_v4`）：

1. **信念-动作显式耦合协议（`contracts.py`, `prompt_builder.py`, `llm_agent.py`, `action_validation.py`, `action_supervision.py`, `tinker_train.py`, `trial_sampling.py`, `endgame_model.py`）**：
   - 新增 `adaptive_v5` 合约与 `belief_coupled_action_and_binary_belief_v5` 协议。
   - 严格要求单行 JSON 按顺序输出：`{"p_bluff": 0.75, "chosen_action_id": "A0"}`（首手无待回应声称时 `"p_bluff": null`），强制先显式评估诈唬概率再选择动作。
   - `LLMAgent._decode` 在关闭额外二分类头（极速模式）时自动提取内联 `p_bluff`（`belief_source="model_inline"`）。
2. **扩充 v5 对手池（`adaptive_opponents.py`, `configs/opponent_pools_v5_adaptive.yaml`）**：
   - 为 `ArchetypeSpec` 新增可选手牌管理开关 `prefer_pure_junk_bluff`、`prioritize_truth_hand_clear`（默认 `False` 保持 v4 不变）。
   - 新增 3 类训练原型（`junk_dumper_clearer`、`tempo_truth_clearer`、`neural_single_bluffer`，共 16 类）+ 1 类未见高压探针（`unseen_adaptive_clearer`）。
3. **v5 后验教师、单调性校准与分层反事实数据（`adaptive_teacher.py`, `benchmark/models.py`）**：
   - `CalibratedPosteriorBelief.fit(..., monotonic_reveals=True)` 约束同桶/近期亮牌权重非负且锚定 Bayes logit 下限 `0.85`。
   - `PosteriorAdaptiveBotV5` 与 `evaluate_v5_posterior_teacher_values`：引入准蒙特卡洛分层诈唬排期与凸组合回报（有真牌时 `0.70 胜率 + 0.15 当局存活 + 0.15 质疑命中`，无真牌时归一化为 `0.824 胜率 + 0.176 存活` 不补贴恐慌乱质疑）。
   - 4 区间分层采样 `extract_v5_action_samples` + 3 区间反事实对照样本 `build_v5_counterfactual_train_samples`（打破“看真牌走捷径”与“无真牌盲目恐慌”）。
4. **v5 RL 基础设施与配置（`tinker_rl.py`, `experiment.py`, `configs/sft_qwen35_9b_lora_v5_adaptive.yaml`）**：
   - 扩展 `RLStepRecord` 遥测、新增 `truth_challenge_hit_bonus` / `low_belief_panic_miss_penalty` / `forced_trap_bonus`、`min_val_truth_challenges` 门槛、滑动自博弈快照池 + 25% 人类风格对手混排。
5. **单元测试与零 API 校验脚本（`tests/test_v5_adaptation.py`, `scripts/validate_v5_adaptation.py`）**。

---

## 三、全项目审阅 & 前沿论文调研已落地的完整修复清单（v3.1）

全项目代码审阅与 2024–2026 年前沿 RL / 多人不完全信息博弈论文调研（MIT *RLCR* `arXiv:2507.16806`、NVIDIA *GDPO* `arXiv:2601.05242`、*MRTPO* `arXiv:2610.21439`、*How Proper Scoring Rules Shape LLM Forecasting* `arXiv:2608.28482`、*CalibSFT*、*POMDP Gradient Interference* `arXiv:2404.14416`、NeurIPS *Turn-Level RL* `arXiv:2505.11821`、*SPIRAL* `arXiv:2506.24119`、*StratFormer*、*TAO / OMIS*、*Safe Opponent Exploitation* `arXiv:2307.12338`）确立的全部 **5 大模块（10 项修复 + 非最优/局中变脸自适应增强 + UI 旧基线标注）** 均已在 `feat/adaptive-v5` 分支落地：

### 1. 模块 A：上下文看人习惯焦点（`adaptive_opponents.py`, `prompt_builder.py`, `adaptive_teacher.py`）
- 扩展 `extract_count_conditioned_profile(obs, recent_window=3)`（保留全部旧字段不变），新增按每小局最后一次 `PLAY`（最大 `step_id`）匹配的纯公开统计 `clear_reveals` / `clear_bluffs`。
- 新增 `adaptive_v5` 专属函数 `render_v5_habit_focus(obs)`，仅在 `adaptive_v5` 且 `ablation_mode == "full"` 时追加 2 行 100% 公开的焦点摘要：
  - **【上家习惯焦点】**：多张占比、分桶亮牌、近 3 次亮牌、清牌亮牌真假；
  - **【下家质疑焦点】**：下一位仍有手牌的存活下家主动质疑总计（对 1 张 / 对 2~3 张 / 命中数）。
- 统一将 `make_v5_action_sample` / `extract_v5_belief_samples` 接入 `action_prompt_for_method` / `belief_prompt_for_method`，保证全链路 prompt 字节一致且 `v2` / `adaptive_v4` 零改动。

### 2. 模块 B：非最优有限理性对手池修复与亮牌似然校准（P0-1 & P1-6，`adaptive_opponents.py`）
- **保留历史标尺不动**：`agents/base.py:estimate_heuristic_bluff_belief` 与经典 `agents/rule_bots.py` 严格不变，保证历史 v2/v3 成绩与旧单测 100% 可复现；同步在 `ui/app.py` 将 `honest_conservative` 等 5 个旧规则对手显式标注为 `(旧版v2/v3规则基线)`。
- **彻底修复 `ParameterizedArchetypeBot.select_action`（P0-1）**：保留强质与 `hand_capacity_prior <= 0.0`（数学必假 100% 必质疑）；正常局面采用精确无偏超几何期望 `_REF_CAP_BY_HAND_AND_COUNT` + 原型自身 `single_challenge_base` / `multi_challenge_base` + 零均值手牌微调计算平滑质疑概率，彻底消除 15/16 原型对 2~3 张 100% 无脑质疑缺陷。
- **400 局仿真校准全部 19 类 `ArchetypeSpec.obs_p_*`（P1-6）**：将公开出牌/质疑与**被亮牌（revealed）**诈唬率对齐实测分布，且验证冻结 `v4_calibrated_posterior.json` 在 15 局只读真人审计集上无退化（AUC `0.5452 -> 0.5464`）。

### 3. 模块 C：非平稳 v5 后验、教师、15% 局中变脸回放与 5 区间反事实数据（P1-4, P2-8，`adaptive_teacher.py`, `experiment.py`, `benchmark/models.py`）
- **近期衰减加权收缩（仅 `adaptive_v5`）**：`posterior_bluff_probability` 与 `CalibratedPosteriorBelief` 新增 `recency_weighted_shrinkage=True` 与 `recency_decay=0.75`（同时为 `infer_opponent_posteriors` 引入 `event_recency_decay=max(recency_decay, 0.90)`，避免高频公开动作被过度衰减而保留亮牌 0.75 的敏捷变脸响应）；`v4` 严格保持默认 `False / 0.90`。
- **拆分 2 张与 3 张纯废牌门槛（P2-8）**：`PosteriorAdaptiveBotV5` 放宽 2 张纯废牌门槛、维持 3 张较严门控（200 局本地竞技场胜率 `60.5%`）。
- **注入 15% 局中变脸回放**：`generate_adaptive_v5_replays(..., switcher_seat_prob=0.15)` 仅从训练侧 `archetypes` 确定性采样差异化 `(early_spec, late_spec)` 对与 `switch_round ∈ {3, 4, 5}`，零未见泄露。
- **零误杀全真清牌留存（P1-4）**：`_classify_v5_decision_regime` 保持零真牌与高疑有真牌最高优先级，非高疑全真清牌归入 `endgame_clear` 并以 `spread = best - worst > 1e-9` 准入（剔除全平局、留存全部有效清牌局）。
- **5 区间反事实对照数据（`build_v5_counterfactual_train_samples`）**：按 `pair_idx % 20` 分配 `40% cf_truth_challenge_flip`、`20% cf_zero_truth_antipanic`、`15% cf_mirror_count_tell`、`15% cf_next_seat_exploit`（先手 `step_id=0, p_bluff=null`，翻转下家 `SingleHunter` vs `MultiHunter` 交错公开历史）、`10% cf_midgame_switch`（3 真 3 假 50% 同桶亮牌翻转时间顺序）。

### 4. 模块 D：单模型“两句话分开对账”（RLCR-Brier + GDPO + MRTPO）+ GRPO 修正 + 双缓冲在线信念（P0-2, P0-3, P1-5，`tinker_rl.py`）
- **完整保留底牌标签**：`RLStepRecord` 新增 `pending_claim_was_bluff: bool | None = None`，`_run_single_rl_episode` 全部 4 处更新统一改用 `dataclasses.replace(...)`，确保 `CHALLENGE` 与 `PLAY` 步均 100% 保留真实底牌标签。
- **EOS 安全 BPE 边界 + 解耦式 MRTPO 路由**：
  - `_decode_consistent_prefixes` 允许非递减前缀（兼容 `<|im_end|>` 解码为空串）并拦截常量/非一致 mock tokenizer；
  - `find_action_token_start` 与 `find_p_bluff_value_span`（含冒号合并守卫与键名边界守卫）精准分离 `p_bluff` 数值段与 `chosen_action_id` 动作段；
  - 对非回退 `adaptive_v5` 步，始终将 `[0 : action_start]` 屏蔽出动作优势（含首手 `p_bluff: null` 与 `belief_reward_scale == 0` 消融），仅在合法数值跨度上注入 `belief_reward_scale * adv_belief`。
- **GDPO 步级 LOO Brier 优势 + 两趟循环**：`compute_belief_brier_advantages` 采用有界严格正常评分规则 $r_i = 1.0 - (p_i - y_i)^2$ 与 Leave-One-Out 基线独立归一化；`run_tinker_lora_rl` 采用严格两趟循环（先 `max_seq_length` 预过滤收齐 `step_pairs`，再一次性算步级 LOO Brier，且在提交 `rl_datums` 前先本地预构 `belief_datums` 防空 batch 崩溃或漏调 `optim_step`）。
- **零成本验证监控**：`evaluate_rl_policy_on_validation`、`best_record`、`rl_metrics.jsonl` 与 `None`-安全控制台日志同步记录 `inline_brier`、`inline_auc`、`inline_belief_count`。
- **修复 GRPO 优势反转（P0-3）**：`compute_group_relative_advantages` 先整局中心化 `(win_val - mean_win)` 再乘 `gamma ** (max_round - round_id)`，彻底消除 12 回合长赢局前期负优势反转，且兼容空步 episode。
- **早/后期 30/70 双缓冲在线信念（P1-5）**：拆分为 `on_policy_belief_early`（`round_id < 3`，上限 1024）与 `on_policy_belief_late`（`round_id >= 3`，上限 2048），每槽位独立按 30% / 70% 抽样。

### 5. 模块 E：评测内联校准与 v5 默认流水线（P2-7 & P2-9，`evaluation/metrics.py`, `experiment.py`, `configs/sft_qwen35_9b_lora_v5_adaptive.yaml`）
- 新增并导出 `compute_inline_belief_calibration`（本地 `_binary_roc_auc`，拒绝 `was_fallback=True`，以 `type(val) in (int, float)` 排除 `bool`/非法 JSON 陷阱，分母与 `compute_belief_calibration` 严格一致）。
- 新增 `V5_DEFAULT_MODEL_KEYS = ("zero_shot", "small_classifier", "rule_counter", "lora_sft", "lora_rl")`，将 `adaptive_v5` 的 `--stage all` 默认流程切换为 `data -> sft_trial -> sft -> rl -> evaluate -> figures` 并同步 `status` / `real_experiments` 判定（`v2` 与 `adaptive_v4` 严格不变）。
- 在 `configs/sft_qwen35_9b_lora_v5_adaptive.yaml` 与 `DEFAULT_RL_V5_CONFIG` 中同步配置 `switcher_seat_prob: 0.15`、`posterior_recency_decay: 0.75`、`posterior_recency_weighted_shrinkage: true` 与 `belief_reward_scale: 0.50`。

---

## 四、15 局真人对战数据的使用规范（严格零泄露）

`results/adaptive_v4_20261124/human_eval/collaborator_demo_20261129.jsonl.gz` **全程只读，绝不进入任何 SFT / RL 训练、后验拟合或超参过拟合**，固定用于 4 项用途：
1. **离线真人真题重放考卷**：对比 `v4` vs `v5` 对真人出牌的识破准度（AUC / LogLoss / ECE）、有真牌质疑率、无真牌防恐慌率与清牌意愿；
2. **经典名场面错题本（Case Study）**：抽取 10~15 个典型翻车局面逐题展示 `v4 -> v5` 决策变化；
3. **抽象策略洞察来源**：已转化为通用的参数化陪练原型与奖励机制，无样本泄露；
4. **v4 实战基线对照组**：与 v5 训完后的新一轮真人盲测并排对比。

---

## 五、零 API 本地验收结果与下一步路线

### 已完成的零 API 验收（全部通过）
1. **全量回归测试**：`pytest -q -rs tests` **231 passed, 0 skipped, 151 subtests passed（89.80s）**（包含 `tests/test_v5_adaptation.py` 新增的 5 大模块全覆盖单测、全部既有 `v2`/`v4` 与 RL/UI/Benchmark/分词器回归测试）。
2. **400 局 19 类陪练实测校准**：`single_hunter` `0.738 / 0.146`、`paranoid_sheriff` `0.171 / 0.751`、`junk_dumper_clearer` `0.128 / 0.130`、`unseen_adaptive_clearer` `0.123 / 0.124`；冻结 `v4_calibrated_posterior.json` 在 15 局只读真人审计集上无退化（AUC `0.5452 -> 0.5464`）。
3. **Deception Mini-Benchmark v2（20 blocks）**：全部 **5/5 项 `verify_microscope_sanity_checks` PASS**；`posterior_adaptive_v5` 胜率 `70.0%`、`Switch Late AUC = 0.9294`（v4 `0.901`）、`CHS Mirror Δp = +0.6725`（v4 `+0.5458`）、`CHS Natural Δp = +0.6287`（v4 `+0.5203`）。
4. **`scripts/validate_v5_adaptation.py` 全量本地审计（零 API）**：
   - 常规教师（96 样本）：`truth>=1` 质疑率 `3.23% -> 20.97%`（高疑 `p>=0.70` 质疑率 `0.0% -> 83.3%`），多张诈唬 `14 -> 21`；
   - 5 区间反事实（40 对 = 80 样本）：有真牌质疑翻转 **`16/16 (100%)`**、`p>=0.70` 质疑率 **`21/21 (100%)`**、`cf_next_seat_exploit` 翻转 **`5/6`**、`cf_midgame_switch` 均值 `Δp = +0.2375`；
   - 80 局人类高压竞技场：无真牌低疑恐慌质疑 `4/114 -> 0/112`、清牌 `19 -> 32`、强质陷阱 `0 -> 14`；
   - 15 局只读真人审计集（零训练泄露）：有真牌抓真人诈唬 **`6/13 (46.2%) -> 22/30 (73.3%)`**、对真人多张 AUC `0.3354 -> 0.4168`（LogLoss `0.8444 -> 0.8121`）、对 AI 多张 LogLoss `0.5592 -> 0.4733`、无真牌低疑恐慌质疑 `0/66`、纯真 `<=3` 张清牌 `0/3 -> 2/3`。

5. **全量 `adaptive_v5` 正式 SFT 数据集与零 API 精准费用估算（`outputs/runs/adaptive_v5_20261130`）**：
   - 50/50 批次满额零缺口：1,000 局（445 局含局中变脸对手）→ **20,800 条样本**（`train` 8,800 动作含 800 条 5 区间反事实 + 8,002 信念、`val` 1,000 + 997、`test` 1,000 + 1,001），100% 通过 `adaptive_v5` 契约校验且零跨集/零反事实泄露；
   - 常规 10,000 条动作分布：有真牌质疑 `31.4%`（高疑 `p>=0.70` 达 `83.9%`）、无真牌低疑恐慌质疑压至 `10.8%`、多张诈唬占多张 `54.2%`、清牌 `591` 次（纯真清牌 `197` 次）；5 区间反事实 `cf_truth_challenge_flip` 翻转 `157/160 (98.1%)`、`cf_next_seat_exploit` 翻转 `47/60 (78.3%)`、`cf_midgame_switch` 均值 `Δp = +0.2538`；
   - 正式 `v5_calibrated_posterior.json`：测试集信念 AUC `0.7569` / LogLoss `0.5672` / Brier `0.1913`；15 局只读真人审计 `vs_human` AUC `0.5336`（v4 `0.4955`）、`vs_human_multi` AUC `0.4018`（v4 `0.3354`）；
   - 真实 `Qwen/Qwen3.5-9B` 分词器实测：22/22 组 `p_bluff`（`0.00..1.00` + `null` + `<|im_end|>`）MRTPO token 分段全部精准通过；`max_input_tokens = 6,364`（远低于 `16,384` 上限）；
   - 精准费用预估（Tinker 官方价目，零付费 API）：5 步 `sft_trial` 上限 **\$6.66**（`trial_cost_estimate.json`）；正式 SFT 3 epochs（1,650 步、`161.67M` 训练 tokens + `95.16M` 验证 tokens）= **\$375.74**（`cost_estimate.json`，低于 v4 的 \$393.65）。

### 待你确认的下一步
1. 将上述代码与文档改动提交并推送到远端 `origin/feat/adaptive-v5` 分支；
2. 确认预算后先运行 5 步小试车 `--stage sft_trial`，验通后再启动正式 `--stage sft` 与 `--stage rl`（RL 前 10 步直接用 `val_inline_brier / val_inline_auc` 实测验收单模型分开对账的实际校准演化）。
