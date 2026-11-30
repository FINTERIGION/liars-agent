# `adaptive_v5` 问题复盘、全项目审阅与优化方案

> **分支**：`feat/adaptive-v5`  
> **日期**：2026-11-30  
> **目的**：归档 15 局真人对战（v4）暴露的核心行为缺陷、已落地的 `adaptive_v5` 基础框架，以及在全项目代码审阅与前沿 RL 论文调研后确立的 **10 项待修复/优化问题与最终解决方案**。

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

## 三、全项目审阅 & 前沿论文调研梳理的 10 项待修复/优化问题与解决方案

在正式运行全量 v5 数据生成和 Tinker 付费训练前，全项目代码审阅与 2024–2026 年前沿 RL 论文调研（MIT RLCR `arXiv:2507.16806`、NVIDIA GDPO `arXiv:2601.05242`、MRTPO `arXiv:2610.21439`、CalibSFT、`arXiv:2608.28482`、POMDP 梯度干扰研究 `arXiv:2404.14416`、NeurIPS Turn-Level RL `arXiv:2505.11821`、SPIRAL `arXiv:2506.24119`）定位出以下 **10 项必须/强烈建议落地的问题与方案**：

### 🔴 一、核心必改项（4 项）

#### 1. 【看人习惯闭环】输入端缺少“关键对手习惯焦点”及两项真人核心习惯
- **位置**：`src/liars_agent/agents/prompt_builder.py`、`src/liars_agent/training/adaptive_opponents.py`
- **问题**：
  - 当前 `render_count_conditioned_summary` 仅将 4 个座位平铺列出，未明确标出谁是当前待回应的**上家**、谁是接下来可能抓自己的**下家**。
  - 缺少真人博弈极关键的两项公开习惯：**最近 3 次亮牌记录（捕捉局中变脸）**、**打光手牌清牌时的亮牌真假记录**。
- **解决方案**：
  - 严格保持 `v2`/`adaptive_v4` 原格式不变；仅在 `adaptive_v5` 完整历史模式（`ablation_mode == "full"`）的 `render_observation` 中新增 2 行紧凑的**“关键对手习惯焦点”**（100% 公开信息，零泄露）：
    - **【上家习惯焦点】**：多张出牌占比、1 张 / 2~3 张亮牌诈唬率、近 3 次亮牌记录、清牌亮牌真假统计；
    - **【下家质疑焦点】**：下一位仍有手牌的存活下家对 1 张 vs 2~3 张的主动质疑率与命中数。
  - 让模型在最终决策时显式融合 **（1）之前人的出牌/质疑习惯 +（2）前半句刚估出的 `p_bluff` +（3）当前手牌与枪膛生死局势**。

#### 2. 【P0-1 · 最极端缺陷】16 类陪练原型中有 15 类对 2~3 张牌都是 100% 无脑必质疑
- **位置**：`src/liars_agent/agents/base.py:66-77`、`src/liars_agent/training/adaptive_opponents.py:427-458`
- **问题（120 局实测）**：
  - `estimate_heuristic_bluff_belief` 硬编码 `voluntary = {1: 0.36, 2: 0.72, 3: 0.86}`，导致 2 张牌最低 `0.748`（中位数 `0.802`）、3 张牌最低 `0.920`（中位数 `0.960`）。
  - 16 类 `ParameterizedArchetypeBot` 中有 **15 类对 2 张和 3 张牌的实际质疑率均为 100.0%**（包括设定 `multi_challenge_base=0.14` 的 `junk_dumper_clearer`）；`single_hunter` 甚至对 1/2/3 张全部 100% 无脑必质疑。
  - 这使得训练环境里任何 2~3 张诈唬都是 100% 自杀，彻底废掉了 AI 的多张诈唬与“看下家质疑习惯切打法”的能力。
- **解决方案**：
  - 保留 `agents/base.py:estimate_heuristic_bluff_belief` 与 `agents/rule_bots.py` 不动（保证 legacy `v2/v3` 规则基线与历史单测 100% 兼容）。
  - 修改 `ParameterizedArchetypeBot.select_action`：
    - `hand_capacity_prior <= 0.0`（数学必假）仍 100% 必质疑；
    - 正常情况使用按 `(claimer_hand_before, claimed_count)` 预计算的零漂移均匀参考容量表 `_REF_CAP_BY_HAND_AND_COUNT` + 原型自身 `single_challenge_base` / `multi_challenge_base` + 零均值中心化的手牌真牌微调（`+0.08 if not truthful else -0.02`）计算平滑质疑概率 `p_ch`。
    - 250 局预演已证实：平均质疑率漂移收紧至 `0.038 / 0.031`，`paranoid_sheriff` 为 `0.20 / 0.78`、`single_hunter` 为 `0.71 / 0.12`，且 Deception Mini-Benchmark v2 全部 5 项健全性校验 PASS。

#### 3. 【P0-2 · RL 核心升级】放弃“透明胶带补丁”，改用论文正统的“单模型两句话分开对账（RLCR-Brier + GDPO + MRTPO）”
- **位置**：`src/liars_agent/training/tinker_rl.py`、`src/liars_agent/experiment.py`
- **问题**：
  - 现行 `build_rl_datum` 将同一整局输赢 `advantage` 无差别赋给 `{"p_bluff": 0.75, "chosen_action_id": "A0"}` 的全部 token，轮盘运气会把本来准确的 `p_bluff` 训歪，且可能诱发模型虚报 `p_bluff >= 0.35` 逃避 `low_belief_panic_miss_penalty`。
  - 最初构想的“对 `p_bluff` 置零掩码（透明胶带）+ 每步夹 4 条旧 SFT 题”在实战中会让内联信念停止进化，且 POMDP 文献（`arXiv:2404.14416`）指出在共享权重中硬混离线 CE 与 PPO 容易引发梯度干扰。
- **解决方案（基于 RLCR `arXiv:2507.16806` + GDPO `arXiv:2601.05242` + MRTPO `arXiv:2610.21439` + `arXiv:2608.28482`）**：
  - 保持**单模型单次推理**（零额外延迟、零额外 API 费用），在 `RLStepRecord` 中额外记录本步待回应声称的真实底牌标签 `pending_claim_was_bluff: bool | None`：
    1. **前半句 `p_bluff` 段 token → 只吃独立归一化的 Brier 真实底牌优势 $A_{\text{belief}}$**：
       - 对每个有待回应声称且非 fallback 的步，计算有界严格正常评分规则奖励：
         $$r_{\text{belief}} = 1.0 - (p_{\text{bluff}} - y_{\text{true}})^2 \in [0, 1]$$
       - 按 GDPO 在同一 RL 更新步（或同组）内对 $r_{\text{belief}}$ 单独做中心化与标准差归一化得到 $A_{\text{belief}}$（完全脱离左轮输赢、做假账直接亏分、面对新对手持续在线进化；`arXiv:2608.28482` 证实 Brier 比 Log 分在 RL 中 AUC 更高且有界不炸梯度）。
       - 按 MRTPO 通过 BPE 安全边界函数 `find_p_bluff_prefix_end` 精准路由：仅赋给 `p_bluff` 前缀段（乘可配权重系数 `belief_reward_scale`，默认如 `0.5`）；首手无待回应声称（`p_bluff: null`）该段优势为 `0.0`。
    2. **后半句 `chosen_action_id` 段 token → 只吃独立归一化的对局胜负与战术优势 $A_{\text{action}}$**：
       - 通过 BPE 安全边界函数 `find_action_token_start` 精准路由，仅赋给动作选择段及结束符。
       - 两者中间的语法键名（`"chosen_action_id":`）置 `0.0`；当 `was_fallback=True` 时不做分段，整句统一承受 `-1.0` 格式惩罚。
    3. **零成本实时监控（拿真机数据验收，不靠猜）**：
       - 在 `evaluate_rl_policy_on_validation` 中每 10 步顺手计算并打印 **`val_inline_brier`** 与 **`val_inline_auc`**（零额外 API 费用），第一时间核查内联 `p_bluff` 校准度演化。

#### 4. 【P0-3 · RL 优势反转】GRPO 先按 `gamma=0.90` 折扣胜率再减全局 `step_mean`，导致长赢局前期拿到负优势
- **位置**：`src/liars_agent/training/tinker_rl.py:153-244`
- **问题（实测验证）**：
  - 在 2 胜 2 负的 GRPO 组中，一场打了 12 小局最终获胜的对局，第 1 小局因 `0.90^11 = 0.314` 折得低于全组均值，导致第 1、2、4 小局全部拿到**负优势（`-0.166, -0.075, -0.420`）**，系统性惩罚稳健持久战。
- **解决方案**：
  - 保持 `compute_step_returns` 数值不变以兼容所有既有单测；抽离共享 `_episode_max_round(ep)` 对齐末局强质回合数。
  - 在 `compute_group_relative_advantages` 中交换顺序：**先在整局层面去中心化 `(win_val - mean_win)`，再乘回合折扣 `gamma ** (max_round - round_id)`**，叠加单独去中心化的局部存活/战术回报 `loc_r - local_mean`，并补充全空步 `ZeroDivisionError` 守卫与明确的 `denom = max(ep_std, step_rms)` 归一化。确保赢局的胜负贡献在所有小局严格非负。

---

### 🟡 二、明显偏差与样本浪费（3 项）

#### 5. 【P1-4】`extract_v5_action_samples` 误杀了 42.9% 的全真清牌局
- **位置**：`src/liars_agent/training/adaptive_teacher.py:1572-1693`
- **问题**：手剩 `<=3` 张且全为真牌时，各出牌动作 Q 值都高，`best - mean(all)` 仅 `0.021~0.025 < 0.03`，导致 **42.9%** 的清牌好题被静默丢弃。
- **解决方案**：
  - `_classify_v5_decision_regime` 保持高疑有真牌状态最高优先级（不抢 `truth_challenge_critical`），非高疑时将全真清牌归入 `endgame_clear`。
  - 准入判断增加 `spread = best - worst`：全真清牌只要 `spread > 1e-9` 即保留（剔除全动作同分的零信号平局，微弱差距交给 `action_supervision` `small_gap=0.5` 软处理）。

#### 6. 【P1-5】RL 在线信念缓存一刀切丢弃 R1~R2 样本（约 18%）
- **位置**：`src/liars_agent/training/tinker_rl.py:794-800, 856-895`
- **问题**：对局只要活到第 3 小局就扔光前两小局的全部在线信念样本，导致开局先验缺失。
- **解决方案**：
  - 拆分为 `on_policy_belief_early`（`round_id < 3`，上限 1024）与 `on_policy_belief_late`（`round_id >= 3`，上限 2048）双缓冲全保留。
  - 抽样时每个槽位独立按 **30% early / 70% late** 抽取（在 `n_on_policy = 1, 2, ...` 下均保持严格 30/70 期望），并记录 `on_policy_beliefs_early_used` / `on_policy_beliefs_late_used`。

#### 7. 【P1-6】19 类 `ArchetypeSpec` 静态似然档案与真实亮牌行为偏离较大
- **位置**：`src/liars_agent/training/adaptive_opponents.py:57-388`
- **问题**：静态声明的 `obs_p_bluff_given_single` 等与实测偏差达 20%+，且未区分“全出牌”与“被亮牌（revealed）”的选择偏差。
- **解决方案**：修完 P0-1 后跑 400 局本地仿真，将 `obs_p_multi_play` / `obs_p_voluntary_challenge` 对齐到实测公开行为频率，将 `obs_p_bluff_given_single` / `obs_p_bluff_given_multi` 对齐到**被亮牌（revealed）**实测频率，并设门槛验证冻结的 `v4_calibrated_posterior.json` 在 15 局只读真人数据上不退化。

---

### 🟢 三、评测、策略与工程收尾（3 项）

#### 8. 【P2-7】评测补齐内联 `p_bluff` 校准指标
- **位置**：`src/liars_agent/evaluation/metrics.py`、`src/liars_agent/experiment.py:1738-1745`
- **解决方案**：在 `evaluation/metrics.py` 新增本地 `_binary_roc_auc` 与防御式 `compute_inline_belief_calibration`（拒绝 `was_fallback=True`、用 `type(val) in (int, float)` 排除 `bool` 陷阱、安全处理 `null`/非法 JSON，分母与 `compute_belief_calibration` 严格对齐），在 `adaptive_v5` 评测报告中与二分类头并排输出 `inline_calibration`。

#### 9. 【P2-8】修完 P0-1 后放宽 `PosteriorAdaptiveBotV5` 过严的 2 张纯废牌门控
- **位置**：`src/liars_agent/training/adaptive_teacher.py:1239-1256`
- **解决方案**：拆分 2 张与 3 张纯废牌门槛（优先 2 张纯废牌、保留 3 张较严门控），通过 200 局本地竞技场按“多张被抓率 + 综合胜率”双指标实测锁定。

#### 10. 【P2-9】修复 `adaptive_v5` 下 `--stage all` 与默认评测模型集指向旧 `lora_rs` 崩溃的问题
- **位置**：`src/liars_agent/experiment.py:26-29, 1782, 1902-1907, 1967-1970`
- **解决方案**：新增 `V5_DEFAULT_MODEL_KEYS = ("zero_shot", "small_classifier", "rule_counter", "lora_sft", "lora_rl")`，统一同步 `run_pipeline` 默认 `model_keys`、`stage == "all"` 序列（走 `rl` 而非 `rs`）、`evaluate` 的 `status` 判定以及 `real_experiments` 完成条件（`v2` 与 `adaptive_v4` 严格不动）。

---

## 四、15 局真人对战数据的使用规范（严格零泄露）

`results/adaptive_v4_20261124/human_eval/collaborator_demo_20261129.jsonl.gz` **全程只读，绝不进入任何 SFT / RL 训练、后验拟合或超参过拟合**，固定用于 4 项用途：
1. **离线真人真题重放考卷**：对比 `v4` vs `v5` 对真人出牌的识破准度（AUC / LogLoss / ECE）、有真牌质疑率、无真牌防恐慌率与清牌意愿；
2. **经典名场面错题本（Case Study）**：抽取 10~15 个典型翻车局面逐题展示 `v4 -> v5` 决策变化；
3. **抽象策略洞察来源**：已转化为通用的参数化陪练原型与奖励机制，无样本泄露；
4. **v4 实战基线对照组**：与 v5 训完后的新一轮真人盲测并排对比。

---

## 五、下一步执行路线（零 API 先行验证）

1. 在 `feat/adaptive-v5` 分支按上述 10 项方案逐一实现并补齐全部回归单元测试（`tests/test_v5_adaptation.py`）；
2. 零 API 本地验收：全量 `pytest`（现有 226 项 + 新增单测全过）、`scripts/validate_v5_adaptation.py`（19 类原型实测质疑/亮牌分布、15 局只读真人审计、教师控制测试、200 局竞技场）、Deception Mini-Benchmark v2 全部 5 项健全性校验全过；
3. 零 API 生成全量 `adaptive_v5` SFT 数据集 + 运行 `--stage estimate_trial` 核算精准费用；
4. 确认预算后再启动付费 Tinker SFT 与 RL 训练（RL 前 10 步先用 `val_inline_brier / val_inline_auc` 实测验收内联概率稳定性）。
