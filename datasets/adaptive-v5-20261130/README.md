# 完整数据集 adaptive-v5-20261130

数据发布在本仓库的 [GitHub Release (`adaptive-v5-20261130`)](https://github.com/FINTERIGION/liars-agent/releases/tag/adaptive-v5-20261130)。本目录仅存放下载说明与 SHA-256 校验清单，完整数据集压缩包存放在 Release 附件中；不含任何付费模型 checkpoint，全部数据由零 API 确定性自博弈生成。

[下载完整压缩包](https://github.com/FINTERIGION/liars-agent/releases/download/adaptive-v5-20261130/liars-agent-adaptive-v5-20261130.tar.gz)：**89,706,718 字节**（约 85.6 MiB）。解压包含完整运行目录 `adaptive_v5_20261130/` 全部 **319** 个文件，原始文件合计 **2,170,613,042 字节**（含 50 批次完整回放、按任务拆分/合并视图、后验校准参数、分类器权重与零 API 费用估算）。

## 样本组成（`method_version = adaptive_v5`）

| 集合 | 动作样本 | 信念样本 | 合计 |
| --- | ---: | ---: | ---: |
| 训练集 `dataset/train.jsonl` | 8,800（含 800 条 5 区间反事实） | 8,002 | 16,802 |
| 验证集 `dataset/val.jsonl` | 1,000 | 997 | 1,997 |
| 测试集 `dataset/test.jsonl` | 1,000 | 1,001 | 2,001 |
| **总计（`shortfall = 0`）** | **10,800** | **10,000** | **20,800** |

- **来源对局**：1,000 局（50 批 × 20 局，其中 445 局含 15% 概率局中变脸对手），按完整 `game_id` 严格划分 80/10/10，反事实样本仅注入训练划分，零跨集泄露；
- **方法契约**：`rules_version = liars_bar_research_v2`、`observation_version = public_history_count_profile_v5`、`teacher_version = calibrated_posterior_continuation_v5`、`decision_schema_version = belief_coupled_action_and_binary_belief_v5`、`prompt_sha256 = e46fa786cd22f0c67c2b18fcf417672f9a54eb6900015e1aab8975633a3bf461`；
- **零 API 精准费用估算**（已内置 `trial_cost_estimate.json` 与 `cost_estimate.json`）：5 步 `sft_trial` 上限 **\$6.66**；3 epochs 正式 `sft`（1,650 步、`max_input_tokens = 6,364`）估算 **\$375.74**。

## 下载、校验与解压

先拉取 `feat/adaptive-v5` 分支代码并安装依赖：

```bash
git clone --branch feat/adaptive-v5 https://github.com/FINTERIGION/liars-agent.git
cd liars-agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[full]'
```

下载 Release 附件（任选 `gh` 或 `curl`）：

```bash
mkdir -p outputs/downloads/adaptive-v5-20261130

# 方式一：使用 GitHub CLI
gh release download adaptive-v5-20261130 --repo FINTERIGION/liars-agent \
  --dir outputs/downloads/adaptive-v5-20261130

# 方式二：直接 curl 下载
curl -L -o outputs/downloads/adaptive-v5-20261130/liars-agent-adaptive-v5-20261130.tar.gz \
  https://github.com/FINTERIGION/liars-agent/releases/download/adaptive-v5-20261130/liars-agent-adaptive-v5-20261130.tar.gz
```

校验压缩包 SHA-256 并解压到 `outputs/runs/`：

```bash
(cd outputs/downloads/adaptive-v5-20261130 && \
  sha256sum -c ../../../datasets/adaptive-v5-20261130/SHA256SUMS)

mkdir -p outputs/runs
test ! -e outputs/runs/adaptive_v5_20261130 && \
  tar -xzf outputs/downloads/adaptive-v5-20261130/liars-agent-adaptive-v5-20261130.tar.gz \
    -C outputs/runs

(cd outputs/runs && sha256sum -c ../../datasets/adaptive-v5-20261130/FILES.sha256)
```

压缩包 SHA-256：

```text
8b1f9957612c3b9fe47145e85c1cc07cc3198c56ca27dc00e846cbb874c22e5d
```

## 直接启动训练（无需重跑 `--stage data`）

解压后目录为 `outputs/runs/adaptive_v5_20261130/`，`experiment.py` 的全部训练、试车与评测路径均按 `--output-dir` 相对解析，直接复用该目录即可（运行任意阶段后会自动以本机路径刷新 `ui_models.yaml`）：

```bash
# 1. 先跑 5 步小试车闭环验收（估算上限 $6.66）
python scripts/run_full_pipeline.py \
  --config configs/sft_qwen35_9b_lora_v5_adaptive.yaml \
  --output-dir outputs/runs/adaptive_v5_20261130 \
  --stage sft_trial --max-train-steps 5

# 2. 小试车验收通过后，启动正式 SFT -> RL -> Evaluate -> Figures
python scripts/run_full_pipeline.py \
  --config configs/sft_qwen35_9b_lora_v5_adaptive.yaml \
  --output-dir outputs/runs/adaptive_v5_20261130 \
  --stage sft

python scripts/run_full_pipeline.py \
  --config configs/sft_qwen35_9b_lora_v5_adaptive.yaml \
  --output-dir outputs/runs/adaptive_v5_20261130 \
  --stage rl
```
