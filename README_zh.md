# 骗子酒馆 AI 决策智能体平台

[![Live Demo](https://img.shields.io/badge/HF%20Space-Live%20Demo-blue)](https://huggingface.co/spaces/FINTERIGION/liars-bar-demo)
[![Model Card](https://img.shields.io/badge/HF%20Model-liars--bar--qwen3.5--9b-yellow)](https://huggingface.co/FINTERIGION/liars-bar-qwen3.5-9b)

**[English](README.md) | 简体中文**

- **在线体验（Hugging Face ZeroGPU）**：[FINTERIGION/liars-bar-demo](https://huggingface.co/spaces/FINTERIGION/liars-bar-demo)
- **开源权重（Model Card，`adaptive_v6` LoRA-RL）**：[FINTERIGION/liars-bar-qwen3.5-9b](https://huggingface.co/FINTERIGION/liars-bar-qwen3.5-9b)

四人非完备信息卡牌博弈（**骗子酒馆 / Liar's Bar**）研究与评测平台：包含确定性规则引擎、规则策略对手、自博弈数据管线、分类器基线、`Qwen/Qwen3.5-9B` 的 LoRA-SFT / RS / RL 训练与配对评测，以及 Gradio 人机对局界面与 Hugging Face ZeroGPU 在线 Demo。

## 文档与发布

- **实验报告**：[v1–v6 演进报告](docs/experiment_evolution_report_v1_to_v6.md) · [v3](docs/formal_experiment_results.md) · [v4](docs/formal_experiment_results_v4.md) · [v6](docs/formal_experiment_results_v6.md)
- **数据集发布**：[`selfplay-v3-20261114`](datasets/selfplay-v3-20261114/README.md)（[Release](https://github.com/FINTERIGION/liars-agent/releases/tag/selfplay-v3-20261114)）· [`adaptive-v5-20261130`](datasets/adaptive-v5-20261130/README.md)（[Release](https://github.com/FINTERIGION/liars-agent/releases/tag/adaptive-v5-20261130)）
- **历史示例**：[examples/README.md](examples/README.md)（仅模拟产物，不作为实验结论）

## 核心规则（`liars_bar_research_v2`）

- **牌组与发牌**：Q / K / A 各 6 张 + JOKER 2 张（共 20 张）；每小局存活玩家各发 5 张，随机选定一种目标牌（Q/K/A），JOKER 为万能真牌。
- **动作与强制质疑**：暗置打出 1～3 张并声称全部为目标牌，或仅质疑最近一手；打空手牌退出本小局，若仅剩当前行动者仍有牌则必须质疑。
- **左轮结算**：每人 6 弹膛 1 发实弹（整场不重置）；诈唬失败或误质疑开 1 枪，已开 `k` 枪者下一枪致死率为 `1/(6-k)`，最后存活者获胜。
- **信息隔离**：玩家仅可见自身手牌、本小局自出牌、目标牌、公开历史、手牌数/开枪次数与亮牌结算；全量真值复盘仅在终局后开放。

规则由 [src/liars_agent/engine/state.py](src/liars_agent/engine/state.py) 固定执行，说明见 [configs/rules_default.yaml](configs/rules_default.yaml)。

## 快速开始

需要 Python 3.10+（当前验证环境：Python 3.13、Tinker 0.39、Gradio 6）。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[full]'
python -m unittest discover -s tests -v
```

离线烟雾检查（无需凭证，不调用付费 API）：

```bash
python scripts/run_full_pipeline.py --stage local --smoke \
  --output-dir outputs/runs/local_check
```

启动本地 Gradio 人机对局界面（默认离线规则对手）：

```bash
python -m liars_agent.ui.app --port 7860
# 可选加载某次运行的分类器 / 模型配置：
python -m liars_agent.ui.app --port 7860 \
  --model-config outputs/runs/experiment/ui_models.yaml
```

## 训练与评测流程

付费 Tinker 阶段需先执行 `tinker auth login`（或配置 `TINKER_API_KEY`），默认配置见 [configs/sft_qwen35_9b_lora.yaml](configs/sft_qwen35_9b_lora.yaml)（其余版本配置位于 `configs/`）。

```bash
python scripts/run_full_pipeline.py --stage data --output-dir outputs/runs/experiment
python scripts/run_full_pipeline.py --stage estimate --output-dir outputs/runs/experiment
python scripts/run_full_pipeline.py --stage preflight --output-dir outputs/runs/experiment
python scripts/run_full_pipeline.py --stage sft_trial --max-train-steps 5 --output-dir outputs/runs/experiment
python scripts/run_full_pipeline.py --stage all --output-dir outputs/runs/experiment
```

`--stage` 支持：`all`、`local`、`data`、`estimate`、`estimate_trial`、`sft`、`sft_trial`、`rs`、`rl`、`rl_v2`、`evaluate`、`endgame_evaluate`、`figures`、`preflight`。所有付费调用共用 `outputs/budget_usage.jsonl` 预算账本，无凭证或真实 checkpoint 时不会伪造模型结果。

Hugging Face ZeroGPU Space 打包与部署见 [scripts/deploy_hf_space.py](scripts/deploy_hf_space.py) 和 [spaces/zerogpu_demo/](spaces/zerogpu_demo/)。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `src/liars_agent/` | 规则引擎、智能体、提示契约、训练/评测管线与 UI |
| `configs/` | 实验、对手池、规则说明与 HF Demo 配置 |
| `scripts/` | 管线入口、数据复评/核验、Space 部署脚本 |
| `datasets/` | Release 数据集下载说明与 SHA-256 校验清单 |
| `results/` | 已归档实验产物（`v3`、`v4`、`v5`、`v6`） |
| `docs/` | 正式报告、校验记录与图表 |
| `spaces/` | Hugging Face ZeroGPU Gradio Space 模板 |

## 作者与许可

Xi Rao — [@ReXeno56](https://github.com/ReXeno56)；Yuchao Feng — [@FINTERIGION](https://github.com/FINTERIGION)；Boyan Zhou — [@luckydrag0n](https://github.com/luckydrag0n)。

代码采用 [Apache License 2.0](LICENSE)。本项目仅用于学术研究与 AI 决策评测，与商业游戏开发商无关联。
