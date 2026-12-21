# Liar's Bar AI Decision Agent Platform

[![Live Demo](https://img.shields.io/badge/HF%20Space-Live%20Demo-blue)](https://huggingface.co/spaces/FINTERIGION/liars-bar-demo)
[![Model Card](https://img.shields.io/badge/HF%20Model-liars--bar--qwen3.5--9b-yellow)](https://huggingface.co/FINTERIGION/liars-bar-qwen3.5-9b)

**English | [简体中文](README_zh.md)**

- **Live Demo (ZeroGPU)**: [FINTERIGION/liars-bar-demo](https://huggingface.co/spaces/FINTERIGION/liars-bar-demo)
- **Model Card (`adaptive_v6` LoRA-RL)**: [FINTERIGION/liars-bar-qwen3.5-9b](https://huggingface.co/FINTERIGION/liars-bar-qwen3.5-9b)

A 4-player imperfect-information card game (**Liar's Bar**) research and evaluation platform: deterministic rule engine, rule-based opponents, self-play data pipeline, classifier baseline, `Qwen/Qwen3.5-9B` LoRA-SFT / RS / RL training and paired evaluation, plus a Gradio human-vs-AI UI and Hugging Face ZeroGPU demo.

## Documentation & Releases

- **Experiment Reports**: [v1–v6 Evolution](docs/experiment_evolution_report_v1_to_v6.md) · [v3](docs/formal_experiment_results.md) · [v4](docs/formal_experiment_results_v4.md) · [v6](docs/formal_experiment_results_v6.md)
- **Dataset Releases**: [`selfplay-v3-20261114`](datasets/selfplay-v3-20261114/README.md) ([Release](https://github.com/FINTERIGION/liars-agent/releases/tag/selfplay-v3-20261114)) · [`adaptive-v5-20261130`](datasets/adaptive-v5-20261130/README.md) ([Release](https://github.com/FINTERIGION/liars-agent/releases/tag/adaptive-v5-20261130))
- **Legacy Examples**: [examples/README.md](examples/README.md) (simulated artifacts only, not experimental results)

## Game Rules (`liars_bar_research_v2`)

- **Deck**: 6 each of Q / K / A + 2 JOKERs (20 cards). Each round deals 5 cards per surviving player and picks one target rank (Q/K/A); JOKER is wild.
- **Actions**: Play 1–3 cards face down claiming the target rank, or challenge the latest play only. Emptying your hand exits the current round; if only the current player still holds cards, challenging is forced.
- **Revolver**: 6 chambers, 1 live bullet per player (fixed for the match). Failed bluff or wrong challenge takes 1 shot; lethal probability after `k` shots is `1/(6-k)`. Last survivor wins.
- **Information Isolation**: Players see only their own hand, current-round plays, target rank, public actions, card/shot counts, and challenge resolutions. Full ground-truth replay unlocks only after game over.

Rules are fixed in [src/liars_agent/engine/state.py](src/liars_agent/engine/state.py) and documented in [configs/rules_default.yaml](configs/rules_default.yaml).

## Quick Start

Requires Python 3.10+ (verified on Python 3.13, Tinker 0.39, Gradio 6).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[full]'
python -m unittest discover -s tests -v
```

Run an offline smoke pipeline (no credentials, no paid API calls):

```bash
python scripts/run_full_pipeline.py --stage local --smoke \
  --output-dir outputs/runs/local_check
```

Launch the local Gradio human-vs-AI UI (offline with rule bots by default):

```bash
python -m liars_agent.ui.app --port 7860
# Optionally load a run's classifier/model config:
python -m liars_agent.ui.app --port 7860 \
  --model-config outputs/runs/experiment/ui_models.yaml
```

## Training & Evaluation Pipeline

Paid Tinker stages require `tinker auth login` (or `TINKER_API_KEY`). Use [configs/sft_qwen35_9b_lora.yaml](configs/sft_qwen35_9b_lora.yaml) or versioned configs in `configs/` (e.g., `v4`/`v5`/`v6`).

```bash
python scripts/run_full_pipeline.py --stage data --output-dir outputs/runs/experiment
python scripts/run_full_pipeline.py --stage estimate --output-dir outputs/runs/experiment
python scripts/run_full_pipeline.py --stage preflight --output-dir outputs/runs/experiment
python scripts/run_full_pipeline.py --stage sft_trial --max-train-steps 5 --output-dir outputs/runs/experiment
python scripts/run_full_pipeline.py --stage all --output-dir outputs/runs/experiment
```

Available `--stage` values: `all`, `local`, `data`, `estimate`, `estimate_trial`, `sft`, `sft_trial`, `rs`, `rl`, `rl_v2`, `evaluate`, `endgame_evaluate`, `figures`, `preflight`. All paid calls share the budget ledger at `outputs/budget_usage.jsonl` and never fabricate model results without valid credentials/checkpoints.

For local Hugging Face ZeroGPU Space staging/deployment, see [scripts/deploy_hf_space.py](scripts/deploy_hf_space.py) and [spaces/zerogpu_demo/](spaces/zerogpu_demo/).

## Repository Layout

| Path | Description |
| --- | --- |
| `src/liars_agent/` | Rule engine, agents, prompt contracts, training/eval pipelines, UI |
| `configs/` | Experiment, opponent-pool, rule-spec, and HF demo configs |
| `scripts/` | Pipeline entrypoint, dataset refinement/audit, Space deploy helpers |
| `datasets/` | Release download notes and SHA-256 manifests |
| `results/` | Archived experiment outputs (`v3`, `v4`, `v5`, `v6`) |
| `docs/` | Formal reports, validation records, and figures |
| `spaces/` | Hugging Face ZeroGPU Gradio Space template |

## Authors & License

Xi Rao — [@ReXeno56](https://github.com/ReXeno56); Yuchao Feng — [@FINTERIGION](https://github.com/FINTERIGION); Boyan Zhou — [@luckydrag0n](https://github.com/luckydrag0n).

Licensed under [Apache License 2.0](LICENSE). For academic research and AI decision evaluation only; not affiliated with any commercial game developer.
