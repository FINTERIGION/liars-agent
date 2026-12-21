---
title: Liar's Bar AI (Qwen3.5-9B v6 RL)
emoji: 🃏
colorFrom: indigo
colorTo: red
sdk: gradio
sdk_version: 6.33.0
python_version: 3.11
app_file: app.py
suggested_hardware: zero-a10g
models:
  - FINTERIGION/liars-bar-qwen3.5-9b
---

# 🃏 Liar's Bar AI — Qwen3.5-9B (`adaptive_v6` RL) ZeroGPU Demo

[![Model Card](https://img.shields.io/badge/HF%20Model-liars--bar--qwen3.5--9b-yellow)](https://huggingface.co/FINTERIGION/liars-bar-qwen3.5-9b)
[![GitHub](https://img.shields.io/badge/GitHub-FINTERIGION%2Fliars--agent-181717?logo=github)](https://github.com/FINTERIGION/liars-agent)

- **Model Card**: [`FINTERIGION/liars-bar-qwen3.5-9b`](https://huggingface.co/FINTERIGION/liars-bar-qwen3.5-9b)
- **Source Code & Training Pipeline**: [`FINTERIGION/liars-agent`](https://github.com/FINTERIGION/liars-agent)

Play 4-player **Liar's Bar (骗子酒馆)** against a single persona-conditioned **`Qwen/Qwen3.5-9B`** LoRA-RL adapter ([`FINTERIGION/liars-bar-qwen3.5-9b`](https://huggingface.co/FINTERIGION/liars-bar-qwen3.5-9b)).

## Features
- **Interactive Tavern Table & Bilingual UI (中文 / English)**: Click 1–3 cards directly from your hand to play face-down, use the dedicated **Challenge** button, see live showdown/Russian Roulette flash banners, and switch instantly between Chinese and English.
- **Single adapter, 4 distinct playstyles**: `tempo_clearer` (节奏清牌流), `mixed_bluffer` (真假混打流), `adaptive_hunter` (鹰眼反制流), `balanced_companion` (均衡陪玩流), plus **Blind-Box** hidden-persona tables and **Situational** mid-game style switching.
- **ZeroGPU Quota Friendly**: Public visitors run on their own Hugging Face ZeroGPU quota (log in for free daily quota or PRO 8× quota & priority), or click **Duplicate this Space** to host an independent copy. Includes a **0-GPU Fast Rule Bots** table preset for instant warm-up.
- **Visual Post-Game Replay**: Strict information isolation during gameplay; after game over, step through every turn's true hands, revolver lethal chambers, inline bluff probability gauge (`p_bluff`), and Blind-Box persona reveal cards.
