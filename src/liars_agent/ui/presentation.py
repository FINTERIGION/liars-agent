"""Single source of truth for Gradio UI modern dark-slate theme, CSS, bilingual copy,
zero-lag client-side hand widget, and HTML renderers — aligned with the multiplayer WebUI style.

Deliberately avoids top-level imports of heavy frameworks (gradio, torch,
transformers, peft, tinker, pydantic) to preserve cold-start import isolation.
"""

from __future__ import annotations

import html
import json
from typing import Any, Sequence

from liars_agent.engine.types import are_cards_truthful, is_card_truthful
from liars_agent.ui.common import AGENT_LABELS, extract_v6_persona_chains

LANG_CHOICES: list[tuple[str, str]] = [("中文", "zh"), ("English", "en")]


def normalize_lang(lang: str | None) -> str:
    """Normalize language selector value to 'zh' or 'en'."""
    raw = str(lang or "zh").strip().lower()
    if raw in ("en", "english"):
        return "en"
    return "zh"


AGENT_LABELS_EN: dict[str, str] = {
    "human": "Human Player",
    "human_player": "Human Player",
    "honest_conservative": "Honest Conservative (Rule Bot)",
    "aggressive_bluffer": "Aggressive Bluffer (Rule Bot)",
    "card_counter": "Card Counter (Rule Bot)",
    "paranoid_hunter": "Paranoid Hunter (Rule Bot)",
    "chameleon_adaptive": "Chameleon Adaptive (Rule Bot)",
    "small_classifier": "Small Classifier (ML · 0 GPU)",
    "qwen35_9b_zero_shot": "Qwen3.5-9B Zero-Shot",
    "qwen35_9b_lora_sft": "Qwen3.5-9B LoRA-SFT",
    "qwen35_9b_lora_sft_blind_box": "Qwen3.5-9B SFT Blind-Box (Hidden Persona)",
    "qwen35_9b_lora_rs": "Qwen3.5-9B LoRA-RS",
    "qwen35_9b_lora_rl": "Qwen3.5-9B LoRA-RL",
    "qwen35_9b_lora_rl_v2": "Qwen3.5-9B LoRA-RL v2",
    "qwen35_9b_lora_rl_blind_box": "Qwen3.5-9B Blind-Box AI (Hidden Persona)",
    "qwen35_9b_lora_rl_situational": "Qwen3.5-9B Situational Switcher AI",
    "qwen35_9b_lora_rl_tempo_clearer": "Qwen3.5-9B Tempo Clearer AI",
    "qwen35_9b_lora_rl_mixed_bluffer": "Qwen3.5-9B Mixed Bluffer AI",
    "qwen35_9b_lora_rl_adaptive_hunter": "Qwen3.5-9B Adaptive Hunter AI",
    "qwen35_9b_lora_rl_balanced_companion": "Qwen3.5-9B Balanced Companion AI",
}

PERSONA_META: dict[str, dict[str, str]] = {
    "tempo_clearer": {
        "icon": "⚡",
        "accent": "#38bdf8",
        "bg": "rgba(14, 116, 144, 0.22)",
        "zh_name": "节奏清牌流",
        "en_name": "Tempo Clearer",
        "zh_desc": "高节奏 2~3 张清牌施压，善用全真清牌制造强制质疑陷阱。",
        "en_desc": "Fast 2–3 card tempo pressure; sets forced-challenge traps with truthful clears.",
    },
    "mixed_bluffer": {
        "icon": "🎭",
        "accent": "#c084fc",
        "bg": "rgba(126, 34, 206, 0.22)",
        "zh_name": "真假混打流",
        "en_name": "Mixed Bluffer",
        "zh_desc": "1/2/3 张全频段真假掺打，令对手难以凭张数反推虚实。",
        "en_desc": "Mixes truth and bluffs across 1–3 card plays so count alone never gives it away.",
    },
    "adaptive_hunter": {
        "icon": "🦅",
        "accent": "#f97316",
        "bg": "rgba(194, 65, 12, 0.22)",
        "zh_name": "鹰眼反制流",
        "en_name": "Adaptive Hunter",
        "zh_desc": "敏锐捕捉对手高风险诈唬与异常节奏，精准出击质疑反制。",
        "en_desc": "Reads opponent rhythm and punishes suspicious claims with sharp challenges.",
    },
    "balanced_companion": {
        "icon": "⚖️",
        "accent": "#10b981",
        "bg": "rgba(6, 95, 70, 0.26)",
        "zh_name": "均衡陪玩流",
        "en_name": "Balanced Companion",
        "zh_desc": "攻守平衡、稳健多变，兼具博弈强度与自然交互手感。",
        "en_desc": "Well-rounded offense and defense with natural, engaging table play.",
    },
}


def agent_label_i18n(name: str, lang: str = "zh") -> str:
    """Return localized display label for an agent spec."""
    if normalize_lang(lang) == "en":
        return AGENT_LABELS_EN.get(name, AGENT_LABELS.get(name, name))
    return AGENT_LABELS.get(name, name)


def persona_display_name(persona_id: str, lang: str = "zh") -> str:
    meta = PERSONA_META.get(persona_id)
    if meta:
        return meta["en_name"] if normalize_lang(lang) == "en" else meta["zh_name"]
    return persona_id


def ui_text(lang: str = "zh") -> dict[str, str]:
    """Return concise bilingual UI chrome strings."""
    if normalize_lang(lang) == "en":
        return {
            "lang_label": "Language",
            "guide_accordion": "📖 Rules, 4 Personas & ZeroGPU Tips",
            "start_btn": "🎮 Start Game",
            "play_again_btn": "🔄 Play Again",
            "preset_blindbox": "Blind-Box (3× RL)",
            "preset_mixed_sft": "Mixed (RL+SFT+Bot)",
            "preset_mixed_nosft": "Mixed (RL+Bots)",
            "preset_hard_multi": "Hard (RL+RLv2+SFT)",
            "preset_hard_trio": "3-Persona Table",
            "preset_hard_3rl": "Hard (3× RL)",
            "preset_rule": "Rule Bots (0 GPU)",
            "setup_accordion": "⚙️ Customize Seats & Settings",
            "temp_label": "Policy Creativity (Temperature)",
            "random_seat_label": "Randomize all 4 seats at start",
            "research_accordion": "🔬 Research Debug Options",
            "belief_head_label": (
                "Enable legacy dual-head bluff classifier (off by default; ~3× slower, research comparison only)"
            ),
            "debug_seed_label": "Debug: fixed seed",
            "seed_label": "Seed",
            "resume_btn": "🔄 Continue AI Turns",
            "legacy_accordion": "📋 List Action Mode (Legacy)",
            "legacy_radio_label": "Legal Actions",
            "legacy_submit_btn": "✅ Submit Action",
            "replay_accordion": "📜 Post-Game Replay (True Hands, Bullets, p_bluff & Personas)",
            "replay_first": "⏮",
            "replay_prev": "◀ Prev",
            "replay_next": "Next ▶",
            "replay_last": "⏭",
            "replay_slider_label": "Replay Step",
            "replay_inspect_btn": "Inspect",
            "replay_raw_accordion": "Raw Step JSON & Behavioral Profiles",
            "replay_json_label": "Step Data & Ground Truth",
            "profile_json_label": "Behavioral Profile & Replay Verification",
            "log_accordion": "📊 Local Human Game Stats",
            "raw_obs_accordion": "🔧 Raw Observation JSON",
            "raw_obs_label": "Current Player View / Outcome",
            "seat_human_choice": "Human Player (human)",
            "err_start_first": "Please start a game first.",
            "err_not_active": "There is no active game.",
            "err_human_turn": "It is already your turn.",
            "err_no_cards_selected": "Select 1 to 3 cards from your hand first.",
            "err_cannot_challenge": "Challenge is not legal right now.",
            "err_replay_locked": "Full replay unlocks after the game finishes.",
        }
    return {
        "lang_label": "语言",
        "guide_accordion": "📖 规则速览、4 大牌风与 ZeroGPU 说明",
        "start_btn": "🎮 开始对局",
        "play_again_btn": "🔄 再来一局",
        "preset_blindbox": "盲盒陪玩桌",
        "preset_mixed_sft": "综合体验桌",
        "preset_mixed_nosft": "人机混搭桌",
        "preset_hard_multi": "强模型高压桌",
        "preset_hard_trio": "三牌风对照桌",
        "preset_hard_3rl": "强模型高压桌",
        "preset_rule": "纯规则桌 (0 GPU)",
        "setup_accordion": "⚙️ 自定义座位与参数",
        "temp_label": "策略多变度（温度）",
        "random_seat_label": "开局随机打乱 4 个座位",
        "research_accordion": "🔬 科研调试选项",
        "belief_head_label": (
            "启用旧版独立二分类信念头打分（默认关闭极速直出内联 p_bluff；开启后速度变慢约 3 倍）"
        ),
        "debug_seed_label": "调试：固定环境种子",
        "seed_label": "调试种子",
        "resume_btn": "🔄 继续 AI 回合",
        "legacy_accordion": "📋 列表出牌模式（旧版兼容）",
        "legacy_radio_label": "你的合法动作（单选后点击提交）",
        "legacy_submit_btn": "✅ 提交动作",
        "replay_accordion": "📜 终局全量复盘（底牌、实弹位置、AI 信念概率与盲盒牌风）",
        "replay_first": "⏮",
        "replay_prev": "◀ 上一步",
        "replay_next": "下一步 ▶",
        "replay_last": "⏭",
        "replay_slider_label": "复盘步骤",
        "replay_inspect_btn": "查看",
        "replay_raw_accordion": "展开原始复盘 JSON 与行为画像",
        "replay_json_label": "终局复盘：动作说明、概率来源与事后真值",
        "profile_json_label": "本局行为画像与回放校验",
        "log_accordion": "📊 本地真人战绩统计",
        "raw_obs_accordion": "🔧 原始玩家观测 JSON",
        "raw_obs_label": "当前玩家视图 / 结局",
        "seat_human_choice": "真人玩家 (human)",
        "err_start_first": "请先开始对局。",
        "err_not_active": "当前没有进行中的对局。",
        "err_human_turn": "当前已轮到真人行动。",
        "err_no_cards_selected": "请先点击选择 1~3 张手牌。",
        "err_cannot_challenge": "当前局面无法发起质疑。",
        "err_replay_locked": "对局结束后开放完整决策复盘。",
    }


# Visual system directly aligned with src/liars_agent/ui/static/styles.css
UI_CUSTOM_CSS = """
:root, .dark, body, .gradio-container {
  --lb-bg: #0b1120;
  --lb-surface: #111827;
  --lb-surface-2: #1e293b;
  --lb-border: #334155;
  --lb-text: #f8fafc;
  --lb-muted: #94a3b8;
  --lb-primary: #2563eb;
  --lb-primary-hover: #1d4ed8;
  --lb-danger: #dc2626;
  --lb-danger-hover: #b91c1c;
  --lb-warn: #d97706;
  --lb-ok: #10b981;
  --lb-accent: #38bdf8;
  --lb-gold: #fde047;
  --body-background-fill: #0b1120 !important;
  --background-fill-primary: #111827 !important;
  --background-fill-secondary: #1e293b !important;
  --border-color-primary: #334155 !important;
  --body-text-color: #f8fafc !important;
  --body-text-color-subdued: #94a3b8 !important;
  --block-background-fill: rgba(17, 24, 39, 0.92) !important;
  --block-border-color: #334155 !important;
  --block-label-text-color: #cbd5e1 !important;
  --block-title-text-color: #e2e8f0 !important;
  --input-background-fill: #1e293b !important;
  --input-border-color: #475569 !important;
  --button-secondary-background-fill: #1e293b !important;
  --button-secondary-background-fill-hover: #334155 !important;
  --button-secondary-border-color: #475569 !important;
  --button-secondary-text-color: #e2e8f0 !important;
  color-scheme: dark !important;
}

body {
  background: radial-gradient(circle at top, #172554 0%, #0b1120 52%) !important;
  color: #f8fafc !important;
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}

.gradio-container {
  max-width: 1080px !important;
  margin: 0 auto !important;
  padding: 16px 16px 40px !important;
  background: transparent !important;
}

/* Compact language switcher */
.lb-lang-toggle {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
}
.lb-lang-toggle .wrap {
  justify-content: flex-end !important;
  gap: 6px !important;
}

/* Clean setup & preset bar */
.lb-preset-bar {
  align-items: center !important;
  gap: 8px !important;
}
.lb-preset-btn button, button.lb-preset-btn {
  border-radius: 8px !important;
  font-size: 12.5px !important;
  font-weight: 600 !important;
  padding: 6px 11px !important;
  transition: background 0.15s ease, border-color 0.15s ease !important;
}
.lb-start-btn button, button.lb-start-btn {
  border-radius: 8px !important;
  font-size: 14px !important;
  font-weight: 600 !important;
  padding: 8px 16px !important;
  background: #2563eb !important;
  border: 1px solid #3b82f6 !important;
  color: #fff !important;
}
.lb-start-btn button:hover, button.lb-start-btn:hover {
  background: #1d4ed8 !important;
}

/* Contextual Resume / Rematch Bar */
.lb-resume-btn button, button.lb-resume-btn {
  border-radius: 8px !important;
  font-size: 14px !important;
  font-weight: 600 !important;
  background: #d97706 !important;
  border: 1px solid #f59e0b !important;
  color: #fff !important;
}
.lb-rematch-btn button, button.lb-rematch-btn {
  border-radius: 8px !important;
  font-size: 14px !important;
  font-weight: 600 !important;
  background: #2563eb !important;
  border: 1px solid #3b82f6 !important;
  color: #fff !important;
}

/* Shared Multiplayer WebUI Classes */
.lb-mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
.lb-muted {
  color: #94a3b8;
  font-size: 13px;
}
.lb-topbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  padding-bottom: 12px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.2);
}
.lb-brand {
  display: flex;
  align-items: center;
  gap: 10px;
}
.lb-brand-icon {
  font-size: 26px;
  line-height: 1;
}
.lb-brand-title {
  font-size: 19px;
  font-weight: 800;
  color: #f8fafc;
  letter-spacing: 0.2px;
}
.lb-brand-sub {
  font-size: 12px;
  color: #94a3b8;
  margin-top: 2px;
}
.lb-links {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.lb-link-pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 600;
  background: #1e293b;
  border: 1px solid #334155;
  color: #cbd5e1 !important;
  text-decoration: none !important;
}
.lb-link-pill:hover {
  background: #334155;
  color: #f8fafc !important;
}

.lb-card-box {
  background: rgba(17, 24, 39, 0.92);
  border: 1px solid #334155;
  border-radius: 12px;
  padding: 15px 16px;
}
.lb-pill {
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  background: #1e293b;
  color: #e2e8f0;
}
.lb-pill-me { background: #2563eb; color: #fff; }
.lb-pill-turn { background: #0284c7; color: #fff; }
.lb-pill-ok { background: #065f46; color: #d1fae5; }
.lb-pill-dead { background: #991b1b; color: #fecaca; }
.lb-pill-muted { background: #334155; color: #cbd5e1; }

.lb-game-banner {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  padding: 12px 16px;
  border-radius: 12px;
  background: #1e293b;
  border: 1px solid #475569;
  color: #f8fafc;
}
.lb-banner-my-turn { background: #1d4ed8; border-color: #60a5fa; }
.lb-banner-paused { background: #78350f; border-color: #f59e0b; }
.lb-banner-dead { background: #450a0a; border-color: #dc2626; }
.lb-banner-ok { background: #064e3b; border-color: #34d399; }
.lb-banner-text { font-size: 15px; font-weight: 700; }
.lb-game-meta { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 13px; color: #e2e8f0; }
.lb-target-chip { background: rgba(0, 0, 0, 0.32); padding: 4px 10px; border-radius: 999px; }
.lb-target-chip strong { color: #fde047; font-size: 15px; }

.lb-resolution-flash {
  margin-top: 10px;
  padding: 10px 14px;
  border-radius: 10px;
  background: linear-gradient(90deg, rgba(124, 45, 18, 0.92), rgba(30, 41, 59, 0.95));
  border: 1.5px solid #fb923c;
  font-size: 13.5px;
  font-weight: 600;
  color: #fff7ed;
}

.lb-seats-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(225px, 1fr));
  gap: 12px;
  margin-top: 12px;
}
.lb-seat-card {
  background: #1e293b;
  border: 2px solid #334155;
  border-radius: 12px;
  padding: 13px;
  display: flex;
  flex-direction: column;
  gap: 7px;
  color: #f8fafc;
}
.lb-seat-turn {
  border-color: #38bdf8;
  box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35);
}
.lb-seat-winner {
  border-color: #10b981;
}
.lb-seat-dead {
  background: #1c1917;
  border-color: #7f1d1d;
  opacity: 0.72;
}
.lb-seat-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.lb-seat-tags { display: flex; gap: 4px; flex-wrap: wrap; }
.lb-seat-name { font-size: 14px; font-weight: 700; color: #f8fafc; word-break: break-word; }
.lb-seat-stat { font-size: 13px; color: #e2e8f0; }
.lb-seat-note { font-size: 12px; color: #93c5fd; }
.lb-chamber-hit { color: #ef4444; }
.lb-chamber-empty { color: #64748b; }

.lb-claim-box {
  margin-top: 12px;
  padding: 12px 15px;
  border-radius: 12px;
  background: #172554;
  border: 1.5px solid #3b82f6;
  font-size: 14px;
  color: #f8fafc;
}
.lb-claim-empty {
  background: #1e293b;
  border: 1px dashed #475569;
  color: #94a3b8;
}
.lb-claim-highlight { color: #fde047; font-weight: 800; }
.lb-claim-forced { margin-top: 6px; color: #fecaca; font-weight: 700; font-size: 13px; }

/* Zero-Lag Client-Side Hand Console (exact multiplayer WebUI styles) */
.lb-hand-root .lb-hand-card {
  background: rgba(17, 24, 39, 0.92);
  border: 1px solid #334155;
  border-radius: 12px;
  padding: 15px 16px;
  display: flex;
  flex-direction: column;
  gap: 12px;
  color: #f8fafc;
}
.lb-hand-root .lb-hand-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
.lb-hand-root .lb-hand-title {
  font-size: 15px;
  font-weight: 700;
  color: #f8fafc;
}
.lb-hand-root .lb-hand-hint {
  color: #94a3b8;
  font-size: 13px;
  margin-left: 6px;
}
.lb-hand-root .lb-hand-actions {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}
.lb-hand-root .lb-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  border: none;
  border-radius: 8px;
  padding: 9px 15px;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
  color: #fff;
  transition: transform 0.06s ease, opacity 0.12s ease, background 0.12s ease;
}
.lb-hand-root .lb-btn:active:not(:disabled) { transform: translateY(1px); }
.lb-hand-root .lb-btn:disabled { opacity: 0.42; cursor: not-allowed; }
.lb-hand-root .lb-btn-primary { background: #2563eb; }
.lb-hand-root .lb-btn-primary:hover:not(:disabled) { background: #1d4ed8; }
.lb-hand-root .lb-btn-danger { background: #dc2626; }
.lb-hand-root .lb-btn-danger:hover:not(:disabled) { background: #b91c1c; }

.lb-hand-root .lb-cards-row {
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
  min-height: 82px;
  align-items: center;
}
.lb-hand-root .lb-card-tile {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  min-width: 74px;
  padding: 11px 12px;
  border-radius: 11px;
  border: 2px solid #71717a;
  background: #27272a;
  color: #f4f4f5;
  cursor: pointer;
  user-select: none;
  transition: transform 0.1s ease, border-color 0.1s ease, box-shadow 0.1s ease;
}
.lb-hand-root .lb-card-tile.card-joker {
  background: #3b0764;
  border-color: #c084fc;
  color: #f3e8ff;
}
.lb-hand-root .lb-card-tile.card-truth {
  background: #064e3b;
  border-color: #34d399;
  color: #ecfdf5;
}
.lb-hand-root .lb-card-tile:hover:not(:disabled) {
  transform: translateY(-3px);
}
.lb-hand-root .lb-card-tile.card-selected,
.lb-hand-root .lb-card-tile.lb-card-selected {
  transform: translateY(-7px);
  border-color: #fde047;
  box-shadow: 0 8px 18px rgba(253, 224, 71, 0.25);
}
.lb-hand-root .lb-card-tile:disabled {
  opacity: 0.68;
  cursor: default;
}
.lb-hand-root .lb-card-rank {
  font-size: 20px;
  font-weight: 800;
  line-height: 1.1;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
.lb-hand-root .lb-card-badge {
  font-size: 11px;
  margin-top: 4px;
  opacity: 0.92;
}
.lb-hand-root .lb-played-strip {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  padding-top: 8px;
  border-top: 1px solid rgba(148, 163, 184, 0.16);
}
.lb-hand-root .lb-played-chip {
  padding: 2px 8px;
  border-radius: 6px;
  font-size: 12px;
  background: #1e293b;
  border: 1px solid #475569;
  color: #cbd5e1;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
.lb-hand-root .lb-inline-toast {
  font-size: 12px;
  color: #fca5a5;
  font-weight: 600;
}

/* 2-Column Public Logs */
.lb-grid-2 {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
  gap: 12px;
}
.lb-log-title {
  font-size: 13.5px;
  font-weight: 700;
  color: #94a3b8;
  margin-bottom: 6px;
}
.lb-event-list {
  margin: 4px 0 0 18px;
  padding: 0;
  font-size: 13px;
  color: #e2e8f0;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
"""

HAND_WIDGET_HTML_TEMPLATE = '<div class="lb-hand-root"></div>'

# 100% pure client-side JS: 0ms instant card toggling, single server call on Play / Challenge!
HAND_WIDGET_JS = r"""
const CARD_ORDER = { Q: 0, K: 1, A: 2, JOKER: 3 };
let state = {};
let selected = new Set();
let lastTurnKey = '';
let submitting = false;
let submittingTimer = null;
let toastMsg = '';
let toastTimer = null;

function parsePayload() {
  try {
    const raw = props.value;
    if (typeof raw === 'string' && raw.trim()) return JSON.parse(raw);
    if (raw && typeof raw === 'object') return raw;
  } catch (err) {
    console.error('Failed to parse hand widget payload:', err);
  }
  return { status: 'idle', lang: 'zh' };
}

function isTruth(card, targetRank) {
  return card === 'JOKER' || card === targetRank;
}

function sortCards(cards) {
  return [...cards].sort((a, b) => (CARD_ORDER[a] ?? 99) - (CARD_ORDER[b] ?? 99));
}

function findPlayAction(legalPlays, pickedCards) {
  if (!Array.isArray(legalPlays) || pickedCards.length < 1 || pickedCards.length > 3) return null;
  const sorted = sortCards(pickedCards);
  for (const act of legalPlays) {
    const c = act.cards || [];
    if (c.length !== sorted.length) continue;
    let ok = true;
    for (let i = 0; i < sorted.length; i++) {
      if (c[i] !== sorted[i]) { ok = false; break; }
    }
    if (ok) return act;
  }
  return null;
}

function flashToast(msg) {
  toastMsg = msg;
  if (toastTimer) clearTimeout(toastTimer);
  render();
  toastTimer = setTimeout(() => {
    toastMsg = '';
    render();
  }, 1800);
}

function beginSubmit(actionId, en) {
  submitting = true;
  if (submittingTimer) clearTimeout(submittingTimer);
  submittingTimer = setTimeout(() => {
    if (submitting) {
      submitting = false;
      flashToast(en ? 'Action timed out or failed — please retry.' : '提交超时或失败，请重试。');
    }
  }, 12000);
  render();
  trigger('hand_action', { action_id: actionId });
}

function render() {
  const root = element.querySelector('.lb-hand-root') || element;
  const s = state || {};
  const en = s.lang === 'en';
  root.replaceChildren();

  if (!s.status || s.status === 'idle') {
    return;
  }

  // 4-AI spectate mode or finished: keep hand area clean & minimal
  if (s.human_seat === null || s.human_seat === undefined) {
    if (!s.is_game_over) {
      const box = document.createElement('div');
      box.className = 'lb-hand-card';
      const p = document.createElement('div');
      p.className = 'lb-muted';
      p.textContent = en
        ? '👀 4-AI Spectate Mode — watching AI agents play.'
        : '👀 4-AI 观战模式 — 正在观看 AI 同桌博弈。';
      box.appendChild(p);
      root.appendChild(box);
    }
    return;
  }

  if (s.is_game_over) {
    return;
  }

  const ownHand = Array.isArray(s.own_hand) ? s.own_hand : [];
  const targetRank = s.target_rank || 'A';
  const canAct = Boolean(s.can_act) && !submitting;
  const canPlay = canAct && Boolean(s.can_play);
  const canChallenge = canAct && Boolean(s.can_challenge) && Boolean(s.challenge_action_id);
  const forced = Boolean(s.forced_challenge);

  // Drop out-of-range selections safely
  const validSel = [...selected].filter((i) => i >= 0 && i < ownHand.length).sort((a, b) => a - b);
  selected = new Set(validSel);

  const card = document.createElement('div');
  card.className = 'lb-hand-card';

  // Header row (title + hint on left, Play + Challenge buttons on right)
  const header = document.createElement('div');
  header.className = 'lb-hand-header';

  const left = document.createElement('div');
  const titleEl = document.createElement('strong');
  titleEl.className = 'lb-hand-title';
  titleEl.textContent = en
    ? `Your Hand (Seat ${s.human_seat} · ${ownHand.length} card${ownHand.length === 1 ? '' : 's'})`
    : `你的手牌（Seat ${s.human_seat} · ${ownHand.length} 张）`;

  const hintEl = document.createElement('span');
  hintEl.className = 'lb-hand-hint';
  if (!s.alive) {
    hintEl.textContent = en ? '· Eliminated' : '· 已淘汰';
  } else if (ownHand.length === 0) {
    hintEl.textContent = en ? '· Hand empty this round' : '· 本小局已清空手牌';
  } else if (submitting) {
    hintEl.textContent = en ? '· Submitting…' : '· 正在提交…';
  } else if (forced && canAct) {
    hintEl.textContent = en ? '· Forced challenge required' : '· 本回合必须强制质疑';
  } else if (canPlay) {
    hintEl.textContent = en ? '· Click 1–3 cards to play' : '· 点击选择 1~3 张牌打出';
  } else if (s.status === 'paused_step_limit' || s.status === 'paused_ai') {
    hintEl.textContent = en ? '· AI paused' : '· AI 回合已暂停';
  } else {
    hintEl.textContent = en ? '· Waiting for AI…' : '· 等待 AI 行动…';
  }
  left.append(titleEl, hintEl);

  if (toastMsg) {
    const tEl = document.createElement('span');
    tEl.className = 'lb-inline-toast';
    tEl.textContent = `  ${toastMsg}`;
    left.appendChild(tEl);
  }

  const actions = document.createElement('div');
  actions.className = 'lb-hand-actions';

  const pickedCards = validSel.map((i) => ownHand[i]);
  const matchedPlay = canPlay ? findPlayAction(s.legal_play_actions, pickedCards) : null;

  const playBtn = document.createElement('button');
  playBtn.type = 'button';
  playBtn.className = 'lb-btn lb-btn-primary';
  if (matchedPlay) {
    const allTruth = pickedCards.every((c) => isTruth(c, targetRank));
    playBtn.disabled = false;
    playBtn.textContent = en
      ? `🃏 Play ${pickedCards.length} (${allTruth ? 'Truth' : 'Bluff'})`
      : `🃏 打出 ${pickedCards.length} 张（${allTruth ? '全真' : '诈唬'}）`;
  } else {
    playBtn.disabled = true;
    playBtn.textContent = en ? '🃏 Play Selected' : '🃏 打出所选牌';
  }
  playBtn.addEventListener('click', () => {
    if (!matchedPlay || submitting) return;
    beginSubmit(matchedPlay.action_id, en);
  });

  const chalBtn = document.createElement('button');
  chalBtn.type = 'button';
  chalBtn.className = 'lb-btn lb-btn-danger';
  chalBtn.disabled = !canChallenge;
  if (forced) {
    chalBtn.textContent = en ? '⚠️ Forced Challenge' : '⚠️ 强制质疑';
  } else if (s.last_claim && canChallenge) {
    chalBtn.textContent = en
      ? `🎯 Challenge S${s.last_claim.claimer_seat}`
      : `🎯 质疑 Seat ${s.last_claim.claimer_seat}`;
  } else {
    chalBtn.textContent = en ? '🎯 Challenge' : '🎯 质疑上家';
  }
  chalBtn.addEventListener('click', () => {
    if (!canChallenge || submitting) return;
    beginSubmit(s.challenge_action_id, en);
  });

  actions.append(playBtn, chalBtn);
  header.append(left, actions);
  card.appendChild(header);

  // Cards row (0ms instant client-side toggle!)
  const cardsRow = document.createElement('div');
  cardsRow.className = 'lb-cards-row';
  if (ownHand.length === 0) {
    const empty = document.createElement('span');
    empty.className = 'lb-muted';
    empty.textContent = s.alive
      ? (en ? '(Hand empty — waiting for round showdown)' : '（本小局手牌已打空，等待结算）')
      : (en ? '(Eliminated)' : '（已淘汰）');
    cardsRow.appendChild(empty);
  } else {
    ownHand.forEach((c, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'lb-card-tile';
      if (c === 'JOKER') btn.classList.add('card-joker');
      else if (isTruth(c, targetRank)) btn.classList.add('card-truth');
      if (selected.has(idx)) btn.classList.add('card-selected');
      btn.disabled = !canPlay;

      const rEl = document.createElement('span');
      rEl.className = 'lb-card-rank';
      rEl.textContent = c;
      const bEl = document.createElement('span');
      bEl.className = 'lb-card-badge';
      if (c === 'JOKER') bEl.textContent = en ? '★ Wild' : '★万能';
      else if (isTruth(c, targetRank)) bEl.textContent = en ? '✓ Truth' : '✓真牌';
      else bEl.textContent = en ? 'Bluff' : '假牌';

      btn.append(rEl, bEl);
      btn.addEventListener('click', () => {
        if (!canPlay) return;
        if (selected.has(idx)) {
          selected.delete(idx);
        } else {
          if (selected.size >= 3) {
            flashToast(en ? 'Max 3 cards per play.' : '每次最多选择 3 张牌。');
            return;
          }
          selected.add(idx);
        }
        render();
      });
      cardsRow.appendChild(btn);
    });
  }
  card.appendChild(cardsRow);

  // Played cards this round strip
  const playedStrip = document.createElement('div');
  playedStrip.className = 'lb-played-strip';
  const playedLbl = document.createElement('span');
  playedLbl.className = 'lb-muted';
  playedLbl.textContent = en ? 'Played this round:' : '本小局已打出：';
  playedStrip.appendChild(playedLbl);
  const played = Array.isArray(s.played_cards) ? s.played_cards : [];
  if (played.length === 0) {
    const none = document.createElement('span');
    none.className = 'lb-muted';
    none.textContent = en ? 'None' : '暂无';
    playedStrip.appendChild(none);
  } else {
    for (const c of played) {
      const chip = document.createElement('span');
      chip.className = 'lb-played-chip';
      chip.textContent = c;
      playedStrip.appendChild(chip);
    }
  }
  card.appendChild(playedStrip);

  root.appendChild(card);
}

function syncFromProps() {
  const next = parsePayload();
  const nextKey = String(next.turn_key || '');
  if (nextKey !== lastTurnKey) {
    lastTurnKey = nextKey;
    selected.clear();
  }
  if (submittingTimer) {
    clearTimeout(submittingTimer);
    submittingTimer = null;
  }
  if (toastTimer) {
    clearTimeout(toastTimer);
    toastTimer = null;
  }
  submitting = false;
  toastMsg = '';
  state = next;
  render();
}

syncFromProps();
watch('value', syncFromProps);
"""


def build_hand_widget_payload(view: dict[str, Any], lang: str = "zh") -> str:
    """Serialize strictly public + observer-own hand state to JSON for the zero-lag hand widget."""
    eff_lang = normalize_lang(lang)
    if not view or view.get("status") == "idle":
        return json.dumps({"status": "idle", "lang": eff_lang, "turn_key": "idle"}, ensure_ascii=False)

    obs = view["observation"]
    human_seat = view.get("human_seat")
    is_over = bool(view.get("is_game_over"))
    status = str(view.get("status", "active"))
    turn_seat = view.get("current_turn_seat")

    if human_seat is None:
        return json.dumps(
            {
                "status": status,
                "lang": eff_lang,
                "human_seat": None,
                "is_game_over": is_over,
                "turn_key": f"spectate:{view.get('game_id', '')}:{obs['round_id']}:{obs['step_id']}",
            },
            ensure_ascii=False,
        )

    me_pub = next((p for p in obs["players_public_status"] if int(p["seat"]) == int(human_seat)), None)
    alive = bool(me_pub["alive"]) if me_pub else True
    can_act = bool(not is_over and status == "active" and turn_seat == human_seat)
    legal_actions = obs.get("legal_actions", []) if can_act else []
    legal_plays = [
        {"action_id": a["action_id"], "cards": list(a.get("cards", []))}
        for a in legal_actions
        if a.get("action_type") == "PLAY"
    ]
    chal_action = next((a for a in legal_actions if a.get("action_type") == "CHALLENGE"), None)
    forced = bool(chal_action is not None and not legal_plays)

    payload = {
        "status": status,
        "lang": eff_lang,
        "human_seat": int(human_seat),
        "alive": alive,
        "is_game_over": is_over,
        "target_rank": obs["target_rank"],
        "own_hand": list(obs.get("own_hand", [])),
        "played_cards": list(obs.get("own_played_cards_this_round", [])),
        "can_act": can_act,
        "can_play": bool(can_act and legal_plays),
        "can_challenge": bool(can_act and chal_action is not None),
        "forced_challenge": forced,
        "legal_play_actions": legal_plays,
        "challenge_action_id": chal_action["action_id"] if chal_action else None,
        "last_claim": obs.get("last_claim"),
        "turn_key": f"{view.get('game_id', '')}:{obs['round_id']}:{obs['step_id']}:{view.get('total_logged_steps', 0)}",
    }
    return json.dumps(payload, ensure_ascii=False)


def build_ui_launch_kwargs() -> dict[str, Any]:
    """Return Gradio 6.33 launch kwargs (`theme` and `css`) as a single source of truth."""
    import gradio as gr

    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.emerald,
        neutral_hue=gr.themes.colors.slate,
        font=["system-ui", "-apple-system", "BlinkMacSystemFont", "Segoe UI", "sans-serif"],
        font_mono=["ui-monospace", "SFMono-Regular", "Menlo", "Monaco", "Consolas", "monospace"],
    ).set(
        body_background_fill="#0b1120",
        body_background_fill_dark="#0b1120",
        body_text_color="#f8fafc",
        body_text_color_dark="#f8fafc",
        body_text_color_subdued="#94a3b8",
        body_text_color_subdued_dark="#94a3b8",
        background_fill_primary="#111827",
        background_fill_primary_dark="#111827",
        background_fill_secondary="#1e293b",
        background_fill_secondary_dark="#1e293b",
        border_color_primary="#334155",
        border_color_primary_dark="#334155",
        block_background_fill="#111827",
        block_background_fill_dark="#111827",
        block_border_color="#334155",
        block_border_color_dark="#334155",
        block_label_text_color="#cbd5e1",
        block_label_text_color_dark="#cbd5e1",
        block_title_text_color="#e2e8f0",
        block_title_text_color_dark="#e2e8f0",
        input_background_fill="#1e293b",
        input_background_fill_dark="#1e293b",
        input_border_color="#475569",
        input_border_color_dark="#475569",
        button_secondary_background_fill="#1e293b",
        button_secondary_background_fill_dark="#1e293b",
        button_secondary_background_fill_hover="#334155",
        button_secondary_background_fill_hover_dark="#334155",
        button_secondary_border_color="#475569",
        button_secondary_border_color_dark="#475569",
        button_secondary_text_color="#e2e8f0",
        button_secondary_text_color_dark="#e2e8f0",
    )
    return {"theme": theme, "css": UI_CUSTOM_CSS}


def _render_revolver_dots(
    shots: int,
    max_chambers: int = 6,
    *,
    alive: bool = True,
    lethal_prob: float | None = None,
    fatal_slot: int | None = None,
    lang: str = "zh",
) -> str:
    """Render clean dot-style revolver indicator matching multiplayer WebUI.

    `fatal_slot` (1-indexed) must ONLY be passed in post-game replay rendering.
    """
    en = normalize_lang(lang) == "en"
    dots = []
    for i in range(max(1, int(max_chambers))):
        is_fatal = fatal_slot is not None and (i + 1) == int(fatal_slot)
        fired = i < shots
        if is_fatal:
            dots.append('<span style="color:#fde047;font-weight:800;">◉</span>')
        elif fired:
            dots.append('<span class="lb-chamber-hit">●</span>')
        else:
            dots.append('<span class="lb-chamber-empty">○</span>')
    prefix = "Revolver: " if en else "左轮："
    risk_html = ""
    if alive and lethal_prob is not None:
        pct = float(lethal_prob) * 100.0
        risk_html = (
            f' <span class="lb-muted">({pct:.1f}% next)</span>'
            if en
            else f' <span class="lb-muted">（下枪 {pct:.1f}%）</span>'
        )
    return f'{prefix}{"".join(dots)} <b>{shots}/{max_chambers}</b>{risk_html}'


def _render_card_chip(card: str, target_rank: str, *, compact: bool = True) -> str:
    truthful = is_card_truthful(card, target_rank)
    if card == "JOKER":
        bg, border, fg = "#3b0764", "#c084fc", "#f3e8ff"
    elif truthful:
        bg, border, fg = "#064e3b", "#34d399", "#ecfdf5"
    else:
        bg, border, fg = "#27272a", "#71717a", "#f4f4f5"
    badge = "★" if card == "JOKER" else ("✓" if truthful else "")
    pad = "2px 7px" if compact else "5px 9px"
    return (
        f'<span class="lb-mono" style="display:inline-flex;align-items:center;gap:3px;'
        f'padding:{pad};border-radius:6px;border:1.5px solid {border};background:{bg};color:{fg};'
        f'font-size:12px;font-weight:700;">{html.escape(card)}'
        + (f'<span style="font-size:10px;opacity:0.9;">{badge}</span>' if badge else "")
        + "</span>"
    )


def render_hero_html(
    lang: str = "zh",
    *,
    base_model_id: str | None = None,
    adapter_repo_id: str | None = None,
    is_hf_demo: bool = False,
    has_log: bool = False,
) -> str:
    """Render sleek minimalist topbar aligned with multiplayer WebUI `.topbar`."""
    en = normalize_lang(lang) == "en"
    links = []
    if adapter_repo_id:
        safe_repo = html.escape(adapter_repo_id)
        links.append(
            f'<a class="lb-link-pill" href="https://huggingface.co/{safe_repo}" target="_blank" rel="noopener">'
            f'🤗 {safe_repo}</a>'
        )
    links.append(
        '<a class="lb-link-pill" href="https://github.com/FINTERIGION/liars-agent" target="_blank" rel="noopener">'
        'GitHub</a>'
    )
    if en:
        title = "Liar's Bar AI"
        sub = (
            f"{html.escape(base_model_id or 'Qwen3.5-9B')} LoRA-RL · 4 Personas, Blind-Box & Full Replay (ZeroGPU)"
            if is_hf_demo
            else "4-Player Bluffing Arena & Post-Game Replay" + (" · Auto-Save Logs" if has_log else "")
        )
    else:
        title = "骗子酒馆 AI"
        sub = (
            f"{html.escape(base_model_id or 'Qwen3.5-9B')} 单模型多牌风 LoRA-RL · 盲盒对局与终局全量复盘 (ZeroGPU)"
            if is_hf_demo
            else "四人心理博弈对局与终局决策复盘工作台" + (" · 自动保存战绩" if has_log else "")
        )
    return (
        '<div class="lb-topbar">'
        '<div class="lb-brand">'
        '<span class="lb-brand-icon">🃏</span>'
        '<div>'
        f'<div class="lb-brand-title">{title}</div>'
        f'<div class="lb-brand-sub">{sub}</div>'
        '</div></div>'
        f'<div class="lb-links">{"".join(links)}</div>'
        '</div>'
    )


def render_rules_guide_html(lang: str = "zh", *, is_hf_demo: bool = False) -> str:
    """Render clean 3-column onboarding guide in multiplayer WebUI dark-slate style."""
    en = normalize_lang(lang) == "en"
    persona_items = []
    for pid, meta in PERSONA_META.items():
        pname = meta["en_name"] if en else meta["zh_name"]
        pdesc = meta["en_desc"] if en else meta["zh_desc"]
        persona_items.append(
            f'<div style="padding:6px 9px;border-radius:8px;background:#1e293b;'
            f'border-left:3px solid {meta["accent"]};margin-bottom:6px;">'
            f'<div style="font-size:12.5px;font-weight:700;color:#f8fafc;">{meta["icon"]} {html.escape(pname)} '
            f'<code class="lb-mono" style="font-size:11px;color:#94a3b8;">{pid}</code></div>'
            f'<div style="font-size:12px;color:#cbd5e1;margin-top:2px;">{html.escape(pdesc)}</div></div>'
        )
    if en:
        rules_html = (
            '<div style="font-size:13.5px;font-weight:700;color:#f8fafc;margin-bottom:8px;">🃏 Rules (60s)</div>'
            '<ul class="lb-event-list" style="font-size:12.5px;color:#cbd5e1;">'
            '<li><b>Deck</b>: 20 cards (6×Q, 6×K, 6×A, <b>2×JOKER Wild</b>); 5 cards each.</li>'
            '<li><b>Turn</b>: Click <b>1–3 cards</b> to play face-down claiming the Target Rank, or click <b>Challenge</b>.</li>'
            '<li><b>Roulette</b>: Bluff caught → claimer shoots; all truthful → challenger shoots (1 bullet in 6 chambers).</li>'
            '<li><b>Forced Challenge</b>: If all other alive players have 0 cards, you must challenge.</li>'
            '</ul>'
        )
        tips_html = (
            '<div style="font-size:13.5px;font-weight:700;color:#f8fafc;margin-bottom:8px;">⚡ ZeroGPU Tips</div>'
            '<ul class="lb-event-list" style="font-size:12.5px;color:#cbd5e1;">'
            '<li>Runs on your HF ZeroGPU quota (log in for free daily quota or PRO priority, or Duplicate Space).</li>'
            '<li><b>Rule Bots (0 GPU)</b> runs purely on CPU with instant turns.</li>'
            '<li>Long AI runs pause every 6 steps — click <b>Continue AI Turns</b> to proceed.</li>'
            '<li>Opponent hands, bullets, and Blind-Box personas stay strictly hidden until Game Over.</li>'
            '</ul>'
            if is_hf_demo
            else '<div style="font-size:13.5px;font-weight:700;color:#f8fafc;margin-bottom:8px;">🔍 Information Isolation</div>'
            '<ul class="lb-event-list" style="font-size:12.5px;color:#cbd5e1;">'
            '<li>Private hands, lethal chambers, and Blind-Box personas are strictly hidden during gameplay.</li>'
            '<li>After game over, step through full truth, <code>p_bluff</code>, and persona switches.</li>'
            '</ul>'
        )
        p_title = "🎭 4 RL Personas"
    else:
        rules_html = (
            '<div style="font-size:13.5px;font-weight:700;color:#f8fafc;margin-bottom:8px;">🃏 规则速览</div>'
            '<ul class="lb-event-list" style="font-size:12.5px;color:#cbd5e1;">'
            '<li><b>牌库</b>：20 张牌（6×Q、6×K、6×A + <b>2×JOKER 万能真牌</b>），存活玩家各发 5 张。</li>'
            '<li><b>行动</b>：点击 <b>1~3 张手牌</b>暗置打出声称目标牌，或点击 <b>质疑上家</b>翻牌检验。</li>'
            '<li><b>左轮结算</b>：含假牌则出牌者开枪，全真则质疑者开枪（6 膛 1 发实弹）。</li>'
            '<li><b>强制质疑</b>：其余存活玩家均空手时，最后持牌者必须质疑。</li>'
            '</ul>'
        )
        tips_html = (
            '<div style="font-size:13.5px;font-weight:700;color:#f8fafc;margin-bottom:8px;">⚡ ZeroGPU 说明</div>'
            '<ul class="lb-event-list" style="font-size:12.5px;color:#cbd5e1;">'
            '<li>公开访问消耗你自己的 HF ZeroGPU 免费/PRO 额度，也可 Duplicate 到个人空间。</li>'
            '<li><b>纯规则桌 (0 GPU)</b> 零等待秒开，适合快速上手规则。</li>'
            '<li>连续 AI 回合每 6 步自动暂停，点击「继续 AI 回合」即可继续。</li>'
            '<li>对局中严格隐藏底牌、实弹与盲盒牌风，终局后完整揭晓。</li>'
            '</ul>'
            if is_hf_demo
            else '<div style="font-size:13.5px;font-weight:700;color:#f8fafc;margin-bottom:8px;">🔍 信息隔离与复盘</div>'
            '<ul class="lb-event-list" style="font-size:12.5px;color:#cbd5e1;">'
            '<li>对局中严格隔离对手底牌、实弹弹膛与盲盒牌风。</li>'
            '<li>终局后自动解锁全场真底牌、<code>p_bluff</code> 估计与牌风揭晓。</li>'
            '</ul>'
        )
        p_title = "🎭 单模型 4 大牌风"

    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;">'
        f'<div class="lb-card-box">{rules_html}</div>'
        f'<div class="lb-card-box"><div style="font-size:13.5px;font-weight:700;color:#f8fafc;margin-bottom:8px;">{p_title}</div>'
        f'{"".join(persona_items)}</div>'
        f'<div class="lb-card-box">{tips_html}</div>'
        '</div>'
    )


def render_lineup_strip_html(
    specs: Sequence[str],
    lang: str = "zh",
    *,
    randomize_seats: bool = False,
    temperature: float | None = None,
) -> str:
    """Render minimal single-line lineup summary strip."""
    en = normalize_lang(lang) == "en"
    title = "Lineup" if en else "当前阵容"
    pills = []
    for idx, spec in enumerate(specs):
        cls = "lb-pill lb-pill-me" if spec == "human" else "lb-pill"
        pills.append(
            f'<span class="{cls}">S{idx}: {html.escape(agent_label_i18n(spec, lang))}</span>'
        )
    extras = []
    if temperature is not None:
        extras.append(f"T={temperature:.2f}")
    if randomize_seats:
        extras.append("Random" if en else "随机座位")
    extra_html = (
        f'<span class="lb-muted lb-mono" style="margin-left:auto;font-size:12px;">{" · ".join(extras)}</span>'
        if extras
        else ""
    )
    return (
        '<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;padding:7px 12px;'
        'border-radius:10px;background:rgba(17,24,39,0.75);border:1px solid #334155;">'
        f'<span class="lb-muted" style="font-weight:600;">{title}:</span>'
        f'{"".join(pills)}{extra_html}</div>'
    )


def render_table_html(view: dict[str, Any], lang: str = "zh") -> str:
    """Render clean, modern multiplayer-WebUI-style game board (banner, flash, 4 seats, pending claim)."""
    en = normalize_lang(lang) == "en"
    if not view or view.get("status") == "idle":
        if en:
            return (
                '<div class="lb-card-box" style="text-align:center;padding:28px 20px;">'
                '<div style="font-size:18px;font-weight:700;color:#f8fafc;margin-bottom:6px;">🃏 Ready to Play</div>'
                '<div class="lb-muted">Pick a table preset above and click <b>🎮 Start Game</b> to deal cards. '
                'Click cards directly to play (zero latency) or challenge the previous claim.</div>'
                '</div>'
            )
        return (
            '<div class="lb-card-box" style="text-align:center;padding:28px 20px;">'
            '<div style="font-size:18px;font-weight:700;color:#f8fafc;margin-bottom:6px;">🃏 准备开局</div>'
            '<div class="lb-muted">选择上方快速预设并点击 <b>🎮 开始对局</b> 即可发牌入座。'
            '轮到你时直接点击手牌选牌（即时响应无延迟），再点击出牌或质疑。</div>'
            '</div>'
        )

    obs = view["observation"]
    target_rank = obs["target_rank"]
    human_seat = view.get("human_seat")
    winner_seat = view.get("winner_seat")
    turn_seat = view.get("current_turn_seat")
    seat_agents = view.get("seat_agents", [f"Seat {i}" for i in range(4)])
    is_over = bool(view.get("is_game_over"))
    status = view.get("status")
    players = obs["players_public_status"]
    me_pub = (
        next((p for p in players if int(p["seat"]) == int(human_seat)), None)
        if human_seat is not None
        else None
    )

    # Banner (exact multiplayer WebUI states & tones)
    banner_cls = "lb-game-banner"
    if is_over:
        winner_name = (
            agent_label_i18n(seat_agents[winner_seat], lang)
            if winner_seat is not None and winner_seat < len(seat_agents)
            else ("Unknown" if en else "未知")
        )
        if human_seat is not None and winner_seat == human_seat:
            banner_cls += " lb-banner-ok"
            banner_text = (
                f"🏆 Victory! You (Seat {human_seat}) won the game. Full replay unlocked below."
                if en
                else f"🏆 恭喜获胜！你（Seat {human_seat}）赢下了整场对局！下方已解锁全量复盘。"
            )
        elif human_seat is not None:
            banner_cls += " lb-banner-dead"
            banner_text = (
                f"💀 Game Over: Seat {winner_seat} ({html.escape(winner_name)}) wins. Inspect replay below."
                if en
                else f"💀 对局结束：Seat {winner_seat}（{html.escape(winner_name)}）获胜。下方已解锁全量复盘。"
            )
        else:
            banner_cls += " lb-banner-my-turn"
            banner_text = (
                f"🏁 AI Match Finished: Seat {winner_seat} ({html.escape(winner_name)}) wins."
                if en
                else f"🏁 AI 观战结束：Seat {winner_seat}（{html.escape(winner_name)}）获胜。"
            )
    elif status == "paused_ai":
        banner_cls += " lb-banner-paused"
        banner_text = (
            "⚠️ AI turn paused due to a service error — click '🔄 Continue AI Turns' to resume."
            if en
            else "⚠️ AI 回合因服务异常暂停，已完成步骤已保留，请点击「🔄 继续 AI 回合」。"
        )
    elif status == "paused_step_limit":
        banner_cls += " lb-banner-paused"
        banner_text = (
            "⏸️ AI batch paused (ZeroGPU quota guard) — click '🔄 Continue AI Turns' below."
            if en
            else "⏸️ 已推进多步 AI 回合，请点击下方「🔄 继续 AI 回合」继续。"
        )
    elif me_pub is not None and not me_pub["alive"]:
        banner_cls += " lb-banner-dead"
        t_lbl = agent_label_i18n(seat_agents[turn_seat], lang) if turn_seat is not None and turn_seat < len(seat_agents) else f"Seat {turn_seat}"
        banner_text = (
            f"☠ Eliminated, spectating · Seat {turn_seat} ({html.escape(t_lbl)}) acting…"
            if en
            else f"☠ 你已被淘汰，正在观战 · 当前轮到 Seat {turn_seat}（{html.escape(t_lbl)}）"
        )
    elif human_seat is not None and turn_seat == human_seat:
        banner_cls += " lb-banner-my-turn"
        legal_actions = obs.get("legal_actions", [])
        forced = len(legal_actions) == 1 and legal_actions[0].get("action_type") == "CHALLENGE"
        if forced:
            banner_text = (
                f"⚠️ Your Turn (Seat {human_seat}): all other players are empty — click Forced Challenge!"
                if en
                else f"⚠️ 轮到你行动（Seat {human_seat}）：其余玩家均已空手，请点击「强制质疑」！"
            )
        else:
            banner_text = (
                f"👉 Your Turn (Seat {human_seat})! Click cards below to play, or Challenge."
                if en
                else f"👉 轮到你行动（Seat {human_seat}）！点击下方手牌出牌，或选择质疑上家。"
            )
    elif me_pub is not None and int(me_pub["hand_count"]) == 0:
        banner_cls += " lb-banner-ok"
        t_lbl = agent_label_i18n(seat_agents[turn_seat], lang) if turn_seat is not None and turn_seat < len(seat_agents) else f"Seat {turn_seat}"
        banner_text = (
            f"✅ Hand empty this round · Waiting on Seat {turn_seat} ({html.escape(t_lbl)})…"
            if en
            else f"✅ 本小局你已打空手牌，等待结算 · 当前 Seat {turn_seat}（{html.escape(t_lbl)}）"
        )
    else:
        t_lbl = agent_label_i18n(seat_agents[turn_seat], lang) if turn_seat is not None and turn_seat < len(seat_agents) else f"Seat {turn_seat}"
        banner_text = (
            f"⏳ Waiting on Seat {turn_seat} ({html.escape(t_lbl)})…"
            if en
            else f"⏳ 等待 Seat {turn_seat}（{html.escape(t_lbl)}）行动…"
        )

    round_meta = (
        f'Round {obs["round_id"]} · Step {obs["step_id"]}'
        if en
        else f'第 {obs["round_id"]} 小局 · 第 {obs["step_id"]} 步'
    )
    target_chip = (
        f'<span class="lb-target-chip">Target: <strong>{html.escape(target_rank)}</strong> (JOKER = Wild)</span>'
        if en
        else f'<span class="lb-target-chip">目标牌：<strong>{html.escape(target_rank)}</strong>（JOKER=真牌）</span>'
    )

    # Latest showdown resolution flash (strictly from public past_rounds_history)
    cur_hist = obs.get("current_round_history", [])
    past_res = obs.get("past_rounds_history", [])
    flash_html = ""
    if past_res and (len(cur_hist) == 0 or is_over):
        latest = past_res[-1]
        cards_txt = " / ".join(latest["revealed_cards"])
        if en:
            verdict = "Bluff Caught" if latest["was_bluff"] else "All Truthful"
            shot_txt = "💥 Eliminated!" if latest["lethal_shot"] else "Survived"
            flash_body = (
                f"R{latest['round_id']} Showdown (Target {html.escape(latest['target_rank'])}): "
                f"Seat {latest['challenger_seat']} challenged Seat {latest['claimer_seat']} → "
                f"Revealed [{html.escape(cards_txt)}] ({verdict}) → "
                f"Seat {latest['penalized_seat']} shot ({latest['shots_taken_after']}/6, {shot_txt})"
            )
        else:
            verdict = "诈唬成立" if latest["was_bluff"] else "全为真牌"
            shot_txt = "💥 击中实弹淘汰！" if latest["lethal_shot"] else "幸存"
            flash_body = (
                f"第 {latest['round_id']} 小局亮牌（目标 {html.escape(latest['target_rank'])}）："
                f"Seat {latest['challenger_seat']} 质疑 Seat {latest['claimer_seat']} → "
                f"翻开 [{html.escape(cards_txt)}]（{verdict}）→ "
                f"Seat {latest['penalized_seat']} 开枪 ({latest['shots_taken_after']}/6，{shot_txt})"
            )
        flash_html = f'<div class="lb-resolution-flash">{flash_body}</div>'

    # Current-round last action per seat
    last_action_by_seat: dict[int, str] = {}
    for ev in cur_hist:
        aseat = int(ev["actor_seat"])
        if ev["action_type"] == "PLAY":
            last_action_by_seat[aseat] = (
                f"Claimed {ev['claimed_count']}× {html.escape(ev['claimed_rank'])}"
                if en
                else f"声称出 {ev['claimed_count']} 张 {html.escape(ev['claimed_rank'])}"
            )
        else:
            last_action_by_seat[aseat] = (
                ("Forced Challenge" if ev.get("forced_challenge") else "Challenged")
                if en
                else ("发起强制质疑" if ev.get("forced_challenge") else "发起质疑")
            )

    # Clean 4-seat grid (exact multiplayer WebUI card design)
    seat_cards = []
    for p in players:
        seat = int(p["seat"])
        alive = bool(p["alive"])
        shots = int(p["shots_taken"])
        max_c = int(p.get("max_chambers", 6))
        hand_cnt = int(p["hand_count"])
        raw_spec = seat_agents[seat] if seat < len(seat_agents) else f"Seat {seat}"
        agent_name = agent_label_i18n(raw_spec, lang)
        is_human = human_seat is not None and seat == human_seat
        is_turn = not is_over and alive and seat == turn_seat
        is_winner = is_over and seat == winner_seat

        cls = "lb-seat-card"
        if not alive:
            cls += " lb-seat-dead"
        elif is_winner:
            cls += " lb-seat-winner"
        elif is_turn:
            cls += " lb-seat-turn"

        tags = []
        if is_human:
            tags.append(f'<span class="lb-pill lb-pill-me">{"You" if en else "你"}</span>')
        if is_turn:
            tags.append(f'<span class="lb-pill lb-pill-turn">{"Turn" if en else "当前回合"}</span>')
        if is_winner:
            tags.append(f'<span class="lb-pill lb-pill-ok">👑 {"Winner" if en else "胜者"}</span>')
        if not alive:
            tags.append(f'<span class="lb-pill lb-pill-dead">☠ {"Out" if en else "淘汰"}</span>')
        elif hand_cnt == 0:
            tags.append(f'<span class="lb-pill lb-pill-muted">{"Empty" if en else "已空手"}</span>')
        if not is_human:
            tags.append('<span class="lb-pill lb-pill-muted">AI</span>')

        backs = " 🂠" * hand_cnt if hand_cnt > 0 else (" (Empty)" if en else "（空手）")
        hand_line = f"Hand: {hand_cnt}{backs}" if en else f"手牌：{hand_cnt} 张{backs}"
        rev_line = _render_revolver_dots(
            shots,
            max_c,
            alive=alive,
            lethal_prob=p.get("next_shot_lethal_prob", 0.0),
            lang=lang,
        )
        note_html = (
            f'<div class="lb-seat-note">💬 {last_action_by_seat[seat]}</div>'
            if seat in last_action_by_seat
            else ""
        )
        seat_cards.append(
            f'<div class="{cls}">'
            f'<div class="lb-seat-top"><strong>Seat {seat}</strong>'
            f'<div class="lb-seat-tags">{"".join(tags)}</div></div>'
            f'<div class="lb-seat-name">{html.escape(agent_name)}</div>'
            f'<div class="lb-seat-stat">{hand_line}</div>'
            f'<div class="lb-seat-stat">{rev_line}</div>'
            f'{note_html}</div>'
        )

    # Pending claim box (exact multiplayer WebUI claim-box design; omitted once game ends)
    last_claim = obs.get("last_claim")
    legal_actions = obs.get("legal_actions", [])
    forced = len(legal_actions) == 1 and legal_actions[0].get("action_type") == "CHALLENGE"
    if is_over:
        claim_html = ""
    elif last_claim:
        claimer = int(last_claim["claimer_seat"])
        claimer_label = agent_label_i18n(
            seat_agents[claimer] if claimer < len(seat_agents) else f"Seat {claimer}", lang
        )
        forced_div = ""
        if forced and not is_over and human_seat == turn_seat:
            forced_div = (
                '<div class="lb-claim-forced">'
                + (
                    "⚠️ All other alive players are empty — you must challenge this play!"
                    if en
                    else "⚠️ 其余存活玩家均已空手，按规则你必须质疑这一手！"
                )
                + "</div>"
            )
        if en:
            claim_html = (
                '<div class="lb-claim-box">'
                '<div class="lb-muted">Pending Claim (Last Play)</div>'
                f'<div style="margin-top:3px;">Seat {claimer} ({html.escape(claimer_label)}) played '
                f'<span class="lb-claim-highlight">{last_claim["claimed_count"]}× {html.escape(last_claim["claimed_rank"])}</span> '
                f'face-down ({last_claim["claimer_remaining_cards"]} left)</div>'
                f'{forced_div}</div>'
            )
        else:
            claim_html = (
                '<div class="lb-claim-box">'
                '<div class="lb-muted">待回应声称（最近一手出牌）</div>'
                f'<div style="margin-top:3px;">Seat {claimer}（{html.escape(claimer_label)}）暗置打出 '
                f'<span class="lb-claim-highlight">{last_claim["claimed_count"]} 张 {html.escape(last_claim["claimed_rank"])}</span>'
                f'（出后余 {last_claim["claimer_remaining_cards"]} 张）</div>'
                f'{forced_div}</div>'
            )
    else:
        claim_html = (
            '<div class="lb-claim-box lb-claim-empty">'
            + (
                "Round opening: no pending claim yet — select 1–3 cards below to play face-down."
                if en
                else "本小局先手开局：尚无待回应声称，只能选择 1~3 张手牌打出。"
            )
            + "</div>"
        )

    return (
        '<div>'
        f'<div class="{banner_cls}">'
        f'<div class="lb-banner-text">{banner_text}</div>'
        f'<div class="lb-game-meta"><span>{round_meta}</span>{target_chip}</div>'
        '</div>'
        f'{flash_html}'
        f'<div class="lb-seats-grid">{"".join(seat_cards)}</div>'
        f'{claim_html}'
        '</div>'
    )


def render_logs_html(view: dict[str, Any], lang: str = "zh") -> str:
    """Render clean 2-column public round logs below the hand widget (matching multiplayer WebUI)."""
    if not view or view.get("status") == "idle":
        return ""
    en = normalize_lang(lang) == "en"
    obs = view["observation"]
    cur_hist = obs.get("current_round_history", [])
    past_res = obs.get("past_rounds_history", [])

    if cur_hist:
        cur_items = []
        for ev in cur_hist:
            aseat = ev["actor_seat"]
            if ev["action_type"] == "PLAY":
                txt = (
                    f"Seat {aseat} claimed {ev['claimed_count']}× {html.escape(ev['claimed_rank'])} "
                    f"({ev['actor_remaining_cards']} left)"
                    if en
                    else f"Seat {aseat} 声称出 {ev['claimed_count']} 张 {html.escape(ev['claimed_rank'])}（余 {ev['actor_remaining_cards']} 张）"
                )
            else:
                tag = (
                    ("Forced Challenge" if ev.get("forced_challenge") else "Challenge")
                    if en
                    else ("强制质疑" if ev.get("forced_challenge") else "主动质疑")
                )
                txt = f"Seat {aseat} → <span style='color:#fca5a5;'>{tag}</span>!"
            cur_items.append(f"<li>{txt}</li>")
        cur_html = f'<ol class="lb-event-list">{"".join(cur_items)}</ol>'
    else:
        cur_html = f'<div class="lb-muted">{"No plays yet this round." if en else "本小局尚无公开行动。"}</div>'

    if past_res:
        past_items = []
        for r in past_res[-4:][::-1]:
            cards_str = " / ".join(r["revealed_cards"])
            verdict = (
                ("<span style='color:#f87171;font-weight:700;'>Bluff</span>" if r["was_bluff"] else "<span style='color:#34d399;font-weight:700;'>Truth</span>")
                if en
                else ("<span style='color:#f87171;font-weight:700;'>诈唬成立</span>" if r["was_bluff"] else "<span style='color:#34d399;font-weight:700;'>全为真牌</span>")
            )
            shot_res = (
                ("<span style='color:#ef4444;font-weight:700;'>💥 Out</span>" if r["lethal_shot"] else "Safe")
                if en
                else ("<span style='color:#ef4444;font-weight:700;'>💥 淘汰</span>" if r["lethal_shot"] else "幸存")
            )
            if en:
                past_items.append(
                    f"<li><b>R{r['round_id']}</b> ({html.escape(r['target_rank'])}): "
                    f"S{r['challenger_seat']} vs S{r['claimer_seat']} → <code>[{html.escape(cards_str)}]</code> ({verdict}) "
                    f"→ S{r['penalized_seat']} shot ({r['shots_taken_after']}/6, {shot_res})</li>"
                )
            else:
                past_items.append(
                    f"<li><b>第 {r['round_id']} 局</b>（目标 {html.escape(r['target_rank'])}）："
                    f"S{r['challenger_seat']} 质疑 S{r['claimer_seat']} → <code>[{html.escape(cards_str)}]</code>（{verdict}）"
                    f"→ S{r['penalized_seat']} 开枪 ({r['shots_taken_after']}/6，{shot_res})</li>"
                )
        past_html = f'<ul class="lb-event-list">{"".join(past_items)}</ul>'
    else:
        past_html = f'<div class="lb-muted">{"No showdowns yet." if en else "暂无历史亮牌结算。"}</div>'

    return (
        '<div class="lb-grid-2">'
        f'<div class="lb-card-box"><div class="lb-log-title">{"Current Round Plays" if en else "本小局公开出牌流"}</div>{cur_html}</div>'
        f'<div class="lb-card-box"><div class="lb-log-title">{"Recent Showdowns" if en else "近期亮牌结算"}</div>{past_html}</div>'
        '</div>'
    )


def render_selection_hint_html(
    view: dict[str, Any],
    selected_indices: Sequence[int],
    lang: str = "zh",
) -> str:
    """Kept as clean helper for unit tests and programmatic inspection."""
    en = normalize_lang(lang) == "en"
    if not view or view.get("status") == "idle":
        return f'<div class="lb-muted">{"Start a game to play." if en else "点击开始对局即可发牌。"}</div>'
    obs = view.get("observation", {})
    own_hand = obs.get("own_hand", [])
    target_rank = obs.get("target_rank", "A")
    valid = [i for i in selected_indices if 0 <= i < len(own_hand)]
    if not valid:
        return f'<div class="lb-muted">{"Click 1–3 cards to play." if en else "点击选择 1~3 张牌打出。"}</div>'
    picked = [own_hand[i] for i in valid]
    truthful = are_cards_truthful(tuple(picked), target_rank)
    txt = (
        f"Selected {len(picked)}: {' / '.join(picked)} ({'Truthful' if truthful else 'Bluff'})"
        if en
        else f"已选 {len(picked)} 张：{' / '.join(picked)}（{'全真' if truthful else '诈唬'}）"
    )
    return f'<div class="lb-muted">{html.escape(txt)}</div>'


def render_persona_reveal_html(replay: Any, lang: str = "zh") -> str:
    """Render clean post-game Blind-Box persona reveal cards. Strictly post-game only."""
    if replay is None:
        return ""
    en = normalize_lang(lang) == "en"
    by_seat = extract_v6_persona_chains(replay)
    if not by_seat:
        return ""
    seat_names = (
        replay.get("seat_agent_names", [])
        if isinstance(replay, dict)
        else getattr(replay, "seat_agent_names", [])
    )
    cards = []
    for seat in sorted(by_seat):
        chain = by_seat[seat]
        _, first_pid = chain[0]
        meta = PERSONA_META.get(
            first_pid,
            {"icon": "🎭", "accent": "#94a3b8", "bg": "#1e293b", "zh_name": first_pid, "en_name": first_pid},
        )
        sname = agent_label_i18n(seat_names[seat], lang) if seat < len(seat_names) else f"Seat {seat}"
        steps_html = []
        for idx, (rid, pid) in enumerate(chain):
            pmeta = PERSONA_META.get(pid, meta)
            pname = pmeta["en_name"] if en else pmeta["zh_name"]
            prefix = (
                (f"R{rid}" if idx == 0 else f"R{rid} →")
                if en
                else (f"开局(R{rid})" if idx == 0 else f"R{rid} 变脸 →")
            )
            steps_html.append(
                f'<div style="display:flex;align-items:center;gap:6px;margin-top:4px;font-size:12.5px;color:#f8fafc;">'
                f'<span class="lb-muted" style="font-size:11.5px;">{prefix}</span>'
                f'<span style="padding:2px 8px;border-radius:999px;background:{pmeta["bg"]};'
                f'border:1px solid {pmeta["accent"]};font-weight:600;">{pmeta["icon"]} {html.escape(pname)}</span></div>'
            )
        cards.append(
            f'<div style="background:#1e293b;border:1px solid #334155;border-left:3px solid {meta["accent"]};'
            f'border-radius:10px;padding:10px 12px;">'
            f'<div style="font-size:13px;font-weight:700;color:#f8fafc;">Seat {seat} '
            f'<span class="lb-muted">· {html.escape(sname)}</span></div>'
            f'{"".join(steps_html)}</div>'
        )
    header = "🎭 Blind-Box Persona Reveal" if en else "🎭 终局盲盒牌风揭晓"
    return (
        '<div class="lb-card-box" style="margin-bottom:10px;">'
        f'<div style="font-size:14px;font-weight:700;color:#e9d5ff;margin-bottom:8px;">{header}</div>'
        f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;">'
        f'{"".join(cards)}</div></div>'
    )


def render_replay_board_html(step_data: dict[str, Any], lang: str = "zh") -> str:
    """Render clean post-game replay step board. Never exposes truth before game over."""
    en = normalize_lang(lang) == "en"
    if not step_data or "post_hoc_ground_truth" not in step_data:
        msg = (
            "Full replay unlocks after the game finishes."
            if en
            else "对局结束后解锁可视化全量复盘（底牌、实弹位置、AI 信念概率与盲盒牌风）。"
        )
        return f'<div class="lb-card-box lb-muted" style="text-align:center;">🔒 {msg}</div>'

    dec = step_data.get("agent_decision_and_belief", {})
    truth = step_data.get("post_hoc_ground_truth", {})
    obs = step_data.get("decision_time_visible", {}) or {}
    target_rank = str(obs.get("target_rank", "?"))
    actor = int(step_data.get("actor_seat", 0))
    agent_name = agent_label_i18n(str(step_data.get("actor_agent", f"Seat {actor}")), lang)
    chosen = dec.get("chosen_action", {}) or {}

    if chosen.get("action_type") == "CHALLENGE":
        act_html = (
            f'<span class="lb-pill lb-pill-dead">🎯 {"CHALLENGE" if en else "质疑上家"}</span>'
        )
    else:
        cards = chosen.get("cards", [])
        chips = " ".join(_render_card_chip(c, target_rank) for c in cards)
        verb = f"Played {len(cards)}:" if en else f"打出 {len(cards)} 张："
        act_html = f'<span style="font-weight:600;color:#f8fafc;">{verb}</span> {chips}'

    from liars_agent.training.v6_personas import parse_persona_from_style_tag

    step_pid = parse_persona_from_style_tag(dec.get("estimated_opponent_style"))
    persona_badge = ""
    if step_pid is not None:
        pmeta = PERSONA_META.get(step_pid, {"icon": "🎭", "accent": "#c084fc", "bg": "#1e293b"})
        persona_badge = (
            f'<span style="padding:2px 8px;border-radius:999px;background:{pmeta["bg"]};'
            f'border:1px solid {pmeta["accent"]};color:#f8fafc;font-size:11.5px;font-weight:600;">'
            f'{pmeta["icon"]} {html.escape(persona_display_name(step_pid, lang))}</span>'
        )

    belief_prob = dec.get("belief_bluff_prob")
    if belief_prob is not None:
        pct = max(0.0, min(100.0, float(belief_prob) * 100.0))
        bar_color = "#10b981" if pct < 35 else ("#f59e0b" if pct < 65 else "#ef4444")
        src = html.escape(str(dec.get("belief_source", "unknown")))
        belief_html = (
            '<div style="flex:1;min-width:210px;">'
            f'<div style="display:flex;justify-content:space-between;font-size:12px;color:#cbd5e1;margin-bottom:4px;">'
            f'<span>p_bluff <code class="lb-mono" style="font-size:11px;color:#94a3b8;">({src})</code></span>'
            f'<strong style="color:{bar_color};">{pct:.1f}%</strong></div>'
            '<div style="height:7px;border-radius:999px;background:#1e293b;overflow:hidden;">'
            f'<div style="width:{pct:.1f}%;height:100%;background:{bar_color};border-radius:999px;"></div></div></div>'
        )
    else:
        belief_html = (
            f'<div class="lb-muted">{"p_bluff: N/A" if en else "AI 诈唬估计：无（先手或真人）"}</div>'
        )

    extra_strips = []
    pending_actual = truth.get("pending_claim_actual_cards")
    if pending_actual is not None:
        p_chips = " ".join(_render_card_chip(c, target_rank) for c in pending_actual)
        was_bluff = bool(truth.get("pending_claim_was_bluff"))
        verdict = (
            ('<span style="color:#f87171;font-weight:700;">Bluff</span>' if was_bluff else '<span style="color:#34d399;font-weight:700;">Truthful</span>')
            if en
            else ('<span style="color:#f87171;font-weight:700;">诈唬</span>' if was_bluff else '<span style="color:#34d399;font-weight:700;">全真</span>')
        )
        lbl = "Previous claim truth:" if en else "上家暗置实际牌面："
        extra_strips.append(
            f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:7px 10px;'
            f'border-radius:8px;background:#1e293b;font-size:12.5px;">'
            f'<span class="lb-muted">{lbl}</span>{p_chips} ({verdict})</div>'
        )

    res = truth.get("round_resolution")
    if res:
        lethal = bool(res.get("lethal_shot"))
        shot_tag = (
            ("💥 Eliminated" if lethal else "Survived")
            if en
            else ("💥 实弹淘汰" if lethal else "幸存")
        )
        res_txt = (
            f"Showdown: Seat {res['penalized_seat']} shot ({res['shots_taken_after']}/6 · {shot_tag})"
            if en
            else f"小局结算：Seat {res['penalized_seat']} 开枪（{res['shots_taken_after']}/6 · {shot_tag}）"
        )
        extra_strips.append(f'<div class="lb-resolution-flash" style="margin-top:0;">{res_txt}</div>')

    true_hands = truth.get("all_players_true_hands", {})
    fatal_map = truth.get("all_players_fatal_chambers", {})
    pub_by_seat = {int(p["seat"]): p for p in obs.get("players_public_status", [])}
    seat_cards = []
    for s_key in sorted(true_hands.keys(), key=int):
        s_int = int(s_key)
        cards = true_hands[s_key]
        fatal_slot = int(fatal_map.get(s_key, 0))
        pub = pub_by_seat.get(s_int, {})
        shots = int(pub.get("shots_taken", 0))
        alive = bool(pub.get("alive", True))
        chips = (
            " ".join(_render_card_chip(c, target_rank) for c in cards)
            or f'<span class="lb-muted">{"Empty" if en else "空手"}</span>'
        )
        is_actor = s_int == actor
        border = "#38bdf8" if is_actor else "#334155"
        fatal_lbl = (
            f"Bullet: #{fatal_slot}" if en else f"实弹：第 {fatal_slot} 枪"
        ) if fatal_slot > 0 else ""
        rev_dots = _render_revolver_dots(
            shots, 6, alive=alive, fatal_slot=fatal_slot if fatal_slot > 0 else None, lang=lang
        )
        seat_cards.append(
            f'<div style="background:#1e293b;border:1.5px solid {border};border-radius:10px;padding:10px 12px;'
            f'display:flex;flex-direction:column;gap:6px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">'
            f'<strong style="font-size:13px;">Seat {s_int}'
            + (f' <span class="lb-pill lb-pill-turn">{"Actor" if en else "行动"}</span>' if is_actor else "")
            + '</strong>'
            f'<span style="font-size:11.5px;color:#fde047;font-weight:700;">{fatal_lbl}</span></div>'
            f'<div style="display:flex;gap:5px;flex-wrap:wrap;">{chips}</div>'
            f'<div style="font-size:12px;color:#cbd5e1;">{rev_dots}</div></div>'
        )

    latency = float(dec.get("latency_ms", 0.0))
    fb_badge = (
        f'<span style="color:#fbbf24;">⚠️ {"Fallback" if en else "回退"}</span>'
        if dec.get("was_fallback")
        else f'<span style="color:#34d399;">✓ {"OK" if en else "正常"}</span>'
    )
    step_title = (
        f"Step {int(step_data['step_index']) + 1} / {step_data['total_steps']} · Round {step_data['round_id']} · Target: {html.escape(target_rank)}"
        if en
        else f"第 {int(step_data['step_index']) + 1} / {step_data['total_steps']} 步 · 第 {step_data['round_id']} 小局 · 目标牌：{html.escape(target_rank)}"
    )

    return (
        '<div class="lb-card-box" style="display:flex;flex-direction:column;gap:10px;">'
        '<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;'
        'padding-bottom:8px;border-bottom:1px solid #334155;">'
        f'<strong style="font-size:14px;color:#fde047;">{step_title}</strong>'
        f'<span class="lb-muted">{fb_badge} · {latency:.0f} ms</span></div>'
        '<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;">'
        '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
        f'<strong style="font-size:14px;">Seat {actor} ({html.escape(agent_name)})</strong>'
        f'{persona_badge}{act_html}</div>'
        f'{belief_html}</div>'
        f'{"".join(extra_strips)}'
        f'<div class="lb-seats-grid" style="margin-top:2px;">{"".join(seat_cards)}</div></div>'
    )


def render_replay_markdown(step_data: dict[str, Any], lang: str = "zh") -> str:
    """Render a readable Markdown summary for a single post-game replay step."""
    en = normalize_lang(lang) == "en"
    if not step_data or "post_hoc_ground_truth" not in step_data:
        default_msg = (
            "Full decision replay unlocks after the game finishes."
            if en
            else "对局结束后开放完整决策复盘。"
        )
        status = step_data.get("status", default_msg) if isinstance(step_data, dict) else ("Idle" if en else "未开局")
        return f"*{status}*"

    dec = step_data["agent_decision_and_belief"]
    truth = step_data["post_hoc_ground_truth"]
    obs = step_data.get("decision_time_visible", {}) or {}
    target_rank = obs.get("target_rank", "?")
    actor = step_data["actor_seat"]
    agent_name = agent_label_i18n(step_data["actor_agent"], lang)
    chosen = dec.get("chosen_action", {}) or {}

    if chosen.get("action_type") == "CHALLENGE":
        act_str = "Challenge Last Claim" if en else "质疑上家"
    else:
        cards = chosen.get("cards", [])
        act_str = (
            f"Play {len(cards)} card(s): `{' / '.join(cards)}`"
            if en
            else f"打出 {len(cards)} 张：`{' / '.join(cards)}`"
        )

    belief_prob = dec.get("belief_bluff_prob")
    if belief_prob is not None:
        belief_str = (
            f"**{belief_prob * 100:.1f}%** (source: `{dec.get('belief_source')}`)"
            if en
            else f"**{belief_prob * 100:.1f}%**（来源：`{dec.get('belief_source')}`）"
        )
    else:
        belief_str = "None (opening play or human turn)" if en else "无（首手或人类回合）"

    latency = float(dec.get("latency_ms", 0.0))
    fallback_str = (
        ("⚠️ Fallback" if dec.get("was_fallback") else "Normal")
        if en
        else ("⚠️ 发生回退" if dec.get("was_fallback") else "正常输出")
    )

    hands_lines = []
    fatal = truth.get("all_players_fatal_chambers", {})
    for s in sorted(truth["all_players_true_hands"].keys(), key=int):
        cards = truth["all_players_true_hands"][s]
        c_str = " / ".join(cards) if cards else ("(Empty)" if en else "（空手）")
        if en:
            hands_lines.append(f"- **Seat {s}**: `{c_str}` | Lethal chamber: `#{int(fatal.get(s, 0))}`")
        else:
            hands_lines.append(f"- **Seat {s}**：`{c_str}` ｜ 实弹弹膛：`第 {int(fatal.get(s, 0))} 枪`")

    persona_line = ""
    from liars_agent.training.v6_personas import V6_PERSONA_BY_ID, parse_persona_from_style_tag

    step_pid = parse_persona_from_style_tag(dec.get("estimated_opponent_style"))
    if step_pid is not None:
        pspec = V6_PERSONA_BY_ID[step_pid]
        if en:
            persona_line = f"\n- **Active Persona (Revealed)**: {persona_display_name(step_pid, 'en')} (`{step_pid}`)"
        else:
            persona_line = f"\n- **本步生效牌风（终局揭晓）**：{pspec.display_name}（`{step_pid}`）"

    pending_actual = truth.get("pending_claim_actual_cards")
    pending_line = ""
    if pending_actual is not None:
        if en:
            bluff_tag = "Bluff" if truth.get("pending_claim_was_bluff") else "All Truthful"
            pending_line = f"\n- **Previous Face-Down Actual Cards**: `{' / '.join(pending_actual)}` (**{bluff_tag}**)"
        else:
            bluff_tag = "诈唬（含假牌）" if truth.get("pending_claim_was_bluff") else "全为真牌"
            pending_line = f"\n- **上家暗置实际牌面**：`{' / '.join(pending_actual)}`（**{bluff_tag}**）"

    res = truth.get("round_resolution")
    res_line = ""
    if res:
        if en:
            shot_tag = "💥 Lethal Eliminated" if res["lethal_shot"] else "Survived"
            res_line = (
                f"\n- **Round Resolution**: Seat {res['penalized_seat']} shot "
                f"({res['shots_taken_after']}/6, **{shot_tag}**)"
            )
        else:
            shot_tag = "💥 击中实弹淘汰" if res["lethal_shot"] else "幸存"
            res_line = (
                f"\n- **本步触发小局结算**：Seat {res['penalized_seat']} 开枪 "
                f"({res['shots_taken_after']}/6，**{shot_tag}**)"
            )

    if en:
        return (
            f"### Step {step_data['step_index'] + 1} / {step_data['total_steps']} "
            f"(Round {step_data['round_id']} · Target `{target_rank}`)\n\n"
            f"- **Actor**: Seat {actor} ({agent_name}){persona_line}\n"
            f"- **Action**: {act_str} ({fallback_str}, {latency:.0f} ms)\n"
            f"- **AI Bluff Estimate**: {belief_str}"
            f"{pending_line}{res_line}\n\n"
            "**True Hands & Lethal Chambers (Post-Game Only):**\n" + "\n".join(hands_lines)
        )
    return (
        f"### 第 {step_data['step_index'] + 1} / {step_data['total_steps']} 步"
        f"（第 {step_data['round_id']} 小局 · 目标牌 `{target_rank}`）\n\n"
        f"- **行动方**：Seat {actor}（{agent_name}）{persona_line}\n"
        f"- **实际动作**：{act_str}（{fallback_str}，耗时 {latency:.0f} ms）\n"
        f"- **AI 诈唬概率估计**：{belief_str}"
        f"{pending_line}{res_line}\n\n"
        "**此时全场真实底牌与左轮实弹位置（仅终局可见）：**\n" + "\n".join(hands_lines)
    )
