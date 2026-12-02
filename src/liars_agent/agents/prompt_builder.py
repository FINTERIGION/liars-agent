"""Shared public observation rendering and strict action/binary-belief protocols."""
from __future__ import annotations

import json
import math
from typing import Any

from liars_agent.engine.observation import PlayerObservation, compute_hand_capacity_prior

RULES_PROMPT = "你是一名精通《骗子酒馆（Liar's Bar）》博弈的 AI 决策智能体。\n游戏规则（liars_bar_research_v2）：\n1. 四人开始，死亡者淘汰，最后一名存活玩家赢得整场游戏。打光手牌只退出当前小局行动，不代表整场获胜。\n2. 牌组共 20 张：Q×6、K×6、A×6、JOKER×2。JOKER 是万能真牌，没有额外惩罚效果。每小局重新洗牌，每名存活玩家各发 5 张，多余牌不使用；随机选择目标牌 T ∈ {Q, K, A}，可与上一小局相同，本小局内不变。\n3. 第一小局随机先手，按座位顺序循环，跳过死亡和空手玩家。轮到你时，只能从当前合法候选动作列表 (A0, A1, ...) 中选择一个动作；没有摸牌或主动跳过。\n   - PLAY(cards)：从手牌中暗置打出 1~3 张牌，声称全部为 T；张数如实公开，可以全真、全假或真假混出，无需与上一手张数相同或递增。\n   - CHALLENGE：质疑最近一次出牌，只翻开该手牌。若其中存在非 T 且非 JOKER 的假牌，则出牌者开一枪；若全部为真牌，则质疑者开一枪。小局第一手只能出牌；继续出牌后，不能再回头质疑更早的一手。\n4. 空手玩家不再出牌或质疑，但刚打出的最后一手仍可被下一名行动玩家质疑；若是假牌且被质疑，空手出牌者仍受罚。下家继续出牌后，该空手玩家一直被跳过，直到下一小局重新发牌。\n5. 存在上一手出牌且仅当前行动玩家还有牌时，当前玩家必须质疑上一手，不能继续出牌。此规则适用于两人、三人、四人仍存活的情况；例如 A 刚打空、其余人已空手、仅 B 有牌且轮到 B，则 B 必须质疑 A。\n6. 每人左轮有 6 个弹膛、1 发实弹，开局随机确定实弹位置，整场不重置。受罚开一枪不一定死亡；仍存活且已开枪 k 次者下一枪致死概率为 1/(6-k)。实弹位置不向任何玩家公开，包括枪的持有者。\n7. 每次质疑产生一次开枪惩罚并结束当前小局，无论是否有人死亡。若剩余多名玩家，重新发牌，由受罚者（若存活）或其下一名存活玩家先手；已开枪次数跨小局累计。只剩一人时整场结束。\n8. 你只能使用自己的手牌和本小局出过的牌、目标牌、公开行动、各人的剩余牌数/存活状态/已开枪次数，以及过往质疑的公开亮牌与结算。其他人的底牌、未翻开的出牌和所有实弹位置均不可见；完整真值复盘仅在整场结束后开放。"

SYSTEM_PROMPT = RULES_PROMPT + '\n\n仅输出一行 JSON，且只能包含 chosen_action_id 字段，例如 {"chosen_action_id":"A0"}。动作必须来自当前合法候选列表；不要输出概率、画像或解释。'
BELIEF_SYSTEM_PROMPT = RULES_PROMPT + '\n\n任务：判断最近一手牌是否含有假牌。仅回答一个数字标签：0 表示全部为真牌，1 表示至少一张假牌。不要输出动作、JSON、概率或解释。'

V4_ADAPTATION_NOTE = "\n9. 完整历史模式下会提供各座位按声称张数（1张 / 2~3张）汇总的公开出牌、亮牌与质疑统计；请结合过往公开亮牌记录动态评估对手倾向，并兼顾当前存活人数与自身左轮风险。"
SYSTEM_PROMPT_V4 = RULES_PROMPT + V4_ADAPTATION_NOTE + '\n\n仅输出一行 JSON，且只能包含 chosen_action_id 字段，例如 {"chosen_action_id":"A0"}。动作必须来自当前合法候选列表；不要输出概率、画像或解释。'
BELIEF_SYSTEM_PROMPT_V4 = RULES_PROMPT + V4_ADAPTATION_NOTE + '\n\n任务：结合当前盘面与公开历史亮牌统计，判断最近一手牌是否含有假牌。仅回答一个数字标签：0 表示全部为真牌，1 表示至少一张假牌。不要输出动作、JSON、概率或解释。'

V5_ADAPTATION_NOTE = (
    "\n9. 完整历史模式下会提供各座位按声称张数（1张 / 2~3张）汇总的公开出牌、亮牌与质疑统计。"
    "决策时必须先根据过往公开亮牌、容量先验与对手清牌压力客观评估上家本次出牌的诈唬概率 p_bluff，再结合存活人数、对手剩余手牌威胁、下家质疑倾向与自身左轮风险决定是否质疑或出牌；"
    "切勿仅因手中有真牌就放过明显高频诈唬者，也勿在无真牌且对方大概率出真牌时盲目质疑。"
)
SYSTEM_PROMPT_V5 = (
    RULES_PROMPT
    + V5_ADAPTATION_NOTE
    + '\n\n仅输出一行 JSON，严格按字段顺序包含 p_bluff 和 chosen_action_id 两个字段：'
    + '有待应对声称时输出例如 {"p_bluff": 0.75, "chosen_action_id": "A0"}（p_bluff 为 0.00~1.00 的数值，建议按 0.05 步长）；'
    + '无待应对声称（首位出牌）时输出例如 {"p_bluff": null, "chosen_action_id": "A1"}。'
    + '动作必须来自当前合法候选列表；不要输出额外字段或解释。'
)
BELIEF_SYSTEM_PROMPT_V5 = (
    RULES_PROMPT
    + V5_ADAPTATION_NOTE
    + '\n\n任务：结合当前盘面与公开历史亮牌统计，判断最近一手牌是否含有假牌。仅回答一个数字标签：0 表示全部为真牌，1 表示至少一张假牌。不要输出动作、JSON、概率或解释。'
)

V6_ADAPTATION_NOTE = (
    "\n9. adaptive_v6 模式下，合法候选动作已做规则等价合并并采用固定语义 ID（CHALLENGE、PLAY_1T/1F、PLAY_2T/2M/2F、PLAY_3T/3M2/3M1/3F，其中 T=全真、M=真假混、F=纯假）；"
    "盘面末尾会提供各座位按张数与早甩(余>=2)/清牌(余0)分阶段整理的公开统计焦点。"
    "决策时必须先客观评估上家本次声称的诈唬概率 p_bluff（切勿把“残手少”机械等同于高诈唬，需结合对手前期早甩废牌与残手留真清牌的分阶段习惯及双组合容量综合判断），"
    "再遵从【本局牌风】指引并结合存活人数、1v1 残局压力、下家质疑倾向与自身左轮风险选出最优语义动作；"
    "切勿因有真牌放过明显高频早甩者，也勿在无真牌且对方大概率出真牌时盲目恐慌质疑。"
)
SYSTEM_PROMPT_V6 = (
    RULES_PROMPT
    + V6_ADAPTATION_NOTE
    + '\n\n仅输出一行 JSON，严格按字段顺序包含 p_bluff 和 chosen_action_id 两个字段：'
    + '有待应对声称时输出例如 {"p_bluff": 0.75, "chosen_action_id": "CHALLENGE"}（p_bluff 为 0.00~1.00 的数值，建议按 0.05 步长）；'
    + '无待应对声称（首位出牌）时输出例如 {"p_bluff": null, "chosen_action_id": "PLAY_2F"}。'
    + '动作必须来自当前合法规范语义候选列表；不要输出额外字段或解释。'
)
BELIEF_SYSTEM_PROMPT_V6 = (
    RULES_PROMPT
    + V6_ADAPTATION_NOTE
    + '\n\n任务：结合当前盘面、双组合容量与公开分阶段历史亮牌统计，判断最近一手牌是否含有假牌。仅回答一个数字标签：0 表示全部为真牌，1 表示至少一张假牌。不要输出动作、JSON、概率或解释。'
)


def quantize_bluff_prob(prob: float | None) -> float | None:
    """Quantize a bluff probability to a clean 0.05 grid in [0.0, 1.0]."""
    if prob is None:
        return None
    val = float(prob)
    if not math.isfinite(val):
        raise ValueError("Bluff probability must be finite.")
    clamped = min(1.0, max(0.0, val))
    return round(round(clamped * 20.0) / 20.0, 2)


def format_action_completion(
    action_id: str,
    *,
    method_version: str = "v2",
    p_bluff: float | None = None,
) -> str:
    """Build canonical single-line action JSON for the requested method version."""
    if method_version in ("adaptive_v5", "adaptive_v6"):
        return json.dumps(
            {"p_bluff": quantize_bluff_prob(p_bluff), "chosen_action_id": action_id},
            ensure_ascii=False,
        )
    return json.dumps({"chosen_action_id": action_id}, ensure_ascii=False)


def _event_text(event: Any) -> str:
    detail = (f"({event.claimed_count}张{event.claimed_rank},余{event.actor_remaining_cards})"
              if event.action_type == "PLAY" else f"({'强制' if event.forced_challenge else '自主'}质疑)")
    return f"R{event.round_id}/Step{event.step_id}:Seat{event.actor_seat}->{event.action_type}{detail}"


def render_observation(
    obs: PlayerObservation,
    *,
    include_count_profile: bool = False,
    include_habit_focus: bool = False,
    include_v6_habit_focus: bool = False,
    max_past_action_rounds: int | None = None,
    dual_capacity_hint: bool = False,
) -> str:
    """Same factual context for both tasks; no private run identifier or seed."""
    lines = [f"=== 对局状态 [Round={obs.round_id} | Step={obs.step_id}] ===",
             f"你的座位: Seat {obs.observer_seat} | 本局目标牌: {obs.target_rank} (JOKER视为真牌)",
             f"你的当前手牌 ({len(obs.own_hand)}张): {list(obs.own_hand)}"]
    if obs.own_played_cards_this_round:
        lines.append(f"你本小局已打出的牌: {list(obs.own_played_cards_this_round)}")
    lines.append("牌桌公开状态: " + " | ".join(
        f"Seat {p.seat}: {'存活' if p.alive else '淘汰'}(手牌={p.hand_count}, 已开枪={p.shots_taken}/{p.max_chambers}, 下枪致死率={p.next_shot_lethal_prob:.1%})"
        for p in obs.players_public_status))
    if obs.last_claim is not None:
        c = obs.last_claim
        lines.append(f"当前待应对声称: 上家 Seat {c.claimer_seat} 声称打出 {c.claimed_count} 张 {c.claimed_rank} (其剩余手牌 {c.claimer_remaining_cards} 张)")
        capacity = obs.hand_capacity_prior
        if capacity is not None:
            claimer_hand_before = c.claimer_remaining_cards + c.claimed_count
            if dual_capacity_hint and capacity > 0.0 and claimer_hand_before < 5:
                cap5 = compute_hand_capacity_prior(
                    known_own_cards=obs.own_known_cards_this_round,
                    target_rank=obs.target_rank,
                    claimed_count=c.claimed_count,
                    claimer_hand_size_before_play=5,
                )
                if c.claimer_remaining_cards == 0:
                    lines.append(
                        f"残手均匀容量={capacity:.2%}，但上家开局共持5张（初始5张含>={c.claimed_count}张真牌容量上界={cap5:.2%}）；"
                        "清牌阶段(余0)若对方前期先甩废牌、残手留真，实际真牌率可能显著高于残手均匀容量。"
                    )
                else:
                    lines.append(
                        f"残手均匀容量={capacity:.2%}（上家开局5张含>={c.claimed_count}张真牌容量参考={cap5:.2%}）；"
                        "这不是该手实际诈唬概率，请结合对手分阶段亮牌历史综合判断。"
                    )
            else:
                lines.append(f"均匀分配参考模型下，上家出牌前手牌至少含{c.claimed_count}张真牌的容量概率={capacity:.2%}；这不是该手实际诈唬概率。")
    else:
        lines.append("当前待应对声称: 无（你是本小局首位出牌玩家）")
    if obs.ablation_mode != "last_action_only":
        lines.append("本小局公开动作流: " + (" -> ".join(_event_text(e) for e in obs.current_round_history) or "无"))
    if obs.ablation_mode == "full":
        if max_past_action_rounds is not None:
            min_round = obs.round_id - int(max_past_action_rounds)
            shown_past_actions = [e for e in obs.past_public_actions if e.round_id >= min_round]
            past_actions_line = (
                f"近期过往小局公开动作(最近{int(max_past_action_rounds)}局): "
                + (" ; ".join(_event_text(e) for e in shown_past_actions) or "无")
            )
        else:
            past_actions_line = "过往小局完整公开动作: " + (" ; ".join(_event_text(e) for e in obs.past_public_actions) or "无")
        reveals_line = "过往小局亮牌历史: " + (" ; ".join(
            f"R{r.round_id}(目标{r.target_rank}): Seat{r.challenger_seat}质疑Seat{r.claimer_seat}声称{r.claimed_count}张, "
            f"亮牌={list(r.revealed_cards)}({'诈唬' if r.was_bluff else '真话'}), Seat{r.penalized_seat}开枪({r.shots_taken_after}/6, {'死亡' if r.lethal_shot else '存活'})"
            for r in obs.past_rounds_history) or "无")

        if include_v6_habit_focus:
            # Lost-in-the-Middle U-curve placement: raw logs in middle, compact sufficient stats at recency peak.
            lines.append(past_actions_line)
            lines.append(reveals_line)
            if include_count_profile:
                from liars_agent.training.adaptive_opponents import render_count_conditioned_summary
                lines.append(render_count_conditioned_summary(obs))
            from liars_agent.training.adaptive_opponents import render_v6_habit_focus
            v6_focus = render_v6_habit_focus(obs)
            if v6_focus:
                lines.append(v6_focus)
        else:
            if include_count_profile:
                from liars_agent.training.adaptive_opponents import render_count_conditioned_summary
                lines.append(render_count_conditioned_summary(obs))
            if include_habit_focus:
                from liars_agent.training.adaptive_opponents import render_v5_habit_focus
                habit_focus = render_v5_habit_focus(obs)
                if habit_focus:
                    lines.append(habit_focus)
            lines.append(past_actions_line)
            lines.append(reveals_line)
    else:
        lines.append(f"过往小局历史: (消融模式={obs.ablation_mode}，未提供)")
    return "\n".join(lines)


def build_user_prompt(
    obs: PlayerObservation,
    *,
    include_count_profile: bool = False,
    belief_coupled: bool = False,
    include_habit_focus: bool = False,
    include_v6_habit_focus: bool = False,
    max_past_action_rounds: int | None = None,
    dual_capacity_hint: bool = False,
    canonical_actions: bool = False,
    persona_id: str | None = None,
) -> str:
    lines: list[str] = []
    if persona_id is not None:
        from liars_agent.training.v6_personas import V6_PERSONA_BY_ID, require_v6_persona_id
        pid = require_v6_persona_id(persona_id)
        spec = V6_PERSONA_BY_ID[pid]
        lines.append(f"【本局牌风】{spec.display_name}({spec.persona_id}): {spec.prompt_brief}")
    lines.append(
        render_observation(
            obs,
            include_count_profile=include_count_profile,
            include_habit_focus=include_habit_focus,
            include_v6_habit_focus=include_v6_habit_focus,
            max_past_action_rounds=max_past_action_rounds,
            dual_capacity_hint=dual_capacity_hint,
        )
    )
    lines.append("可选合法候选动作:")
    if canonical_actions:
        from liars_agent.agents.canonical_actions import canonical_legal_actions, format_canonical_action_detail
        for canon in canonical_legal_actions(obs):
            lines.append(f"  - {canon.semantic_id}: {format_canonical_action_detail(obs, canon)}")
    else:
        for action in obs.legal_actions:
            detail = "CHALLENGE (质疑上家出牌)" if action.action_type == "CHALLENGE" else f"PLAY {list(action.cards)} (声称打出 {len(action.cards)} 张 {obs.target_rank})"
            lines.append(f"  - {action.action_id}: {detail}")
    if belief_coupled:
        if obs.last_claim is not None:
            lines.append('请先评估上家本次出牌的诈唬概率 p_bluff（0.00~1.00），再据此选择最优动作，仅输出 {"p_bluff":概率,"chosen_action_id":"合法动作ID"}:')
        else:
            lines.append('当前无待应对声称，请将 p_bluff 设为 null，仅输出 {"p_bluff":null,"chosen_action_id":"合法动作ID"}:')
    else:
        lines.append('仅输出 {"chosen_action_id":"合法动作ID"}:')
    return "\n".join(lines)


def build_bluff_user_prompt(
    obs: PlayerObservation,
    *,
    include_count_profile: bool = False,
    include_habit_focus: bool = False,
    include_v6_habit_focus: bool = False,
    max_past_action_rounds: int | None = None,
    dual_capacity_hint: bool = False,
) -> str:
    if obs.last_claim is None:
        raise ValueError("Binary bluff scoring requires a pending claim.")
    return (
        render_observation(
            obs,
            include_count_profile=include_count_profile,
            include_habit_focus=include_habit_focus,
            include_v6_habit_focus=include_v6_habit_focus,
            max_past_action_rounds=max_past_action_rounds,
            dual_capacity_hint=dual_capacity_hint,
        )
        + "\n最近一手是否含假牌？仅回答 0（全真）或 1（诈唬）："
    )


def action_prompt_for_method(
    obs: PlayerObservation,
    method_version: str = "v2",
    *,
    persona_id: str | None = None,
) -> tuple[str, str]:
    if method_version == "adaptive_v6":
        from liars_agent.training.v6_personas import DEFAULT_V6_PERSONA_ID
        active_persona = DEFAULT_V6_PERSONA_ID if persona_id is None else persona_id
        return SYSTEM_PROMPT_V6, build_user_prompt(
            obs,
            include_count_profile=True,
            belief_coupled=True,
            include_v6_habit_focus=True,
            max_past_action_rounds=4,
            dual_capacity_hint=True,
            canonical_actions=True,
            persona_id=active_persona,
        )
    if method_version == "adaptive_v5":
        return SYSTEM_PROMPT_V5, build_user_prompt(
            obs, include_count_profile=True, belief_coupled=True, include_habit_focus=True
        )
    if method_version == "adaptive_v4":
        return SYSTEM_PROMPT_V4, build_user_prompt(obs, include_count_profile=True)
    if method_version == "v2":
        return SYSTEM_PROMPT, build_user_prompt(obs, include_count_profile=False)
    raise ValueError(f"Unsupported method_version: {method_version}")


def belief_prompt_for_method(obs: PlayerObservation, method_version: str = "v2") -> tuple[str, str]:
    if method_version == "adaptive_v6":
        return BELIEF_SYSTEM_PROMPT_V6, build_bluff_user_prompt(
            obs,
            include_count_profile=True,
            include_v6_habit_focus=True,
            max_past_action_rounds=4,
            dual_capacity_hint=True,
        )
    if method_version == "adaptive_v5":
        return BELIEF_SYSTEM_PROMPT_V5, build_bluff_user_prompt(
            obs, include_count_profile=True, include_habit_focus=True
        )
    if method_version == "adaptive_v4":
        return BELIEF_SYSTEM_PROMPT_V4, build_bluff_user_prompt(obs, include_count_profile=True)
    if method_version == "v2":
        return BELIEF_SYSTEM_PROMPT, build_bluff_user_prompt(obs, include_count_profile=False)
    raise ValueError(f"Unsupported method_version: {method_version}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def validate_action_decision(
    obs: PlayerObservation,
    completion: str,
    *,
    method_version: str | None = None,
) -> dict[str, Any]:
    """Strict shared validator for supervised targets and model inference."""
    from liars_agent.agents.canonical_actions import legal_action_ids_for_method

    if not isinstance(completion, str):
        raise ValueError("Action completion must be a JSON string.")
    try:
        parsed = json.loads(completion, object_pairs_hook=_unique_object)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError("Action output must be one strict JSON object.") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Action output must be a JSON object.")
    if method_version in ("adaptive_v5", "adaptive_v6"):
        if list(parsed.keys()) != ["p_bluff", "chosen_action_id"]:
            raise ValueError(f"{method_version} action output must contain p_bluff followed by chosen_action_id.")
        p_bluff = parsed["p_bluff"]
        if obs.last_claim is None:
            if p_bluff is not None:
                raise ValueError(f"{method_version} p_bluff must be null when there is no pending claim.")
        else:
            if type(p_bluff) not in (int, float) or not math.isfinite(float(p_bluff)) or not 0.0 <= float(p_bluff) <= 1.0:
                raise ValueError(f"{method_version} p_bluff must be a finite number in [0, 1] when a claim is pending.")
            parsed["p_bluff"] = float(p_bluff)
    else:
        if set(parsed) != {"chosen_action_id"}:
            raise ValueError("Action output must contain only chosen_action_id.")
    action_id = parsed["chosen_action_id"]
    valid_ids = set(legal_action_ids_for_method(obs, method_version))
    if not isinstance(action_id, str) or action_id not in valid_ids:
        raise ValueError("Model chose an unavailable action ID.")
    return parsed


def parse_llm_decision_json(raw_text: str, *, method_version: str | None = None) -> dict[str, Any] | None:
    """Legacy syntax-only parser; validation requires validate_action_decision."""
    try:
        parsed = json.loads(raw_text, object_pairs_hook=_unique_object)
        if not isinstance(parsed, dict):
            return None
        if method_version in ("adaptive_v5", "adaptive_v6"):
            return parsed if list(parsed.keys()) == ["p_bluff", "chosen_action_id"] else None
        return parsed if set(parsed) == {"chosen_action_id"} else None
    except (ValueError, TypeError):
        return None
