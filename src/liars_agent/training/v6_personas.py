"""Companion playstyles (personas) and stateless deterministic outer scheduler for adaptive_v6.

Implements the two-layer companion architecture motivated by PCSP (`arXiv:2605.23652`),
RIDGE (State-Conditioned Reward Blending), and KL-RL Mode Collapse (2025):
- Bottom layer: a single persona-conditioned LoRA model trained uniformly across 4
  distinct persona reward landscapes (preventing single-objective mode collapse).
- Top layer: a strictly stateless, retry-safe `SituationPersonaScheduler` that assigns
  non-duplicate blind-box table lineups, adapts to table pressure, and performs
  mid-game style switches without leaking hidden persona labels during gameplay.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Literal

from liars_agent.engine.observation import PlayerObservation
from liars_agent.engine.state import _derive_seed

SchedulerMode = Literal["fixed", "blind_box", "situational"]

# Single source of truth for adaptive_v6 SFT teacher, RL returns, and YAML defaults.
V6_DEFAULT_WIN_WEIGHT: float = 0.50
V6_DEFAULT_ROUND_SURVIVAL_WEIGHT: float = 0.05
V6_DEFAULT_GAMMA: float = 0.90
V6_DEFAULT_CAUSAL_SHOT_PENALTY: float = -0.10
V6_DEFAULT_CHALLENGE_MISS_PENALTY: float = -0.05
V6_DEFAULT_LOW_BELIEF_PANIC_PENALTY: float = -0.15
V6_DEFAULT_MONOTONY_PENALTY: float = -0.08
V6_DEFAULT_CHALLENGE_HIT_BONUS: float = 0.12
V6_DEFAULT_FORCED_TRAP_BONUS: float = 0.12
V6_RIDGE_DUEL_MULT: float = 1.35
V6_RIDGE_HIGH_RISK_BRAKE: float = 0.50
V6_SAD_PROBE_HIT_BONUS: float = 0.04
V6_TEACHER_AFFINE_OFFSET: float = 0.30
V6_TEACHER_AFFINE_SCALE: float = 1.25
V6_DEFAULT_SAMPLING_TEMPERATURE: float = 0.45
V6_DEFAULT_RL_TEMPERATURE: float = 0.80
V6_DEFAULT_RL_TOP_P: float = 0.95
V6_DEFAULT_TRIAL_MAX_TEMPERATURE: float = 0.35
V6_VAL_MAX_REM0_FALSE_CHAL_RATE: float = 0.35
V6_VAL_MAX_REM2_C1_FALSE_CHAL_RATE: float = 0.35


@dataclass(frozen=True)
class PersonaSpec:
    """Behavioral, prompt, teacher, and RL shaping profile for one adaptive_v6 persona."""

    persona_id: str
    display_name: str
    prompt_brief: str
    challenge_hit_bonus: float
    multi_bluff_pass_bonus: float
    multi_truth_play_bonus: float
    vol_single_bluff_pass_bonus: float
    mixed_bluff_pass_bonus: float
    full_hand_single_truth_bonus: float
    truth_clear_bonus: float
    forced_trap_bonus: float
    max_single_card_ratio: float
    sad_probe_cutoff: float | None
    # Teacher behavioral targets for PosteriorAdaptiveBotV6 & SFT rollout continuation
    teacher_challenge_cutoff_shift: float
    teacher_multi_truth_prob: float
    teacher_pure_junk_2c_prob: float
    teacher_pure_junk_3c_prob: float
    teacher_vol_single_bluff_prob: float
    teacher_mixed_bluff_prob: float


TEMPO_CLEARER_PERSONA = PersonaSpec(
    persona_id="tempo_clearer",
    display_name="节奏清牌流",
    prompt_brief=(
        "你本局走快节奏清牌压制路线：手牌充裕时积极打2~3张牌抢先手，保持多张全真与多张纯废甩牌约45%~55%真假混打，"
        "剩<=3张全真时果断清牌制造强质陷阱；若下家专抓多张则立刻切多张全真钓鱼或单张偷鸡。"
    ),
    challenge_hit_bonus=0.12,
    multi_bluff_pass_bonus=0.075,
    multi_truth_play_bonus=0.065,
    vol_single_bluff_pass_bonus=0.0,
    mixed_bluff_pass_bonus=0.0,
    full_hand_single_truth_bonus=0.0,
    truth_clear_bonus=0.12,
    forced_trap_bonus=0.12,
    max_single_card_ratio=0.65,
    sad_probe_cutoff=None,
    teacher_challenge_cutoff_shift=0.02,
    teacher_multi_truth_prob=0.78,
    teacher_pure_junk_2c_prob=0.52,
    teacher_pure_junk_3c_prob=0.26,
    teacher_vol_single_bluff_prob=0.06,
    teacher_mixed_bluff_prob=0.10,
)

MIXED_BLUFFER_PERSONA = PersonaSpec(
    persona_id="mixed_bluffer",
    display_name="真假混打流",
    prompt_brief=(
        "你本局走高不可预测性真假混打路线：1张、2张、3张全频段掺杂真牌与诈唬，适当用有真牌单张/多张偷鸡打乱对手节奏，"
        "令对手难以从张数反推真假，并在手剩<=3张全真时果断清牌收割。"
    ),
    challenge_hit_bonus=0.12,
    multi_bluff_pass_bonus=0.025,
    multi_truth_play_bonus=0.015,
    vol_single_bluff_pass_bonus=0.095,
    mixed_bluff_pass_bonus=0.085,
    full_hand_single_truth_bonus=0.0,
    truth_clear_bonus=0.10,
    forced_trap_bonus=0.12,
    max_single_card_ratio=0.75,
    sad_probe_cutoff=None,
    teacher_challenge_cutoff_shift=0.01,
    teacher_multi_truth_prob=0.48,
    teacher_pure_junk_2c_prob=0.45,
    teacher_pure_junk_3c_prob=0.22,
    teacher_vol_single_bluff_prob=0.32,
    teacher_mixed_bluff_prob=0.22,
)

ADAPTIVE_HUNTER_PERSONA = PersonaSpec(
    persona_id="adaptive_hunter",
    display_name="鹰眼反制流",
    prompt_brief=(
        "你本局走精准读人反制路线：密切紧盯上家早甩(余>=2)与清牌(余0)分阶段亮牌记录，"
        "对高频早甩废牌者果断精准抓诈（含低风险揭盖试探），对前期甩废、残手留真清牌者避免误质，稳抓时机反打清牌。"
    ),
    challenge_hit_bonus=0.16,
    multi_bluff_pass_bonus=0.010,
    multi_truth_play_bonus=0.015,
    vol_single_bluff_pass_bonus=0.0,
    mixed_bluff_pass_bonus=0.0,
    full_hand_single_truth_bonus=0.055,
    truth_clear_bonus=0.10,
    forced_trap_bonus=0.10,
    max_single_card_ratio=0.80,
    sad_probe_cutoff=0.52,
    teacher_challenge_cutoff_shift=-0.06,
    teacher_multi_truth_prob=0.35,
    teacher_pure_junk_2c_prob=0.28,
    teacher_pure_junk_3c_prob=0.10,
    teacher_vol_single_bluff_prob=0.08,
    teacher_mixed_bluff_prob=0.06,
)

BALANCED_COMPANION_PERSONA = PersonaSpec(
    persona_id="balanced_companion",
    display_name="均衡陪玩流",
    prompt_brief=(
        "你本局走全面均衡陪玩路线：兼顾精准分阶段读人抓诈、合理2~3张真假配合与残局清牌压制，"
        "依据存活人数、自身开枪风险与上下家习惯灵活切换攻守节奏。"
    ),
    challenge_hit_bonus=0.12,
    multi_bluff_pass_bonus=0.045,
    multi_truth_play_bonus=0.045,
    vol_single_bluff_pass_bonus=0.0,
    mixed_bluff_pass_bonus=0.0,
    full_hand_single_truth_bonus=0.015,
    truth_clear_bonus=0.10,
    forced_trap_bonus=0.12,
    max_single_card_ratio=0.80,
    sad_probe_cutoff=0.58,
    teacher_challenge_cutoff_shift=0.0,
    teacher_multi_truth_prob=0.45,
    teacher_pure_junk_2c_prob=0.38,
    teacher_pure_junk_3c_prob=0.18,
    teacher_vol_single_bluff_prob=0.12,
    teacher_mixed_bluff_prob=0.08,
)

V6_PERSONAS: tuple[PersonaSpec, ...] = (
    TEMPO_CLEARER_PERSONA,
    MIXED_BLUFFER_PERSONA,
    ADAPTIVE_HUNTER_PERSONA,
    BALANCED_COMPANION_PERSONA,
)
V6_PERSONA_IDS: tuple[str, ...] = tuple(p.persona_id for p in V6_PERSONAS)
V6_PERSONA_BY_ID: dict[str, PersonaSpec] = {p.persona_id: p for p in V6_PERSONAS}
DEFAULT_V6_PERSONA_ID: str = "balanced_companion"


def require_v6_persona_id(persona_id: str | None) -> str:
    """Validate and return a canonical v6 persona ID."""
    if not isinstance(persona_id, str) or persona_id not in V6_PERSONA_BY_ID:
        raise ValueError(f"Unsupported adaptive_v6 persona_id: {persona_id!r}; expected one of {V6_PERSONA_IDS}.")
    return persona_id


def assign_distinct_blind_box_personas(num_seats: int, game_seed: int) -> list[str]:
    """Deterministically assign non-duplicate initial blind-box personas across table seats."""
    if num_seats < 0:
        raise ValueError("num_seats must be non-negative.")
    if num_seats == 0:
        return []
    rng = random.Random(_derive_seed(game_seed, "v6_blind_box_table"))
    pool = list(V6_PERSONA_IDS)
    rng.shuffle(pool)
    result: list[str] = []
    while len(result) < num_seats:
        if len(result) > 0 and len(result) % len(pool) == 0:
            rng.shuffle(pool)
        result.append(pool[len(result) % len(pool)])
    return result


def parse_persona_from_style_tag(style_tag: str | None) -> str | None:
    """Extract persona_id from `AgentDecisionRecord.estimated_opponent_style = 'persona:<id>'`."""
    if not isinstance(style_tag, str) or not style_tag.startswith("persona:"):
        return None
    pid = style_tag[len("persona:") :].strip()
    return pid if pid in V6_PERSONA_BY_ID else None


def is_v6_sad_probe_eligible(
    obs: PlayerObservation,
    spec: PersonaSpec,
    *,
    profile: dict[str, dict[str, Any]] | None = None,
) -> bool:
    """Strictly public-observation SAD floor-safe probe gate shared by SFT teacher & RL.

    Deliberately NEVER reads self-reported `inline_p_bluff` so RL cannot game
    `+V6_SAD_PROBE_HIT_BONUS` by inflating reported bluff probabilities.
    """
    if spec.sad_probe_cutoff is None or obs.last_claim is None:
        return False
    if obs.last_claim.claimed_count < 2 or obs.last_claim.claimer_remaining_cards < 2:
        return False
    if obs.own_shots_taken != 0:
        return False
    num_alive = sum(1 for p in obs.players_public_status if p.alive)
    if num_alive < 3:
        return False
    if profile is None:
        from liars_agent.training.adaptive_opponents import extract_count_conditioned_profile
        profile = extract_count_conditioned_profile(obs)
    c_prof = profile.get(str(obs.last_claim.claimer_seat), {})
    return bool(c_prof.get("early_censored_multi_flag"))


def compute_v6_persona_process_delta(
    spec: PersonaSpec,
    *,
    action_type: str,
    was_fallback: bool = False,
    challenge_succeeded: bool | None = None,
    caught_bluff_this_round: bool = False,
    was_bluff_play: bool = False,
    had_truth_card: bool = False,
    low_belief_panic_miss: bool = False,
    is_hand_clear: bool = False,
    is_truth_play: bool = False,
    is_pure_junk_bluff: bool = False,
    is_mixed_bluff: bool = False,
    claim_count: int = 0,
    bluff_passed: bool = False,
    forced_trap_succeeded: bool = False,
    own_hand_size: int = 5,
    own_shots_taken: int = 0,
    num_alive: int = 4,
    sad_probe_eligible: bool = False,
    used_cap_categories: set[str] | frozenset[str] = frozenset(),
    truth_challenge_hit_bonus: float = 0.0,
    caught_bluff_penalty: float = 0.0,
    causal_shot_penalty: float = V6_DEFAULT_CAUSAL_SHOT_PENALTY,
    challenge_miss_penalty: float = V6_DEFAULT_CHALLENGE_MISS_PENALTY,
    low_belief_panic_miss_penalty: float = V6_DEFAULT_LOW_BELIEF_PANIC_PENALTY,
    apply_monotony: bool = False,
    had_multi_play_opp: bool = False,
    monotony_penalty: float = 0.0,
) -> tuple[float, tuple[str, ...]]:
    """Single-source-of-truth v6 process reward delta shared 1:1 by SFT teacher and RL returns.

    Returns `(process_delta, triggered_cap_categories)` where `triggered_cap_categories` lists
    the per-round farming-cap keys consumed by this step (out of `"multi_bluff"`,
    `"multi_truth"`, `"vol_single"`, `"mixed_bluff"`, `"single_truth_conserve"`).
    """
    duel_mult = V6_RIDGE_DUEL_MULT if num_alive == 2 else 1.0
    risk_brake = V6_RIDGE_HIGH_RISK_BRAKE if own_shots_taken >= 3 else 1.0
    delta = 0.0
    triggered: list[str] = []

    if action_type == "CHALLENGE":
        if challenge_succeeded is True:
            if not was_fallback:
                delta += spec.challenge_hit_bonus
                if sad_probe_eligible:
                    delta += V6_SAD_PROBE_HIT_BONUS
                if had_truth_card and truth_challenge_hit_bonus != 0.0:
                    delta += truth_challenge_hit_bonus
        elif challenge_succeeded is False:
            delta += causal_shot_penalty
            delta += challenge_miss_penalty
            if low_belief_panic_miss and low_belief_panic_miss_penalty != 0.0:
                delta += low_belief_panic_miss_penalty
    else:
        if caught_bluff_this_round:
            delta += causal_shot_penalty
            is_bluff = bool(was_bluff_play or is_pure_junk_bluff or is_mixed_bluff)
            if is_bluff and had_truth_card and caught_bluff_penalty != 0.0:
                delta += caught_bluff_penalty
        if not was_fallback:
            if is_hand_clear and is_truth_play:
                delta += spec.truth_clear_bonus * duel_mult
            if is_hand_clear and forced_trap_succeeded:
                delta += spec.forced_trap_bonus * duel_mult
            if (
                claim_count >= 2
                and is_pure_junk_bluff
                and bluff_passed
                and spec.multi_bluff_pass_bonus != 0.0
                and "multi_bluff" not in used_cap_categories
            ):
                delta += spec.multi_bluff_pass_bonus * risk_brake
                triggered.append("multi_bluff")
            if (
                claim_count >= 2
                and is_truth_play
                and spec.multi_truth_play_bonus != 0.0
                and "multi_truth" not in used_cap_categories
            ):
                delta += spec.multi_truth_play_bonus
                triggered.append("multi_truth")
            if (
                claim_count == 1
                and is_pure_junk_bluff
                and had_truth_card
                and bluff_passed
                and spec.vol_single_bluff_pass_bonus != 0.0
                and "vol_single" not in used_cap_categories
            ):
                delta += spec.vol_single_bluff_pass_bonus * risk_brake
                triggered.append("vol_single")
            if (
                claim_count >= 2
                and is_mixed_bluff
                and bluff_passed
                and spec.mixed_bluff_pass_bonus != 0.0
                and "mixed_bluff" not in used_cap_categories
            ):
                delta += spec.mixed_bluff_pass_bonus * risk_brake
                triggered.append("mixed_bluff")
            if (
                claim_count == 1
                and is_truth_play
                and own_hand_size >= 4
                and spec.full_hand_single_truth_bonus != 0.0
                and "single_truth_conserve" not in used_cap_categories
            ):
                delta += spec.full_hand_single_truth_bonus
                triggered.append("single_truth_conserve")
            if apply_monotony and had_multi_play_opp and claim_count == 1 and monotony_penalty != 0.0:
                delta += monotony_penalty

    return float(delta), tuple(triggered)


@dataclass(frozen=True)
class SituationPersonaScheduler:
    """Strictly stateless, retry-safe outer persona scheduler for adaptive_v6 gameplay.

    Never mutates internal memory across turns: `resolve_persona(obs)` is a pure
    deterministic function of `(seed, mode, initial_persona_id, obs.round_id,
    obs.observer_seat, obs.players_public_status, obs.past_rounds_history)`, ensuring
    exact replay determinism and zero desynchronization after UI API retries.
    """

    mode: SchedulerMode = "blind_box"
    initial_persona_id: str = DEFAULT_V6_PERSONA_ID
    seed: int = 42
    midgame_switch_prob: float = 0.35
    switch_rounds: tuple[int, ...] = (4, 5)

    def __post_init__(self) -> None:
        if self.mode not in ("fixed", "blind_box", "situational"):
            raise ValueError(f"Unsupported persona scheduler mode: {self.mode!r}")
        require_v6_persona_id(self.initial_persona_id)
        if not 0.0 <= float(self.midgame_switch_prob) <= 1.0:
            raise ValueError("midgame_switch_prob must be in [0, 1].")
        if not self.switch_rounds:
            raise ValueError("switch_rounds must be non-empty.")

    def resolve_persona(self, obs: PlayerObservation) -> str:
        """Pure deterministic persona selection for the current public observation."""
        if self.mode == "fixed":
            return self.initial_persona_id

        if self.mode == "blind_box":
            rng = random.Random(_derive_seed(self.seed, "v6_blind_box_switch", obs.observer_seat))
            switch_round = rng.choice(self.switch_rounds)
            will_switch = rng.random() < self.midgame_switch_prob
            alternatives = [pid for pid in V6_PERSONA_IDS if pid != self.initial_persona_id]
            alt_persona = rng.choice(alternatives)
            was_caught_bluff = any(
                r.claimer_seat == obs.observer_seat and r.was_bluff and r.challenge_succeeded
                for r in obs.past_rounds_history
            )
            if will_switch and (obs.round_id >= switch_round or was_caught_bluff):
                return alt_persona
            return self.initial_persona_id

        # mode == "situational": state-conditioned probability table sampled per round
        num_alive = sum(1 for p in obs.players_public_status if p.alive)
        own_shots = obs.own_shots_taken
        if num_alive <= 2:
            weights = (
                ("mixed_bluffer", 0.45),
                ("tempo_clearer", 0.35),
                ("adaptive_hunter", 0.20),
            )
        elif own_shots >= 4:
            weights = (
                ("adaptive_hunter", 0.45),
                ("mixed_bluffer", 0.30),
                ("tempo_clearer", 0.25),
            )
        elif own_shots <= 1:
            weights = (
                ("tempo_clearer", 0.35),
                ("mixed_bluffer", 0.30),
                ("adaptive_hunter", 0.20),
                ("balanced_companion", 0.15),
            )
        else:
            weights = (
                ("balanced_companion", 0.30),
                ("adaptive_hunter", 0.30),
                ("mixed_bluffer", 0.25),
                ("tempo_clearer", 0.15),
            )

        rng = random.Random(_derive_seed(self.seed, "v6_situational_persona", obs.observer_seat, obs.round_id))
        u = rng.random()
        acc = 0.0
        for pid, prob in weights:
            acc += prob
            if u <= acc:
                return pid
        return weights[-1][0]
