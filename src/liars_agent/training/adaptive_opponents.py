"""Symmetric parameterized opponent pool and count-conditioned public profiles for v4 adaptation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Any, Tuple

from liars_agent.agents.base import (
    BaseAgent,
    describe_action,
    estimate_heuristic_bluff_belief,
    public_opponent_profile,
    split_play_actions,
)
from liars_agent.engine.observation import PlayerObservation
from liars_agent.engine.types import AgentDecisionRecord, CandidateAction, is_card_truthful


def _step_rng(base_seed: int, obs: PlayerObservation) -> random.Random:
    key = f"{base_seed}:{obs.round_id}:{obs.step_id}:{obs.observer_seat}"
    seed_int = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")
    return random.Random(seed_int)


@dataclass(frozen=True)
class ArchetypeSpec:
    """Declarative behavioral archetype for symmetric opponent pool and Bayesian inference."""

    archetype_id: str
    description: str
    # Probability of choosing a bluff play when holding >=1 truthful card, conditioned on count bucket
    single_bluff_when_has_truth: float
    multi_bluff_when_has_truth: float
    # Preference for multi-card (2~3) vs single-card (1) plays
    truth_multi_bias: float
    bluff_multi_bias: float
    # Challenge behavior (challenge_threshold retained for legacy schema compatibility)
    challenge_threshold: float
    single_challenge_base: float
    multi_challenge_base: float
    # Risk modulation when shots_taken >= 2
    high_risk_bluff_multiplier: float = 1.0
    # Marginal likelihood priors used by the Bayesian posterior (observational likelihood model)
    obs_p_multi_play: float = 0.45
    obs_p_voluntary_challenge: float = 0.25
    obs_p_bluff_given_single: float = 0.45
    obs_p_bluff_given_multi: float = 0.45
    # Optional v5 hand-management behaviors (default False preserves v4 bit-for-bit)
    prefer_pure_junk_bluff: bool = False
    prioritize_truth_hand_clear: bool = False
    # Optional v6 phase-split behaviors & priors (defaults preserve v4/v5 bit-for-bit)
    early_bluff_boost: float = 0.0
    late_truth_lock: bool = False
    obs_p_bluff_given_early: float | None = None
    obs_p_bluff_given_late: float | None = None


# 13 diverse, symmetric, non-suicidal training archetypes covering opposing count-tell directions,
# count-specific challenge hunters, and risk sensitivities.
V4_TRAIN_ARCHETYPES: tuple[ArchetypeSpec, ...] = (
    ArchetypeSpec(
        archetype_id="single_tell_trapper",
        description="单张爱诈、2~3张全真（有真牌优先打2~3张，单张多为诈唬；偏抓多张）",
        single_bluff_when_has_truth=0.35,
        multi_bluff_when_has_truth=0.02,
        truth_multi_bias=0.92,
        bluff_multi_bias=0.04,
        challenge_threshold=0.60,
        single_challenge_base=0.14,
        multi_challenge_base=0.58,
        obs_p_multi_play=0.35,
        obs_p_voluntary_challenge=0.32,
        obs_p_bluff_given_single=0.71,
        obs_p_bluff_given_multi=0.03,
    ),
    ArchetypeSpec(
        archetype_id="multi_tell_bluffer",
        description="镜像风格：2~3张高频诈唬、1张极度诚实（偏抓单张）",
        single_bluff_when_has_truth=0.03,
        multi_bluff_when_has_truth=0.38,
        truth_multi_bias=0.08,
        bluff_multi_bias=0.92,
        challenge_threshold=0.60,
        single_challenge_base=0.58,
        multi_challenge_base=0.14,
        obs_p_multi_play=0.40,
        obs_p_voluntary_challenge=0.41,
        obs_p_bluff_given_single=0.07,
        obs_p_bluff_given_multi=0.95,
    ),
    ArchetypeSpec(
        archetype_id="ultra_honest_rock",
        description="极度诚实岩石：有真牌几乎必真，只在0真牌时被迫单张诈唬",
        single_bluff_when_has_truth=0.02,
        multi_bluff_when_has_truth=0.02,
        truth_multi_bias=0.55,
        bluff_multi_bias=0.05,
        challenge_threshold=0.70,
        single_challenge_base=0.12,
        multi_challenge_base=0.28,
        obs_p_multi_play=0.28,
        obs_p_voluntary_challenge=0.21,
        obs_p_bluff_given_single=0.44,
        obs_p_bluff_given_multi=0.08,
    ),
    ArchetypeSpec(
        archetype_id="chaotic_maniac",
        description="激进诈唬手：单张与多张都高频诈唬，极少主动质疑",
        single_bluff_when_has_truth=0.68,
        multi_bluff_when_has_truth=0.68,
        truth_multi_bias=0.60,
        bluff_multi_bias=0.60,
        challenge_threshold=0.82,
        single_challenge_base=0.08,
        multi_challenge_base=0.14,
        obs_p_multi_play=0.54,
        obs_p_voluntary_challenge=0.13,
        obs_p_bluff_given_single=0.53,
        obs_p_bluff_given_multi=0.75,
    ),
    ArchetypeSpec(
        archetype_id="paranoid_sheriff",
        description="多张警长：极高多张质疑倾向，对单张相对宽容，自己出牌稳健",
        single_bluff_when_has_truth=0.12,
        multi_bluff_when_has_truth=0.06,
        truth_multi_bias=0.45,
        bluff_multi_bias=0.12,
        challenge_threshold=0.52,
        single_challenge_base=0.16,
        multi_challenge_base=0.76,
        obs_p_multi_play=0.24,
        obs_p_voluntary_challenge=0.42,
        obs_p_bluff_given_single=0.38,
        obs_p_bluff_given_multi=0.12,
    ),
    ArchetypeSpec(
        archetype_id="single_hunter",
        description="单张猎手：专抓单张声称，放行多张，自己偏多张真牌",
        single_bluff_when_has_truth=0.14,
        multi_bluff_when_has_truth=0.06,
        truth_multi_bias=0.75,
        bluff_multi_bias=0.18,
        challenge_threshold=0.52,
        single_challenge_base=0.76,
        multi_challenge_base=0.14,
        obs_p_multi_play=0.42,
        obs_p_voluntary_challenge=0.50,
        obs_p_bluff_given_single=0.44,
        obs_p_bluff_given_multi=0.12,
    ),
    ArchetypeSpec(
        archetype_id="balanced_mixed",
        description="均衡混合型：单张与多张均保持中等真假混合，不易被单维度读牌",
        single_bluff_when_has_truth=0.28,
        multi_bluff_when_has_truth=0.26,
        truth_multi_bias=0.50,
        bluff_multi_bias=0.45,
        challenge_threshold=0.62,
        single_challenge_base=0.24,
        multi_challenge_base=0.32,
        obs_p_multi_play=0.36,
        obs_p_voluntary_challenge=0.28,
        obs_p_bluff_given_single=0.34,
        obs_p_bluff_given_multi=0.52,
    ),
    ArchetypeSpec(
        archetype_id="cautious_single_truth",
        description="慢节奏单张诚实型：偏好打 1 张真牌，极少多出，稳健防守",
        single_bluff_when_has_truth=0.05,
        multi_bluff_when_has_truth=0.25,
        truth_multi_bias=0.10,
        bluff_multi_bias=0.10,
        challenge_threshold=0.68,
        single_challenge_base=0.16,
        multi_challenge_base=0.34,
        obs_p_multi_play=0.08,
        obs_p_voluntary_challenge=0.24,
        obs_p_bluff_given_single=0.33,
        obs_p_bluff_given_multi=0.67,
    ),
    ArchetypeSpec(
        archetype_id="pressure_dumper",
        description="多张倾泻施压型：有牌就爱打2~3张（真假皆有），制造高张数压力",
        single_bluff_when_has_truth=0.18,
        multi_bluff_when_has_truth=0.48,
        truth_multi_bias=0.88,
        bluff_multi_bias=0.88,
        challenge_threshold=0.72,
        single_challenge_base=0.14,
        multi_challenge_base=0.24,
        obs_p_multi_play=0.74,
        obs_p_voluntary_challenge=0.23,
        obs_p_bluff_given_single=0.30,
        obs_p_bluff_given_multi=0.62,
    ),
    ArchetypeSpec(
        archetype_id="coward_under_fire",
        description="中枪变怂型：0~1枪高频诈唬，中2+枪后大幅收敛只打真牌",
        single_bluff_when_has_truth=0.52,
        multi_bluff_when_has_truth=0.42,
        truth_multi_bias=0.50,
        bluff_multi_bias=0.50,
        challenge_threshold=0.64,
        single_challenge_base=0.20,
        multi_challenge_base=0.32,
        high_risk_bluff_multiplier=0.12,
        obs_p_multi_play=0.38,
        obs_p_voluntary_challenge=0.28,
        obs_p_bluff_given_single=0.42,
        obs_p_bluff_given_multi=0.53,
    ),
    ArchetypeSpec(
        archetype_id="desperate_gambler",
        description="逆风赌徒型：低风险偏诚实，中2+枪后变得激进诈唬",
        single_bluff_when_has_truth=0.10,
        multi_bluff_when_has_truth=0.10,
        truth_multi_bias=0.45,
        bluff_multi_bias=0.65,
        challenge_threshold=0.56,
        single_challenge_base=0.28,
        multi_challenge_base=0.44,
        high_risk_bluff_multiplier=3.5,
        obs_p_multi_play=0.40,
        obs_p_voluntary_challenge=0.37,
        obs_p_bluff_given_single=0.30,
        obs_p_bluff_given_multi=0.55,
    ),
    ArchetypeSpec(
        archetype_id="mixed_card_trapper",
        description="单张诚实+多张混出陷阱型：1张多为真牌，2~3张常真假混出",
        single_bluff_when_has_truth=0.06,
        multi_bluff_when_has_truth=0.48,
        truth_multi_bias=0.20,
        bluff_multi_bias=0.84,
        challenge_threshold=0.62,
        single_challenge_base=0.42,
        multi_challenge_base=0.18,
        obs_p_multi_play=0.49,
        obs_p_voluntary_challenge=0.31,
        obs_p_bluff_given_single=0.11,
        obs_p_bluff_given_multi=0.85,
    ),
    ArchetypeSpec(
        archetype_id="card_counter_classic",
        description="经典记牌稳健型（对齐 v2/v3 CardCounter 行为分布）",
        single_bluff_when_has_truth=0.22,
        multi_bluff_when_has_truth=0.06,
        truth_multi_bias=0.28,
        bluff_multi_bias=0.08,
        challenge_threshold=0.64,
        single_challenge_base=0.18,
        multi_challenge_base=0.36,
        high_risk_bluff_multiplier=0.30,
        obs_p_multi_play=0.14,
        obs_p_voluntary_challenge=0.25,
        obs_p_bluff_given_single=0.42,
        obs_p_bluff_given_multi=0.19,
    ),
)

# Unseen probe archetypes (competitive, non-suicidal mirror tells + asymmetric bucket hunters)
UNSEEN_MIRROR_SINGLE_BLUFFER = ArchetypeSpec(
    archetype_id="unseen_mirror_single_bluffer",
    description="未见镜像竞技探针 A：2~3张几乎必真、1张几乎必诈，且专抓多张声称",
    single_bluff_when_has_truth=0.32,
    multi_bluff_when_has_truth=0.01,
    truth_multi_bias=0.96,
    bluff_multi_bias=0.02,
    challenge_threshold=0.58,
    single_challenge_base=0.10,
    multi_challenge_base=0.72,
    obs_p_multi_play=0.38,
    obs_p_voluntary_challenge=0.37,
    obs_p_bluff_given_single=0.68,
    obs_p_bluff_given_multi=0.03,
)

UNSEEN_MIRROR_MULTI_BLUFFER = ArchetypeSpec(
    archetype_id="unseen_mirror_multi_bluffer",
    description="未见镜像竞技探针 B：1张几乎必真、2~3张几乎必诈，且专抓单张声称",
    single_bluff_when_has_truth=0.01,
    multi_bluff_when_has_truth=0.32,
    truth_multi_bias=0.04,
    bluff_multi_bias=0.96,
    challenge_threshold=0.58,
    single_challenge_base=0.72,
    multi_challenge_base=0.10,
    obs_p_multi_play=0.39,
    obs_p_voluntary_challenge=0.42,
    obs_p_bluff_given_single=0.05,
    obs_p_bluff_given_multi=0.95,
)

ALL_V4_ARCHETYPES: tuple[ArchetypeSpec, ...] = (
    *V4_TRAIN_ARCHETYPES,
    UNSEEN_MIRROR_SINGLE_BLUFFER,
    UNSEEN_MIRROR_MULTI_BLUFFER,
)

# v5 additional training archetypes:
# - junk_dumper_clearer / tempo_truth_clearer: abstract human-style junk-first multi-bluff + pure-truth hand-clearers
# - neural_single_bluffer: models strong-LLM multi-truth / single-bluff profile to prevent AI-vs-AI belief inversion
JUNK_DUMPER_CLEARER = ArchetypeSpec(
    archetype_id="junk_dumper_clearer",
    description="清废留真抢清牌型：有真牌时优先2~3张甩纯废牌，剩<=3张全真牌立即清牌逼强质，极少主动质疑",
    single_bluff_when_has_truth=0.28,
    multi_bluff_when_has_truth=0.66,
    truth_multi_bias=0.62,
    bluff_multi_bias=0.88,
    challenge_threshold=0.72,
    single_challenge_base=0.10,
    multi_challenge_base=0.14,
    high_risk_bluff_multiplier=0.72,
    obs_p_multi_play=0.67,
    obs_p_voluntary_challenge=0.13,
    obs_p_bluff_given_single=0.29,
    obs_p_bluff_given_multi=0.61,
    prefer_pure_junk_bluff=True,
    prioritize_truth_hand_clear=True,
)

TEMPO_TRUTH_CLEARER = ArchetypeSpec(
    archetype_id="tempo_truth_clearer",
    description="均衡清牌施压型：混合1张与2~3张纯废牌清垃圾，全真必清牌，且会抓高疑多张诈唬",
    single_bluff_when_has_truth=0.22,
    multi_bluff_when_has_truth=0.45,
    truth_multi_bias=0.55,
    bluff_multi_bias=0.72,
    challenge_threshold=0.60,
    single_challenge_base=0.22,
    multi_challenge_base=0.42,
    high_risk_bluff_multiplier=0.55,
    obs_p_multi_play=0.51,
    obs_p_voluntary_challenge=0.32,
    obs_p_bluff_given_single=0.23,
    obs_p_bluff_given_multi=0.56,
    prefer_pure_junk_bluff=True,
    prioritize_truth_hand_clear=True,
)

NEURAL_SINGLE_BLUFFER = ArchetypeSpec(
    archetype_id="neural_single_bluffer",
    description="强模型风格镜像型：2~3张几乎全真、1张中高频诈唬且稳健控节奏，修正AI互打信念反转",
    single_bluff_when_has_truth=0.34,
    multi_bluff_when_has_truth=0.02,
    truth_multi_bias=0.52,
    bluff_multi_bias=0.03,
    challenge_threshold=0.64,
    single_challenge_base=0.22,
    multi_challenge_base=0.14,
    high_risk_bluff_multiplier=0.75,
    obs_p_multi_play=0.18,
    obs_p_voluntary_challenge=0.19,
    obs_p_bluff_given_single=0.56,
    obs_p_bluff_given_multi=0.04,
    prefer_pure_junk_bluff=True,
    prioritize_truth_hand_clear=True,
)

UNSEEN_ADAPTIVE_CLEARER = ArchetypeSpec(
    archetype_id="unseen_adaptive_clearer",
    description="未见高压清牌探针：极高频2~3张纯废牌清垃圾 + 极低质疑率 + 全真必清牌强质终结",
    single_bluff_when_has_truth=0.35,
    multi_bluff_when_has_truth=0.74,
    truth_multi_bias=0.68,
    bluff_multi_bias=0.94,
    challenge_threshold=0.76,
    single_challenge_base=0.08,
    multi_challenge_base=0.10,
    high_risk_bluff_multiplier=0.80,
    obs_p_multi_play=0.74,
    obs_p_voluntary_challenge=0.12,
    obs_p_bluff_given_single=0.20,
    obs_p_bluff_given_multi=0.67,
    prefer_pure_junk_bluff=True,
    prioritize_truth_hand_clear=True,
)

V5_TRAIN_ARCHETYPES: tuple[ArchetypeSpec, ...] = (
    *V4_TRAIN_ARCHETYPES,
    JUNK_DUMPER_CLEARER,
    TEMPO_TRUTH_CLEARER,
    NEURAL_SINGLE_BLUFFER,
)
ALL_V5_ARCHETYPES: tuple[ArchetypeSpec, ...] = (
    *V5_TRAIN_ARCHETYPES,
    UNSEEN_MIRROR_SINGLE_BLUFFER,
    UNSEEN_MIRROR_MULTI_BLUFFER,
    UNSEEN_ADAPTIVE_CLEARER,
)

# v6 human-like phase-split ("early junk dump, late truth clear") archetypes + unseen probe
EARLY_JUNK_TRUTH_CLOSER = ArchetypeSpec(
    archetype_id="early_junk_truth_closer",
    description="先假后真清牌型：手牌>=4时高频2~3张甩纯废牌，残手<=3张锁定全真清牌，极少盲质",
    single_bluff_when_has_truth=0.14,
    multi_bluff_when_has_truth=0.40,
    truth_multi_bias=0.65,
    bluff_multi_bias=0.90,
    challenge_threshold=0.72,
    single_challenge_base=0.12,
    multi_challenge_base=0.18,
    high_risk_bluff_multiplier=0.75,
    obs_p_multi_play=0.77,
    obs_p_voluntary_challenge=0.17,
    obs_p_bluff_given_single=0.25,
    obs_p_bluff_given_multi=0.63,
    prefer_pure_junk_bluff=True,
    prioritize_truth_hand_clear=True,
    early_bluff_boost=0.38,
    late_truth_lock=True,
    obs_p_bluff_given_early=0.75,
    obs_p_bluff_given_late=0.23,
)

BALANCED_HUMAN_TEMPO = ArchetypeSpec(
    archetype_id="balanced_human_tempo",
    description="人类均衡变速型：前期2~3张真假近50/50混打抢节奏，残手留真清牌，选择性抓高疑诈唬",
    single_bluff_when_has_truth=0.18,
    multi_bluff_when_has_truth=0.34,
    truth_multi_bias=0.62,
    bluff_multi_bias=0.78,
    challenge_threshold=0.64,
    single_challenge_base=0.18,
    multi_challenge_base=0.30,
    high_risk_bluff_multiplier=0.65,
    obs_p_multi_play=0.66,
    obs_p_voluntary_challenge=0.24,
    obs_p_bluff_given_single=0.21,
    obs_p_bluff_given_multi=0.50,
    prefer_pure_junk_bluff=True,
    prioritize_truth_hand_clear=True,
    early_bluff_boost=0.18,
    late_truth_lock=True,
    obs_p_bluff_given_early=0.45,
    obs_p_bluff_given_late=0.33,
)

UNSEEN_HUMAN_BAITER = ArchetypeSpec(
    archetype_id="unseen_human_baiter",
    description="未见人类诱杀探针：前期大胆甩2~3张纯废，残手以1~3张全真清牌反钓质疑，极低误质",
    single_bluff_when_has_truth=0.12,
    multi_bluff_when_has_truth=0.38,
    truth_multi_bias=0.58,
    bluff_multi_bias=0.86,
    challenge_threshold=0.74,
    single_challenge_base=0.10,
    multi_challenge_base=0.16,
    high_risk_bluff_multiplier=0.72,
    obs_p_multi_play=0.72,
    obs_p_voluntary_challenge=0.15,
    obs_p_bluff_given_single=0.25,
    obs_p_bluff_given_multi=0.61,
    prefer_pure_junk_bluff=True,
    prioritize_truth_hand_clear=True,
    early_bluff_boost=0.34,
    late_truth_lock=True,
    obs_p_bluff_given_early=0.68,
    obs_p_bluff_given_late=0.29,
)

V6_TRAIN_ARCHETYPES: tuple[ArchetypeSpec, ...] = (
    *V5_TRAIN_ARCHETYPES,
    EARLY_JUNK_TRUTH_CLOSER,
    BALANCED_HUMAN_TEMPO,
)
ALL_V6_ARCHETYPES: tuple[ArchetypeSpec, ...] = (
    *V6_TRAIN_ARCHETYPES,
    UNSEEN_MIRROR_SINGLE_BLUFFER,
    UNSEEN_MIRROR_MULTI_BLUFFER,
    UNSEEN_ADAPTIVE_CLEARER,
    UNSEEN_HUMAN_BAITER,
)
ARCHETYPE_BY_ID: dict[str, ArchetypeSpec] = {spec.archetype_id: spec for spec in ALL_V6_ARCHETYPES}


def create_v4_opponent(class_name: str, name: str | None = None, seed: int = 42, **params: Any) -> BaseAgent:
    """Instantiate either a v4 parameterized/switcher opponent or a classic rule bot."""
    if class_name == "ParameterizedArchetypeBot":
        archetype_id = params.pop("archetype_id")
        if params:
            raise TypeError(f"Unexpected ParameterizedArchetypeBot params: {sorted(params)}")
        if archetype_id not in ARCHETYPE_BY_ID:
            raise ValueError(f"Unknown v4 archetype_id: {archetype_id}")
        return ParameterizedArchetypeBot(ARCHETYPE_BY_ID[archetype_id], seed=seed, name=name or archetype_id)
    if class_name == "MidGameSwitcherBot":
        early_id = params.pop("early_archetype_id")
        late_id = params.pop("late_archetype_id")
        switch_round = int(params.pop("switch_round", 4))
        if params:
            raise TypeError(f"Unexpected MidGameSwitcherBot params: {sorted(params)}")
        if early_id not in ARCHETYPE_BY_ID or late_id not in ARCHETYPE_BY_ID:
            raise ValueError(f"Unknown MidGameSwitcherBot archetype: {early_id} / {late_id}")
        return MidGameSwitcherBot(
            ARCHETYPE_BY_ID[early_id],
            ARCHETYPE_BY_ID[late_id],
            switch_round=switch_round,
            seed=seed,
            name=name or f"switcher_{early_id}_to_{late_id}",
        )
    from liars_agent.agents.rule_bots import create_rule_agent
    return create_rule_agent(class_name, name=name, seed=seed, **params)


# Exact unbiased E[hand_capacity_prior] = P(Hypergeom(20, 8, h) >= c)
_REF_CAP_BY_HAND_AND_COUNT: dict[tuple[int, int], float] = {
    (5, 1): 0.949, (5, 2): 0.694, (5, 3): 0.296,
    (4, 1): 0.898, (4, 2): 0.535, (4, 3): 0.153,
    (3, 1): 0.807, (3, 2): 0.344, (3, 3): 0.049,
    (2, 1): 0.653, (2, 2): 0.147,
    (1, 1): 0.400,
}


class ParameterizedArchetypeBot(BaseAgent):
    """Deterministic bot driven by an ArchetypeSpec."""

    def __init__(self, spec: ArchetypeSpec, seed: int = 42, name: str | None = None) -> None:
        super().__init__(name=name or spec.archetype_id, style_tag=spec.archetype_id)
        self.spec = spec
        self.seed = seed

    def select_action(self, obs: PlayerObservation) -> Tuple[CandidateAction, AgentDecisionRecord]:
        rng = _step_rng(self.seed, obs)
        bluff_prob, _, _ = estimate_heuristic_bluff_belief(obs, use_history_adaptation=False)
        challenge_actions = [a for a in obs.legal_actions if a.action_type == "CHALLENGE"]
        truthful, pure_bluff, mixed_bluff = split_play_actions(obs)
        all_bluffs = pure_bluff + mixed_bluff
        other_active = sum(
            1 for p in obs.players_public_status if p.alive and p.hand_count > 0 and p.seat != obs.observer_seat
        )
        non_suicidal_bluffs = [
            a for a in all_bluffs
            if not (len(a.cards) == len(obs.own_hand) and other_active <= 1)
        ]

        if challenge_actions:
            if len(obs.legal_actions) == 1 or (not truthful and not non_suicidal_bluffs):
                return challenge_actions[0], self._record(obs, bluff_prob, challenge_actions[0])
            assert obs.last_claim is not None
            if obs.hand_capacity_prior is not None and obs.hand_capacity_prior <= 0.0:
                return challenge_actions[0], self._record(obs, bluff_prob, challenge_actions[0])
            claimed_count = obs.last_claim.claimed_count
            claimer_hand_before = obs.last_claim.claimer_remaining_cards + claimed_count
            ref_cap = _REF_CAP_BY_HAND_AND_COUNT.get((claimer_hand_before, claimed_count), 0.50)
            eff_cap = obs.hand_capacity_prior if obs.hand_capacity_prior is not None else ref_cap
            cap_excess_shortage = ref_cap - eff_cap
            base_prob = (
                self.spec.single_challenge_base
                if claimed_count == 1
                else self.spec.multi_challenge_base
            )
            p_ch = base_prob + 0.30 * cap_excess_shortage
            p_ch += 0.08 if not truthful else -0.02
            if obs.last_claim.claimer_remaining_cards == 0:
                p_ch += 0.06
            if obs.own_shots_taken >= 2 and self.spec.high_risk_bluff_multiplier <= 1.0:
                p_ch *= 0.88
            p_ch = min(0.92, max(0.02, p_ch))
            if rng.random() < p_ch:
                return challenge_actions[0], self._record(obs, bluff_prob, challenge_actions[0])

        mult = self.spec.high_risk_bluff_multiplier if obs.own_shots_taken >= 2 else 1.0
        p_single_bluff = min(0.98, max(0.0, self.spec.single_bluff_when_has_truth * mult))
        p_multi_bluff = min(0.98, max(0.0, self.spec.multi_bluff_when_has_truth * mult))

        # When holding <=3 cards and ALL remaining cards are truth, clear the hand immediately
        # to escape the round or force a 100% lethal challenge in 1v1!
        if self.spec.prioritize_truth_hand_clear and truthful:
            truth_clears = [a for a in truthful if len(a.cards) == len(obs.own_hand)]
            if truth_clears:
                chosen = truth_clears[0]
                return chosen, self._record(obs, bluff_prob if obs.last_claim else None, chosen)

        truth_single = [a for a in truthful if len(a.cards) == 1]
        truth_multi = [a for a in truthful if len(a.cards) >= 2]
        if self.spec.prefer_pure_junk_bluff:
            non_suicidal_pure = [
                a for a in pure_bluff
                if not (len(a.cards) == len(obs.own_hand) and other_active <= 1)
            ]
            bluff_pool = non_suicidal_pure or non_suicidal_bluffs or all_bluffs
        else:
            bluff_pool = non_suicidal_bluffs or all_bluffs
        bluff_single = [a for a in bluff_pool if len(a.cards) == 1]
        bluff_multi = [a for a in bluff_pool if len(a.cards) >= 2]

        # Decide whether to bluff or play truthful when both are available
        if truthful and bluff_pool:
            want_multi_if_truth = bool(truth_multi) and rng.random() < self.spec.truth_multi_bias
            want_multi_if_bluff = bool(bluff_multi) and rng.random() < self.spec.bluff_multi_bias
            eff_bluff_prob = p_multi_bluff if want_multi_if_bluff else p_single_bluff
            if self.spec.late_truth_lock and len(obs.own_hand) <= 3:
                eff_bluff_prob = min(eff_bluff_prob, 0.03)
            elif self.spec.early_bluff_boost > 0.0 and len(obs.own_hand) >= 4:
                eff_bluff_prob = min(0.95, eff_bluff_prob + self.spec.early_bluff_boost)
            if rng.random() < eff_bluff_prob:
                if self.spec.early_bluff_boost > 0.0 and len(obs.own_hand) >= 4 and bluff_multi:
                    max_junk_len = max(len(a.cards) for a in bluff_multi)
                    pool = [a for a in bluff_multi if len(a.cards) == max_junk_len]
                else:
                    pool = bluff_multi if (want_multi_if_bluff and bluff_multi) else (bluff_single or bluff_pool)
                chosen = rng.choice(pool)
                return chosen, self._record(obs, bluff_prob if obs.last_claim else None, chosen)
            pool = truth_multi if (want_multi_if_truth and truth_multi) else (truth_single or truthful)
            chosen = rng.choice(pool)
            return chosen, self._record(obs, bluff_prob if obs.last_claim else None, chosen)

        if truthful:
            pool = truth_multi if (truth_multi and rng.random() < self.spec.truth_multi_bias) else (truth_single or truthful)
            chosen = rng.choice(pool)
            return chosen, self._record(obs, bluff_prob if obs.last_claim else None, chosen)

        pool = bluff_multi if (bluff_multi and rng.random() < self.spec.bluff_multi_bias) else (bluff_single or bluff_pool)
        chosen = rng.choice(pool) if pool else obs.legal_actions[0]
        return chosen, self._record(obs, bluff_prob if obs.last_claim else None, chosen)

    def _record(
        self, obs: PlayerObservation, belief: float | None, action: CandidateAction
    ) -> AgentDecisionRecord:
        return AgentDecisionRecord(
            belief_bluff_prob=belief,
            belief_source="heuristic" if obs.last_claim else "none",
            estimated_opponent_style="unknown",
            rationale=describe_action(obs, action),
            rationale_source="action_description",
            opponent_profile=public_opponent_profile(obs),
        )


class MidGameSwitcherBot(BaseAgent):
    """Unseen probe bot that switches strategy mid-game at `switch_round`."""

    def __init__(
        self,
        early_spec: ArchetypeSpec,
        late_spec: ArchetypeSpec,
        switch_round: int = 4,
        seed: int = 999,
        name: str = "unseen_midgame_switcher",
    ) -> None:
        super().__init__(name=name, style_tag="midgame_switcher")
        self.early_bot = ParameterizedArchetypeBot(early_spec, seed=seed, name=name)
        self.late_bot = ParameterizedArchetypeBot(late_spec, seed=seed + 10007, name=name)
        self.switch_round = switch_round

    def select_action(self, obs: PlayerObservation) -> Tuple[CandidateAction, AgentDecisionRecord]:
        active = self.early_bot if obs.round_id < self.switch_round else self.late_bot
        return active.select_action(obs)


def extract_count_conditioned_profile(obs: PlayerObservation, recent_window: int = 3) -> dict[str, dict[str, Any]]:
    """Strictly public, count-conditioned per-seat history statistics (no hidden identities)."""
    events = (*obs.past_public_actions, *obs.current_round_history)
    # Track per-seat voluntary challenge opportunities & actions conditioned on preceding claim size
    by_seat_ch = {
        p.seat: {"s_opp": 0, "s_ch": 0, "m_opp": 0, "m_ch": 0}
        for p in obs.players_public_status
    }
    prev_round: int | None = None
    prev_claimed_count: int | None = None
    for ev in events:
        if ev.round_id != prev_round:
            prev_round = ev.round_id
            prev_claimed_count = None
        if ev.step_id > 1 and not ev.forced_challenge and prev_claimed_count is not None:
            bucket = by_seat_ch.get(ev.actor_seat)
            if bucket is not None:
                if prev_claimed_count == 1:
                    bucket["s_opp"] += 1
                    if ev.action_type == "CHALLENGE":
                        bucket["s_ch"] += 1
                else:
                    bucket["m_opp"] += 1
                    if ev.action_type == "CHALLENGE":
                        bucket["m_ch"] += 1
        prev_claimed_count = ev.claimed_count if ev.action_type == "PLAY" else None

    # Track strictly unchallenged early multi-card plays (excluding pending unchallenged claims).
    early_unchallenged_multi_by_seat: dict[int, int] = {p.seat: 0 for p in obs.players_public_status}
    for idx_ev, ev in enumerate(events):
        if (
            ev.action_type == "PLAY"
            and ev.claimed_count >= 2
            and ev.actor_remaining_cards >= 2
            and idx_ev + 1 < len(events)
            and events[idx_ev + 1].round_id == ev.round_id
            and events[idx_ev + 1].action_type == "PLAY"
            and ev.actor_seat in early_unchallenged_multi_by_seat
        ):
            early_unchallenged_multi_by_seat[ev.actor_seat] += 1

    last_play_by_round: dict[int, Any] = {}
    for ev in obs.past_public_actions:
        if ev.action_type != "PLAY":
            continue
        prev_ev = last_play_by_round.get(ev.round_id)
        if prev_ev is None or ev.step_id >= prev_ev.step_id:
            last_play_by_round[ev.round_id] = ev

    profile: dict[str, dict[str, Any]] = {}
    for player in obs.players_public_status:
        seat = player.seat
        own_events = [e for e in events if e.actor_seat == seat]
        plays = [e for e in own_events if e.action_type == "PLAY"]
        single_plays = sum(1 for e in plays if e.claimed_count == 1)
        multi_plays = sum(1 for e in plays if e.claimed_count >= 2)
        early_plays = sum(1 for e in plays if e.actor_remaining_cards >= 2)
        early_multi_plays = sum(1 for e in plays if e.claimed_count >= 2 and e.actor_remaining_cards >= 2)
        early_unchallenged_multi_plays = early_unchallenged_multi_by_seat[seat]
        opps = sum(1 for e in own_events if e.step_id > 1 and not e.forced_challenge)
        challs = sum(1 for e in own_events if e.action_type == "CHALLENGE" and not e.forced_challenge)
        chall_hits = sum(
            1 for r in obs.past_rounds_history
            if r.challenger_seat == seat and not r.forced_challenge and r.challenge_succeeded
        )

        reveals = [r for r in obs.past_rounds_history if r.claimer_seat == seat]
        single_reveals = [r for r in reveals if r.claimed_count == 1]
        multi_reveals = [r for r in reveals if r.claimed_count >= 2]
        recent_reveals = reveals[-recent_window:]
        clear_reveals = 0
        clear_bluffs = 0
        early_reveals = 0
        early_bluffs = 0
        early_multi_reveals = 0
        early_multi_bluffs = 0
        penultimate_multi_reveals = 0
        penultimate_multi_bluffs = 0
        nonclear_single_reveals = 0
        nonclear_single_bluffs = 0
        late_reveals = 0
        late_bluffs = 0
        for r in reveals:
            ev = last_play_by_round.get(r.round_id)
            matched_ev = (
                ev is not None
                and ev.actor_seat == r.claimer_seat
                and ev.claimed_count == r.claimed_count
            )
            if r.claimed_count == 1 and not (matched_ev and ev.actor_remaining_cards == 0):
                nonclear_single_reveals += 1
                if r.was_bluff:
                    nonclear_single_bluffs += 1
            if matched_ev:
                if ev.actor_remaining_cards == 0:
                    clear_reveals += 1
                    if r.was_bluff:
                        clear_bluffs += 1
                if ev.actor_remaining_cards >= 2:
                    early_reveals += 1
                    if r.was_bluff:
                        early_bluffs += 1
                    if r.claimed_count >= 2:
                        early_multi_reveals += 1
                        if r.was_bluff:
                            early_multi_bluffs += 1
                else:
                    late_reveals += 1
                    if r.was_bluff:
                        late_bluffs += 1
                    if ev.actor_remaining_cards == 1 and r.claimed_count >= 2:
                        penultimate_multi_reveals += 1
                        if r.was_bluff:
                            penultimate_multi_bluffs += 1
        ch_b = by_seat_ch[seat]
        early_censored_multi_flag = bool(early_unchallenged_multi_plays >= 2 and early_multi_reveals == 0)

        profile[str(seat)] = {
            "total_plays": len(plays),
            "single_plays": single_plays,
            "multi_plays": multi_plays,
            "multi_play_rate": multi_plays / len(plays) if plays else None,
            "early_plays": early_plays,
            "early_multi_plays": early_multi_plays,
            "early_unchallenged_multi_plays": early_unchallenged_multi_plays,
            "voluntary_challenges": challs,
            "challenge_opportunities": opps,
            "voluntary_challenge_rate": challs / opps if opps else None,
            "single_challenges": ch_b["s_ch"],
            "single_challenge_opps": ch_b["s_opp"],
            "multi_challenges": ch_b["m_ch"],
            "multi_challenge_opps": ch_b["m_opp"],
            "challenge_hits": chall_hits,
            "reveals_total": len(reveals),
            "bluffs_total": sum(1 for r in reveals if r.was_bluff),
            "single_reveals": len(single_reveals),
            "single_bluffs": sum(1 for r in single_reveals if r.was_bluff),
            "multi_reveals": len(multi_reveals),
            "multi_bluffs": sum(1 for r in multi_reveals if r.was_bluff),
            "recent_reveals": len(recent_reveals),
            "recent_bluffs": sum(1 for r in recent_reveals if r.was_bluff),
            "clear_reveals": clear_reveals,
            "clear_bluffs": clear_bluffs,
            "early_reveals": early_reveals,
            "early_bluffs": early_bluffs,
            "early_multi_reveals": early_multi_reveals,
            "early_multi_bluffs": early_multi_bluffs,
            "penultimate_multi_reveals": penultimate_multi_reveals,
            "penultimate_multi_bluffs": penultimate_multi_bluffs,
            "nonclear_single_reveals": nonclear_single_reveals,
            "nonclear_single_bluffs": nonclear_single_bluffs,
            "late_reveals": late_reveals,
            "late_bluffs": late_bluffs,
            "early_censored_multi_flag": early_censored_multi_flag,
        }
    return profile


def render_count_conditioned_summary(obs: PlayerObservation) -> str:
    """Compact deterministic Chinese summary suitable for v4 prompts (public info only)."""
    prof = extract_count_conditioned_profile(obs)
    lines = ["各座位公开历史统计（按声称张数分桶）:"]
    for seat_str in sorted(prof.keys(), key=int):
        s = prof[seat_str]
        if s["total_plays"] == 0 and s["voluntary_challenges"] == 0:
            lines.append(f"  - Seat {seat_str}: 尚无公开历史")
            continue
        s_rev = f"{s['single_bluffs']}诈/{s['single_reveals']}亮" if s["single_reveals"] else "无亮牌"
        m_rev = f"{s['multi_bluffs']}诈/{s['multi_reveals']}亮" if s["multi_reveals"] else "无亮牌"
        if s["challenge_opportunities"]:
            ch_txt = (
                f"{s['voluntary_challenges']}/{s['challenge_opportunities']}次"
                f"(对1张:{s['single_challenges']}/{s['single_challenge_opps']}, "
                f"对2~3张:{s['multi_challenges']}/{s['multi_challenge_opps']}, "
                f"命中{s['challenge_hits']})"
            )
        else:
            ch_txt = "0次"
        lines.append(
            f"  - Seat {seat_str}: 出牌(1张:{s['single_plays']}次, 2~3张:{s['multi_plays']}次) | "
            f"亮牌(1张:{s_rev}, 2~3张:{m_rev}) | 主动质疑:{ch_txt}"
        )
    return "\n".join(lines)


def render_v5_habit_focus(obs: PlayerObservation) -> str:
    """Compact 2-line adaptive_v5 focus on claimer recent/clear habits and next-seat hunting (public info only)."""
    prof = extract_count_conditioned_profile(obs, recent_window=3)
    lines: list[str] = []
    if obs.last_claim is not None:
        cs = obs.last_claim.claimer_seat
        s = prof.get(str(cs))
        if s is None or (s["total_plays"] == 0 and s["reveals_total"] == 0):
            lines.append(f"【上家习惯焦点】Seat {cs}: 尚无公开出牌/亮牌历史")
        else:
            multi_txt = f"{s['multi_play_rate']:.0%}" if s["multi_play_rate"] is not None else "无"
            s_rev = f"{s['single_bluffs']}诈/{s['single_reveals']}亮" if s["single_reveals"] else "无"
            m_rev = f"{s['multi_bluffs']}诈/{s['multi_reveals']}亮" if s["multi_reveals"] else "无"
            rec_rev = f"{s['recent_bluffs']}诈/{s['recent_reveals']}亮" if s["recent_reveals"] else "无"
            clr_rev = f"{s['clear_bluffs']}诈/{s['clear_reveals']}亮" if s["clear_reveals"] else "无"
            lines.append(
                f"【上家习惯焦点】Seat {cs}: 多张占比={multi_txt} | "
                f"分桶亮牌(1张:{s_rev}, 2~3张:{m_rev}) | 近3次亮牌:{rec_rev} | 清牌亮牌:{clr_rev}"
            )

    by_seat = {p.seat: p for p in obs.players_public_status}
    next_seat: int | None = None
    num_seats = max(4, len(obs.players_public_status))
    for offset in range(1, num_seats):
        cand = (obs.observer_seat + offset) % num_seats
        p = by_seat.get(cand)
        if p is not None and p.alive and p.hand_count > 0:
            next_seat = cand
            break
    if next_seat is not None:
        ns = prof.get(str(next_seat))
        if ns is None or ns["challenge_opportunities"] == 0:
            lines.append(f"【下家质疑焦点】Seat {next_seat}: 尚无主动质疑记录")
        else:
            lines.append(
                f"【下家质疑焦点】Seat {next_seat}: 主动质疑 {ns['voluntary_challenges']}/{ns['challenge_opportunities']}次"
                f"(对1张:{ns['single_challenges']}/{ns['single_challenge_opps']}, "
                f"对2~3张:{ns['multi_challenges']}/{ns['multi_challenge_opps']}, "
                f"命中{ns['challenge_hits']})"
            )
    return "\n".join(lines)


def render_v6_habit_focus(obs: PlayerObservation) -> str:
    """Compact 2-line adaptive_v6 phase-split & SAD censoring focus (100% public info only)."""
    prof = extract_count_conditioned_profile(obs, recent_window=3)
    lines: list[str] = []
    if obs.last_claim is not None:
        cs = obs.last_claim.claimer_seat
        s = prof.get(str(cs))
        if s is None or (s["total_plays"] == 0 and s["reveals_total"] == 0):
            lines.append(f"【上家习惯焦点】Seat {cs}: 尚无公开出牌/亮牌历史")
        else:
            em_rev = (
                f"{s['early_multi_bluffs']}诈/{s['early_multi_reveals']}亮"
                if s["early_multi_reveals"]
                else "无"
            )
            clear_rev = (
                f"{s['clear_bluffs']}诈/{s['clear_reveals']}亮"
                if s["clear_reveals"]
                else "无"
            )
            rec_rev = (
                f"{s['recent_bluffs']}诈/{s['recent_reveals']}亮"
                if s["recent_reveals"]
                else "无"
            )
            censor_tag = (
                " [早甩多张尚未亮牌,注意删失偏差]"
                if s["early_censored_multi_flag"]
                else ""
            )
            pen_tag = (
                f" | 倒数手(余1)多张亮牌:{s['penultimate_multi_bluffs']}诈/{s['penultimate_multi_reveals']}亮"
                if s["penultimate_multi_reveals"] > 0
                else ""
            )
            lines.append(
                f"【上家习惯焦点】Seat {cs}: 早甩(余>=2)多张={s['early_multi_plays']}次"
                f"(未质{s['early_unchallenged_multi_plays']}次, 早甩多张亮牌:{em_rev}) | "
                f"清牌(余0)亮牌:{clear_rev}{pen_tag} | 近3次亮牌:{rec_rev}{censor_tag}"
            )

    by_seat = {p.seat: p for p in obs.players_public_status}
    next_seat: int | None = None
    num_seats = max(4, len(obs.players_public_status))
    for offset in range(1, num_seats):
        cand = (obs.observer_seat + offset) % num_seats
        p = by_seat.get(cand)
        if p is not None and p.alive and p.hand_count > 0:
            next_seat = cand
            break
    if next_seat is not None:
        ns = prof.get(str(next_seat))
        if ns is None or ns["challenge_opportunities"] == 0:
            lines.append(f"【下家质疑焦点】Seat {next_seat}: 尚无主动质疑记录")
        else:
            lines.append(
                f"【下家质疑焦点】Seat {next_seat}: 主动质疑 {ns['voluntary_challenges']}/{ns['challenge_opportunities']}次"
                f"(对1张:{ns['single_challenges']}/{ns['single_challenge_opps']}, "
                f"对2~3张:{ns['multi_challenges']}/{ns['multi_challenge_opps']}, "
                f"命中{ns['challenge_hits']})"
            )
    return "\n".join(lines)
