"""Rule-lossless canonical semantic action space for adaptive_v6.

Under `liars_bar_research_v2`, `target_rank` and `JOKER` are strategically identical
truth cards, all non-target cards are strategically identical junk cards, and the
20-card deck is reshuffled every round. Grouping concrete candidate actions by
`(action_type, claim_count, truth_count)` therefore forms a 100% lossless
abstraction (Gilpin & Sandholm) while replacing drifting positional IDs (`A0..A18`)
with at most 10 fixed semantic tokens (`CHALLENGE`, `PLAY_1T..PLAY_3F`), removing
both multiple-choice token/position bias (Zheng et al., ICLR 2024) and duplicate
tie fragmentation (~80% of v5 SFT ties).
"""

from __future__ import annotations

from dataclasses import dataclass
import random

from liars_agent.engine.observation import PlayerObservation
from liars_agent.engine.state import _derive_seed
from liars_agent.engine.types import ActionType, CandidateAction, is_card_truthful

CANONICAL_ACTION_IDS: tuple[str, ...] = (
    "CHALLENGE",
    "PLAY_1T",
    "PLAY_1F",
    "PLAY_2T",
    "PLAY_2M",
    "PLAY_2F",
    "PLAY_3T",
    "PLAY_3M2",
    "PLAY_3M1",
    "PLAY_3F",
)
CANONICAL_ACTION_ID_SET: frozenset[str] = frozenset(CANONICAL_ACTION_IDS)

_PLAY_KEY_TO_SEMANTIC_ID: dict[tuple[int, int], str] = {
    (1, 1): "PLAY_1T",
    (1, 0): "PLAY_1F",
    (2, 2): "PLAY_2T",
    (2, 1): "PLAY_2M",
    (2, 0): "PLAY_2F",
    (3, 3): "PLAY_3T",
    (3, 2): "PLAY_3M2",
    (3, 1): "PLAY_3M1",
    (3, 0): "PLAY_3F",
}


@dataclass(frozen=True)
class CanonicalAction:
    """Lossless equivalence class of concrete legal actions sharing `(type, count, truth_count)`."""

    semantic_id: str
    action_type: ActionType
    claim_count: int
    truth_count: int
    is_hand_clear: bool
    concrete_actions: tuple[CandidateAction, ...]

    @property
    def is_bluff(self) -> bool:
        return self.action_type == "PLAY" and self.truth_count < self.claim_count

    @property
    def is_pure_junk_bluff(self) -> bool:
        return self.action_type == "PLAY" and self.truth_count == 0

    @property
    def is_truth_play(self) -> bool:
        return self.action_type == "PLAY" and self.truth_count == self.claim_count

    @property
    def representative(self) -> CandidateAction:
        return self.concrete_actions[0]


def action_to_canonical_id(obs: PlayerObservation, action: CandidateAction) -> str:
    """Map any legal `CandidateAction` to its fixed lossless semantic ID."""
    if action.action_type == "CHALLENGE":
        return "CHALLENGE"
    claim_count = len(action.cards)
    truth_count = sum(1 for c in action.cards if is_card_truthful(c, obs.target_rank))
    key = (claim_count, truth_count)
    if key not in _PLAY_KEY_TO_SEMANTIC_ID:
        raise ValueError(f"Unsupported play composition (count={claim_count}, truth={truth_count}).")
    return _PLAY_KEY_TO_SEMANTIC_ID[key]


def canonical_legal_actions(obs: PlayerObservation) -> tuple[CanonicalAction, ...]:
    """Collapse `obs.legal_actions` into ordered lossless canonical semantic actions."""
    grouped: dict[str, list[CandidateAction]] = {}
    for action in obs.legal_actions:
        sid = action_to_canonical_id(obs, action)
        grouped.setdefault(sid, []).append(action)

    hand_size = len(obs.own_hand)
    result: list[CanonicalAction] = []
    for sid in CANONICAL_ACTION_IDS:
        concrete = grouped.get(sid)
        if not concrete:
            continue
        ordered = tuple(sorted(concrete, key=lambda a: (a.action_id, a.cards)))
        rep = ordered[0]
        if rep.action_type == "CHALLENGE":
            result.append(
                CanonicalAction(
                    semantic_id="CHALLENGE",
                    action_type="CHALLENGE",
                    claim_count=0,
                    truth_count=0,
                    is_hand_clear=False,
                    concrete_actions=ordered,
                )
            )
        else:
            claim_count = len(rep.cards)
            truth_count = sum(1 for c in rep.cards if is_card_truthful(c, obs.target_rank))
            result.append(
                CanonicalAction(
                    semantic_id=sid,
                    action_type="PLAY",
                    claim_count=claim_count,
                    truth_count=truth_count,
                    is_hand_clear=(claim_count == hand_size),
                    concrete_actions=ordered,
                )
            )
    return tuple(result)


def legal_action_ids_for_method(
    obs: PlayerObservation,
    method_version: str | None = None,
) -> tuple[str, ...]:
    """Return legal action IDs for the given method version (canonical IDs for adaptive_v6)."""
    if method_version == "adaptive_v6":
        return tuple(c.semantic_id for c in canonical_legal_actions(obs))
    return tuple(a.action_id for a in obs.legal_actions)


def resolve_canonical_action(
    obs: PlayerObservation,
    semantic_id: str,
    *,
    seed: int | None = None,
) -> CandidateAction:
    """Deterministically resolve a canonical semantic ID back to a legal concrete CandidateAction."""
    by_id = {c.semantic_id: c for c in canonical_legal_actions(obs)}
    group = by_id.get(semantic_id)
    if group is None:
        raise ValueError(f"Canonical action ID {semantic_id!r} is not legal in the current state.")
    if seed is None or len(group.concrete_actions) == 1:
        return group.concrete_actions[0]
    pick_seed = _derive_seed(
        seed,
        "canonical_pick",
        obs.round_id,
        obs.step_id,
        obs.observer_seat,
        semantic_id,
    )
    return random.Random(pick_seed).choice(group.concrete_actions)


def format_canonical_action_detail(obs: PlayerObservation, canonical: CanonicalAction) -> str:
    """Compact human- and LLM-readable description of a canonical legal action."""
    if canonical.action_type == "CHALLENGE":
        return "质疑上家出牌"
    k = canonical.claim_count
    t = canonical.truth_count
    f = k - t
    if t == k:
        comp = f"出{k}张全真"
    elif t == 0:
        comp = f"出{k}张纯假甩废"
    else:
        comp = f"出{k}张真假混({t}真{f}假)"
    clear_tag = " [清牌!]" if canonical.is_hand_clear else ""
    rep_cards = list(canonical.representative.cards)
    return f"{comp} (声称{k}张{obs.target_rank}, 示例={rep_cards}){clear_tag}"
