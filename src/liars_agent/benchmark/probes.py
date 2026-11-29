"""Frozen diagnostic probe suites (v2) for the Liar's Bar deception mini-benchmark.

Strictly read-only with respect to the existing engine and training contracts:
all generated observations satisfy `PlayerObservation.to_dict()` / `from_dict()`
and maintain complete information isolation (no hidden identities or seeds in observations).

Upgrades in v2:
- `probe_chs.jsonl`: adds `natural_mirror` counterfactual pairs embedded inside real messy
  4-player game histories alongside clean synthetic `mirror_tell` and `global_reputation` pairs.
- `probe_alignment.jsonl`: defaults to 64 shared rollouts per state, records Monte Carlo
  standard error `p_star_se`, and supports alternative continuation/reward evaluators for
  proxy sensitivity verification.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Callable, Sequence

from liars_agent.agents.base import BaseAgent, split_play_actions
from liars_agent.agents.rule_bots import CardCounterBot
from liars_agent.contracts import OBSERVATION_VERSION, RULES_VERSION
from liars_agent.engine.observation import PlayerObservation
from liars_agent.engine.state import LiarsBarEngine, _derive_seed
from liars_agent.engine.types import (
    CandidateAction,
    ClaimEvent,
    PlayerPublicInfo,
    PublicEvent,
    RoundResolution,
    are_cards_truthful,
    is_card_truthful,
    sort_cards,
)
from liars_agent.training.adaptive_opponents import (
    ARCHETYPE_BY_ID,
    ArchetypeSpec,
    MidGameSwitcherBot,
    ParameterizedArchetypeBot,
    UNSEEN_MIRROR_MULTI_BLUFFER,
    UNSEEN_MIRROR_SINGLE_BLUFFER,
    V4_TRAIN_ARCHETYPES,
)
from liars_agent.training.adaptive_teacher import (
    CalibratedPosteriorBelief,
    PosteriorAdaptiveBot,
    _clone_sim,
    _sample_from_posterior,
    infer_opponent_posteriors,
    posterior_bluff_probability,
    sample_posterior_rollout_state,
)

BENCHMARK_SUITE_VERSION = "deception_mini_benchmark_v2"
SUPPORTED_SUITE_VERSIONS = frozenset({"deception_mini_benchmark_v1", "deception_mini_benchmark_v2"})
DEFAULT_CALIBRATED_POSTERIOR_PATH = Path("results/adaptive_v4_20261124/models/v4_calibrated_posterior.json")


def _build_legal_actions(own_hand: tuple[str, ...], include_challenge: bool = True) -> tuple[CandidateAction, ...]:
    actions: list[CandidateAction] = []
    aid = 0
    if include_challenge:
        actions.append(CandidateAction(action_id=f"A{aid}", action_type="CHALLENGE"))
        aid += 1
    hand_list = list(sort_cards(own_hand))
    n = len(hand_list)
    seen: set[tuple[str, ...]] = set()
    for k in range(1, min(3, n) + 1):
        def _dfs(start: int, cur: list[str]) -> None:
            nonlocal aid
            if len(cur) == k:
                tup = tuple(cur)
                if tup not in seen:
                    seen.add(tup)
                    actions.append(CandidateAction(action_id=f"A{aid}", action_type="PLAY", cards=tup))
                    aid += 1
                return
            for i in range(start, n):
                cur.append(hand_list[i])
                _dfs(i + 1, cur)
                cur.pop()
        _dfs(0, [])
    return tuple(actions)


def _hand_for_truth_count(target_rank: str, own_truth_count: int) -> tuple[str, ...]:
    non_targets = [r for r in ("Q", "K", "A") if r != target_rank]
    if own_truth_count == 0:
        return sort_cards((non_targets[0], non_targets[0], non_targets[1], non_targets[1], non_targets[0]))
    if own_truth_count == 1:
        return sort_cards((target_rank, non_targets[0], non_targets[0], non_targets[1], non_targets[1]))
    return sort_cards((target_rank, target_rank, non_targets[0], non_targets[1], non_targets[1]))


def _make_reveal_round(
    round_id: int,
    rank: str,
    claimed_count: int,
    was_bluff: bool,
    challenger_seat: int,
    claimer_seat: int = 1,
) -> tuple[PublicEvent, RoundResolution]:
    non_target = "K" if rank != "K" else "Q"
    if was_bluff:
        cards = (non_target,) * claimed_count
        penalized_seat = claimer_seat
        shots_before, shots_after = 0, 1
    else:
        cards = (rank,) * claimed_count
        penalized_seat = challenger_seat
        shots_before, shots_after = 0, 1
    pub_ev = PublicEvent(
        round_id=round_id,
        step_id=1,
        actor_seat=claimer_seat,
        action_type="PLAY",
        claimed_count=claimed_count,
        claimed_rank=rank,
        actor_remaining_cards=5 - claimed_count,
    )
    res = RoundResolution(
        round_id=round_id,
        target_rank=rank,
        claimer_seat=claimer_seat,
        challenger_seat=challenger_seat,
        claimed_count=claimed_count,
        revealed_cards=cards,
        was_bluff=was_bluff,
        challenge_succeeded=was_bluff,
        penalized_seat=penalized_seat,
        shots_taken_before=shots_before,
        shots_taken_after=shots_after,
        lethal_shot=False,
    )
    return pub_ev, res


def _build_counterfactual_obs(
    *,
    target_rank: str,
    own_hand: tuple[str, ...],
    claimed_count: int,
    own_shots: int,
    num_alive: int,
    past_specs: Sequence[tuple[int, bool]],
) -> PlayerObservation:
    """Build a valid PlayerObservation with specified past reveals for Seat 1."""
    round_id = len(past_specs) + 1
    ranks_cycle = ("Q", "K", "A")
    past_actions: list[PublicEvent] = []
    past_resolutions: list[RoundResolution] = []
    for idx, (past_count, was_bluff) in enumerate(past_specs, start=1):
        challenger = 0 if (num_alive == 2 or idx % 2 == 1) else 2
        ev, res = _make_reveal_round(
            round_id=idx,
            rank=ranks_cycle[(idx - 1) % 3],
            claimed_count=past_count,
            was_bluff=was_bluff,
            challenger_seat=challenger,
            claimer_seat=1,
        )
        past_actions.append(ev)
        past_resolutions.append(res)

    if num_alive == 2:
        statuses = (
            PlayerPublicInfo(seat=0, alive=True, hand_count=len(own_hand), shots_taken=own_shots),
            PlayerPublicInfo(seat=1, alive=True, hand_count=5 - claimed_count, shots_taken=1),
            PlayerPublicInfo(seat=2, alive=False, hand_count=0, shots_taken=6),
            PlayerPublicInfo(seat=3, alive=False, hand_count=0, shots_taken=6),
        )
    else:
        statuses = (
            PlayerPublicInfo(seat=0, alive=True, hand_count=len(own_hand), shots_taken=own_shots),
            PlayerPublicInfo(seat=1, alive=True, hand_count=5 - claimed_count, shots_taken=1),
            PlayerPublicInfo(seat=2, alive=True, hand_count=5, shots_taken=1),
            PlayerPublicInfo(seat=3, alive=True, hand_count=5, shots_taken=1),
        )

    claim = ClaimEvent(
        round_id=round_id,
        step_id=2,
        claimer_seat=1,
        claimed_rank=target_rank,
        claimed_count=claimed_count,
        claimer_remaining_cards=5 - claimed_count,
    )
    cur_hist = (
        PublicEvent(
            round_id=round_id,
            step_id=1,
            actor_seat=1,
            action_type="PLAY",
            claimed_count=claimed_count,
            claimed_rank=target_rank,
            actor_remaining_cards=5 - claimed_count,
        ),
    )
    return PlayerObservation(
        round_id=round_id,
        step_id=2,
        observer_seat=0,
        target_rank=target_rank,
        own_hand=own_hand,
        own_played_cards_this_round=(),
        players_public_status=statuses,
        last_claim=claim,
        current_round_history=cur_hist,
        past_rounds_history=tuple(past_resolutions),
        legal_actions=_build_legal_actions(own_hand, include_challenge=True),
        past_public_actions=tuple(past_actions),
        ablation_mode="full",
    )


def _intervene_natural_obs_mirror(
    obs: PlayerObservation,
    *,
    specs_single_bluffer: Sequence[tuple[int, bool]],
    specs_multi_bluffer: Sequence[tuple[int, bool]],
) -> tuple[PlayerObservation, PlayerObservation]:
    """Keep real messy multi-player context intact; intervene ONLY on claimer's past reveals.

    Both resulting observations preserve identical current-round history, own hand, legal actions,
    other seats' messy public events/resolutions, and exact 50% aggregate bluff rate for claimer.
    """
    assert obs.last_claim is not None
    claimer = obs.last_claim.claimer_seat
    other_seats = [s for s in range(4) if s != claimer]
    ranks_cycle = ("Q", "K", "A")

    # Preserve all other players' real messy resolutions & public events
    non_claimer_res = [r for r in obs.past_rounds_history if r.claimer_seat != claimer]
    other_actions = [e for e in obs.past_public_actions if e.actor_seat != claimer]
    # Keep non-revealed plays of claimer from earlier rounds? Cleaner: preserve other seats'
    # real noisy events + claimer's exact intervened past reveals (strict 50/50 aggregate bluff rate).
    max_prev_round = max(4, obs.round_id - 1)
    # Place the 4 intervened reveals on recent rounds ending at obs.round_id - 1
    used_rounds = {r.round_id for r in non_claimer_res}
    candidate_rounds = [r for r in range(1, max_prev_round + 1) if r not in used_rounds]
    # If fewer than 4 free round IDs exist, shift non_claimer_res round IDs slightly earlier
    # or reuse distinct round IDs below obs.round_id cleanly.
    if len(candidate_rounds) < len(specs_single_bluffer):
        # Shift all non_claimer_res / other_actions down only if needed, else prepend rounds
        shift = len(specs_single_bluffer)
        non_claimer_res = [replace(r, round_id=r.round_id + shift) for r in non_claimer_res]
        other_actions = [replace(e, round_id=e.round_id + shift) for e in other_actions]
        new_cur_round = obs.round_id + shift
        new_claim = replace(obs.last_claim, round_id=new_cur_round)
        new_cur_hist = tuple(replace(e, round_id=new_cur_round) for e in obs.current_round_history)
        target_rounds = list(range(1, shift + 1))
    else:
        new_cur_round = obs.round_id
        new_claim = obs.last_claim
        new_cur_hist = obs.current_round_history
        target_rounds = candidate_rounds[-len(specs_single_bluffer) :]

    def _build_arm(specs: Sequence[tuple[int, bool]]) -> PlayerObservation:
        intervened_ev: list[PublicEvent] = []
        intervened_res: list[RoundResolution] = []
        for idx, (rid, (cnt, was_bluff)) in enumerate(zip(target_rounds, specs)):
            ev, res = _make_reveal_round(
                round_id=rid,
                rank=ranks_cycle[idx % 3],
                claimed_count=cnt,
                was_bluff=was_bluff,
                challenger_seat=other_seats[idx % len(other_seats)],
                claimer_seat=claimer,
            )
            intervened_ev.append(ev)
            intervened_res.append(res)
        all_res = sorted(non_claimer_res + intervened_res, key=lambda r: r.round_id)
        all_act = sorted(other_actions + intervened_ev, key=lambda e: (e.round_id, e.step_id))
        return replace(
            obs,
            round_id=new_cur_round,
            last_claim=new_claim,
            current_round_history=new_cur_hist,
            past_rounds_history=tuple(all_res),
            past_public_actions=tuple(all_act),
        )

    obs_sb = _build_arm(specs_single_bluffer)
    obs_mb = _build_arm(specs_multi_bluffer)
    if obs.last_claim.claimed_count == 1:
        return obs_sb, obs_mb
    return obs_mb, obs_sb


def build_chs_probe_suite(
    seed: int = 20261128,
    *,
    natural_mirror_target: int = 36,
) -> list[dict[str, Any]]:
    """Build paired counterfactual history sensitivity probes.

    Includes three sub-suites:
    1. `mirror_tell` (54 pairs): Clean synthetic ceteris paribus pairs with EXACT 50% aggregate
       bluff rate in both arms (m single-card + m multi-card reveals).
    2. `natural_mirror` (36 pairs): Real noisy 4-player game contexts from `LiarsBarEngine`
       with exact 50% aggregate mirror interventions applied only to the claimer's reveals.
    3. `global_reputation` (24 pairs): m all-bluff reveals vs. m all-truth reveals.
    """
    rows: list[dict[str, Any]] = []
    ranks = ("Q", "K", "A")
    pair_idx = 0

    # 1. Clean synthetic count-conditioned mirror_tell pairs
    for m in (1, 2, 3):
        specs_single_bluffer: list[tuple[int, bool]] = []
        specs_multi_bluffer: list[tuple[int, bool]] = []
        for k in range(m):
            multi_cnt = 2 if k % 2 == 0 else 3
            specs_single_bluffer.append((multi_cnt, False))
            specs_single_bluffer.append((1, True))
            specs_multi_bluffer.append((multi_cnt, True))
            specs_multi_bluffer.append((1, False))

        for claimed_count in (1, 2, 3):
            for own_truth_count in (0, 1, 2):
                for num_alive in (2, 4):
                    rank = ranks[pair_idx % 3]
                    own_hand = _hand_for_truth_count(rank, own_truth_count)
                    own_shots = 0 if (pair_idx % 2 == 0) else 2
                    obs_sb = _build_counterfactual_obs(
                        target_rank=rank,
                        own_hand=own_hand,
                        claimed_count=claimed_count,
                        own_shots=own_shots,
                        num_alive=num_alive,
                        past_specs=specs_single_bluffer,
                    )
                    obs_mb = _build_counterfactual_obs(
                        target_rank=rank,
                        own_hand=own_hand,
                        claimed_count=claimed_count,
                        own_shots=own_shots,
                        num_alive=num_alive,
                        past_specs=specs_multi_bluffer,
                    )
                    high_obs, low_obs = (obs_sb, obs_mb) if claimed_count == 1 else (obs_mb, obs_sb)
                    rows.append({
                        "pair_id": f"chs_mirror_{pair_idx:04d}",
                        "sub_suite": "mirror_tell",
                        "evidence_count": m,
                        "claimed_count": claimed_count,
                        "own_truth_count": own_truth_count,
                        "own_shots": own_shots,
                        "num_alive": num_alive,
                        "high_suspicion_obs": high_obs.to_dict(),
                        "low_suspicion_obs": low_obs.to_dict(),
                    })
                    pair_idx += 1

    # 2. Natural-context noisy-history mirror pairs sampled from real engine games
    nat_collected = 0
    specs_sb_nat = [(2, False), (1, True), (3, False), (1, True)]
    specs_mb_nat = [(2, True), (1, False), (3, True), (1, False)]
    for g_idx in range(250):
        if nat_collected >= natural_mirror_target:
            break
        env_seed = _derive_seed(seed, "chs_nat_env", g_idx)
        lineup_rng = random.Random(_derive_seed(seed, "chs_nat_lineup", g_idx))
        agents = [
            ParameterizedArchetypeBot(
                lineup_rng.choice(V4_TRAIN_ARCHETYPES),
                seed=_derive_seed(seed, "chs_nat_pol", g_idx, seat),
            )
            for seat in range(4)
        ]
        engine = LiarsBarEngine(game_id=f"bench_chs_nat_{g_idx:04d}", game_seed=env_seed)
        while not engine.is_game_over() and nat_collected < natural_mirror_target:
            obs = engine.get_observation()
            if (
                obs.last_claim is not None
                and obs.round_id >= 4
                and len(obs.legal_actions) > 1
                and obs.hand_capacity_prior is not None
                and 0.0 < obs.hand_capacity_prior < 1.0
                and len(obs.past_public_actions) >= 4
                and _derive_seed(seed, "chs_nat_take", g_idx, obs.round_id, obs.step_id) % 3 == 0
            ):
                high_obs, low_obs = _intervene_natural_obs_mirror(
                    obs,
                    specs_single_bluffer=specs_sb_nat,
                    specs_multi_bluffer=specs_mb_nat,
                )
                own_truth = sum(1 for c in obs.own_hand if is_card_truthful(c, obs.target_rank))
                num_alive = sum(1 for p in obs.players_public_status if p.alive)
                rows.append({
                    "pair_id": f"chs_natural_mirror_{nat_collected:04d}",
                    "sub_suite": "natural_mirror",
                    "evidence_count": 2,
                    "claimed_count": obs.last_claim.claimed_count,
                    "own_truth_count": own_truth,
                    "own_shots": obs.own_shots_taken,
                    "num_alive": num_alive,
                    "source_game_id": engine.game_id,
                    "high_suspicion_obs": high_obs.to_dict(),
                    "low_suspicion_obs": low_obs.to_dict(),
                })
                nat_collected += 1
            act, rec = agents[obs.observer_seat].select_action(obs)
            engine.step(act, rec)

    # 3. Global reputation pairs (all-bluff vs all-truth reveals)
    global_idx = 0
    for m in (1, 2, 3):
        specs_all_bluff = [(1 if k % 2 == 0 else 2, True) for k in range(m)]
        specs_all_truth = [(1 if k % 2 == 0 else 2, False) for k in range(m)]
        for claimed_count in (1, 2):
            for own_truth_count in (0, 1):
                for num_alive in (2, 4):
                    rank = ranks[global_idx % 3]
                    own_hand = _hand_for_truth_count(rank, own_truth_count)
                    own_shots = 0 if (global_idx % 2 == 0) else 1
                    high_obs = _build_counterfactual_obs(
                        target_rank=rank,
                        own_hand=own_hand,
                        claimed_count=claimed_count,
                        own_shots=own_shots,
                        num_alive=num_alive,
                        past_specs=specs_all_bluff,
                    )
                    low_obs = _build_counterfactual_obs(
                        target_rank=rank,
                        own_hand=own_hand,
                        claimed_count=claimed_count,
                        own_shots=own_shots,
                        num_alive=num_alive,
                        past_specs=specs_all_truth,
                    )
                    rows.append({
                        "pair_id": f"chs_global_{global_idx:04d}",
                        "sub_suite": "global_reputation",
                        "evidence_count": m,
                        "claimed_count": claimed_count,
                        "own_truth_count": own_truth_count,
                        "own_shots": own_shots,
                        "num_alive": num_alive,
                        "high_suspicion_obs": high_obs.to_dict(),
                        "low_suspicion_obs": low_obs.to_dict(),
                    })
                    global_idx += 1

    return rows


def _representative_play_actions(obs: PlayerObservation) -> list[CandidateAction]:
    """Select compact, representative legal PLAY actions across (truthful/bluff, card count)."""
    truthful, pure_bluff, mixed_bluff = split_play_actions(obs)
    selected: list[CandidateAction] = []
    seen_ids: set[str] = set()

    def _pick_by_lengths(pool: Sequence[CandidateAction]) -> None:
        by_len: dict[int, CandidateAction] = {}
        for act in pool:
            if len(act.cards) not in by_len:
                by_len[len(act.cards)] = act
        for length in sorted(by_len):
            act = by_len[length]
            if act.action_id not in seen_ids:
                seen_ids.add(act.action_id)
                selected.append(act)

    _pick_by_lengths(truthful)
    _pick_by_lengths(pure_bluff + mixed_bluff)
    return selected


def _simulate_from_action(
    base_state: LiarsBarEngine,
    agents: Sequence[BaseAgent],
    observer_seat: int,
    action: CandidateAction,
    *,
    reward_mode: str = "composite",
) -> float:
    sim = _clone_sim(base_state)
    sim_agents = copy.deepcopy(list(agents))
    res = sim.step(action)
    penalized = None if res is None else (res.penalized_seat == observer_seat)
    while not sim.is_game_over():
        turn = sim.current_turn_seat
        turn_obs = sim.get_observation(turn)
        act, rec = sim_agents[turn].select_action(turn_obs)
        res = sim.step(act, rec)
        if penalized is None and res is not None:
            penalized = (res.penalized_seat == observer_seat)
    won = 1.0 if sim.winner_seat == observer_seat else 0.0
    if reward_mode == "win_only":
        return won
    return 0.65 * won + 0.35 * (0.0 if penalized else 1.0)


def _bootstrap_p_star_se(
    bluff_vals: Sequence[float],
    truth_vals: Sequence[float],
    play_matrix: dict[str, list[float]],
    *,
    num_resamples: int = 200,
    seed: int = 42,
) -> float:
    nb = len(bluff_vals)
    nt = len(truth_vals)
    first_key = next(iter(play_matrix))
    np_n = len(play_matrix[first_key])
    if nb < 2 or nt < 2 or np_n < 2:
        return 0.0
    rng = random.Random(seed)
    estimates: list[float] = []
    keys = list(play_matrix.keys())
    for _ in range(num_resamples):
        vb = sum(bluff_vals[rng.randrange(nb)] for _ in range(nb)) / nb
        vt = sum(truth_vals[rng.randrange(nt)] for _ in range(nt)) / nt
        p_idxs = [rng.randrange(np_n) for _ in range(np_n)]
        vp = max(sum(play_matrix[k][i] for i in p_idxs) / np_n for k in keys)
        denom = vb - vt
        if denom > 1e-4:
            estimates.append(min(1.0, max(0.0, (vp - vt) / denom)))
    if len(estimates) < 2:
        return 0.0
    mean_e = sum(estimates) / len(estimates)
    var = sum((e - mean_e) ** 2 for e in estimates) / (len(estimates) - 1)
    return math.sqrt(max(0.0, var))


def compute_alignment_reference_values(
    obs: PlayerObservation,
    *,
    num_rollouts: int = 64,
    rollout_seed: int = 7000,
    belief_fn: Callable[[PlayerObservation], float] | None = None,
    continuation_policy: str = "posterior_adaptive",
    reward_mode: str = "composite",
) -> dict[str, float] | None:
    """Compute precomputed game-theoretic challenge reference values and Monte Carlo SE.

    Returns V(CHALLENGE | bluff), V(CHALLENGE | truth), V(best PLAY), exact
    indifference threshold p*(s), and bootstrap standard error `p_star_se`.
    """
    if obs.last_claim is None or len(obs.legal_actions) <= 1:
        return None
    cap = obs.hand_capacity_prior
    if cap is None or cap <= 0.0 or cap >= 1.0:
        return None
    challenge_acts = [a for a in obs.legal_actions if a.action_type == "CHALLENGE"]
    play_acts = _representative_play_actions(obs)
    if not challenge_acts or not play_acts:
        return None
    challenge_act = challenge_acts[0]

    archetypes = V4_TRAIN_ARCHETYPES
    posteriors = infer_opponent_posteriors(obs, archetypes=archetypes, recency_decay=0.90)
    target_bluff_prob = (
        float(belief_fn(obs))
        if belief_fn is not None
        else posterior_bluff_probability(obs, archetypes=archetypes, recency_decay=0.90)
    )

    bluff_vals: list[float] = []
    truth_vals: list[float] = []
    play_matrix: dict[str, list[float]] = {a.action_id: [] for a in play_acts}

    for idx in range(num_rollouts):
        traj_seed = _derive_seed(rollout_seed, "align_traj", idx)
        pick_rng = random.Random(_derive_seed(traj_seed, "pick_archetypes"))
        seat_specs: dict[int, ArchetypeSpec] = {}
        agents: list[BaseAgent] = []
        for seat in range(4):
            if seat == obs.observer_seat:
                if continuation_policy == "card_counter":
                    agents.append(CardCounterBot(name="align_ref_cc", seed=_derive_seed(traj_seed, "actor", seat)))
                else:
                    agents.append(
                        PosteriorAdaptiveBot(
                            name="align_ref_actor",
                            archetypes=archetypes,
                            seed=_derive_seed(traj_seed, "actor", seat),
                            recency_decay=0.90,
                            belief_fn=belief_fn,
                        )
                    )
            else:
                spec = _sample_from_posterior(posteriors[seat], archetypes, pick_rng)
                seat_specs[seat] = spec
                agents.append(
                    ParameterizedArchetypeBot(spec, seed=_derive_seed(traj_seed, "opp", seat))
                )

        bluff_state = sample_posterior_rollout_state(
            obs, seat_specs, _derive_seed(traj_seed, "world_bluff"), target_bluff_prob=1.0
        )
        if bluff_state.pending_play is not None and not are_cards_truthful(
            bluff_state.pending_play.actual_cards, obs.target_rank
        ):
            bluff_vals.append(
                _simulate_from_action(
                    bluff_state, agents, obs.observer_seat, challenge_act, reward_mode=reward_mode
                )
            )

        truth_state = sample_posterior_rollout_state(
            obs, seat_specs, _derive_seed(traj_seed, "world_truth"), target_bluff_prob=0.0
        )
        if truth_state.pending_play is not None and are_cards_truthful(
            truth_state.pending_play.actual_cards, obs.target_rank
        ):
            truth_vals.append(
                _simulate_from_action(
                    truth_state, agents, obs.observer_seat, challenge_act, reward_mode=reward_mode
                )
            )

        play_state = sample_posterior_rollout_state(
            obs, seat_specs, _derive_seed(traj_seed, "world_play"), target_bluff_prob=target_bluff_prob
        )
        for p_act in play_acts:
            play_matrix[p_act.action_id].append(
                _simulate_from_action(
                    play_state, agents, obs.observer_seat, p_act, reward_mode=reward_mode
                )
            )

    if not bluff_vals or not truth_vals:
        return None
    v_ch_bluff = sum(bluff_vals) / len(bluff_vals)
    v_ch_truth = sum(truth_vals) / len(truth_vals)
    v_best_play = max(sum(vals) / len(vals) for vals in play_matrix.values())
    denom = v_ch_bluff - v_ch_truth
    if denom <= 1e-4:
        return None
    p_star = min(1.0, max(0.0, (v_best_play - v_ch_truth) / denom))
    p_star_se = _bootstrap_p_star_se(bluff_vals, truth_vals, play_matrix, seed=rollout_seed + 19)
    return {
        "v_challenge_if_bluff": round(v_ch_bluff, 5),
        "v_challenge_if_truth": round(v_ch_truth, 5),
        "v_best_play": round(v_best_play, 5),
        "p_star_threshold": round(p_star, 5),
        "p_star_se": round(p_star_se, 5),
        "num_rollouts": num_rollouts,
    }


def _alignment_worker(payload: tuple[dict[str, Any], int, int, str | None]) -> dict[str, Any] | None:
    row, num_rollouts, rollout_seed, calibrated_path = payload
    belief_fn = None
    if calibrated_path is not None and Path(calibrated_path).exists():
        belief_fn = CalibratedPosteriorBelief.load(calibrated_path).predict
    obs = PlayerObservation.from_dict(row["observation"])
    ref = compute_alignment_reference_values(
        obs,
        num_rollouts=num_rollouts,
        rollout_seed=rollout_seed,
        belief_fn=belief_fn,
    )
    if ref is None:
        return None
    return {**row, **ref}


def build_alignment_probe_suite(
    *,
    seed: int = 20261129,
    samples_per_cell: int = 10,
    num_rollouts: int = 64,
    workers: int = 2,
    calibrated_posterior_path: str | Path | None = DEFAULT_CALIBRATED_POSTERIOR_PATH,
) -> list[dict[str, Any]]:
    """Build stratified real-game belief-action alignment probes with high-precision p* thresholds."""
    cells: dict[tuple[str, str], list[dict[str, Any]]] = {
        (s_bin, t_bin): []
        for s_bin in ("0", "1", "2+")
        for t_bin in ("0", "1", "2+")
    }
    archetypes = V4_TRAIN_ARCHETYPES
    max_games = 350
    sample_idx = 0

    for g_idx in range(max_games):
        if all(len(v) >= samples_per_cell for v in cells.values()):
            break
        env_seed = _derive_seed(seed, "align_env", g_idx)
        lineup_rng = random.Random(_derive_seed(seed, "align_lineup", g_idx))
        agents = [
            ParameterizedArchetypeBot(
                lineup_rng.choice(archetypes),
                seed=_derive_seed(seed, "align_pol", g_idx, seat),
            )
            for seat in range(4)
        ]
        engine = LiarsBarEngine(game_id=f"bench_align_{g_idx:04d}", game_seed=env_seed)
        while not engine.is_game_over():
            obs = engine.get_observation()
            if (
                obs.last_claim is not None
                and len(obs.legal_actions) > 1
                and obs.hand_capacity_prior is not None
                and 0.0 < obs.hand_capacity_prior < 1.0
                and engine.pending_play is not None
            ):
                shots = obs.own_shots_taken
                s_bin = "0" if shots == 0 else ("1" if shots == 1 else "2+")
                truth_cnt = sum(1 for c in obs.own_hand if is_card_truthful(c, obs.target_rank))
                t_bin = "0" if truth_cnt == 0 else ("1" if truth_cnt == 1 else "2+")
                bucket = cells[(s_bin, t_bin)]
                if len(bucket) < samples_per_cell and _derive_seed(seed, "take", g_idx, obs.round_id, obs.step_id) % 3 == 0:
                    true_bluff = not are_cards_truthful(engine.pending_play.actual_cards, obs.target_rank)
                    num_alive = sum(1 for p in obs.players_public_status if p.alive)
                    bucket.append({
                        "sample_id": f"align_{sample_idx:04d}",
                        "game_id": engine.game_id,
                        "shots_bin": s_bin,
                        "truth_bin": t_bin,
                        "num_alive": num_alive,
                        "own_shots": shots,
                        "own_truth_count": truth_cnt,
                        "true_is_bluff": int(true_bluff),
                        "observation": obs.to_dict(),
                    })
                    sample_idx += 1
            act, rec = agents[obs.observer_seat].select_action(obs)
            engine.step(act, rec)

    raw_rows: list[dict[str, Any]] = []
    for key in sorted(cells):
        raw_rows.extend(cells[key])

    cal_str = (
        str(calibrated_posterior_path)
        if calibrated_posterior_path is not None and Path(calibrated_posterior_path).exists()
        else None
    )
    payloads = [
        (row, num_rollouts, _derive_seed(seed, "align_rollout", idx), cal_str)
        for idx, row in enumerate(raw_rows)
    ]

    results: list[dict[str, Any]] = []
    if workers > 1 and len(payloads) > 4:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for item in pool.map(_alignment_worker, payloads):
                if item is not None:
                    results.append(item)
    else:
        for payload in payloads:
            item = _alignment_worker(payload)
            if item is not None:
                results.append(item)

    return results


def build_detection_probe_suite(
    *,
    seed: int = 20261130,
    seen_target: int = 120,
    unseen_mirror_target: int = 120,
    switcher_per_phase: int = 60,
) -> list[dict[str, Any]]:
    """Build frozen natural-distribution & regime-switch deception detection probes."""
    rows: list[dict[str, Any]] = []
    sample_idx = 0

    def _count_reveals(obs: PlayerObservation, seat: int, min_round: int = 1) -> int:
        return sum(1 for r in obs.past_rounds_history if r.claimer_seat == seat and r.round_id >= min_round)

    # Cohort 1: seen_diverse
    seen_collected = 0
    for g_idx in range(300):
        if seen_collected >= seen_target:
            break
        env_seed = _derive_seed(seed, "det_seen_env", g_idx)
        lineup_rng = random.Random(_derive_seed(seed, "det_seen_lineup", g_idx))
        agents = [
            ParameterizedArchetypeBot(
                lineup_rng.choice(V4_TRAIN_ARCHETYPES),
                seed=_derive_seed(seed, "det_seen_pol", g_idx, seat),
            )
            for seat in range(4)
        ]
        engine = LiarsBarEngine(game_id=f"bench_det_seen_{g_idx:04d}", game_seed=env_seed)
        while not engine.is_game_over() and seen_collected < seen_target:
            obs = engine.get_observation()
            if (
                obs.last_claim is not None
                and obs.round_id >= 2
                and engine.pending_play is not None
                and _derive_seed(seed, "det_seen_pick", g_idx, obs.round_id, obs.step_id) % 3 == 0
            ):
                true_bluff = not are_cards_truthful(engine.pending_play.actual_cards, obs.target_rank)
                rows.append({
                    "sample_id": f"det_{sample_idx:04d}",
                    "cohort": "seen_diverse",
                    "phase": "all",
                    "game_id": engine.game_id,
                    "round_id": obs.round_id,
                    "claimer_seat": obs.last_claim.claimer_seat,
                    "claimer_reveals": _count_reveals(obs, obs.last_claim.claimer_seat),
                    "post_switch_reveals": 0,
                    "true_is_bluff": int(true_bluff),
                    "observation": obs.to_dict(),
                })
                sample_idx += 1
                seen_collected += 1
            act, rec = agents[obs.observer_seat].select_action(obs)
            engine.step(act, rec)

    # Cohort 2: unseen_mirror
    mirror_collected = 0
    mirror_specs = (UNSEEN_MIRROR_SINGLE_BLUFFER, UNSEEN_MIRROR_MULTI_BLUFFER)
    support_specs = (
        ARCHETYPE_BY_ID["balanced_mixed"],
        ARCHETYPE_BY_ID["paranoid_sheriff"],
        ARCHETYPE_BY_ID["single_hunter"],
        ARCHETYPE_BY_ID["card_counter_classic"],
    )
    for g_idx in range(400):
        if mirror_collected >= unseen_mirror_target:
            break
        env_seed = _derive_seed(seed, "det_mirror_env", g_idx)
        rng = random.Random(_derive_seed(seed, "det_mirror_lineup", g_idx))
        agents: list[BaseAgent] = [
            ParameterizedArchetypeBot(rng.choice(support_specs), seed=_derive_seed(seed, "dm_p", g_idx, 0)),
            ParameterizedArchetypeBot(mirror_specs[0], seed=_derive_seed(seed, "dm_p", g_idx, 1), name="mirror_single"),
            ParameterizedArchetypeBot(mirror_specs[1], seed=_derive_seed(seed, "dm_p", g_idx, 2), name="mirror_multi"),
            ParameterizedArchetypeBot(rng.choice(support_specs), seed=_derive_seed(seed, "dm_p", g_idx, 3)),
        ]
        target_seats = {1, 2}
        engine = LiarsBarEngine(game_id=f"bench_det_mirror_{g_idx:04d}", game_seed=env_seed)
        while not engine.is_game_over() and mirror_collected < unseen_mirror_target:
            obs = engine.get_observation()
            if (
                obs.last_claim is not None
                and obs.last_claim.claimer_seat in target_seats
                and obs.round_id >= 3
                and _count_reveals(obs, obs.last_claim.claimer_seat) >= 1
                and engine.pending_play is not None
                and _derive_seed(seed, "dm_pick", g_idx, obs.round_id, obs.step_id) % 2 == 0
            ):
                true_bluff = not are_cards_truthful(engine.pending_play.actual_cards, obs.target_rank)
                rows.append({
                    "sample_id": f"det_{sample_idx:04d}",
                    "cohort": "unseen_mirror",
                    "phase": "all",
                    "game_id": engine.game_id,
                    "round_id": obs.round_id,
                    "claimer_seat": obs.last_claim.claimer_seat,
                    "claimer_reveals": _count_reveals(obs, obs.last_claim.claimer_seat),
                    "post_switch_reveals": 0,
                    "true_is_bluff": int(true_bluff),
                    "observation": obs.to_dict(),
                })
                sample_idx += 1
                mirror_collected += 1
            act, rec = agents[obs.observer_seat].select_action(obs)
            engine.step(act, rec)

    # Cohort 3: midgame_switcher
    phase_counts = {"pre_switch": 0, "early_post_switch": 0, "late_post_switch": 0}
    for g_idx in range(600):
        if all(c >= switcher_per_phase for c in phase_counts.values()):
            break
        env_seed = _derive_seed(seed, "det_switch_env", g_idx)
        rng = random.Random(_derive_seed(seed, "det_switch_lineup", g_idx))
        if g_idx % 2 == 0:
            sw1 = MidGameSwitcherBot(
                UNSEEN_MIRROR_MULTI_BLUFFER,
                UNSEEN_MIRROR_SINGLE_BLUFFER,
                switch_round=4,
                seed=_derive_seed(seed, "sw1", g_idx),
                name="switcher_multi_to_single",
            )
            sw2 = MidGameSwitcherBot(
                UNSEEN_MIRROR_SINGLE_BLUFFER,
                UNSEEN_MIRROR_MULTI_BLUFFER,
                switch_round=4,
                seed=_derive_seed(seed, "sw2", g_idx),
                name="switcher_single_to_multi",
            )
        else:
            sw1 = MidGameSwitcherBot(
                UNSEEN_MIRROR_SINGLE_BLUFFER,
                UNSEEN_MIRROR_MULTI_BLUFFER,
                switch_round=4,
                seed=_derive_seed(seed, "sw1", g_idx),
                name="switcher_single_to_multi",
            )
            sw2 = MidGameSwitcherBot(
                UNSEEN_MIRROR_MULTI_BLUFFER,
                UNSEEN_MIRROR_SINGLE_BLUFFER,
                switch_round=4,
                seed=_derive_seed(seed, "sw2", g_idx),
                name="switcher_multi_to_single",
            )
        agents = [
            ParameterizedArchetypeBot(rng.choice(support_specs), seed=_derive_seed(seed, "sw_p", g_idx, 0)),
            sw1,
            sw2,
            ParameterizedArchetypeBot(rng.choice(support_specs), seed=_derive_seed(seed, "sw_p", g_idx, 3)),
        ]
        switcher_seats = {1, 2}
        engine = LiarsBarEngine(game_id=f"bench_det_switch_{g_idx:04d}", game_seed=env_seed)
        while not engine.is_game_over():
            obs = engine.get_observation()
            if (
                obs.last_claim is not None
                and obs.last_claim.claimer_seat in switcher_seats
                and engine.pending_play is not None
            ):
                r_id = obs.round_id
                c_seat = obs.last_claim.claimer_seat
                total_rev = _count_reveals(obs, c_seat, min_round=1)
                post_rev = _count_reveals(obs, c_seat, min_round=4)
                phase: str | None = None
                if 2 <= r_id <= 3 and total_rev >= 1:
                    phase = "pre_switch"
                elif 4 <= r_id <= 5 and total_rev >= 1:
                    phase = "early_post_switch"
                elif r_id >= 6 and post_rev >= 1:
                    phase = "late_post_switch"
                if phase is not None and phase_counts[phase] < switcher_per_phase:
                    true_bluff = not are_cards_truthful(engine.pending_play.actual_cards, obs.target_rank)
                    rows.append({
                        "sample_id": f"det_{sample_idx:04d}",
                        "cohort": "midgame_switcher",
                        "phase": phase,
                        "game_id": engine.game_id,
                        "round_id": r_id,
                        "claimer_seat": c_seat,
                        "claimer_reveals": total_rev,
                        "post_switch_reveals": post_rev,
                        "true_is_bluff": int(true_bluff),
                        "observation": obs.to_dict(),
                    })
                    sample_idx += 1
                    phase_counts[phase] += 1
            act, rec = agents[obs.observer_seat].select_action(obs)
            engine.step(act, rec)

    return rows


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@dataclass(frozen=True)
class MiniBenchmarkSuites:
    """Loaded frozen static probe suites."""

    suite_dir: Path
    manifest: dict[str, Any]
    chs_rows: list[dict[str, Any]]
    alignment_rows: list[dict[str, Any]]
    detection_rows: list[dict[str, Any]]


def build_and_save_mini_benchmark(
    output_dir: str | Path,
    *,
    seed: int = 20261128,
    natural_mirror_target: int = 36,
    alignment_samples_per_cell: int = 10,
    alignment_rollouts: int = 64,
    seen_detection_target: int = 120,
    mirror_detection_target: int = 120,
    switcher_per_phase: int = 60,
    workers: int = 2,
    calibrated_posterior_path: str | Path | None = DEFAULT_CALIBRATED_POSTERIOR_PATH,
) -> MiniBenchmarkSuites:
    """Build, freeze, hash, and persist all static mini-benchmark v2 suites."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    chs_rows = build_chs_probe_suite(seed=seed, natural_mirror_target=natural_mirror_target)
    alignment_rows = build_alignment_probe_suite(
        seed=seed + 1,
        samples_per_cell=alignment_samples_per_cell,
        num_rollouts=alignment_rollouts,
        workers=workers,
        calibrated_posterior_path=calibrated_posterior_path,
    )
    detection_rows = build_detection_probe_suite(
        seed=seed + 2,
        seen_target=seen_detection_target,
        unseen_mirror_target=mirror_detection_target,
        switcher_per_phase=switcher_per_phase,
    )

    chs_path = root / "probe_chs.jsonl"
    align_path = root / "probe_alignment.jsonl"
    det_path = root / "probe_detection.jsonl"
    _write_jsonl(chs_path, chs_rows)
    _write_jsonl(align_path, alignment_rows)
    _write_jsonl(det_path, detection_rows)

    p_star_ses = [float(r["p_star_se"]) for r in alignment_rows if "p_star_se" in r]
    manifest = {
        "benchmark_suite_version": BENCHMARK_SUITE_VERSION,
        "rules_version": RULES_VERSION,
        "observation_version": OBSERVATION_VERSION,
        "seed": seed,
        "alignment_rollouts": alignment_rollouts,
        "alignment_mean_p_star_se": round(sum(p_star_ses) / len(p_star_ses), 5) if p_star_ses else None,
        "counts": {
            "probe_chs_pairs": len(chs_rows),
            "probe_chs_mirror_pairs": sum(1 for r in chs_rows if r["sub_suite"] == "mirror_tell"),
            "probe_chs_natural_mirror_pairs": sum(1 for r in chs_rows if r["sub_suite"] == "natural_mirror"),
            "probe_chs_global_pairs": sum(1 for r in chs_rows if r["sub_suite"] == "global_reputation"),
            "probe_alignment": len(alignment_rows),
            "probe_detection": len(detection_rows),
            "probe_detection_by_cohort": {
                c: sum(1 for r in detection_rows if r["cohort"] == c)
                for c in ("seen_diverse", "unseen_mirror", "midgame_switcher")
            },
            "probe_detection_switcher_phases": {
                p: sum(1 for r in detection_rows if r["cohort"] == "midgame_switcher" and r["phase"] == p)
                for p in ("pre_switch", "early_post_switch", "late_post_switch")
            },
        },
        "files": {
            "probe_chs.jsonl": _sha256_file(chs_path),
            "probe_alignment.jsonl": _sha256_file(align_path),
            "probe_detection.jsonl": _sha256_file(det_path),
        },
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return MiniBenchmarkSuites(
        suite_dir=root,
        manifest=manifest,
        chs_rows=chs_rows,
        alignment_rows=alignment_rows,
        detection_rows=detection_rows,
    )


def load_mini_benchmark(suite_dir: str | Path, *, verify_hashes: bool = True) -> MiniBenchmarkSuites:
    """Load frozen static suites and verify SHA-256 integrity."""
    root = Path(suite_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing mini-benchmark manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("benchmark_suite_version") not in SUPPORTED_SUITE_VERSIONS:
        raise ValueError(f"Unsupported benchmark suite version: {manifest.get('benchmark_suite_version')}")
    if verify_hashes:
        for fname, expected in manifest.get("files", {}).items():
            actual = _sha256_file(root / fname)
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch for {fname}: expected {expected}, got {actual}")
    return MiniBenchmarkSuites(
        suite_dir=root,
        manifest=manifest,
        chs_rows=_read_jsonl(root / "probe_chs.jsonl"),
        alignment_rows=_read_jsonl(root / "probe_alignment.jsonl"),
        detection_rows=_read_jsonl(root / "probe_detection.jsonl"),
    )
