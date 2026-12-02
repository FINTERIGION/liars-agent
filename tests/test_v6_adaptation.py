import ast
import copy
import inspect
import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from liars_agent.agents.canonical_actions import (
    CANONICAL_ACTION_IDS,
    action_to_canonical_id,
    canonical_legal_actions,
    legal_action_ids_for_method,
    resolve_canonical_action,
)
from liars_agent.agents.llm_agent import LLMAgent
from liars_agent.agents.prompt_builder import (
    action_prompt_for_method,
    belief_prompt_for_method,
    format_action_completion,
    render_observation,
    validate_action_decision,
)
from liars_agent.contracts import current_contract, detect_method_version
from liars_agent.engine.observation import PlayerObservation
from liars_agent.engine.replay import verify_replay_determinism
from liars_agent.engine.state import LiarsBarEngine, _derive_seed
from liars_agent.engine.types import (
    AgentDecisionRecord,
    CandidateAction,
    ClaimEvent,
    PlayerPublicInfo,
    PublicEvent,
    RoundResolution,
    sort_cards,
)
from liars_agent.evaluation.endgame_coverage import source_game_identity
from liars_agent.evaluation.endgame_model import _model_metadata, evaluate_endgame_models
from liars_agent.evaluation.metrics import (
    compute_behavioral_profile,
    compute_persona_breakdown,
    compute_phase_challenge_diagnostics,
)
from liars_agent.experiment import (
    DEFAULT_RL_V6_CONFIG,
    _v6_latin_square_persona_map,
    generate_rs_data,
    llm_factory,
    load_config,
    run_pipeline,
    train_rl,
    trial_settings,
)
from liars_agent.training.action_supervision import (
    DEFAULT_ACTION_SUPERVISION_POLICY,
    V6_ACTION_SUPERVISION_POLICY,
    action_target_completions,
    make_action_supervision,
)
from liars_agent.training.action_validation import V6_GROUPS, _summarize_state, evaluate_action_validation
from liars_agent.training.adaptive_opponents import (
    ARCHETYPE_BY_ID,
    BALANCED_HUMAN_TEMPO,
    EARLY_JUNK_TRUTH_CLOSER,
    ParameterizedArchetypeBot,
    UNSEEN_HUMAN_BAITER,
    V6_TRAIN_ARCHETYPES,
    extract_count_conditioned_profile,
    render_v6_habit_focus,
)
from liars_agent.training.adaptive_teacher import (
    CalibratedPosteriorBelief,
    PosteriorAdaptiveBotV6,
    V6_ACTIVE_BELIEF_WEIGHT_INDICES,
    V6_BELIEF_FEATURE_NAMES,
    _archetype_bayes_bluff_prob,
    _classify_v6_decision_regime,
    build_v6_counterfactual_train_samples,
    evaluate_v6_posterior_teacher_values,
    extract_v6_action_samples,
    extract_v6_belief_features,
    extract_v6_belief_samples,
    generate_adaptive_v6_replays,
    infer_opponent_posteriors,
    make_v6_action_sample,
    posterior_bluff_probability,
)
from liars_agent.training.tinker_backend import SampleResult
from liars_agent.training.tinker_rl import (
    RLEpisodeResult,
    RLStepRecord,
    _RLRolloutActor,
    _run_single_rl_episode,
    _v6_val_selection_key,
    compute_group_relative_advantages,
    compute_step_returns,
    compute_v6_aux_weight_scales,
    evaluate_rl_policy_on_validation,
    find_action_token_start,
    find_p_bluff_value_span,
    run_tinker_lora_rl,
)
from liars_agent.training.tinker_train import run_tinker_lora_sft, validate_training_sample
from liars_agent.training.v6_personas import (
    V6_DEFAULT_CAUSAL_SHOT_PENALTY,
    V6_DEFAULT_CHALLENGE_HIT_BONUS,
    V6_DEFAULT_CHALLENGE_MISS_PENALTY,
    V6_DEFAULT_FORCED_TRAP_BONUS,
    V6_DEFAULT_GAMMA,
    V6_DEFAULT_LOW_BELIEF_PANIC_PENALTY,
    V6_DEFAULT_MONOTONY_PENALTY,
    V6_DEFAULT_RL_TEMPERATURE,
    V6_DEFAULT_RL_TOP_P,
    V6_DEFAULT_ROUND_SURVIVAL_WEIGHT,
    V6_DEFAULT_SAMPLING_TEMPERATURE,
    V6_DEFAULT_TRIAL_MAX_TEMPERATURE,
    V6_DEFAULT_WIN_WEIGHT,
    V6_PERSONA_BY_ID,
    V6_PERSONA_IDS,
    V6_SAD_PROBE_HIT_BONUS,
    V6_VAL_MAX_REM0_FALSE_CHAL_RATE,
    V6_VAL_MAX_REM2_C1_FALSE_CHAL_RATE,
    SituationPersonaScheduler,
    assign_distinct_blind_box_personas,
    compute_v6_persona_process_delta,
    is_v6_sad_probe_eligible,
    parse_persona_from_style_tag,
)
from liars_agent.ui.app import (
    InteractiveSessionManager,
    configured_agent_factory,
    render_replay_markdown,
    summarize_replay_personas,
)


def _make_obs(
    own_hand: tuple[str, ...],
    target_rank: str = "A",
    *,
    last_claim: ClaimEvent | None = None,
    num_alive: int = 4,
    past_rounds: tuple[RoundResolution, ...] = (),
    past_actions: tuple[PublicEvent, ...] = (),
    cur_hist: tuple[PublicEvent, ...] | None = None,
    own_shots: int = 0,
    own_played: tuple[str, ...] = (),
    round_id: int = 7,
    step_id: int | None = None,
    forced_only_challenge: bool = False,
) -> PlayerObservation:
    own_hand = sort_cards(own_hand)
    legal: list[CandidateAction] = []
    aid = 0
    if last_claim is not None:
        legal.append(CandidateAction(action_id=f"A{aid}", action_type="CHALLENGE"))
        aid += 1
    if not forced_only_challenge:
        seen = set()
        hand = list(own_hand)
        for k in range(1, min(3, len(hand)) + 1):
            def _dfs(start: int, cur: list[str]) -> None:
                nonlocal aid
                if len(cur) == k:
                    t = tuple(cur)
                    if t not in seen:
                        seen.add(t)
                        legal.append(CandidateAction(action_id=f"A{aid}", action_type="PLAY", cards=t))
                        aid += 1
                    return
                for i in range(start, len(hand)):
                    cur.append(hand[i])
                    _dfs(i + 1, cur)
                    cur.pop()
            _dfs(0, [])

    claimer_rem = last_claim.claimer_remaining_cards if last_claim is not None else 5
    statuses = (
        PlayerPublicInfo(seat=0, alive=True, hand_count=len(own_hand), shots_taken=own_shots),
        PlayerPublicInfo(seat=1, alive=True, hand_count=claimer_rem, shots_taken=1),
        PlayerPublicInfo(seat=2, alive=(num_alive >= 3), hand_count=4 if num_alive >= 3 else 0, shots_taken=1 if num_alive >= 3 else 6),
        PlayerPublicInfo(seat=3, alive=(num_alive >= 4), hand_count=5 if num_alive >= 4 else 0, shots_taken=1 if num_alive >= 4 else 6),
    )
    if cur_hist is None:
        cur_hist = (
            (PublicEvent(round_id, 1, 1, "PLAY", last_claim.claimed_count, last_claim.claimed_rank, claimer_rem),)
            if last_claim is not None
            else ()
        )
    return PlayerObservation(
        round_id=round_id,
        step_id=(step_id if step_id is not None else (2 if last_claim is not None else 1)),
        observer_seat=0,
        target_rank=target_rank,
        own_hand=own_hand,
        own_played_cards_this_round=own_played,
        players_public_status=statuses,
        last_claim=last_claim,
        current_round_history=cur_hist,
        past_rounds_history=past_rounds,
        legal_actions=tuple(legal),
        past_public_actions=past_actions,
        ablation_mode="full",
    )


class _FakeModelInput:
    @classmethod
    def from_ints(cls, ints):
        return list(ints)


class _FakeDatum:
    def __init__(self, model_input, loss_fn_inputs):
        self.model_input = model_input
        self.loss_fn_inputs = loss_fn_inputs


class _FakeSDK:
    ModelInput = _FakeModelInput
    Datum = _FakeDatum


class _CharTok:
    eos_token_id = 1000
    _EOS_MARKER = "\u0003"

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
        return_dict=False,
    ):
        parts = []
        for m in messages:
            if m["role"] == "assistant":
                parts.append(f"<assistant>{m['content']}{self._EOS_MARKER}</assistant>")
            else:
                parts.append(f"<{m['role']}>{m['content']}</{m['role']}>")
        if add_generation_prompt:
            parts.append("<assistant>")
            text = "\n".join(parts[:-1]) + "\n" + parts[-1]
        else:
            text = "\n".join(parts)
        return self.encode(text) if tokenize else text

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in ("0", "1"):
            return [ord(text)]
        marker = "\n<assistant>"
        if marker in text:
            head, tail = text.split(marker, 1)
            compact = head[:64] + marker + tail
        else:
            compact = text[:128]
        out: list[int] = []
        for ch in compact:
            if ch == self._EOS_MARKER:
                out.append(self.eos_token_id)
            else:
                out.append(ord(ch))
        return out

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        out = []
        for t in ids:
            if int(t) == self.eos_token_id:
                continue
            out.append(chr(int(t)))
        return "".join(out)


class _MockLedger:
    def snapshot(self):
        return {"estimated_cost_usd": 0.0}


class _MockFuture:
    def __init__(self, path: str) -> None:
        self.path = path


class _MockTrainClient:
    def save_weights_and_get_sampling_client(self):
        return "mock_sampler"

    def save_state(self, tag: str):
        return _MockFuture(f"tinker://state/{tag}")

    def save_weights_for_sampler(self, tag: str):
        return _MockFuture(f"tinker://sampler/{tag}")


class _MockService:
    def create_training_client_from_state(self, _path: str):
        return _MockTrainClient()

    def create_training_client_from_state_with_optimizer(self, _path: str):
        return _MockTrainClient()


class _MockV6RLBackend:
    sdk = _FakeSDK()
    tokenizer = _CharTok()
    ledger = _MockLedger()
    service = _MockService()

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.seen_persona_prompts: list[str] = []

    def preflight(self) -> None:
        return None

    def sample(self, messages, **kwargs):
        user_msg = messages[-1]["content"]
        self.seen_persona_prompts.append(user_msg)
        rng = random.Random(int(kwargs.get("seed", 0)))
        # Parse legal canonical IDs directly from prompt lines "- PLAY_..." or "- CHALLENGE:"
        legal_ids = []
        for line in user_msg.splitlines():
            s = line.strip()
            if s.startswith("- "):
                token = s[2:].split(":", 1)[0].strip()
                if token in CANONICAL_ACTION_IDS:
                    legal_ids.append(token)
        if not legal_ids:
            legal_ids = ["CHALLENGE"]
        has_claim = "当前待应对声称: 上家" in user_msg
        if has_claim:
            p = 0.80 if rng.random() < 0.45 else 0.20
            if p > 0.5 and "CHALLENGE" in legal_ids:
                sid = "CHALLENGE"
            else:
                plays = [x for x in legal_ids if x != "CHALLENGE"]
                # Differentiate personas slightly so validation spread & multi-play metrics exercise cleanly
                if "快节奏清牌压制路线" in user_msg:
                    multi = [x for x in plays if x.startswith(("PLAY_2", "PLAY_3"))]
                    sid = rng.choice(multi) if multi else rng.choice(plays or legal_ids)
                elif "精准读人反制路线" in user_msg:
                    single = [x for x in plays if x.startswith("PLAY_1")]
                    sid = rng.choice(single) if single else rng.choice(plays or legal_ids)
                else:
                    sid = rng.choice(plays or legal_ids)
            text = f'{{"p_bluff": {p:.2f}, "chosen_action_id": "{sid}"}}'
        else:
            if "快节奏清牌压制路线" in user_msg:
                multi = [x for x in legal_ids if x.startswith(("PLAY_2", "PLAY_3"))]
                sid = rng.choice(multi) if multi else rng.choice(legal_ids)
            elif "精准读人反制路线" in user_msg:
                single = [x for x in legal_ids if x.startswith("PLAY_1")]
                sid = rng.choice(single) if single else rng.choice(legal_ids)
            else:
                sid = rng.choice(legal_ids)
            text = f'{{"p_bluff": null, "chosen_action_id": "{sid}"}}'
        comp_ids = tuple([ord(ch) for ch in text] + [self.tokenizer.eos_token_id])
        return [
            SampleResult(
                text=text,
                stop_reason="stop",
                prompt_tokens=8,
                completion_tokens=len(comp_ids),
                latency_ms=1.0,
                prompt_token_ids=(65, 66, 67, 68),
                completion_token_ids=comp_ids,
                completion_logprobs=tuple([-0.2] * len(comp_ids)),
            )
        ]

    def run_training_batch(
        self,
        client,
        datums,
        *,
        learning_rate=None,
        loss_fn="cross_entropy",
        loss_fn_config=None,
        step_optimizer=True,
    ):
        if not datums:
            raise ValueError("No data provided")
        self.calls.append({
            "loss_fn": loss_fn,
            "loss_fn_config": loss_fn_config,
            "step_optimizer": step_optimizer,
            "datums": list(datums),
        })
        return {"loss": 0.1}


class TestV6Adaptation(unittest.TestCase):
    def test_canonical_actions_and_replay_determinism(self) -> None:
        # 1. Verify bijection across all 5-card truth counts 0..5 and <=9 legal canonical classes
        claim = ClaimEvent(2, 1, 1, "A", 2, 3)
        for n_truth in range(6):
            hand = tuple(["A"] * min(n_truth, 4) + ["JOKER"] * max(0, n_truth - 4) + ["K", "Q", "K", "Q", "K"][: 5 - n_truth])
            obs = _make_obs(hand, target_rank="A", last_claim=claim)
            canon = canonical_legal_actions(obs)
            sids = [c.semantic_id for c in canon]
            self.assertEqual(len(sids), len(set(sids)))
            self.assertLessEqual(len(canon), 9)
            self.assertEqual(legal_action_ids_for_method(obs, "adaptive_v6"), tuple(sids))
            self.assertEqual(
                legal_action_ids_for_method(obs, "adaptive_v5"),
                tuple(a.action_id for a in obs.legal_actions),
            )
            # Every concrete legal action must appear in exactly one canonical class
            covered = [a for c in canon for a in c.concrete_actions]
            self.assertEqual(len(covered), len(obs.legal_actions))
            for c in canon:
                resolved_a = resolve_canonical_action(obs, c.semantic_id, seed=777)
                resolved_b = resolve_canonical_action(obs, c.semantic_id, seed=777)
                self.assertEqual(resolved_a, resolved_b)
                self.assertEqual(action_to_canonical_id(obs, resolved_a), c.semantic_id)

        # Illegal canonical ID raises ValueError
        obs_all_junk = _make_obs(("K", "K", "Q", "Q", "K"), target_rank="A", last_claim=claim)
        with self.assertRaises(ValueError):
            resolve_canonical_action(obs_all_junk, "PLAY_1T", seed=1)

        # 2. Forced-challenge parity: len(canonical) == 1 iff len(legal_actions) == 1
        obs_forced = _make_obs(("A", "K"), target_rank="A", last_claim=claim, forced_only_challenge=True)
        self.assertEqual(len(obs_forced.legal_actions), 1)
        self.assertEqual(legal_action_ids_for_method(obs_forced, "adaptive_v6"), ("CHALLENGE",))

        # 3. Full v6 replay generation passes strict replay determinism verification
        replays = generate_adaptive_v6_replays(4, base_seed=20261202)
        self.assertEqual(len(replays), 4)
        for rep in replays:
            verify_replay_determinism(rep, raise_on_error=True)

    def test_v6_contract_prompts_and_validation(self) -> None:
        c5 = current_contract("adaptive_v5")
        c6 = current_contract("adaptive_v6")
        self.assertNotEqual(c6, c5)
        self.assertEqual(detect_method_version(c6), "adaptive_v6")

        # Build an observation with 6 past rounds to verify 4-round sliding window + U-reordering
        past_actions = tuple(
            PublicEvent(r, 1, 1, "PLAY", 2, ("Q", "K", "A")[(r - 1) % 3], 3)
            for r in range(1, 7)
        )
        past_rounds = tuple(
            RoundResolution(r, ("Q", "K", "A")[(r - 1) % 3], 1, 0, 2, ("K", "Q"), True, True, 1, 0, 1, False)
            for r in range(1, 7)
        )
        # Claimer clears hand with 2 cards (hand_before = 2 < 5, capacity > 0) -> triggers dual_capacity_hint!
        claim_clear = ClaimEvent(7, 4, 1, "A", 2, 0)
        obs_clear = _make_obs(
            ("A", "K", "Q", "Q", "K"),
            target_rank="A",
            last_claim=claim_clear,
            past_rounds=past_rounds,
            past_actions=past_actions,
        )

        # Completion validation strictly enforces canonical semantic IDs and key order
        good = format_action_completion("PLAY_2F", method_version="adaptive_v6", p_bluff=0.73)
        self.assertEqual(good, '{"p_bluff": 0.75, "chosen_action_id": "PLAY_2F"}')
        parsed = validate_action_decision(obs_clear, good, method_version="adaptive_v6")
        self.assertEqual(parsed["chosen_action_id"], "PLAY_2F")
        self.assertAlmostEqual(parsed["p_bluff"], 0.75)

        # Positional ID "A0" must be rejected under adaptive_v6
        with self.assertRaises(ValueError):
            validate_action_decision(obs_clear, '{"p_bluff": 0.75, "chosen_action_id": "A0"}', method_version="adaptive_v6")
        # Reversed key order rejected
        with self.assertRaises(ValueError):
            validate_action_decision(obs_clear, '{"chosen_action_id": "CHALLENGE", "p_bluff": 0.75}', method_version="adaptive_v6")

        # Prompt checks: persona brief, canonical IDs, U-reordering, 4-round window, dual_capacity_hint
        sys_p, usr_p = action_prompt_for_method(obs_clear, "adaptive_v6", persona_id="tempo_clearer")
        self.assertIn("PLAY_1T", sys_p)
        self.assertIn("快节奏清牌压制路线", usr_p)
        self.assertIn("- CHALLENGE:", usr_p)
        self.assertIn("- PLAY_2F:", usr_p)
        self.assertNotIn("- A0:", usr_p)
        # 4-round sliding window drops R1/R2 from raw action log while keeping R3..R6
        self.assertIn("R6/Step1:Seat1->PLAY", usr_p)
        self.assertIn("R3/Step1:Seat1->PLAY", usr_p)
        self.assertNotIn("R1/Step1:Seat1->PLAY", usr_p)
        self.assertNotIn("R2/Step1:Seat1->PLAY", usr_p)
        # Dual capacity hint present when capacity > 0 and hand_before < 5
        self.assertIn("初始5张含", usr_p)
        # Lost in the Middle U-reordering: recent action log appears BEFORE habit focus & summary
        idx_log = usr_p.find("近期过往小局公开动作")
        idx_focus = usr_p.find("【上家习惯焦点】")
        idx_actions = usr_p.find("可选合法候选动作")
        self.assertGreater(idx_log, 0)
        self.assertGreater(idx_focus, idx_log)
        self.assertGreater(idx_actions, idx_focus)

        # Impossible claim (capacity == 0.0) MUST NOT show 5-card capacity hint!
        obs_imp = _make_obs(
            ("A", "A", "A", "A", "JOKER"),
            target_rank="A",
            own_played=("A", "A", "JOKER"),  # 8/8 truth accounted for!
            last_claim=ClaimEvent(7, 4, 1, "A", 2, 0),
        )
        self.assertEqual(obs_imp.hand_capacity_prior, 0.0)
        _, usr_imp = action_prompt_for_method(obs_imp, "adaptive_v6", persona_id="balanced_companion")
        self.assertNotIn("初始5张含", usr_imp)

        # Belief prompt must NEVER leak persona brief
        _, b_usr = belief_prompt_for_method(obs_clear, "adaptive_v6")
        self.assertNotIn("快节奏清牌压制路线", b_usr)
        self.assertNotIn("【本局牌风】", b_usr)
        self.assertIn("初始5张含", b_usr)

        # validate_training_sample enforces valid persona_id on adaptive_v6 action samples
        sample = make_v6_action_sample(
            obs_clear,
            "PLAY_2F",
            "g_v6_test",
            persona_id="tempo_clearer",
            teacher_p_bluff=0.25,
            rollout_candidate_values={sid: (0.85 if sid == "PLAY_2F" else 0.40) for sid in legal_action_ids_for_method(obs_clear, "adaptive_v6")},
        )
        validate_training_sample(sample, method_version="adaptive_v6")
        bad_persona = copy.deepcopy(sample)
        bad_persona["persona_id"] = "nonexistent_persona"
        with self.assertRaises(ValueError):
            validate_training_sample(bad_persona, method_version="adaptive_v6")

    def test_v6_mixed_equilibrium_supervision_and_validation(self) -> None:
        obs = _make_obs(
            ("A", "A", "K", "Q", "K"),
            target_rank="A",
            last_claim=ClaimEvent(4, 2, 1, "A", 2, 3),
        )
        legal_ids = legal_action_ids_for_method(obs, "adaptive_v6")

        # 1. Near-tie PLAY_2T (0.80) & PLAY_2F (0.78) with CHALLENGE far below (0.60) -> mixed_play (2 targets, w=1.0)
        vals_mix = {sid: 0.50 for sid in legal_ids}
        vals_mix["CHALLENGE"] = 0.60
        vals_mix["PLAY_2T"] = 0.80
        vals_mix["PLAY_2F"] = 0.78
        s_mix = make_v6_action_sample(
            obs, "PLAY_2T", "g_mix", persona_id="tempo_clearer", teacher_p_bluff=0.35, rollout_candidate_values=vals_mix
        )
        sup_mix = s_mix["action_supervision"]
        self.assertEqual(sup_mix["group"], "mixed_play")
        self.assertEqual(sup_mix["target_action_ids"], ["PLAY_2F", "PLAY_2T"])
        self.assertEqual(sup_mix["loss_weight"], 1.0)
        self.assertEqual(
            action_target_completions(s_mix, V6_ACTION_SUPERVISION_POLICY),
            [
                '{"p_bluff": 0.35, "chosen_action_id": "PLAY_2F"}',
                '{"p_bluff": 0.35, "chosen_action_id": "PLAY_2T"}',
            ],
        )

        # 2. Audited PLAY-vs-CHALLENGE guard: CHALLENGE at 0.77 (gap 0.03 <= 0.05) MUST keep small_gap (NO mixed_play!)
        vals_guard = dict(vals_mix)
        vals_guard["CHALLENGE"] = 0.77
        s_guard = make_v6_action_sample(
            obs, "PLAY_2T", "g_guard", persona_id="tempo_clearer", teacher_p_bluff=0.55, rollout_candidate_values=vals_guard
        )
        sup_guard = s_guard["action_supervision"]
        self.assertEqual(sup_guard["group"], "small_gap")
        self.assertEqual(sup_guard["target_action_ids"], ["PLAY_2T"])
        self.assertEqual(sup_guard["loss_weight"], 0.5)

        # 3. CHALLENGE best with close PLAY -> small_gap (not mixed_play)
        vals_ch = {sid: 0.50 for sid in legal_ids}
        vals_ch["CHALLENGE"] = 0.82
        vals_ch["PLAY_1T"] = 0.80
        s_ch = make_v6_action_sample(
            obs, "CHALLENGE", "g_ch", persona_id="adaptive_hunter", teacher_p_bluff=0.80, rollout_candidate_values=vals_ch
        )
        self.assertEqual(s_ch["action_supervision"]["group"], "small_gap")
        self.assertEqual(s_ch["action_supervision"]["target_action_ids"], ["CHALLENGE"])

        # 4. Strict v3/v6 pairing enforcement
        with self.assertRaises(ValueError):
            make_action_supervision(s_mix, vals_mix, DEFAULT_ACTION_SUPERVISION_POLICY)

        # 5. action_validation.py V6_GROUPS & canonical evaluation without crash
        self.assertIn("mixed_play", V6_GROUPS)

        class _MockValResult:
            def __init__(self, loss_fn_outputs):
                self.loss_fn_outputs = loss_fn_outputs

        class _MockValBackend:
            sdk = _FakeSDK()
            tokenizer = _CharTok()

            def run_training_batch(self, client, data, *, learning_rate=None):
                outs = []
                for datum in data:
                    weights = datum.loss_fn_inputs["weights"]
                    # Assign a valid negative logprob per answer token so legal logmass <= 0
                    n_ans = sum(1 for w in weights if float(w) > 0)
                    lp = -3.0 / max(1, n_ans)
                    outs.append({"logprobs": [lp if float(w) > 0 else 0.0 for w in weights]})
                return _MockValResult(outs)

        summary = evaluate_action_validation(
            [s_mix, s_guard, s_ch],
            _MockValBackend(),
            client=object(),
            batch_size=4,
            max_seq_length=512,
            policy=V6_ACTION_SUPERVISION_POLICY,
        )
        self.assertIn("mixed_play", summary["subgroups"])
        self.assertEqual(summary["subgroups"]["mixed_play"]["num_samples"], 1)
        self.assertEqual(summary["num_samples"], 3)

    def test_v6_phase_profile_belief_and_sad_probe(self) -> None:
        # 1. Pending claim exclusion in early_unchallenged_multi_plays & SAD censoring flag
        past_actions_censored = (
            PublicEvent(1, 1, 1, "PLAY", 2, "Q", 3),
            PublicEvent(1, 2, 2, "PLAY", 1, "Q", 4),  # Seat 1's R1 early 2c play passed unchallenged!
            PublicEvent(2, 1, 1, "PLAY", 3, "K", 2),
            PublicEvent(2, 2, 2, "PLAY", 1, "K", 4),  # Seat 1's R2 early 3c play passed unchallenged!
        )
        # Current round has a pending 2c early dump from Seat 1 (NOT followed by another PLAY yet!)
        obs_censored = _make_obs(
            ("A", "K", "Q", "Q", "K"),
            target_rank="A",
            last_claim=ClaimEvent(3, 2, 1, "A", 2, 3),
            num_alive=4,
            past_actions=past_actions_censored,
            own_shots=0,
            round_id=3,
        )
        prof = extract_count_conditioned_profile(obs_censored)["1"]
        self.assertEqual(prof["early_unchallenged_multi_plays"], 2)  # Pending R3 claim MUST NOT be counted!
        self.assertEqual(prof["early_multi_reveals"], 0)
        self.assertTrue(prof["early_censored_multi_flag"])
        focus_txt = render_v6_habit_focus(obs_censored)
        self.assertIn("早甩多张尚未亮牌", focus_txt)

        # Once 1 early multi-card reveal occurs (Seat 1's R3 early 2c play is challenged & revealed),
        # early_censored_multi_flag immediately flips False!
        obs_revealed = _make_obs(
            ("A", "K", "Q", "Q", "K"),
            target_rank="A",
            last_claim=ClaimEvent(4, 2, 1, "A", 2, 3),
            num_alive=4,
            past_actions=past_actions_censored + (
                PublicEvent(3, 1, 1, "PLAY", 2, "A", 3),
            ),
            past_rounds=(
                RoundResolution(3, "A", 1, 0, 2, ("K", "Q"), True, True, 1, 0, 1, False),
            ),
            own_shots=0,
            round_id=4,
        )
        prof_rev = extract_count_conditioned_profile(obs_revealed)["1"]
        self.assertEqual(prof_rev["early_multi_reveals"], 1)
        self.assertFalse(prof_rev["early_censored_multi_flag"])

        # 2. SAD floor-safe probe: triggers for adaptive_hunter at shots==0, NOT tempo_clearer, NOT shots>=1, shuts off after reveal
        hunter = PosteriorAdaptiveBotV6(persona_id="adaptive_hunter", seed=7, belief_fn=lambda _o: 0.55)
        tempo = PosteriorAdaptiveBotV6(persona_id="tempo_clearer", seed=7, belief_fn=lambda _o: 0.55)
        act_h, _ = hunter.select_action(obs_censored)
        act_t, _ = tempo.select_action(obs_censored)
        self.assertEqual(act_h.action_type, "CHALLENGE")
        self.assertEqual(act_t.action_type, "PLAY")

        obs_censored_shot1 = _make_obs(
            ("A", "K", "Q", "Q", "K"),
            target_rank="A",
            last_claim=ClaimEvent(3, 2, 1, "A", 2, 3),
            num_alive=4,
            past_actions=past_actions_censored,
            own_shots=1,
            round_id=3,
        )
        act_h_shot1, _ = hunter.select_action(obs_censored_shot1)
        self.assertEqual(act_h_shot1.action_type, "PLAY")
        act_h_rev, _ = hunter.select_action(obs_revealed)
        self.assertEqual(act_h_rev.action_type, "PLAY")

        # 3. Phase-split posterior separates early junk dump (rem=3) vs late truth clear (rem=0) by >= +0.30
        phase_actions = (
            PublicEvent(1, 1, 1, "PLAY", 2, "Q", 3),
            PublicEvent(2, 1, 1, "PLAY", 3, "K", 2),
            PublicEvent(3, 1, 1, "PLAY", 2, "A", 3),
            PublicEvent(4, 1, 1, "PLAY", 3, "Q", 2),
            PublicEvent(4, 2, 2, "PLAY", 1, "Q", 4),
            PublicEvent(4, 3, 1, "PLAY", 2, "Q", 0),
            PublicEvent(5, 1, 1, "PLAY", 2, "K", 3),
            PublicEvent(5, 2, 2, "PLAY", 1, "K", 4),
            PublicEvent(5, 3, 1, "PLAY", 3, "K", 0),
        )
        phase_res = (
            RoundResolution(1, "Q", 1, 0, 2, ("K", "A"), True, True, 1, 0, 1, False),
            RoundResolution(2, "K", 1, 0, 3, ("Q", "Q", "A"), True, True, 1, 1, 2, False),
            RoundResolution(3, "A", 1, 0, 2, ("Q", "K"), True, True, 1, 2, 3, False),
            RoundResolution(4, "Q", 1, 0, 2, ("Q", "Q"), False, False, 0, 0, 1, False),
            RoundResolution(5, "K", 1, 0, 3, ("K", "K", "JOKER"), False, False, 0, 1, 2, False),
        )
        obs_early = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            target_rank="A",
            last_claim=ClaimEvent(6, 2, 1, "A", 2, 3),
            past_rounds=phase_res,
            past_actions=phase_actions,
            round_id=6,
        )
        obs_late = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            target_rank="A",
            last_claim=ClaimEvent(6, 4, 1, "A", 2, 0),
            past_rounds=phase_res,
            past_actions=phase_actions,
            cur_hist=(
                PublicEvent(6, 1, 1, "PLAY", 3, "A", 2),
                PublicEvent(6, 2, 2, "PLAY", 1, "A", 4),
                PublicEvent(6, 3, 1, "PLAY", 2, "A", 0),
            ),
            round_id=6,
        )
        p_early = posterior_bluff_probability(obs_early, archetypes=V6_TRAIN_ARCHETYPES, recency_weighted_shrinkage=True, phase_aware=True)
        p_late = posterior_bluff_probability(obs_late, archetypes=V6_TRAIN_ARCHETYPES, recency_weighted_shrinkage=True, phase_aware=True)
        self.assertGreaterEqual(p_early - p_late, 0.30)

        # 4. 24-dim feature extractor & 26-weight CalibratedPosteriorBelief v6 fit/save/load
        f24 = extract_v6_belief_features(obs_early)
        self.assertEqual(len(f24), 24)
        self.assertTrue(all(math.isfinite(v) for v in f24))

        reps = generate_adaptive_v6_replays(6, base_seed=99)
        b_rows = extract_v6_belief_samples(reps, target_samples=48, seed=99)
        pairs = [(PlayerObservation.from_dict(r["observation"]), int(r["label"])) for r in b_rows]
        cal = CalibratedPosteriorBelief(
            archetypes=V6_TRAIN_ARCHETYPES,
            recency_decay=0.75,
            recency_weighted_shrinkage=True,
            feature_version="v6",
            phase_aware_shrinkage=True,
        )
        cal.fit(pairs, monotonic_reveals=True)
        self.assertEqual(len(cal.weights), 26)
        with tempfile.TemporaryDirectory() as tmp:
            p_path = Path(tmp) / "v6_post.json"
            cal.save(p_path, method_version="adaptive_v6")
            reloaded = CalibratedPosteriorBelief.load(p_path, method_version="adaptive_v6")
            self.assertEqual(reloaded.feature_version, "v6")
            self.assertEqual(len(reloaded.weights), 26)
            self.assertAlmostEqual(reloaded.predict(obs_early), cal.predict(obs_early), places=4)

        # 5. New phase-split archetypes behave cleanly
        for spec in (EARLY_JUNK_TRUTH_CLOSER, BALANCED_HUMAN_TEMPO, UNSEEN_HUMAN_BAITER):
            bot = ParameterizedArchetypeBot(spec, seed=13)
            act, _ = bot.select_action(_make_obs(("A", "K", "K", "Q", "Q"), target_rank="A", last_claim=None))
            self.assertEqual(act.action_type, "PLAY")

    def test_v6_counterfactuals_and_local_pipeline_smoke(self) -> None:
        # 1. 7-regime counterfactual pairs (20 pairs -> 40 samples covering all 7 regimes)
        cf_samples, cf_gids = build_v6_counterfactual_train_samples(20, seed=42, num_rollouts=8)
        self.assertEqual(len(cf_samples), 40)
        self.assertEqual(len(cf_gids), 40)
        regimes: dict[str, int] = {}
        for row in cf_samples:
            validate_training_sample(row, method_version="adaptive_v6")
            reg = row["decision_regime"]
            regimes[reg] = regimes.get(reg, 0) + 1
        self.assertEqual(
            set(regimes.keys()),
            {
                "cf_truth_challenge_flip",
                "cf_early_bluff_late_truth",
                "cf_persona_flip",
                "cf_zero_truth_antipanic",
                "cf_next_seat_exploit",
                "cf_mirror_count_tell",
                "cf_midgame_switch",
            },
        )
        # Verify cf_early_bluff_late_truth positive Δp_bluff >= 0.30
        eb_rows = [r for r in cf_samples if r["decision_regime"] == "cf_early_bluff_late_truth"]
        for i in range(0, len(eb_rows), 2):
            self.assertGreaterEqual(eb_rows[i]["teacher_p_bluff"] - eb_rows[i + 1]["teacher_p_bluff"], 0.30)

        # 2. Config loading & generate_rs_data v6 guard
        config = load_config(Path("configs/sft_qwen35_9b_lora_v6_companion.yaml"))
        self.assertEqual(config["method_version"], "adaptive_v6")
        self.assertEqual(config["contract"], current_contract("adaptive_v6"))
        self.assertTrue(config["rl"]["use_aivat_win"])
        self.assertAlmostEqual(config["rl"]["min_advantage_std"], 0.12)
        self.assertEqual(
            config["rl"]["loss_fn_config"],
            {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28},
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                generate_rs_data(config, Path(tmp), backend=object())  # type: ignore[arg-type]

        # 3. End-to-end local pipeline smoke test
        config["dataset"].update(
            total_target_samples=12,
            belief_target_samples=12,
            num_games=6,
            max_games=12,
            workers=1,
            batch_games=6,
            rollout_trajectories_per_state=4,
            min_advantage_margin=0.0,
            counterfactual_train_pairs=14,
        )
        config["evaluation"].update(num_blocks=1, unseen_belief_samples=12, unseen_belief_max_games=6)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "v6_smoke"
            status = run_pipeline(config, out, stage="local")
            self.assertEqual(status["stages"]["data"], "complete")
            self.assertEqual(status["stages"]["evaluate"], "complete")
            post_path = out / "models/v6_calibrated_posterior.json"
            self.assertTrue(post_path.exists())
            cal = CalibratedPosteriorBelief.load(post_path, method_version="adaptive_v6")
            self.assertEqual(cal.feature_version, "v6")
            self.assertEqual(len(cal.weights), 26)
            self.assertEqual(len(cal.archetypes), len(V6_TRAIN_ARCHETYPES))

            train_rows = [
                json.loads(line)
                for line in (out / "dataset/action_train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertTrue(any(str(r.get("source", "")).startswith("v6_counterfactual") for r in train_rows))
            for row in train_rows:
                validate_training_sample(row, method_version="adaptive_v6")
            for split in ("val", "test"):
                rows = [
                    json.loads(line)
                    for line in (out / f"dataset/action_{split}.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertFalse(any(str(r.get("source", "")).startswith("v6_counterfactual") for r in rows))

    def test_v6_aivat_unbiased_variance_and_forced_challenge_guard(self) -> None:
        # 1 & 2. Exact closed-form chamber-aware AIVAT check + real-engine Monte Carlo (120 episodes):
        # On Round 1 (fresh 4p table rem=[6,6,6,6]), production `_run_single_rl_episode` MUST match:
        # - Opponent penalized & survives: k1 = (1/6)*(1/3 - 6/23) = 5/414
        # - Opponent penalized & dies:     k1 = (5/6)*(6/23 - 1/3) = -25/414
        # - Hero penalized & survives:     k1 = (1/6)*(0 - 5/23)   = -5/138
        # - Hero penalized & dies:         k1 = (5/6)*(5/23)       = 25/138
        k_opp_surv = (1.0 / 6.0) * (1.0 / 3.0 - 6.0 / 23.0)
        k_opp_die = (5.0 / 6.0) * (6.0 / 23.0 - 1.0 / 3.0)
        k_hero_surv = (1.0 / 6.0) * (0.0 - 5.0 / 23.0)
        k_hero_die = (5.0 / 6.0) * (5.0 / 23.0)
        backend = _MockV6RLBackend()
        opps = [
            lambda s: ParameterizedArchetypeBot(EARLY_JUNK_TRUTH_CLOSER, seed=s),
            lambda s: ParameterizedArchetypeBot(BALANCED_HUMAN_TEMPO, seed=s),
            lambda s: ParameterizedArchetypeBot(ARCHETYPE_BY_ID["single_hunter"], seed=s),
        ]
        raw_wins: list[float] = []
        aivat_wins: list[float] = []
        fut_terms: list[float] = []
        r1_opp_checked = 0
        r1_hero_checked = 0
        gamma = 0.90
        for g in range(120):
            ep = _run_single_rl_episode(
                backend,  # type: ignore[arg-type]
                "mock_sampler",
                opps,
                env_seed=5000 + g,
                seat=g % 4,
                actor_seed=6000 + g,
                group_seed=7000 + g,
                game_id=f"aivat_mc_{g}",
                method_version="adaptive_v6",
                temperature=0.65,
                top_p=0.90,
                max_new_tokens=64,
                persona_id=V6_PERSONA_IDS[g % 4],
            )
            raw_w = 1.0 if ep.won else 0.0
            raw_wins.append(raw_w)
            self.assertIsNotNone(ep.aivat_win_value)
            self.assertGreaterEqual(len(ep.round_aivat_terms), 1)
            self.assertAlmostEqual(
                float(ep.aivat_win_value),
                raw_w + sum(k for _, _, k in ep.round_aivat_terms),
                places=10,
            )
            r1_id, r1_alive, r1_k = ep.round_aivat_terms[0]
            self.assertEqual((r1_id, r1_alive), (1, 4))
            if ep.round_penalized_seat[1] == ep.seat:
                r1_hero_checked += 1
                self.assertTrue(
                    abs(r1_k - k_hero_surv) < 1e-9 or abs(r1_k - k_hero_die) < 1e-9,
                    f"Unexpected hero R1 k_r={r1_k}",
                )
            else:
                r1_opp_checked += 1
                self.assertTrue(
                    abs(r1_k - k_opp_surv) < 1e-9 or abs(r1_k - k_opp_die) < 1e-9,
                    f"Unexpected opponent R1 k_r={r1_k}",
                )
            aivat_wins.append(float(ep.aivat_win_value))
            for st in ep.steps:
                fut = sum(
                    (gamma ** (max(0, r - st.round_id) + 2.0 * max(0, n_r - 1))) * k_r
                    for r, n_r, k_r in ep.round_aivat_terms
                    if r >= st.round_id
                )
                fut_terms.append(fut)
        self.assertGreater(r1_opp_checked, 0)
        self.assertGreater(r1_hero_checked, 0)

        mean_raw = sum(raw_wins) / len(raw_wins)
        mean_aivat = sum(aivat_wins) / len(aivat_wins)
        var_raw = sum((x - mean_raw) ** 2 for x in raw_wins) / len(raw_wins)
        var_aivat = sum((x - mean_aivat) ** 2 for x in aivat_wins) / len(aivat_wins)
        mean_fut = sum(fut_terms) / max(1, len(fut_terms))
        self.assertLess(abs(mean_aivat - mean_raw), 0.08)
        self.assertLess(var_aivat, var_raw)
        self.assertLess(abs(mean_fut), 0.03)

        # 3. Verify audited forced-challenge cross-round guard in _run_single_rl_episode
        # Run 30 games with forced-challenge-prone opponents; unconditionally assert >=1 checked challenge & valid pen
        checked_challenges = 0
        for g in range(30):
            ep = _run_single_rl_episode(
                backend,  # type: ignore[arg-type]
                "mock_sampler",
                opps,
                env_seed=9000 + g,
                seat=0,
                actor_seed=9100 + g,
                group_seed=9200 + g,
                game_id=f"fc_guard_{g}",
                method_version="adaptive_v6",
                temperature=0.65,
                top_p=0.90,
                max_new_tokens=64,
                persona_id="tempo_clearer",
            )
            for st in ep.steps:
                if st.action_type == "CHALLENGE":
                    self.assertIsNotNone(st.challenge_succeeded)
                    pen = ep.round_penalized_seat.get(st.round_id)
                    self.assertIsNotNone(pen)
                    checked_challenges += 1
                    if st.challenge_succeeded:
                        self.assertNotEqual(pen, ep.seat)
                    else:
                        self.assertEqual(pen, ep.seat)
        self.assertGreater(checked_challenges, 0)

    def test_v6_rl_drgrpo_dapo_ridge_aux_and_pcsp(self) -> None:
        # 1. RIDGE modulation, causal_shot_penalty isolation, fallback guard, per-round cap & monotony targeting
        ep_v6 = RLEpisodeResult(
            game_id="ridge_test",
            seat=0,
            won=False,
            round_penalized_seat={1: 1, 2: 0, 3: 1, 4: 1},
            persona_id="tempo_clearer",
            steps=(
                # R1: 2 multi-bluff passes in SAME round -> bonus only awarded ONCE!
                RLStepRecord(1, 1, (1,), (2,), (-0.1,), "PLAY", False, persona_id="tempo_clearer", claim_count=2, was_pure_junk_bluff=True, bluff_passed=True, own_shots_taken_at_step=0, num_alive_at_step=4),
                RLStepRecord(1, 3, (1,), (2,), (-0.1,), "PLAY", False, persona_id="tempo_clearer", claim_count=2, was_pure_junk_bluff=True, bluff_passed=True, own_shots_taken_at_step=0, num_alive_at_step=4),
                # R2: innocent PLAY step on a round where seat 0 got penalized (e.g. forced challenge) -> NO causal_shot_penalty!
                RLStepRecord(2, 1, (1,), (2,), (-0.1,), "PLAY", False, persona_id="tempo_clearer", claim_count=1, was_truth_play=True, caught_bluff_this_round=False, had_multi_play_opp=True, own_shots_taken_at_step=0, num_alive_at_step=4),
                # R2: causal failed challenge on same penalized round -> gets causal_shot_penalty (-0.10) + challenge_miss_penalty (-0.05) = -0.15!
                RLStepRecord(2, 2, (1,), (2,), (-0.1,), "CHALLENGE", False, persona_id="tempo_clearer", challenge_succeeded=False, had_truth_card=True),
                # R3: RIDGE 1v1 (num_alive=2) truth hand clear + forced trap -> 1.35x multiplier!
                RLStepRecord(3, 1, (1,), (2,), (-0.1,), "PLAY", False, persona_id="tempo_clearer", claim_count=2, was_truth_play=True, cleared_hand=True, forced_trap_succeeded=True, num_alive_at_step=2),
                # R4: RIDGE high-risk brake (shots>=3) multi-bluff pass -> 0.50x multiplier!
                RLStepRecord(4, 1, (1,), (2,), (-0.1,), "PLAY", False, persona_id="tempo_clearer", claim_count=2, was_pure_junk_bluff=True, bluff_passed=True, own_shots_taken_at_step=3, num_alive_at_step=3),
                # R4: fallback step gets ZERO positive bonus
                RLStepRecord(4, 2, (1,), (2,), (-0.1,), "PLAY", True, persona_id="tempo_clearer", claim_count=2, was_truth_play=True, cleared_hand=True, forced_trap_succeeded=True, num_alive_at_step=2),
            ),
        )
        rets = compute_step_returns(
            ep_v6,
            win_weight=0.0,
            round_survival_weight=0.05,
            fallback_penalty=-1.0,
            causal_shot_penalty=-0.10,
            challenge_miss_penalty=-0.05,
            monotony_penalty=-0.08,
            use_v6_persona_shaping=True,
        )
        spec_tc = V6_PERSONA_BY_ID["tempo_clearer"]
        # R1 step 0 gets survival + multi_bluff_pass_bonus; step 1 gets survival ONLY (per-round cap!)
        self.assertAlmostEqual(rets[0], 0.05 + spec_tc.multi_bluff_pass_bonus, places=6)
        self.assertAlmostEqual(rets[1], 0.05, places=6)
        # R2 innocent PLAY gets 0.0 survival ONLY (no -0.10 causal shot penalty!), while causal failed CHALLENGE gets -0.15!
        self.assertAlmostEqual(rets[2], 0.0, places=6)
        self.assertAlmostEqual(rets[3], -0.15, places=6)
        # R3 1v1 clear + forced trap + multi_truth: 1.35x on clear & forced trap!
        expected_r3 = 0.05 + spec_tc.truth_clear_bonus * 1.35 + spec_tc.forced_trap_bonus * 1.35 + spec_tc.multi_truth_play_bonus
        self.assertAlmostEqual(rets[4], expected_r3, places=6)
        # R4 high-risk brake (shots=3): 0.50x on multi_bluff_pass_bonus
        self.assertAlmostEqual(rets[5], 0.05 + spec_tc.multi_bluff_pass_bonus * 0.50, places=6)
        # R4 fallback: survival + fallback_penalty ONLY (zero clear/trap bonus!)
        self.assertAlmostEqual(rets[6], 0.05 - 1.0, places=6)

        # Monotony penalty targets ONLY claim_count==1 & had_multi_play_opp==True when ratio > max_single_card_ratio
        ep_mono = RLEpisodeResult(
            game_id="mono_test",
            seat=0,
            won=False,
            round_penalized_seat={1: 1, 2: 1, 3: 1, 4: 1},
            persona_id="tempo_clearer",  # max_single_card_ratio = 0.65
            steps=(
                RLStepRecord(1, 1, (1,), (2,), (-0.1,), "PLAY", False, persona_id="tempo_clearer", claim_count=1, had_multi_play_opp=True),
                RLStepRecord(2, 1, (1,), (2,), (-0.1,), "PLAY", False, persona_id="tempo_clearer", claim_count=1, had_multi_play_opp=True),
                RLStepRecord(3, 1, (1,), (2,), (-0.1,), "PLAY", False, persona_id="tempo_clearer", claim_count=1, had_multi_play_opp=True),
                RLStepRecord(4, 1, (1,), (2,), (-0.1,), "PLAY", False, persona_id="tempo_clearer", claim_count=1, had_multi_play_opp=False),
            ),
        )
        m_rets = compute_step_returns(
            ep_mono, win_weight=0.0, round_survival_weight=0.05, monotony_penalty=-0.08, use_v6_persona_shaping=True
        )
        self.assertAlmostEqual(m_rets[0], 0.05 - 0.08, places=6)
        self.assertAlmostEqual(m_rets[3], 0.05, places=6)  # had_multi_play_opp=False untouched!

        # 2. Dr. GRPO min_advantage_std=0.12 prevents all-lose tiny-noise blowup without flattening strong groups
        low_ep1 = RLEpisodeResult("l1", 0, False, {1: 0}, (RLStepRecord(1, 1, (1,), (2,), (-0.1,), "PLAY", False, persona_id="tempo_clearer", claim_count=2, was_truth_play=True),), persona_id="tempo_clearer")
        low_ep2 = RLEpisodeResult("l2", 0, False, {1: 0}, (RLStepRecord(1, 1, (1,), (2,), (-0.1,), "PLAY", False, persona_id="tempo_clearer", claim_count=1, was_truth_play=True),), persona_id="tempo_clearer")
        pairs_no_floor, _ = compute_group_relative_advantages(
            [low_ep1, low_ep2], win_weight=0.50, round_survival_weight=0.05, use_v6_persona_shaping=True, min_advantage_std=0.0
        )
        pairs_floor, _ = compute_group_relative_advantages(
            [low_ep1, low_ep2], win_weight=0.50, round_survival_weight=0.05, use_v6_persona_shaping=True, min_advantage_std=0.12
        )
        self.assertGreater(abs(pairs_no_floor[0][1]), 0.99)
        self.assertLess(abs(pairs_floor[0][1]), 0.30)

        # 3. MRTPO token boundaries across ALL 10 canonical IDs x all 21 p_bluff values + null + EOS
        tok = _CharTok()
        p_vals: list[float | None] = [None] + [round(i * 0.05, 2) for i in range(21)]
        for sid in CANONICAL_ACTION_IDS:
            for pv in p_vals:
                txt = format_action_completion(sid, method_version="adaptive_v6", p_bluff=pv)
                ids = [ord(ch) for ch in txt] + [tok.eos_token_id]
                a_start = find_action_token_start(ids, tok)
                self.assertGreater(a_start, 0)
                self.assertLess(a_start, len(ids))
                v_span = find_p_bluff_value_span(ids, tok)
                if pv is None:
                    self.assertIsNone(v_span)
                else:
                    self.assertIsNotNone(v_span)
                    vs, ve = v_span  # type: ignore[misc]
                    self.assertGreater(vs, 0)
                    self.assertLess(vs, ve)
                    self.assertLessEqual(ve, a_start)

        # 4. End-to-end run_tinker_lora_rl (v6): DAPO Clip-Higher, 4-persona coverage, clamped span norm,
        # Forward-KL action aux weight splitting, Latin-square PCSP validation & anti-deadlock selection key
        src_meta = {
            "contract": current_contract("adaptive_v6"),
            "base_model": "Qwen/Qwen3.5-9B",
            "state_path": "tinker://sft/state",
            "sampler_path": "tinker://sft/sampler",
            "lora_config": {"r": 16, "train_mlp": True, "train_attn": True, "train_unembed": False},
        }
        opps = [
            lambda s: ParameterizedArchetypeBot(EARLY_JUNK_TRUTH_CLOSER, seed=s),
            lambda s: ParameterizedArchetypeBot(BALANCED_HUMAN_TEMPO, seed=s),
            lambda s: ParameterizedArchetypeBot(ARCHETYPE_BY_ID["single_hunter"], seed=s),
        ]
        # Create a mini action_train.jsonl with mixed_play sample to verify action_aux_weight / len(completions)
        obs_aux = _make_obs(("A", "A", "K", "Q", "K"), target_rank="A", last_claim=ClaimEvent(4, 2, 1, "A", 2, 3))
        lids = legal_action_ids_for_method(obs_aux, "adaptive_v6")
        vals_aux = {sid: 0.50 for sid in lids}
        vals_aux["CHALLENGE"] = 0.55
        vals_aux["PLAY_2T"] = 0.80
        vals_aux["PLAY_2F"] = 0.78
        aux_rows = [
            make_v6_action_sample(obs_aux, "PLAY_2T", f"aux_{pid}", persona_id=pid, teacher_p_bluff=0.35, rollout_candidate_values=vals_aux)
            for pid in V6_PERSONA_IDS
        ]
        with tempfile.TemporaryDirectory() as tmp:
            aux_path = Path(tmp) / "action_train.jsonl"
            aux_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in aux_rows) + "\n", encoding="utf-8")
            backend = _MockV6RLBackend()
            rl_meta = run_tinker_lora_rl(
                output_dir=Path(tmp) / "rl_v6",
                source_metadata=src_meta,
                opponent_pool_sampler=lambda _s: opps,
                belief_train_path=None,
                action_train_path=aux_path,
                num_steps=1,
                groups_per_step=4,
                group_size=2,
                belief_aux_batch_size=4,
                belief_aux_weight=0.25,
                on_policy_belief_ratio=1.0,
                belief_reward_scale=0.60,
                action_aux_batch_size=4,
                action_aux_weight=0.15,
                action_supervision_policy=V6_ACTION_SUPERVISION_POLICY,
                loss_fn="ppo",
                loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 1.28},
                use_aivat_win=True,
                min_advantage_std=0.12,
                causal_shot_penalty=-0.10,
                challenge_miss_penalty=-0.05,
                monotony_penalty=-0.08,
                rollout_workers=1,
                eval_every_steps=1,
                eval_blocks=4,
                checkpoint_every_steps=1,
                method_version="adaptive_v6",
                backend=backend,  # type: ignore[arg-type]
            )
            # Default caught_bluff_penalty in adaptive_v6 MUST resolve to 0.0 (zero double-penalty trap)
            self.assertAlmostEqual(rl_meta["rl_config"]["caught_bluff_penalty"], 0.0, places=6)
            ppo_call = next(c for c in backend.calls if c["loss_fn"] == "ppo")
            self.assertEqual(
                ppo_call["loss_fn_config"],
                {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28},
            )
            ce_call = next(c for c in backend.calls if c["loss_fn"] == "cross_entropy")
            m_row = json.loads((Path(tmp) / "rl_v6/rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(m_row["action_aux_used"], 4)  # 4 balanced states (2 mixed_play completions each = 8 datums)
            expected_bel_w, expected_act_state_w = compute_v6_aux_weight_scales(
                num_rl_datums=m_row["rl_datums"],
                rl_action_grad_mass=m_row["rl_action_grad_mass"],
                belief_aux_count=len(ce_call["datums"]) - 8,
                action_aux_count=4,
                belief_aux_weight=0.25,
                action_aux_weight=0.15,
            )
            expected_per_comp_w = expected_act_state_w / 2.0
            self.assertGreater(expected_per_comp_w, 0.075)
            self.assertEqual(
                sum(1 for d in ce_call["datums"] if abs(sum(d.loss_fn_inputs["weights"]) - expected_per_comp_w) < 1e-6),
                8,
            )
            self.assertAlmostEqual(m_row["aux_action_weight_sum"], expected_act_state_w * 4.0, places=3)
            self.assertAlmostEqual(
                m_row["aux_belief_weight_sum"],
                expected_bel_w * (len(ce_call["datums"]) - 8),
                places=3,
            )
            self.assertIsNotNone(m_row["aux_to_rl_action_ratio"])
            self.assertGreater(m_row["aux_to_rl_action_ratio"], 0.0)
            self.assertGreater(m_row["brier_routed_steps"], 0)
            self.assertGreater(m_row["rl_action_grad_mass"], 0.0)
            self.assertGreater(m_row["rl_belief_grad_mass"], 0.0)
            total_ppo_abs_adv = sum(
                abs(float(a))
                for d in ppo_call["datums"]
                for a in d.loss_fn_inputs["advantages"]
            )
            self.assertAlmostEqual(
                total_ppo_abs_adv,
                m_row["rl_action_grad_mass"] + m_row["rl_belief_grad_mass"],
                places=2,
            )
            self.assertLess(m_row["rl_action_grad_mass"], total_ppo_abs_adv)
            prog = json.loads((Path(tmp) / "rl_v6/rl_progress.json").read_text(encoding="utf-8"))
            best_ckpt = prog["best_checkpoint"]
            for fkey in (
                "rem0_truth_opps",
                "rem0_truth_false_challenge_rate",
                "rem0_c3_truth_opps",
                "rem0_c3_truth_false_challenge_rate",
                "rem2_c1_truth_opps",
                "rem2_c1_truth_false_challenge_rate",
            ):
                self.assertIn(fkey, best_ckpt)
            val = m_row["validation"]
            self.assertIsNotNone(val["aivat_win_rate"])
            self.assertIsNotNone(val["duel_1v1_win_rate"])
            self.assertIsNotNone(val["vs_clearer_inline_auc"])
            self.assertIsNotNone(val["persona_multi_play_spread"])
            self.assertEqual(set(val["per_persona_stats"].keys()), set(V6_PERSONA_IDS))
            # Latin-square validation with 4 blocks = 16 games -> exactly 4 games per persona!
            for pid in V6_PERSONA_IDS:
                self.assertEqual(val["per_persona_stats"][pid]["games"], 4)

        # Anti-deadlock lexicographic selection key: all-gate-pass beats partial, partial beats worse partial
        good_val = {
            "aivat_win_rate": 0.42,
            "win_rate": 0.40,
            "duel_1v1_win_rate": 0.55,
            "inline_auc": 0.72,
            "vs_clearer_inline_auc": 0.65,
            "multi_play_ratio": 0.35,
            "hand_clears": 4,
            "truth_card_challenges": 3,
            "persona_multi_play_spread": 0.14,
            "fallback_rate": 0.0,
        }
        partial_val = dict(good_val, multi_play_ratio=0.10, aivat_win_rate=0.50)
        worse_partial = dict(partial_val, inline_auc=0.40, fallback_rate=0.05)
        self.assertGreater(
            _v6_val_selection_key(good_val, eval_blocks=8, min_val_truth_challenges=2),
            _v6_val_selection_key(partial_val, eval_blocks=8, min_val_truth_challenges=2),
        )
        self.assertGreater(
            _v6_val_selection_key(partial_val, eval_blocks=8, min_val_truth_challenges=2),
            _v6_val_selection_key(worse_partial, eval_blocks=8, min_val_truth_challenges=2),
        )

        # 5. Production Dr. GRPO clamped token-span length normalization inside run_tinker_lora_rl:
        # Exercise actual tinker_rl.py MRTPO span scaling on both unequal-length IDs (PLAY_1T vs PLAY_3M2)
        # and a 1-token action span edge case (verifying exact sum==4.0 and 1.5 clamp in emitted PPO datums).
        c_short = tuple(ord(ch) for ch in format_action_completion("PLAY_1T", method_version="adaptive_v6", p_bluff=None)) + (tok.eos_token_id,)
        c_long = tuple(ord(ch) for ch in format_action_completion("PLAY_3M2", method_version="adaptive_v6", p_bluff=None)) + (tok.eos_token_id,)
        rec_short = RLStepRecord(1, 1, (10, 11), c_short, (-0.1,) * len(c_short), "PLAY", False, persona_id="tempo_clearer")
        rec_long = RLStepRecord(1, 2, (10, 11), c_long, (-0.1,) * len(c_long), "PLAY", False, persona_id="tempo_clearer")
        fake_ep = RLEpisodeResult("span_ep", 0, True, {1: 1}, (rec_short, rec_long), persona_id="tempo_clearer")
        with tempfile.TemporaryDirectory() as tmp:
            span_backend = _MockV6RLBackend()
            with patch("liars_agent.training.tinker_rl.collect_paired_rl_group", return_value=[fake_ep, fake_ep]), \
                 patch("liars_agent.training.tinker_rl.compute_group_relative_advantages", return_value=([(rec_short, 1.0), (rec_long, 1.0)], {"mean_return": 0.5, "std_return": 0.2, "kept_steps": 2})):
                run_tinker_lora_rl(
                    output_dir=Path(tmp) / "span_norm",
                    source_metadata=src_meta,
                    opponent_pool_sampler=lambda _s: opps,
                    num_steps=1,
                    groups_per_step=1,
                    group_size=2,
                    belief_aux_batch_size=0,
                    action_aux_batch_size=0,
                    belief_reward_scale=0.0,
                    rollout_workers=1,
                    eval_every_steps=0,
                    checkpoint_every_steps=1,
                    method_version="adaptive_v6",
                    backend=span_backend,  # type: ignore[arg-type]
                )
            span_datums = next(c for c in span_backend.calls if c["loss_fn"] == "ppo")["datums"]
            self.assertEqual(len(span_datums), 2)
            # Both unequal-length action spans (n_act=10 vs n_act=11) MUST sum to exact 4.0 * adv(=1.0)
            self.assertNotEqual(len(c_short), len(c_long))
            self.assertAlmostEqual(sum(span_datums[0].loss_fn_inputs["advantages"]), 4.0, places=6)
            self.assertAlmostEqual(sum(span_datums[1].loss_fn_inputs["advantages"]), 4.0, places=6)

            # 1-token action span edge case -> clamped at 1.5 * adv(=1.0)
            class _TwoTok:
                def decode(self, ids, skip_special_tokens=True):
                    mapping = {1: '{"chosen_action_id": ', 2: '"X"}'}
                    return "".join(mapping.get(int(t), "") for t in ids)

            rec_1tok = RLStepRecord(1, 1, (10, 11), (1, 2), (-0.1, -0.1), "PLAY", False, persona_id="tempo_clearer")
            ep_1tok = RLEpisodeResult("span_1tok", 0, True, {1: 1}, (rec_1tok,), persona_id="tempo_clearer")
            span_backend_1 = _MockV6RLBackend()
            span_backend_1.tokenizer = _TwoTok()  # type: ignore[assignment]
            with patch("liars_agent.training.tinker_rl.collect_paired_rl_group", return_value=[ep_1tok, ep_1tok]), \
                 patch("liars_agent.training.tinker_rl.compute_group_relative_advantages", return_value=([(rec_1tok, 1.0)], {"mean_return": 0.5, "std_return": 0.2, "kept_steps": 1})):
                run_tinker_lora_rl(
                    output_dir=Path(tmp) / "span_norm_1tok",
                    source_metadata=src_meta,
                    opponent_pool_sampler=lambda _s: opps,
                    num_steps=1,
                    groups_per_step=1,
                    group_size=2,
                    belief_aux_batch_size=0,
                    action_aux_batch_size=0,
                    belief_reward_scale=0.0,
                    rollout_workers=1,
                    eval_every_steps=0,
                    checkpoint_every_steps=1,
                    method_version="adaptive_v6",
                    backend=span_backend_1,  # type: ignore[arg-type]
                )
            d1_advs = next(c for c in span_backend_1.calls if c["loss_fn"] == "ppo")["datums"][0].loss_fn_inputs["advantages"]
            self.assertAlmostEqual(d1_advs[-1], 1.5, places=6)
            self.assertAlmostEqual(d1_advs[-2], 0.0, places=6)

        # 6. FCP Step-0 SFT anchor retention even after >4 RL snapshots registered
        cfg = load_config(Path("configs/sft_qwen35_9b_lora_v6_companion.yaml"))
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "fcp_check"
            (out_dir / "models/sft").mkdir(parents=True, exist_ok=True)
            (out_dir / "dataset").mkdir(parents=True, exist_ok=True)
            sft_anchor = "tinker://sft/step0_anchor"
            (out_dir / "models/sft/adapter_metadata.json").write_text(
                json.dumps({
                    "contract": current_contract("adaptive_v6"),
                    "base_model": cfg["base_model"],
                    "state_path": "tinker://sft/state0",
                    "sampler_path": sft_anchor,
                    "lora_config": {"r": 16},
                    "formal_training_complete": True,
                }),
                encoding="utf-8",
            )
            (out_dir / "dataset/belief_train.jsonl").write_text("", encoding="utf-8")
            (out_dir / "dataset/action_train.jsonl").write_text("", encoding="utf-8")
            captured: dict = {}

            def _capture_rl(**kwargs):
                cb = kwargs["on_snapshot_saved"]
                for step_i in range(1, 9):
                    cb(step_i, f"tinker://rl/step{step_i}")
                sampler = kwargs["opponent_pool_sampler"]
                seen_samplers: set[str] = set()
                for sd in range(250):
                    for fac in sampler(sd):
                        bot = fac(sd)
                        sp = getattr(bot, "_sampler_path", None)
                        if sp is not None:
                            seen_samplers.add(sp)
                captured["seen_samplers"] = seen_samplers
                return {"sampler_path": "tinker://rl/best"}

            with patch("liars_agent.training.tinker_rl.run_tinker_lora_rl", side_effect=_capture_rl):
                train_rl(cfg, out_dir, backend=object())  # type: ignore[arg-type]
            self.assertIn(sft_anchor, captured["seen_samplers"])
            self.assertGreaterEqual(len(captured["seen_samplers"]), 5)

    def test_v6_agent_scheduler_metrics_and_ui(self) -> None:
        # 1. LLMAgent 0-API forced-challenge shortcut returns num_samples copies with persona:<id>
        class _FailIfCalledBackend:
            base_model = "Qwen/Qwen3.5-9B"
            rates = {"prefill": 0.30, "sample": 0.807}

            def sample(self, *args, **kwargs):
                raise AssertionError("Forced-challenge shortcut must NOT call backend.sample!")

            def score_binary_choice(self, *args, **kwargs):
                raise AssertionError("Forced-challenge shortcut must NOT call backend.score_binary_choice!")

        obs_forced = _make_obs(
            ("A", "K"),
            target_rank="A",
            last_claim=ClaimEvent(3, 4, 1, "A", 2, 0),
            forced_only_challenge=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            meta_path = Path(tmp) / "rl_meta.json"
            meta_path.write_text(
                json.dumps({
                    "contract": current_contract("adaptive_v6"),
                    "base_model": "Qwen/Qwen3.5-9B",
                    "sampler_path": "tinker://run/sampler_weights/step_001",
                }),
                encoding="utf-8",
            )
            agent = LLMAgent(
                name="qwen35_9b_lora_rl_blind_box",
                mode="lora_rl",
                adapter_path=meta_path,
                backend=_FailIfCalledBackend(),  # type: ignore[arg-type]
                method_version="adaptive_v6",
                include_belief_in_select=True,
                shortcut_single_legal_action=True,
                persona_id="tempo_clearer",
            )
            cands = agent.sample_candidates(obs_forced, num_samples=3)
            self.assertEqual(len(cands), 3)
            for act, rec in cands:
                self.assertEqual(act.action_type, "CHALLENGE")
                self.assertEqual(rec.belief_source, "not_requested")
                self.assertEqual(rec.rationale_source, "forced_single_action_shortcut")
                self.assertEqual(rec.estimated_opponent_style, "persona:tempo_clearer")
                self.assertEqual(parse_persona_from_style_tag(rec.estimated_opponent_style), "tempo_clearer")
            # 3. Endgame model metadata cache safety
            meta = _model_metadata("qwen35_9b_lora_rl_blind_box", agent)
            self.assertEqual(meta["parameters"]["method_version"], "adaptive_v6")
            self.assertEqual(meta["parameters"]["persona_id"], "tempo_clearer")

        # 2. Stateless SituationPersonaScheduler retry safety & non-duplicate blind-box assignment
        sched_bb = SituationPersonaScheduler(mode="blind_box", initial_persona_id="tempo_clearer", seed=123, midgame_switch_prob=1.0)
        sched_sit = SituationPersonaScheduler(mode="situational", seed=123)
        obs_r5 = _make_obs(("A", "K", "Q"), last_claim=None, round_id=5, own_shots=4)
        self.assertEqual(sched_bb.resolve_persona(obs_r5), sched_bb.resolve_persona(obs_r5))
        self.assertNotEqual(sched_bb.resolve_persona(obs_r5), "tempo_clearer")  # switch_prob=1.0 at R5 switches!
        self.assertEqual(sched_sit.resolve_persona(obs_r5), sched_sit.resolve_persona(obs_r5))

        for sd in range(20):
            assigned = assign_distinct_blind_box_personas(3, sd)
            self.assertEqual(len(assigned), 3)
            self.assertEqual(len(set(assigned)), 3)

        # 3. Metrics multi_play_ratio / hand_clears (unconditional type & range checks)
        reps = generate_adaptive_v6_replays(3, base_seed=303)
        rep_dicts = [r.to_dict() for r in reps]
        checked_metrics_seats = 0
        for name in reps[0].seat_agent_names:
            bprof = compute_behavioral_profile(rep_dicts, name)
            self.assertIsInstance(bprof["hand_clears"], int)
            self.assertGreaterEqual(bprof["hand_clears"], 0)
            if bprof["multi_play_ratio"] is not None:
                self.assertIsInstance(bprof["multi_play_ratio"], float)
                self.assertGreaterEqual(bprof["multi_play_ratio"], 0.0)
                self.assertLessEqual(bprof["multi_play_ratio"], 1.0)
                checked_metrics_seats += 1
        self.assertGreater(checked_metrics_seats, 0)

        # 4. UI blind-box non-duplicate assignment with zero mid-game persona leakage, post-game reveal & fatal chamber fix
        class _DummyBackend:
            base_model = "Qwen/Qwen3.5-9B"
            rates = {"prefill": 0.30, "sample": 0.807}

        with tempfile.TemporaryDirectory() as tmp:
            ui_rl_meta = Path(tmp) / "ui_rl_meta.json"
            ui_rl_meta.write_text(
                json.dumps({
                    "contract": current_contract("adaptive_v6"),
                    "base_model": "Qwen/Qwen3.5-9B",
                    "sampler_path": "tinker://ui/sampler_weights/step_001",
                }),
                encoding="utf-8",
            )
            ui_cfg = {
                "contract": current_contract("adaptive_v6"),
                "method_version": "adaptive_v6",
                "base_model": "Qwen/Qwen3.5-9B",
                "budget_path": "/tmp/unused_budget.json",
                "budget_limit_usd": 0.0,
                "rl_adapter": str(ui_rl_meta),
                "sampling": {"temperature": 0.65},
            }
            with patch("liars_agent.training.tinker_backend.TinkerBackend", return_value=_DummyBackend()):
                fac = configured_agent_factory(ui_cfg, prewarm=False)
                mgr = InteractiveSessionManager(agent_factory=fac)
                view = mgr.start_game(
                    "human",
                    "qwen35_9b_lora_rl_blind_box",
                    "qwen35_9b_lora_rl_blind_box",
                    "qwen35_9b_lora_rl_blind_box",
                    game_seed=2026,
                    auto_advance=False,
                    temperature_override=0.70,
                )
                self.assertAlmostEqual(mgr.agents[1].temperature, 0.70)  # type: ignore[attr-defined]
                # Public seat names MUST stay generic (no persona ID leaked during game!)
                for seat_idx in (1, 2, 3):
                    self.assertEqual(view["seat_agents"][seat_idx], "qwen35_9b_lora_rl_blind_box")
                # Internal initial blind-box personas across the 3 AI seats MUST be pairwise distinct!
                init_pids = [mgr.agents[s].persona_scheduler.initial_persona_id for s in (1, 2, 3)]  # type: ignore[attr-defined]
                self.assertEqual(len(set(init_pids)), 3)

        # summarize_replay_personas unconditionally finds a seat with >=2 steps and asserts mid-game switch rendering
        target_steps: list[dict] = []
        target_rep_dict: dict | None = None
        for rep_obj in reps:
            rd = rep_obj.to_dict()
            for seat_i in range(4):
                cand_steps = [st for st in rd["steps"] if st["actor_seat"] == seat_i]
                if len(cand_steps) >= 2:
                    target_steps = cand_steps
                    target_rep_dict = rd
                    break
            if target_rep_dict is not None:
                break
        self.assertIsNotNone(target_rep_dict)
        self.assertGreaterEqual(len(target_steps), 2)
        target_steps[0]["decision_record"]["estimated_opponent_style"] = "persona:tempo_clearer"
        target_steps[-1]["decision_record"]["estimated_opponent_style"] = "persona:adaptive_hunter"
        target_steps[-1]["round_id"] = max(target_steps[0]["round_id"] + 1, target_steps[-1]["round_id"])
        from liars_agent.engine.replay import GameReplayBundle
        md = summarize_replay_personas(GameReplayBundle.from_dict(target_rep_dict))  # type: ignore[arg-type]
        self.assertIn("节奏清牌流", md)
        self.assertIn("鹰眼反制流", md)
        self.assertIn("变脸", md)

        # fatal_chamber_slot off-by-one bugfix: slot 6 must render as "第 6 枪", NOT "第 7 枪"!
        fake_step_data = {
            "step_index": 0,
            "total_steps": 5,
            "round_id": 1,
            "step_id": 1,
            "actor_seat": 1,
            "actor_agent": "qwen35_9b_lora_rl_blind_box",
            "decision_time_visible": {"target_rank": "A"},
            "agent_decision_and_belief": {
                "chosen_action": {"action_type": "CHALLENGE"},
                "belief_bluff_prob": 0.75,
                "belief_source": "model_inline",
                "estimated_opponent_style": "persona:tempo_clearer",
                "was_fallback": False,
                "latency_ms": 120.0,
            },
            "post_hoc_ground_truth": {
                "all_players_true_hands": {"0": ["A"], "1": ["K"]},
                "all_players_fatal_chambers": {"0": 1, "1": 6},
                "pending_claim_actual_cards": ["K"],
                "pending_claim_was_bluff": True,
                "round_resolution": None,
            },
        }
        replay_md = render_replay_markdown(fake_step_data)
        self.assertIn("第 1 枪", replay_md)
        self.assertIn("第 6 枪", replay_md)
        self.assertNotIn("第 7 枪", replay_md)
        self.assertIn("节奏清牌流", replay_md)

    def test_v6_sft_teacher_and_rl_reward_single_source_of_truth(self) -> None:
        # 1. AST guardrail: evaluate_v6_posterior_teacher_values MUST contain zero hardcoded persona ID strings
        # and MUST call both shared functions `compute_v6_persona_process_delta` & `is_v6_sad_probe_eligible`.
        teacher_tree = ast.parse(inspect.getsource(evaluate_v6_posterior_teacher_values))
        teacher_str_lits = {
            node.value
            for node in ast.walk(teacher_tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        for pid in V6_PERSONA_IDS:
            self.assertNotIn(pid, teacher_str_lits, f"Hardcoded persona branch {pid!r} leaked into SFT teacher!")
        teacher_calls = {
            node.func.id
            for node in ast.walk(teacher_tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertIn("compute_v6_persona_process_delta", teacher_calls)
        self.assertIn("is_v6_sad_probe_eligible", teacher_calls)

        rl_tree = ast.parse(inspect.getsource(compute_step_returns))
        rl_calls = {
            node.func.id
            for node in ast.walk(rl_tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertIn("compute_v6_persona_process_delta", rl_calls)
        import textwrap
        actor_tree = ast.parse(textwrap.dedent(inspect.getsource(_RLRolloutActor.select_action)))
        actor_calls = {
            node.func.id
            for node in ast.walk(actor_tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertIn("is_v6_sad_probe_eligible", actor_calls)

        # 2. Exact numeric parity across mixed_bluff, full_hand_single_truth, SAD probe, per-round caps & C2 default
        spec_mb = V6_PERSONA_BY_ID["mixed_bluffer"]
        spec_ah = V6_PERSONA_BY_ID["adaptive_hunter"]
        ep_mb = RLEpisodeResult(
            game_id="sot_mb",
            seat=0,
            won=False,
            round_penalized_seat={1: 1, 2: 0},
            persona_id="mixed_bluffer",
            steps=(
                # R1 step 0: mixed bluff passed -> +mixed_bluff_pass_bonus
                RLStepRecord(1, 1, (1,), (2,), (-0.1,), "PLAY", False, persona_id="mixed_bluffer", claim_count=2, was_bluff_play=True, was_mixed_bluff=True, bluff_passed=True, own_hand_size_at_step=5, own_shots_taken_at_step=0),
                # R1 step 1: 2nd mixed bluff passed in SAME round -> capped to 0!
                RLStepRecord(1, 3, (1,), (2,), (-0.1,), "PLAY", False, persona_id="mixed_bluffer", claim_count=2, was_bluff_play=True, was_mixed_bluff=True, bluff_passed=True, own_hand_size_at_step=3, own_shots_taken_at_step=0),
                # R2: caught bluff with truth card under default caught_bluff_penalty=None -> ONLY causal_shot_penalty (-0.10), NOT -0.30!
                RLStepRecord(2, 1, (1,), (2,), (-0.1,), "PLAY", False, persona_id="mixed_bluffer", claim_count=2, was_bluff_play=True, was_pure_junk_bluff=True, had_truth_card=True, caught_bluff_this_round=True),
            ),
        )
        mb_rets = compute_step_returns(
            ep_mb,
            win_weight=0.0,
            round_survival_weight=0.05,
            causal_shot_penalty=V6_DEFAULT_CAUSAL_SHOT_PENALTY,
            use_v6_persona_shaping=True,
        )
        d0, c0 = compute_v6_persona_process_delta(
            spec_mb, action_type="PLAY", claim_count=2, is_mixed_bluff=True, bluff_passed=True
        )
        self.assertEqual(c0, ("mixed_bluff",))
        self.assertAlmostEqual(mb_rets[0], 0.05 + d0, places=6)
        self.assertAlmostEqual(mb_rets[1], 0.05, places=6)
        self.assertAlmostEqual(mb_rets[2], V6_DEFAULT_CAUSAL_SHOT_PENALTY, places=6)
        # Verify legacy v4/v5 default caught_bluff_penalty=None STILL resolves to -0.20!
        legacy_rets = compute_step_returns(
            ep_mb, win_weight=0.0, round_survival_weight=0.05, use_v6_persona_shaping=False
        )
        self.assertAlmostEqual(legacy_rets[2], -0.20, places=6)

        # adaptive_hunter full-hand single-truth conservation & SAD probe hit bonus
        ep_ah = RLEpisodeResult(
            game_id="sot_ah",
            seat=0,
            won=False,
            round_penalized_seat={1: 1, 2: 1},
            persona_id="adaptive_hunter",
            steps=(
                RLStepRecord(1, 1, (1,), (2,), (-0.1,), "PLAY", False, persona_id="adaptive_hunter", claim_count=1, was_truth_play=True, own_hand_size_at_step=5),
                RLStepRecord(1, 3, (1,), (2,), (-0.1,), "PLAY", False, persona_id="adaptive_hunter", claim_count=1, was_truth_play=True, own_hand_size_at_step=4),
                RLStepRecord(2, 2, (1,), (2,), (-0.1,), "CHALLENGE", False, persona_id="adaptive_hunter", challenge_succeeded=True, sad_probe_eligible=True),
            ),
        )
        ah_rets = compute_step_returns(
            ep_ah, win_weight=0.0, round_survival_weight=0.05, use_v6_persona_shaping=True
        )
        self.assertAlmostEqual(ah_rets[0], 0.05 + spec_ah.full_hand_single_truth_bonus, places=6)
        self.assertAlmostEqual(ah_rets[1], 0.05, places=6)  # per-round cap
        self.assertAlmostEqual(ah_rets[2], 0.05 + spec_ah.challenge_hit_bonus + V6_SAD_PROBE_HIT_BONUS, places=6)

        # 3. SAD probe public-only gate check (never reads self-reported inline_p_bluff)
        pa_censored = (
            PublicEvent(1, 1, 1, "PLAY", 2, "Q", 3),
            PublicEvent(1, 2, 2, "PLAY", 1, "Q", 4),
            PublicEvent(2, 1, 1, "PLAY", 3, "K", 2),
            PublicEvent(2, 2, 2, "PLAY", 1, "K", 4),
        )
        obs_sad = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            target_rank="A",
            last_claim=ClaimEvent(3, 2, 1, "A", 2, 3),
            num_alive=4,
            past_actions=pa_censored,
            own_shots=0,
            round_id=3,
        )
        self.assertTrue(is_v6_sad_probe_eligible(obs_sad, spec_ah))
        self.assertFalse(is_v6_sad_probe_eligible(obs_sad, V6_PERSONA_BY_ID["tempo_clearer"]))
        obs_sad_shot1 = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            target_rank="A",
            last_claim=ClaimEvent(3, 2, 1, "A", 2, 3),
            num_alive=4,
            past_actions=pa_censored,
            own_shots=1,
            round_id=3,
        )
        self.assertFalse(is_v6_sad_probe_eligible(obs_sad_shot1, spec_ah))

        # 4. C1 causal attribution guard in evaluate_v6_posterior_teacher_values:
        # bluff_passed and caught_bluff_this_round MUST be strictly mutually exclusive across ALL rollouts!
        recorded_delta_kwargs: list[dict] = []
        orig_delta = compute_v6_persona_process_delta

        def _spy_delta(*args, **kwargs):
            recorded_delta_kwargs.append(dict(kwargs))
            return orig_delta(*args, **kwargs)

        obs_lead = _make_obs(("A", "A", "K", "Q", "K"), target_rank="A", last_claim=None, round_id=3)
        with patch("liars_agent.training.adaptive_teacher.compute_v6_persona_process_delta", side_effect=_spy_delta):
            evaluate_v6_posterior_teacher_values(obs_lead, persona_id="tempo_clearer", num_rollouts=12, rollout_seed=77)
        self.assertGreater(len(recorded_delta_kwargs), 0)
        passed_seen = 0
        caught_seen = 0
        for kw in recorded_delta_kwargs:
            if kw.get("bluff_passed"):
                passed_seen += 1
                self.assertFalse(kw.get("caught_bluff_this_round"), "C1 violation: passed bluff penalized as caught!")
            if kw.get("caught_bluff_this_round"):
                caught_seen += 1
                self.assertFalse(kw.get("bluff_passed"), "C1 violation: caught bluff marked as passed!")
        self.assertGreater(passed_seen, 0)
        self.assertGreater(caught_seen, 0)

        # 5. M1 config sync guard: v6_personas.py == DEFAULT_RL_V6_CONFIG == YAML config
        cfg = load_config(Path("configs/sft_qwen35_9b_lora_v6_companion.yaml"))
        rl_yaml = cfg["rl"]
        expected_sync = {
            "win_weight": V6_DEFAULT_WIN_WEIGHT,
            "round_survival_weight": V6_DEFAULT_ROUND_SURVIVAL_WEIGHT,
            "gamma": V6_DEFAULT_GAMMA,
            "challenge_hit_bonus": V6_DEFAULT_CHALLENGE_HIT_BONUS,
            "forced_trap_bonus": V6_DEFAULT_FORCED_TRAP_BONUS,
            "causal_shot_penalty": V6_DEFAULT_CAUSAL_SHOT_PENALTY,
            "challenge_miss_penalty": V6_DEFAULT_CHALLENGE_MISS_PENALTY,
            "low_belief_panic_miss_penalty": V6_DEFAULT_LOW_BELIEF_PANIC_PENALTY,
            "monotony_penalty": V6_DEFAULT_MONOTONY_PENALTY,
            "caught_bluff_penalty": 0.0,
            "temperature": V6_DEFAULT_RL_TEMPERATURE,
            "top_p": V6_DEFAULT_RL_TOP_P,
            "eval_temperature": V6_DEFAULT_SAMPLING_TEMPERATURE,
        }
        for key, expected_val in expected_sync.items():
            self.assertAlmostEqual(float(DEFAULT_RL_V6_CONFIG[key]), expected_val, places=6)
            self.assertAlmostEqual(float(rl_yaml[key]), expected_val, places=6)
        self.assertAlmostEqual(float(cfg["sampling"]["temperature"]), V6_DEFAULT_SAMPLING_TEMPERATURE, places=6)
        _, v6_trial_sampling = trial_settings(cfg)
        self.assertAlmostEqual(float(v6_trial_sampling["temperature"]), V6_DEFAULT_TRIAL_MAX_TEMPERATURE, places=6)
        v2_cfg = load_config(Path("configs/sft_qwen35_9b_lora.yaml"))
        _, v2_trial_sampling = trial_settings(v2_cfg)
        self.assertAlmostEqual(float(v2_trial_sampling["temperature"]), float(v2_cfg["sampling"]["temperature"]), places=6)
        self.assertAlmostEqual(float(V6_ACTION_SUPERVISION_POLICY["play_mix_tolerance"]), 0.020, places=6)
        self.assertAlmostEqual(float(cfg["training"]["action_supervision"]["play_mix_tolerance"]), 0.020, places=6)

        # 6. C5 validation 4-seat shared env_seed guard: v6 shares env_seed per block; v5 preserves per-seat seeds
        opps = [
            lambda s: ParameterizedArchetypeBot(EARLY_JUNK_TRUTH_CLOSER, seed=s),
            lambda s: ParameterizedArchetypeBot(BALANCED_HUMAN_TEMPO, seed=s),
            lambda s: ParameterizedArchetypeBot(ARCHETYPE_BY_ID["single_hunter"], seed=s),
        ]
        captured_v6_seeds: dict[str, int] = {}
        captured_v5_seeds: dict[str, int] = {}

        def _fake_ep(target_map: dict[str, int]):
            def _runner(*_args, **kwargs):
                target_map[kwargs["game_id"]] = int(kwargs["env_seed"])
                return RLEpisodeResult(
                    game_id=kwargs["game_id"],
                    seat=kwargs["seat"],
                    won=(kwargs["seat"] == 0),
                    round_penalized_seat={1: 1},
                    steps=(),
                    persona_id=kwargs.get("persona_id"),
                    aivat_win_value=0.25,
                )
            return _runner

        with patch("liars_agent.training.tinker_rl._run_single_rl_episode", side_effect=_fake_ep(captured_v6_seeds)):
            evaluate_rl_policy_on_validation(
                object(),  # type: ignore[arg-type]
                "mock",
                lambda _s: opps,
                num_blocks=3,
                seed=42,
                method_version="adaptive_v6",
                rollout_workers=1,
            )
        for blk in range(3):
            blk_seeds = {captured_v6_seeds[f"rl_val_b{blk:02d}_s{s}"] for s in range(4)}
            self.assertEqual(len(blk_seeds), 1, f"adaptive_v6 block {blk} seats MUST share one env_seed!")
        self.assertEqual(len({captured_v6_seeds[f"rl_val_b{blk:02d}_s0"] for blk in range(3)}), 3)

        with patch("liars_agent.training.tinker_rl._run_single_rl_episode", side_effect=_fake_ep(captured_v5_seeds)):
            evaluate_rl_policy_on_validation(
                object(),  # type: ignore[arg-type]
                "mock",
                lambda _s: opps,
                num_blocks=2,
                seed=42,
                method_version="adaptive_v5",
                rollout_workers=1,
            )
        for blk in range(2):
            blk_seeds = {captured_v5_seeds[f"rl_val_b{blk:02d}_s{s}"] for s in range(4)}
            self.assertEqual(len(blk_seeds), 4, "adaptive_v5 MUST preserve legacy per-seat env_seed!")

    def test_v6_belief_orthogonal_weights_and_universal_rem0(self) -> None:
        # 1. Authoritative feature metadata & 8-active orthogonal weight masking (18 zeros exact)
        self.assertEqual(len(V6_BELIEF_FEATURE_NAMES), 26)
        self.assertEqual(V6_ACTIVE_BELIEF_WEIGHT_INDICES, (0, 8, 13, 18, 19, 23, 24, 25))
        reps = generate_adaptive_v6_replays(10, base_seed=31415)
        b_rows = extract_v6_belief_samples(reps, target_samples=120, seed=31415)
        pairs = [(PlayerObservation.from_dict(r["observation"]), int(r["label"])) for r in b_rows]
        cal = CalibratedPosteriorBelief(
            archetypes=V6_TRAIN_ARCHETYPES,
            recency_decay=0.75,
            recency_weighted_shrinkage=True,
            feature_version="v6",
            phase_aware_shrinkage=True,
        )
        cal.fit(pairs, monotonic_reveals=True)
        active_set = set(V6_ACTIVE_BELIEF_WEIGHT_INDICES)
        for idx in range(26):
            if idx not in active_set:
                self.assertEqual(cal.weights[idx], 0.0, f"Masked feature {idx} ({V6_BELIEF_FEATURE_NAMES[idx]}) must be 0.0!")
        self.assertGreaterEqual(cal.weights[24], 0.90)
        self.assertGreaterEqual(cal.weights[13], 0.0)
        self.assertGreaterEqual(cal.weights[19], 0.0)

        # 2. Strict mutual exclusion between index 8 (rem==0) & index 18 (rem==1), plus index 23==0 at rem==1
        pa_censored = (
            PublicEvent(1, 1, 1, "PLAY", 2, "Q", 3),
            PublicEvent(1, 2, 2, "PLAY", 1, "Q", 4),
            PublicEvent(2, 1, 1, "PLAY", 3, "K", 2),
            PublicEvent(2, 2, 2, "PLAY", 1, "K", 4),
        )
        obs_rem0 = _make_obs(("A", "K", "Q", "K", "Q"), last_claim=ClaimEvent(4, 4, 1, "A", 2, 0), past_actions=pa_censored, round_id=4)
        obs_rem1 = _make_obs(("A", "K", "Q", "K", "Q"), last_claim=ClaimEvent(4, 3, 1, "A", 2, 1), past_actions=pa_censored, round_id=4)
        obs_rem2 = _make_obs(("A", "K", "Q", "K", "Q"), last_claim=ClaimEvent(4, 2, 1, "A", 2, 2), past_actions=pa_censored, round_id=4)
        f0 = extract_v6_belief_features(obs_rem0)
        f1 = extract_v6_belief_features(obs_rem1)
        f2 = extract_v6_belief_features(obs_rem2)
        self.assertEqual((f0[8], f0[18]), (1.0, 0.0))
        self.assertEqual((f1[8], f1[18]), (0.0, 1.0))
        self.assertEqual((f2[8], f2[18]), (0.0, 0.0))
        self.assertEqual(f1[23], 0.0)
        self.assertLess(f0[23], 0.0)
        self.assertGreater(f2[23], 0.0)

        # 3. Universal rem==0 5-card filtration for generic legacy archetype (`balanced_mixed`) on BOTH
        # voluntary 3-4p clears (`other_active=2`) and forced-challenge clears (`other_active=1`),
        # while rem==1 penultimate dump is NOT falsely truth-locked!
        bm_spec = ARCHETYPE_BY_ID["balanced_mixed"]
        self.assertFalse(bm_spec.late_truth_lock)
        self.assertFalse(bm_spec.prioritize_truth_hand_clear)
        cap_rem = 0.16   # naive 2-card uniform capacity for claiming 2 cards
        cap5 = 0.72      # initial 5-card capacity
        p_no_phase = _archetype_bayes_bluff_prob(bm_spec, 2, cap_rem, 0)
        p_rem0_vol = _archetype_bayes_bluff_prob(
            bm_spec, 2, cap_rem, 0, claimer_remaining_cards=0, initial_5card_capacity=cap5, other_active_from_claimer=2
        )
        p_rem0_forced = _archetype_bayes_bluff_prob(
            bm_spec, 2, cap_rem, 0, claimer_remaining_cards=0, initial_5card_capacity=cap5, other_active_from_claimer=1
        )
        p_rem1 = _archetype_bayes_bluff_prob(
            bm_spec, 2, cap_rem, 0, claimer_remaining_cards=1, initial_5card_capacity=cap5, other_active_from_claimer=2
        )
        self.assertGreaterEqual(p_no_phase - p_rem0_vol, 0.15)
        self.assertLess(p_rem0_forced, p_rem0_vol)
        self.assertGreater(p_rem1, p_rem0_vol + 0.15)

        # 4. infer_opponent_posteriors(phase_aware=True) excludes rem==1 bluffs from obs_p_bluff_given_late
        obs_rem1_rev = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            last_claim=ClaimEvent(4, 2, 1, "A", 2, 3),
            past_actions=(PublicEvent(1, 1, 1, "PLAY", 2, "Q", 1), PublicEvent(2, 1, 1, "PLAY", 2, "K", 1)),
            past_rounds=(
                RoundResolution(1, "Q", 1, 0, 2, ("K", "A"), True, True, 1, 0, 1, False),
                RoundResolution(2, "K", 1, 0, 2, ("Q", "A"), True, True, 1, 1, 2, False),
            ),
            round_id=4,
        )
        obs_rem0_rev = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            last_claim=ClaimEvent(4, 2, 1, "A", 2, 3),
            past_actions=(PublicEvent(1, 1, 1, "PLAY", 2, "Q", 0), PublicEvent(2, 1, 1, "PLAY", 2, "K", 0)),
            past_rounds=(
                RoundResolution(1, "Q", 1, 0, 2, ("K", "A"), True, True, 1, 0, 1, False),
                RoundResolution(2, "K", 1, 0, 2, ("Q", "A"), True, True, 1, 1, 2, False),
            ),
            round_id=4,
        )
        post_r1 = infer_opponent_posteriors(obs_rem1_rev, archetypes=V6_TRAIN_ARCHETYPES, phase_aware=True)[1]
        post_r0 = infer_opponent_posteriors(obs_rem0_rev, archetypes=V6_TRAIN_ARCHETYPES, phase_aware=True)[1]
        self.assertGreater(post_r1["early_junk_truth_closer"], post_r0["early_junk_truth_closer"])
        # Zero double-counting invariant: on phase-invariant archetypes (V4_TRAIN_ARCHETYPES),
        # phase_aware=True MUST equal phase_aware=False identically (no 1.8+1.6 double weight!).
        from liars_agent.training.adaptive_opponents import V4_TRAIN_ARCHETYPES
        post_v4_off = infer_opponent_posteriors(obs_rem0_rev, archetypes=V4_TRAIN_ARCHETYPES, phase_aware=False)[1]
        post_v4_on = infer_opponent_posteriors(obs_rem0_rev, archetypes=V4_TRAIN_ARCHETYPES, phase_aware=True)[1]
        for aid in post_v4_off:
            self.assertAlmostEqual(post_v4_on[aid], post_v4_off[aid], places=10)

        # 5. Counterfactual cf_persona_flip exact 1:1 balance & chunk-parallel bit-for-bit determinism
        cf_full, _ = build_v6_counterfactual_train_samples(40, seed=42, num_rollouts=2)
        cf_c0, _ = build_v6_counterfactual_train_samples(20, seed=42, num_rollouts=2, pair_start=0)
        cf_c1, _ = build_v6_counterfactual_train_samples(20, seed=42, num_rollouts=2, pair_start=20)
        self.assertEqual(cf_full, cf_c0 + cf_c1)
        pf_alts = [
            cf_full[i + 1]["persona_id"]
            for i in range(0, len(cf_full), 2)
            if cf_full[i].get("decision_regime") == "cf_persona_flip"
        ]
        self.assertEqual(pf_alts.count("adaptive_hunter"), 3)
        self.assertEqual(pf_alts.count("mixed_bluffer"), 3)

        # 6. Physical isolation static guardrail: validate_v6_adaptation.py MUST contain ZERO human_eval references!
        val_script_text = (Path(__file__).resolve().parents[1] / "scripts/validate_v6_adaptation.py").read_text(encoding="utf-8")
        self.assertNotIn("human_eval", val_script_text)
        self.assertNotIn("collaborator_demo", val_script_text)
        self.assertNotIn("adaptive_v5_demo", val_script_text)

    def test_v6_prompt_dual_capacity_phase_alignment(self) -> None:
        obs_rem0 = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            last_claim=ClaimEvent(3, 4, 1, "A", 2, 0),
            round_id=3,
        )
        obs_rem1 = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            last_claim=ClaimEvent(3, 3, 1, "A", 2, 1),
            round_id=3,
        )
        obs_rem2_c1 = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            last_claim=ClaimEvent(3, 2, 1, "A", 1, 2),
            round_id=3,
        )
        obs_full5 = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            last_claim=ClaimEvent(3, 2, 1, "A", 2, 3),
            round_id=3,
        )
        txt0 = render_observation(obs_rem0, dual_capacity_hint=True)
        txt1 = render_observation(obs_rem1, dual_capacity_hint=True)
        txt2 = render_observation(obs_rem2_c1, dual_capacity_hint=True)
        txt5 = render_observation(obs_full5, dual_capacity_hint=True)

        self.assertIn("清牌阶段(余0)", txt0)
        self.assertIn("实际真牌率可能显著高于残手均匀容量", txt0)
        for txt_nonclear in (txt1, txt2):
            self.assertIn("容量参考=", txt_nonclear)
            self.assertIn("请结合对手分阶段亮牌历史综合判断", txt_nonclear)
            self.assertNotIn("实际真牌率可能显著高于残手均匀容量", txt_nonclear)
            self.assertNotIn("清牌阶段(余0)", txt_nonclear)
        self.assertNotIn("残手均匀容量=", txt5)
        self.assertIn("均匀分配参考模型下", txt5)

    def test_v6_rem2_cleanup_and_cf_coverage(self) -> None:
        # 1. _classify_v6_decision_regime: rem=2,c=1 is NOT forced into truth_challenge_critical,
        # while rem=2,c>=2 and rem=0 align 1:1 with clear_threat!
        obs_r2_c1 = _make_obs(("A", "K", "Q", "K"), last_claim=ClaimEvent(3, 3, 1, "A", 1, 2), round_id=3)
        obs_r2_c2 = _make_obs(("A", "K", "Q", "K"), last_claim=ClaimEvent(3, 3, 1, "A", 2, 2), round_id=3)
        obs_r2_c3 = _make_obs(("A", "K", "Q", "K"), last_claim=ClaimEvent(3, 3, 1, "A", 3, 2), round_id=3)
        obs_r0_c1 = _make_obs(("A", "K", "Q", "K"), last_claim=ClaimEvent(3, 4, 1, "A", 1, 0), round_id=3)
        self.assertEqual(_classify_v6_decision_regime(obs_r2_c1, 0.45), "regular")
        self.assertEqual(_classify_v6_decision_regime(obs_r2_c1, 0.62), "truth_challenge_critical")
        self.assertEqual(_classify_v6_decision_regime(obs_r2_c2, 0.45), "truth_challenge_critical")
        self.assertEqual(_classify_v6_decision_regime(obs_r2_c3, 0.45), "truth_challenge_critical")
        self.assertEqual(_classify_v6_decision_regime(obs_r0_c1, 0.25), "truth_challenge_critical")

        # 2. Symmetric admission in extract_v6_action_samples: weak-advantage CHALLENGE (adv<0.015, spread>=0.02)
        # MUST NOT bypass margin asymmetrically!
        obs_crit = _make_obs(("A", "K", "Q", "K"), last_claim=ClaimEvent(3, 3, 1, "A", 2, 2), round_id=3)
        fake_bundle = {
            "game_id": "sym_admit_test",
            "steps": [
                {
                    "actor_seat": 0,
                    "round_id": 3,
                    "step_id": 3,
                    "observation": obs_crit.to_dict(),
                }
            ],
        }
        # mean = (0.51 + 0.505 + 0.48) / 3 = 0.49833 -> adv(CHALLENGE) = 0.01167 < 0.015, spread = 0.03 >= 0.02
        fake_vals = {"CHALLENGE": 0.51, "PLAY_1T": 0.505, "PLAY_1F": 0.48}
        with patch(
            "liars_agent.training.adaptive_teacher.evaluate_v6_posterior_teacher_values",
            return_value=fake_vals,
        ):
            admitted = extract_v6_action_samples(
                [fake_bundle],
                target_samples=4,
                belief_fn=lambda _o: 0.60,
                num_rollouts=2,
                margin=0.03,
                seed=11,
            )
        self.assertEqual(len(admitted), 0, "CHALLENGE with adv<0.015 must NOT be asymmetrically admitted!")

        # 3. Engine-consistent rem==2/1, c==1 counterfactual coverage & strict contract validation
        cf_rows, _ = build_v6_counterfactual_train_samples(40, seed=42, num_rollouts=2)
        rem2_c1_rows = []
        rem1_c1_rows = []
        for row in cf_rows:
            obs_row = validate_training_sample(row, action_supervision_policy=V6_ACTION_SUPERVISION_POLICY)
            lc = obs_row.last_claim
            if lc is not None and lc.claimed_count == 1 and lc.claimer_remaining_cards in (1, 2):
                self.assertEqual(len(obs_row.current_round_history), 3)
                self.assertEqual(lc.step_id, 3)
                self.assertEqual(obs_row.step_id, 4)
                self.assertEqual(obs_row.players_public_status[2].hand_count, 4)
                if lc.claimer_remaining_cards == 2:
                    rem2_c1_rows.append(row)
                else:
                    rem1_c1_rows.append(row)
        self.assertGreater(len(rem2_c1_rows), 0)
        self.assertGreater(len(rem1_c1_rows), 0)

    def test_v6_phase_routing_rem0_c1_and_rem1_profile(self) -> None:
        from liars_agent.training.adaptive_opponents import V4_TRAIN_ARCHETYPES

        # Past rounds:
        # R1: Seat 1 played 1 card leaving rem=0 (clear single, truthful)
        # R2: Seat 1 played 2 cards leaving rem=1 (penultimate multi, bluff)
        # R3: Seat 1 played 1 card with NO matching past_public_actions entry (ev is None -> counts as nonclear_single!)
        # R4: Seat 1 played 1 card leaving rem=4 (nonclear single, truthful)
        pa = (
            PublicEvent(1, 3, 1, "PLAY", 1, "Q", 0),
            PublicEvent(2, 2, 1, "PLAY", 2, "K", 1),
            PublicEvent(4, 1, 1, "PLAY", 1, "A", 4),
        )
        pr = (
            RoundResolution(1, "Q", 1, 0, 1, ("Q",), False, False, 0, 0, 1, False),
            RoundResolution(2, "K", 1, 0, 2, ("Q", "A"), True, True, 1, 0, 1, False),
            RoundResolution(3, "A", 1, 0, 1, ("K",), True, True, 1, 1, 2, False),
            RoundResolution(4, "A", 1, 0, 1, ("A",), False, False, 0, 1, 2, False),
        )
        obs_c1 = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            last_claim=ClaimEvent(5, 2, 1, "A", 1, 4),
            past_actions=pa,
            past_rounds=pr,
            round_id=5,
        )
        prof = extract_count_conditioned_profile(obs_c1)["1"]
        self.assertEqual(prof["clear_reveals"], 1)
        self.assertEqual(prof["clear_bluffs"], 0)
        self.assertEqual(prof["penultimate_multi_reveals"], 1)
        self.assertEqual(prof["penultimate_multi_bluffs"], 1)
        self.assertEqual(prof["nonclear_single_reveals"], 2)  # R3 (ev=None) + R4 (rem=4), excluding R1 (rem=0)
        self.assertEqual(prof["nonclear_single_bluffs"], 1)

        focus = render_v6_habit_focus(obs_c1)
        self.assertIn("倒数手(余1)多张亮牌:1诈/1亮", focus)

        # Feature branch alignment across all 3 branches
        f_nonclear_single = extract_v6_belief_features(obs_c1)
        self.assertAlmostEqual(f_nonclear_single[19], (1 + 0.5) / (2 + 1.0), places=6)
        obs_rem1_c2 = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            last_claim=ClaimEvent(5, 3, 1, "A", 2, 1),
            past_actions=pa,
            past_rounds=pr,
            round_id=5,
        )
        f_nonclear_multi = extract_v6_belief_features(obs_rem1_c2)
        self.assertAlmostEqual(f_nonclear_multi[19], (1 + 0.5) / (1 + 1.0), places=6)
        obs_rem0_c1 = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            last_claim=ClaimEvent(5, 4, 1, "A", 1, 0),
            past_actions=pa,
            past_rounds=pr,
            round_id=5,
        )
        f_clear = extract_v6_belief_features(obs_rem0_c1)
        self.assertAlmostEqual(f_clear[19], (0 + 0.5) / (1 + 1.0), places=6)

        # Lossless Bayesian routing: on V4_TRAIN_ARCHETYPES (all obs_p_bluff_given_late is None),
        # phase_aware=True MUST equal phase_aware=False bit-for-bit on BOTH c==1 and c>=2!
        pa_both = (
            PublicEvent(1, 3, 1, "PLAY", 1, "Q", 0),
            PublicEvent(2, 3, 1, "PLAY", 2, "K", 0),
            PublicEvent(3, 1, 1, "PLAY", 2, "A", 3),
        )
        pr_both = (
            RoundResolution(1, "Q", 1, 0, 1, ("K",), True, True, 1, 0, 1, False),
            RoundResolution(2, "K", 1, 0, 2, ("K", "K"), False, False, 0, 0, 1, False),
            RoundResolution(3, "A", 1, 0, 2, ("Q", "K"), True, True, 1, 1, 2, False),
        )
        obs_both = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            last_claim=ClaimEvent(4, 2, 1, "A", 1, 4),
            past_actions=pa_both,
            past_rounds=pr_both,
            round_id=4,
        )
        p_off = infer_opponent_posteriors(obs_both, archetypes=V4_TRAIN_ARCHETYPES, phase_aware=False)[1]
        p_on = infer_opponent_posteriors(obs_both, archetypes=V4_TRAIN_ARCHETYPES, phase_aware=True)[1]
        for aid in p_off:
            self.assertAlmostEqual(p_on[aid], p_off[aid], places=10)

        # On V6_TRAIN_ARCHETYPES (where early_junk_truth_closer has obs_p_bluff_given_late=0.05),
        # rem==0 c==1 bluff must penalize early_junk_truth_closer far more than rem==4 c==1 bluff!
        obs_r0_c1_bluff = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            last_claim=ClaimEvent(3, 2, 1, "A", 1, 4),
            past_actions=(PublicEvent(1, 3, 1, "PLAY", 1, "Q", 0),),
            past_rounds=(RoundResolution(1, "Q", 1, 0, 1, ("K",), True, True, 1, 0, 1, False),),
            round_id=3,
        )
        obs_r4_c1_bluff = _make_obs(
            ("A", "K", "Q", "K", "Q"),
            last_claim=ClaimEvent(3, 2, 1, "A", 1, 4),
            past_actions=(PublicEvent(1, 1, 1, "PLAY", 1, "Q", 4),),
            past_rounds=(RoundResolution(1, "Q", 1, 0, 1, ("K",), True, True, 1, 0, 1, False),),
            round_id=3,
        )
        post_r0_c1 = infer_opponent_posteriors(obs_r0_c1_bluff, archetypes=V6_TRAIN_ARCHETYPES, phase_aware=True)[1]
        post_r4_c1 = infer_opponent_posteriors(obs_r4_c1_bluff, archetypes=V6_TRAIN_ARCHETYPES, phase_aware=True)[1]
        self.assertLess(post_r0_c1["early_junk_truth_closer"], post_r4_c1["early_junk_truth_closer"])

    def test_v6_convex_batch_gd_calibration_health(self) -> None:
        # 1. Empty input guard
        cal_empty = CalibratedPosteriorBelief(
            archetypes=V6_TRAIN_ARCHETYPES,
            recency_decay=0.75,
            recency_weighted_shrinkage=True,
            feature_version="v6",
            phase_aware_shrinkage=True,
        )
        cal_empty.fit([], monotonic_reveals=True)
        self.assertEqual(cal_empty.weights[24], 1.0)
        self.assertEqual(sum(abs(w) for i, w in enumerate(cal_empty.weights) if i != 24), 0.0)

        # 2. Permutation invariance + non-forced filtering + generator safety + sign/bound health
        reps = generate_adaptive_v6_replays(16, base_seed=7771)
        b_rows = extract_v6_belief_samples(reps, target_samples=256, seed=7771)
        pairs = [(PlayerObservation.from_dict(r["observation"]), int(r["label"])) for r in b_rows]
        non_forced = [(o, y) for o, y in pairs if len(o.legal_actions) > 1]
        self.assertGreater(len(non_forced), 100)

        cal_orig = CalibratedPosteriorBelief(
            archetypes=V6_TRAIN_ARCHETYPES, recency_decay=0.75, recency_weighted_shrinkage=True,
            feature_version="v6", phase_aware_shrinkage=True,
        )
        cal_rev = CalibratedPosteriorBelief(
            archetypes=V6_TRAIN_ARCHETYPES, recency_decay=0.75, recency_weighted_shrinkage=True,
            feature_version="v6", phase_aware_shrinkage=True,
        )
        cal_orig.fit((p for p in pairs), monotonic_reveals=True)  # generator input!
        cal_rev.fit(list(reversed(pairs)), monotonic_reveals=True)
        for i in range(26):
            self.assertAlmostEqual(cal_orig.weights[i], cal_rev.weights[i], places=10)

        # Adding forced-challenge (len(legal_actions)==1) y=0 rows must NOT alter fitted weights
        forced_obs = PlayerObservation(
            round_id=2,
            step_id=3,
            observer_seat=0,
            target_rank="A",
            own_hand=("K", "Q"),
            own_played_cards_this_round=(),
            players_public_status=(
                PlayerPublicInfo(0, True, 2, 1),
                PlayerPublicInfo(1, True, 0, 1),
                PlayerPublicInfo(2, False, 0, 6),
                PlayerPublicInfo(3, False, 0, 6),
            ),
            last_claim=ClaimEvent(2, 2, 1, "A", 2, 0),
            current_round_history=(PublicEvent(2, 1, 1, "PLAY", 2, "A", 0),),
            past_rounds_history=(),
            legal_actions=(CandidateAction("A0", "CHALLENGE", ()),),
            past_public_actions=(),
            ablation_mode="full",
        )
        cal_plus_forced = CalibratedPosteriorBelief(
            archetypes=V6_TRAIN_ARCHETYPES, recency_decay=0.75, recency_weighted_shrinkage=True,
            feature_version="v6", phase_aware_shrinkage=True,
        )
        cal_plus_forced.fit(pairs + [(forced_obs, 0)] * 25, monotonic_reveals=True)
        for i in range(26):
            self.assertAlmostEqual(cal_orig.weights[i], cal_plus_forced.weights[i], places=10)

        # All-forced generator input safely falls back AND actually fits rather than returning untouched init weights
        cal_only_forced = CalibratedPosteriorBelief(
            archetypes=V6_TRAIN_ARCHETYPES, recency_decay=0.75, recency_weighted_shrinkage=True,
            feature_version="v6", phase_aware_shrinkage=True,
        )
        cal_only_forced.fit((p for p in [(forced_obs, 1)] * 8), monotonic_reveals=True)
        self.assertGreaterEqual(cal_only_forced.weights[24], 0.90)
        self.assertGreater(cal_only_forced.weights[0], 0.0)

        # Weight signs & non-forced train mean_p calibration accuracy
        active_set = set(V6_ACTIVE_BELIEF_WEIGHT_INDICES)
        for i in range(26):
            if i not in active_set:
                self.assertEqual(cal_orig.weights[i], 0.0)
        self.assertGreaterEqual(cal_orig.weights[24], 0.90)
        self.assertLessEqual(cal_orig.weights[8], 0.0)
        self.assertGreaterEqual(cal_orig.weights[13], 0.0)
        self.assertGreaterEqual(cal_orig.weights[19], 0.0)
        self.assertGreaterEqual(cal_orig.weights[23], 0.0)
        mean_y = sum(y for _, y in non_forced) / len(non_forced)
        mean_p = sum(cal_orig.predict(o) for o, _ in non_forced) / len(non_forced)
        self.assertLess(abs(mean_p - mean_y), 0.01)

    def test_v6_rl_aux_gradient_scaling_and_val_gates(self) -> None:
        # 1. Scale invariance & zero-count guards in compute_v6_aux_weight_scales
        ratios = []
        for n_rl, mass in ((64, 204.8), (250, 800.0), (400, 1280.0)):
            pb, pa = compute_v6_aux_weight_scales(
                num_rl_datums=n_rl,
                rl_action_grad_mass=mass,
                belief_aux_count=8,
                action_aux_count=8,
                belief_aux_weight=0.25,
                action_aux_weight=0.15,
            )
            self.assertGreater(pb, 0.0)
            ratios.append((pa * 8.0) / mass)
        for r in ratios:
            self.assertAlmostEqual(r, ratios[0], places=6)
        pb0, pa0 = compute_v6_aux_weight_scales(
            num_rl_datums=250, rl_action_grad_mass=0.0,
            belief_aux_count=0, action_aux_count=0,
            belief_aux_weight=0.25, action_aux_weight=0.15,
        )
        self.assertEqual((pb0, pa0), (0.0, 0.0))
        _, pa_zero_mass = compute_v6_aux_weight_scales(
            num_rl_datums=100, rl_action_grad_mass=0.0,
            belief_aux_count=4, action_aux_count=4,
            belief_aux_weight=0.25, action_aux_weight=0.15,
        )
        self.assertAlmostEqual(pa_zero_mass * 4.0, 15.0, places=6)

        # 2. evaluate_rl_policy_on_validation strict `is False` filter (None NOT counted as truth!)
        fake_steps = (
            # rem=0, c=3, truth -> false challenge (1/2)
            RLStepRecord(1, 2, (1,), (2,), (-0.1,), "CHALLENGE", False, pending_claim_was_bluff=False, pending_claimer_remaining=0, pending_claimed_count=3),
            # rem=0, c=3, truth -> did not challenge (0/2)
            RLStepRecord(1, 3, (1,), (2,), (-0.1,), "PLAY", False, pending_claim_was_bluff=False, pending_claimer_remaining=0, pending_claimed_count=3),
            # rem=0, c=3, None -> MUST BE IGNORED!
            RLStepRecord(1, 4, (1,), (2,), (-0.1,), "CHALLENGE", False, pending_claim_was_bluff=None, pending_claimer_remaining=0, pending_claimed_count=3),
            # rem=0, c=1, bluff -> NOT truth
            RLStepRecord(1, 5, (1,), (2,), (-0.1,), "CHALLENGE", False, pending_claim_was_bluff=True, pending_claimer_remaining=0, pending_claimed_count=1),
            # rem=2, c=1, truth -> 1/4 false challenge = 0.25
            RLStepRecord(2, 2, (1,), (2,), (-0.1,), "CHALLENGE", False, pending_claim_was_bluff=False, pending_claimer_remaining=2, pending_claimed_count=1),
            RLStepRecord(2, 3, (1,), (2,), (-0.1,), "PLAY", False, pending_claim_was_bluff=False, pending_claimer_remaining=2, pending_claimed_count=1),
            RLStepRecord(2, 4, (1,), (2,), (-0.1,), "PLAY", False, pending_claim_was_bluff=False, pending_claimer_remaining=2, pending_claimed_count=1),
            RLStepRecord(2, 5, (1,), (2,), (-0.1,), "PLAY", False, pending_claim_was_bluff=False, pending_claimer_remaining=2, pending_claimed_count=1),
            # rem=2, c=1, None -> MUST BE IGNORED!
            RLStepRecord(2, 6, (1,), (2,), (-0.1,), "CHALLENGE", False, pending_claim_was_bluff=None, pending_claimer_remaining=2, pending_claimed_count=1),
        )
        opps = [
            lambda s: ParameterizedArchetypeBot(EARLY_JUNK_TRUTH_CLOSER, seed=s),
            lambda s: ParameterizedArchetypeBot(BALANCED_HUMAN_TEMPO, seed=s),
            lambda s: ParameterizedArchetypeBot(ARCHETYPE_BY_ID["single_hunter"], seed=s),
        ]
        with patch(
            "liars_agent.training.tinker_rl._run_single_rl_episode",
            side_effect=lambda *_a, **kw: RLEpisodeResult(
                game_id=kw["game_id"],
                seat=kw["seat"],
                won=(kw["seat"] == 0),
                round_penalized_seat={1: 1},
                steps=fake_steps if kw["seat"] == 0 else (),
                persona_id=kw.get("persona_id"),
                aivat_win_value=0.25,
            ),
        ):
            v_res = evaluate_rl_policy_on_validation(
                object(),  # type: ignore[arg-type]
                "mock",
                lambda _s: opps,
                num_blocks=1,
                seed=7,
                method_version="adaptive_v6",
                rollout_workers=1,
            )
        self.assertEqual(v_res["rem0_truth_opps"], 2)
        self.assertAlmostEqual(v_res["rem0_truth_false_challenge_rate"], 0.5, places=4)
        self.assertEqual(v_res["rem0_c3_truth_opps"], 2)
        self.assertAlmostEqual(v_res["rem0_c3_truth_false_challenge_rate"], 0.5, places=4)
        self.assertEqual(v_res["rem2_c1_truth_opps"], 4)
        self.assertAlmostEqual(v_res["rem2_c1_truth_false_challenge_rate"], 0.25, places=4)

        # 3. _v6_val_selection_key new false-challenge gates (opps < 3 exempted, opps >= 3 enforced)
        base_v = {
            "aivat_win_rate": 0.45,
            "win_rate": 0.45,
            "duel_1v1_win_rate": 0.55,
            "inline_auc": 0.72,
            "vs_clearer_inline_auc": 0.65,
            "persona_multi_play_spread": 0.14,
            "multi_play_ratio": 0.35,
            "hand_clears": 3,
            "truth_card_challenges": 5,
            "fallback_rate": 0.0,
            "rem0_truth_opps": 5,
            "rem0_truth_false_challenge_rate": V6_VAL_MAX_REM0_FALSE_CHAL_RATE,
            "rem2_c1_truth_opps": 5,
            "rem2_c1_truth_false_challenge_rate": V6_VAL_MAX_REM2_C1_FALSE_CHAL_RATE,
        }
        k_pass = _v6_val_selection_key(base_v, min_val_truth_challenges=2, eval_blocks=8)
        k_small_n = _v6_val_selection_key(
            {**base_v, "rem0_truth_opps": 2, "rem0_truth_false_challenge_rate": 1.0, "rem2_c1_truth_opps": 2, "rem2_c1_truth_false_challenge_rate": 1.0},
            min_val_truth_challenges=2,
            eval_blocks=8,
        )
        k_fail_rem0 = _v6_val_selection_key(
            {**base_v, "rem0_truth_opps": 4, "rem0_truth_false_challenge_rate": 0.50},
            min_val_truth_challenges=2,
            eval_blocks=8,
        )
        k_fail_rem2 = _v6_val_selection_key(
            {**base_v, "rem2_c1_truth_opps": 4, "rem2_c1_truth_false_challenge_rate": 0.50},
            min_val_truth_challenges=2,
            eval_blocks=8,
        )
        self.assertEqual(k_pass[0], 1)
        self.assertEqual(k_small_n[0], 1)
        self.assertEqual(k_fail_rem0[0], 0)
        self.assertEqual(k_fail_rem2[0], 0)
        self.assertGreater(k_pass, k_fail_rem0)
        self.assertGreater(k_pass, k_fail_rem2)

        # 4. Tokenize-failure skip & actual valid aux count scaling inside run_tinker_lora_rl
        from liars_agent.training.tinker_train import _tokenize_sft_datum as _real_tok_sft

        src_meta = {
            "contract": current_contract("adaptive_v6"),
            "base_model": "Qwen/Qwen3.5-9B",
            "state_path": "tinker://sft/state",
            "sampler_path": "tinker://sft/sampler",
            "lora_config": {"r": 16, "train_mlp": True, "train_attn": True, "train_unembed": False},
        }
        obs_aux = _make_obs(("A", "A", "K", "Q", "K"), target_rank="A", last_claim=ClaimEvent(4, 2, 1, "A", 2, 3))
        lids = legal_action_ids_for_method(obs_aux, "adaptive_v6")
        vals_aux = {sid: 0.50 for sid in lids}
        vals_aux["PLAY_2T"] = 0.80
        vals_aux["PLAY_2F"] = 0.78
        aux_rows = [
            make_v6_action_sample(obs_aux, "PLAY_2T", f"skip_{pid}", persona_id=pid, teacher_p_bluff=0.35, rollout_candidate_values=vals_aux)
            for pid in V6_PERSONA_IDS
        ]

        def _reject_one_persona(system, prompt_text, task, completion, sample_id, *args, **kwargs):
            if task == "action" and str(sample_id).startswith("skip_adaptive_hunter"):
                raise ValueError("simulated overlong sample")
            return _real_tok_sft(system, prompt_text, task, completion, sample_id, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            aux_path = Path(tmp) / "action_train.jsonl"
            aux_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in aux_rows) + "\n", encoding="utf-8")
            backend = _MockV6RLBackend()
            with patch("liars_agent.training.tinker_rl._tokenize_sft_datum", side_effect=_reject_one_persona):
                run_tinker_lora_rl(
                    output_dir=Path(tmp) / "rl_skip",
                    source_metadata=src_meta,
                    opponent_pool_sampler=lambda _s: opps,
                    belief_train_path=None,
                    action_train_path=aux_path,
                    num_steps=1,
                    groups_per_step=2,
                    group_size=2,
                    belief_aux_batch_size=0,
                    action_aux_batch_size=4,
                    action_aux_weight=0.15,
                    action_supervision_policy=V6_ACTION_SUPERVISION_POLICY,
                    rollout_workers=1,
                    eval_every_steps=0,
                    checkpoint_every_steps=1,
                    method_version="adaptive_v6",
                    backend=backend,  # type: ignore[arg-type]
                )
            m_skip = json.loads((Path(tmp) / "rl_skip/rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(m_skip["action_aux_used"], 3)  # 1 of 4 persona states rejected -> exact count = 3
            _, expected_act_w = compute_v6_aux_weight_scales(
                num_rl_datums=m_skip["rl_datums"],
                rl_action_grad_mass=m_skip["rl_action_grad_mass"],
                belief_aux_count=0,
                action_aux_count=3,
                belief_aux_weight=0.25,
                action_aux_weight=0.15,
            )
            self.assertAlmostEqual(m_skip["aux_action_weight_sum"], expected_act_w * 3.0, places=3)

    def test_v6_mixed_play_validation_collapse_detector_and_sft_default_policy(self) -> None:
        # 1. Numerically stable log-space collapse detector (including 1e-304 extreme logprobs)
        desc_mix = {"group": "mixed_play", "target_action_ids": ["PLAY_2_TRUTH", "PLAY_2_PURE_BLUFF"]}
        balanced = _summarize_state(
            {"PLAY_2_TRUTH": (math.log(0.5), 4), "PLAY_2_PURE_BLUFF": (math.log(0.5), 4)},
            desc_mix,
            "PLAY_2_TRUTH",
        )
        self.assertAlmostEqual(balanced["target_normalized_entropy"], 1.0, places=6)
        self.assertAlmostEqual(balanced["min_target_share"], 0.5, places=6)
        self.assertAlmostEqual(balanced["target_soft_ce"], math.log(2.0), places=6)

        collapsed = _summarize_state(
            {"PLAY_2_TRUTH": (math.log(0.99), 4), "PLAY_2_PURE_BLUFF": (math.log(0.01), 4)},
            desc_mix,
            "PLAY_2_TRUTH",
        )
        self.assertLess(collapsed["target_normalized_entropy"], 0.10)
        self.assertAlmostEqual(collapsed["min_target_share"], 0.01, places=6)
        self.assertGreater(collapsed["target_soft_ce"], collapsed["action_set_nll"] + 2.0)

        extreme = _summarize_state(
            {"PLAY_2_TRUTH": (-700.0, 4), "PLAY_2_PURE_BLUFF": (-700.0, 4)},
            desc_mix,
            "PLAY_2_TRUTH",
        )
        self.assertTrue(math.isfinite(extreme["target_normalized_entropy"]))
        self.assertAlmostEqual(extreme["target_normalized_entropy"], 1.0, places=6)
        self.assertAlmostEqual(extreme["min_target_share"], 0.5, places=6)

        singleton = _summarize_state(
            {"PLAY_2_TRUTH": (math.log(0.8), 4), "PLAY_1_TRUTH": (math.log(0.2), 4)},
            {"group": "clear", "target_action_ids": ["PLAY_2_TRUTH"]},
            "PLAY_2_TRUTH",
        )
        self.assertIsNone(singleton["target_normalized_entropy"])
        self.assertIsNone(singleton["min_target_share"])
        self.assertAlmostEqual(singleton["target_soft_ce"], singleton["action_set_nll"], places=6)

        # 2. evaluate_action_validation auto-resolves V6_ACTION_SUPERVISION_POLICY when policy=None
        obs = _make_obs(("A", "A", "K", "Q", "K"), last_claim=None, round_id=1)
        vals = {sid: 0.30 for sid in legal_action_ids_for_method(obs, "adaptive_v6")}
        vals["PLAY_2T"] = 0.80
        vals["PLAY_2F"] = 0.79
        v6_row = make_v6_action_sample(
            obs, "PLAY_2T", "val_default_g1", persona_id="tempo_clearer",
            teacher_p_bluff=None, rollout_candidate_values=vals,
            action_supervision_policy=V6_ACTION_SUPERVISION_POLICY,
        )

        class _FakeValBackend:
            sdk = _FakeSDK()
            tokenizer = _CharTok()

            def run_training_batch(self, _client, data, learning_rate=None):
                class _Res:
                    loss_fn_outputs = [
                        {"logprobs": [-0.2] * len(d.loss_fn_inputs["weights"])} for d in data
                    ]
                return _Res()

        val_out = evaluate_action_validation([v6_row], _FakeValBackend(), object(), batch_size=8, max_seq_length=4096, policy=None)
        self.assertEqual(val_out["policy"]["version"], V6_ACTION_SUPERVISION_POLICY["version"])
        self.assertEqual(val_out["subgroups"]["mixed_play"]["num_samples"], 1)
        self.assertIsNotNone(val_out["subgroups"]["mixed_play"]["target_normalized_entropy"])
        self.assertIsNotNone(val_out["subgroups"]["mixed_play"]["min_target_share"])

        # Malformed contract still fails cleanly with ValueError
        bad_row = {**v6_row, "contract": {"bad": True}}
        with self.assertRaises(ValueError):
            evaluate_action_validation([bad_row], _FakeValBackend(), object(), batch_size=8, max_seq_length=4096, policy=None)

        # 3. run_tinker_lora_sft with action_supervision_policy=None & method_version="adaptive_v6" resolves v6 policy
        # Verify by passing an incompatible resume_metadata (with v2 policy) which must raise ValueError!
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "action supervision objective"):
                run_tinker_lora_sft(
                    {"train": [], "val": [], "test": []},
                    output_dir=tmp,
                    method_version="adaptive_v6",
                    action_supervision_policy=None,
                    resume_from="tinker://fake/state",
                    resume_metadata={
                        "contract": current_contract("adaptive_v6"),
                        "state_path": "tinker://fake/state",
                        "base_model": "Qwen/Qwen3.5-9B",
                        "lora_config": {"r": 16, "train_mlp": True, "train_attn": True, "train_unembed": False},
                        "action_supervision_policy": DEFAULT_ACTION_SUPERVISION_POLICY,
                    },
                )

    def test_v6_latin_square_eval_endgame_contract_and_ui_sft_blindbox(self) -> None:
        from collections import Counter
        from types import SimpleNamespace
        from liars_agent.contracts import require_contract
        from liars_agent.ui.app import create_ui

        # 1. Exact 45/45/45/45 Latin-square persona schedule & cross-model pairing
        pmap = _v6_latin_square_persona_map(1042, 45)
        self.assertEqual(len(pmap), 180)
        counts = Counter(pmap.values())
        for pid in V6_PERSONA_IDS:
            self.assertEqual(counts[pid], 45)
        for b in range(45):
            b_seed = _derive_seed(1042, "eval_block", b)
            blk_pids = {pmap[_derive_seed(b_seed, "cand", s)] for s in range(4)}
            self.assertEqual(blk_pids, set(V6_PERSONA_IDS))
        cfg = load_config(Path("configs/sft_qwen35_9b_lora_v6_companion.yaml"))
        fake_backend = SimpleNamespace(base_model="Qwen/Qwen3.5-9B", rates={"prefill": 0.30, "sample": 0.807})
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for sub in ("sft", "rl"):
                p = tmp_path / f"models/{sub}/adapter_metadata.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(
                    json.dumps(
                        {
                            "contract": current_contract("adaptive_v6"),
                            "base_model": "Qwen/Qwen3.5-9B",
                            "sampler_path": f"tinker://fake/sampler_weights/{sub}",
                        }
                    ),
                    encoding="utf-8",
                )
            f_zs = llm_factory(cfg, tmp_path, fake_backend, "zero_shot", persona_by_seed=pmap)
            f_sft = llm_factory(cfg, tmp_path, fake_backend, "lora_sft", persona_by_seed=pmap)
            f_rl = llm_factory(cfg, tmp_path, fake_backend, "lora_rl", persona_by_seed=pmap)
            sample_seed = _derive_seed(_derive_seed(1042, "eval_block", 7), "cand", 2)
            self.assertEqual(f_zs(sample_seed).persona_id, pmap[sample_seed])
            self.assertEqual(f_sft(sample_seed).persona_id, pmap[sample_seed])
            self.assertEqual(f_rl(sample_seed).persona_id, pmap[sample_seed])

        # 2. compute_phase_challenge_diagnostics & compute_persona_breakdown (incl. forced exclusion, non-v6 & 0-step seat)
        obs_rem0_c3 = _make_obs(("A", "K", "Q"), last_claim=ClaimEvent(2, 4, 1, "A", 3, 0), round_id=2)
        obs_rem2_c1 = _make_obs(("A", "K", "Q"), last_claim=ClaimEvent(2, 3, 1, "A", 1, 2), round_id=2)
        obs_forced = PlayerObservation.from_dict({
            **obs_rem0_c3.to_dict(),
            "legal_actions": [{"action_id": "A0", "action_type": "CHALLENGE", "cards": []}],
        })
        replays = [
            {
                "seat_agent_names": ["lora_rl", "opp1", "opp2", "opp3"],
                "winner_seat": 0,
                "steps": [
                    {
                        "actor_seat": 0,
                        "observation": obs_rem0_c3.to_dict(),
                        "chosen_action": {"action_id": "A0", "action_type": "CHALLENGE", "cards": []},
                        "pending_claim_was_bluff": False,
                        "decision_record": {"estimated_opponent_style": "persona:tempo_clearer"},
                    },
                    {
                        "actor_seat": 0,
                        "observation": obs_forced.to_dict(),
                        "chosen_action": {"action_id": "A0", "action_type": "CHALLENGE", "cards": []},
                        "pending_claim_was_bluff": False,
                        "decision_record": {"estimated_opponent_style": "persona:tempo_clearer"},
                    },
                    {
                        "actor_seat": 0,
                        "observation": obs_rem2_c1.to_dict(),
                        "chosen_action": {"action_id": "A1", "action_type": "PLAY", "cards": ["A", "K"]},
                        "pending_claim_was_bluff": False,
                        "decision_record": {"estimated_opponent_style": "persona:tempo_clearer"},
                    },
                ],
            },
            # 0-step seat + non-v6 seat safety
            {
                "seat_agent_names": ["lora_rl", "rule_counter", "opp2", "opp3"],
                "winner_seat": 1,
                "steps": [
                    {
                        "actor_seat": 1,
                        "observation": obs_rem2_c1.to_dict(),
                        "chosen_action": {"action_id": "A1", "action_type": "PLAY", "cards": ["A"]},
                        "pending_claim_was_bluff": False,
                        "decision_record": {"estimated_opponent_style": "unknown"},
                    },
                ],
            },
        ]
        pcd = compute_phase_challenge_diagnostics(replays, "lora_rl")
        self.assertEqual(pcd["rem0_c3"]["opps"], 1)  # forced challenge excluded!
        self.assertEqual(pcd["rem0_c3"]["truth_false_challenges"], 1)
        self.assertEqual(pcd["rem2_c1"]["opps"], 1)
        self.assertEqual(pcd["rem2_c1"]["truth_false_challenges"], 0)
        pb_rl = compute_persona_breakdown(replays, "lora_rl")
        self.assertEqual(pb_rl["by_persona"]["tempo_clearer"]["games"], 1)
        self.assertEqual(pb_rl["by_persona"]["tempo_clearer"]["wins"], 1)
        self.assertAlmostEqual(pb_rl["by_persona"]["tempo_clearer"]["multi_play_ratio"], 1.0, places=4)
        pb_rule = compute_persona_breakdown(replays, "rule_counter")
        self.assertEqual(pb_rule["by_persona"], {})
        self.assertIsNone(pb_rule["persona_multi_play_spread"])

        # 3. endgame_model & endgame_coverage cross-contract support (incl. cf_v6_* train IDs & validate_run_artifacts)
        from liars_agent.agents.rule_bots import CardCounterBot
        from liars_agent.experiment import validate_run_artifacts
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src_run = tmp_p / "src_v6"
            (src_run / "dataset/batches").mkdir(parents=True)
            (src_run / "evaluation").mkdir(parents=True)
            (src_run / "config.json").write_text(json.dumps({"contract": current_contract("adaptive_v6")}), encoding="utf-8")
            (src_run / "dataset/game_splits.json").write_text(
                json.dumps({"train": ["g1", "cf_v6_42_0000_honest", "cf_v6_42_0000_bluffer"], "val": [], "test": []}),
                encoding="utf-8",
            )
            (src_run / "dataset/batches/replays_0.jsonl").write_text(json.dumps({"game_id": "g1", "game_seed": 123}) + "\n", encoding="utf-8")
            ids, seeds = source_game_identity(src_run)
            self.assertIn("g1", ids)
            self.assertIn("cf_v6_42_0000_honest", ids)
            self.assertIn(123, seeds)

            # Missing real replay IDs (or cf_v6_* leaked into val) MUST still raise ValueError
            (src_run / "dataset/game_splits.json").write_text(
                json.dumps({"train": ["g1", "missing_real_game"], "val": [], "test": []}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                source_game_identity(src_run)
            (src_run / "dataset/game_splits.json").write_text(
                json.dumps({"train": ["g1"], "val": ["cf_v6_42_0000_honest"], "test": []}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                source_game_identity(src_run)

            cov_dir = tmp_p / "cov"
            cov_dir.mkdir()
            (cov_dir / "coverage_report.json").write_text(json.dumps({"contract": current_contract("v2"), "status": "complete"}), encoding="utf-8")
            row_obs = {"sample_id": "eg1", "observation": obs_rem0_c3.to_dict(), "scenario_tags": ["empty_claimer_free"], "alive_players": 4}
            (cov_dir / "observations.jsonl").write_text(json.dumps(row_obs) + "\n", encoding="utf-8")
            (cov_dir / "no_pending_claim.jsonl").write_text("", encoding="utf-8")
            (cov_dir / "labels.jsonl").write_text(json.dumps({"sample_id": "eg1", "label": 0}) + "\n", encoding="utf-8")
            eg_rep = evaluate_endgame_models(cov_dir, {"rule_counter": CardCounterBot(name="rule_counter", seed=1)}, method_version="adaptive_v6")
            require_contract(eg_rep, "top endgame report", method_version="adaptive_v6")
            require_contract(eg_rep["models"]["rule_counter"], "model endgame report", method_version="adaptive_v6")
            (src_run / "evaluation/endgame_rule_counter.json").write_text(
                json.dumps(eg_rep["models"]["rule_counter"]), encoding="utf-8"
            )
            (src_run / "evaluation/endgame_summary.json").write_text(
                json.dumps({"contract": current_contract("adaptive_v6"), "models": eg_rep["models"]}), encoding="utf-8"
            )
            validate_run_artifacts(src_run, method_version="adaptive_v6")

        # 4. UI qwen35_9b_lora_sft_blind_box wiring + 0.45 temperature under SFT-only, RL-only, and SFT+RL
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            sft_p = tmp_p / "sft.json"
            rl_p = tmp_p / "rl.json"
            sft_p.write_text(
                json.dumps(
                    {
                        "contract": current_contract("adaptive_v6"),
                        "base_model": "Qwen/Qwen3.5-9B",
                        "sampler_path": "tinker://fake/sampler_weights/sft",
                    }
                ),
                encoding="utf-8",
            )
            rl_p.write_text(
                json.dumps(
                    {
                        "contract": current_contract("adaptive_v6"),
                        "base_model": "Qwen/Qwen3.5-9B",
                        "sampler_path": "tinker://fake/sampler_weights/rl",
                    }
                ),
                encoding="utf-8",
            )
            base_ui_cfg = {
                "contract": current_contract("adaptive_v6"),
                "method_version": "adaptive_v6",
                "base_model": "Qwen/Qwen3.5-9B",
                "budget_path": str(tmp_p / "budget.jsonl"),
                "budget_limit_usd": 10.0,
                "sampling": {"top_p": 0.9, "max_new_tokens": 256, "fallback_strategy": "card_counter_safe"},
            }
            for tag, extra in (
                ("sft_only", {"sft_adapter": str(sft_p)}),
                ("rl_only", {"rl_adapter": str(rl_p)}),
                ("both", {"sft_adapter": str(sft_p), "rl_adapter": str(rl_p)}),
            ):
                ui_cfg = {**base_ui_cfg, **extra}
                fac = configured_agent_factory(ui_cfg, prewarm=False)
                if "sft_adapter" in extra:
                    with patch("liars_agent.training.tinker_backend.TinkerBackend", return_value=fake_backend):
                        sft_bb = fac("qwen35_9b_lora_sft_blind_box", 42)
                    self.assertEqual(sft_bb.adapter_path, str(sft_p))
                    self.assertEqual(sft_bb.mode, "lora_sft")
                    self.assertAlmostEqual(sft_bb.temperature, V6_DEFAULT_SAMPLING_TEMPERATURE, places=6)
                    self.assertIsNotNone(sft_bb.persona_scheduler)
                    self.assertEqual(sft_bb.persona_scheduler.mode, "blind_box")
                demo = create_ui(ui_cfg)
                dropdowns = [c for c in demo.blocks.values() if getattr(c, "label", "") == "Seat 1"]
                self.assertEqual(len(dropdowns), 1)
                vals_list = [v for _, v in dropdowns[0].choices]
                self.assertEqual(len(vals_list), len(set(vals_list)), f"Duplicate dropdown choices in {tag}!")
                self.assertEqual("qwen35_9b_lora_sft_blind_box" in vals_list, "sft_adapter" in extra)
                self.assertEqual("qwen35_9b_lora_rl_blind_box" in vals_list, "rl_adapter" in extra)
                sliders = [c for c in demo.blocks.values() if getattr(c, "label", None) == "策略多变度（温度）"]
                self.assertEqual(len(sliders), 1)
                self.assertAlmostEqual(float(sliders[0].value), V6_DEFAULT_SAMPLING_TEMPERATURE, places=6)


if __name__ == "__main__":
    unittest.main()
