import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from liars_agent.agents.llm_agent import LLMAgent
from liars_agent.agents.prompt_builder import (
    action_prompt_for_method,
    belief_prompt_for_method,
    format_action_completion,
    quantize_bluff_prob,
    validate_action_decision,
)
from liars_agent.contracts import current_contract, detect_method_version
from liars_agent.engine.observation import PlayerObservation
from liars_agent.engine.state import LiarsBarEngine, _derive_seed
from liars_agent.engine.types import CandidateAction, ClaimEvent, PlayerPublicInfo, PublicEvent, RoundResolution, sort_cards
from liars_agent.evaluation.metrics import compute_belief_calibration, compute_inline_belief_calibration
from liars_agent.experiment import V5_DEFAULT_MODEL_KEYS, load_config, run_pipeline
from liars_agent.training.action_supervision import action_target_completions
from liars_agent.training.action_validation import candidate_completion
from liars_agent.training.adaptive_opponents import (
    ARCHETYPE_BY_ID,
    JUNK_DUMPER_CLEARER,
    ParameterizedArchetypeBot,
    V5_TRAIN_ARCHETYPES,
    extract_count_conditioned_profile,
    render_v5_habit_focus,
)
from liars_agent.training.adaptive_teacher import (
    CalibratedPosteriorBelief,
    PosteriorAdaptiveBotV5,
    build_v5_counterfactual_train_samples,
    evaluate_v5_posterior_teacher_values,
    extract_v5_action_samples,
    generate_adaptive_v5_replays,
    make_v5_action_sample,
)
from liars_agent.training.tinker_backend import SampleResult
from liars_agent.training.tinker_rl import (
    RLEpisodeResult,
    RLStepRecord,
    _run_single_rl_episode,
    build_rl_datum,
    compute_belief_brier_advantages,
    compute_group_relative_advantages,
    compute_step_returns,
    find_action_token_start,
    find_p_bluff_value_span,
    run_tinker_lora_rl,
)
from liars_agent.training.tinker_train import validate_training_sample
from liars_agent.ui.app import AGENT_LABELS


def _make_obs(
    own_hand: tuple[str, ...],
    target_rank: str = "A",
    *,
    last_claim: ClaimEvent | None = None,
    num_alive: int = 2,
    past_rounds: tuple[RoundResolution, ...] = (),
    past_actions: tuple[PublicEvent, ...] = (),
    own_shots: int = 0,
) -> PlayerObservation:
    own_hand = sort_cards(own_hand)
    legal: list[CandidateAction] = []
    aid = 0
    if last_claim is not None:
        legal.append(CandidateAction(action_id=f"A{aid}", action_type="CHALLENGE"))
        aid += 1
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
    cur_hist = (
        (PublicEvent(7, 1, 1, "PLAY", last_claim.claimed_count, last_claim.claimed_rank, claimer_rem),)
        if last_claim is not None
        else ()
    )
    return PlayerObservation(
        round_id=7,
        step_id=2 if last_claim is not None else 1,
        observer_seat=0,
        target_rank=target_rank,
        own_hand=own_hand,
        own_played_cards_this_round=(),
        players_public_status=statuses,
        last_claim=last_claim,
        current_round_history=cur_hist,
        past_rounds_history=past_rounds,
        legal_actions=tuple(legal),
        past_public_actions=past_actions,
        ablation_mode="full",
    )


class TestV5Adaptation(unittest.TestCase):
    def test_v5_contract_and_belief_coupled_validation(self) -> None:
        c2 = current_contract("v2")
        c4 = current_contract("adaptive_v4")
        c5 = current_contract("adaptive_v5")
        self.assertNotEqual(c5, c4)
        self.assertNotEqual(c5, c2)
        self.assertEqual(detect_method_version(c5), "adaptive_v5")

        claim = ClaimEvent(7, 1, 1, "A", 2, 2)
        obs_claim = _make_obs(("A", "K", "Q", "Q", "K"), last_claim=claim)
        obs_lead = _make_obs(("A", "K", "Q", "Q", "K"), last_claim=None)

        self.assertEqual(quantize_bluff_prob(0.73), 0.75)
        self.assertIsNone(quantize_bluff_prob(None))

        valid_claim = format_action_completion("A0", method_version="adaptive_v5", p_bluff=0.73)
        self.assertEqual(valid_claim, '{"p_bluff": 0.75, "chosen_action_id": "A0"}')
        parsed = validate_action_decision(obs_claim, valid_claim, method_version="adaptive_v5")
        self.assertEqual(parsed["chosen_action_id"], "A0")
        self.assertAlmostEqual(parsed["p_bluff"], 0.75)

        valid_lead = format_action_completion("A0", method_version="adaptive_v5", p_bluff=None)
        self.assertEqual(valid_lead, '{"p_bluff": null, "chosen_action_id": "A0"}')
        parsed_lead = validate_action_decision(obs_lead, valid_lead, method_version="adaptive_v5")
        self.assertIsNone(parsed_lead["p_bluff"])

        # Order enforcement: chosen_action_id before p_bluff must be rejected
        with self.assertRaises(ValueError):
            validate_action_decision(
                obs_claim, '{"chosen_action_id": "A0", "p_bluff": 0.75}', method_version="adaptive_v5"
            )
        # Missing p_bluff or wrong nullability must be rejected
        with self.assertRaises(ValueError):
            validate_action_decision(obs_claim, '{"chosen_action_id": "A0"}', method_version="adaptive_v5")
        with self.assertRaises(ValueError):
            validate_action_decision(obs_claim, '{"p_bluff": null, "chosen_action_id": "A0"}', method_version="adaptive_v5")
        with self.assertRaises(ValueError):
            validate_action_decision(obs_lead, '{"p_bluff": 0.5, "chosen_action_id": "A0"}', method_version="adaptive_v5")
        with self.assertRaises(ValueError):
            validate_action_decision(obs_claim, '{"p_bluff": true, "chosen_action_id": "A0"}', method_version="adaptive_v5")
        with self.assertRaises(ValueError):
            validate_action_decision(obs_claim, '{"p_bluff": 1.2, "chosen_action_id": "A0"}', method_version="adaptive_v5")

        # candidate_completion & action_target_completions preserve p_bluff prefix
        sample = make_v5_action_sample(
            obs_claim,
            obs_claim.legal_actions[0],
            "g_test",
            teacher_p_bluff=0.81,
            rollout_candidate_values={a.action_id: (0.9 if i < 2 else 0.2) for i, a in enumerate(obs_claim.legal_actions)},
        )
        validate_training_sample(sample, method_version="adaptive_v5")
        swapped = candidate_completion(sample, "A1")
        self.assertEqual(swapped, '{"p_bluff": 0.8, "chosen_action_id": "A1"}')
        targets = action_target_completions(sample)
        self.assertEqual(
            targets,
            ['{"p_bluff": 0.8, "chosen_action_id": "A0"}', '{"p_bluff": 0.8, "chosen_action_id": "A1"}'],
        )
        a_sys, a_usr = action_prompt_for_method(obs_claim, "adaptive_v5")
        b_sys, b_usr = belief_prompt_for_method(obs_claim, "adaptive_v5")
        self.assertIn("p_bluff", a_sys)
        self.assertIn("p_bluff", a_usr)
        self.assertIn("0", b_sys)
        self.assertIn("0（全真）或 1（诈唬）", b_usr)

    def test_v5_opponents_and_posterior_bot_behavior(self) -> None:
        # 1. Junk dumper clearer immediately clears <=3 pure truth cards
        obs_clear = _make_obs(("A", "A", "JOKER"), target_rank="A", last_claim=None, num_alive=2)
        dumper = ParameterizedArchetypeBot(JUNK_DUMPER_CLEARER, seed=7)
        act_d, _ = dumper.select_action(obs_clear)
        self.assertEqual(act_d.action_type, "PLAY")
        self.assertEqual(len(act_d.cards), 3)

        v5_bot = PosteriorAdaptiveBotV5(seed=7)
        act_v5, _ = v5_bot.select_action(obs_clear)
        self.assertEqual(act_v5.action_type, "PLAY")
        self.assertEqual(len(act_v5.cards), 3)

        # 2. PosteriorAdaptiveBotV5 challenges high P(bluff) EVEN WHILE HOLDING TRUTH CARDS
        obs_truth_hi = _make_obs(("A", "A", "K", "Q", "Q"), target_rank="A", last_claim=ClaimEvent(7, 1, 1, "A", 3, 2), num_alive=4)
        bot_hi = PosteriorAdaptiveBotV5(seed=7, belief_fn=lambda _o: 0.82)
        act_hi, rec_hi = bot_hi.select_action(obs_truth_hi)
        self.assertEqual(act_hi.action_type, "CHALLENGE")
        self.assertAlmostEqual(rec_hi.belief_bluff_prob, 0.82)

        # 3. PosteriorAdaptiveBotV5 refuses panic challenge when truth=0 and P(bluff) is low
        obs_zero_lo = _make_obs(("K", "K", "Q", "Q"), target_rank="A", last_claim=ClaimEvent(7, 1, 1, "A", 1, 4), num_alive=3)
        bot_lo = PosteriorAdaptiveBotV5(seed=7, belief_fn=lambda _o: 0.22)
        act_lo, _ = bot_lo.select_action(obs_zero_lo)
        self.assertEqual(act_lo.action_type, "PLAY")

        # 4. Teacher challenge_hit_weight keeps all values in [0, 1] and boosts Q(A0) on high-belief truth states
        q_no_chal = evaluate_v5_posterior_teacher_values(
            obs_truth_hi, num_rollouts=8, rollout_seed=11, belief_fn=lambda _o: 0.85,
            win_weight=0.80, challenge_hit_weight=0.0,
        )
        q_with_chal = evaluate_v5_posterior_teacher_values(
            obs_truth_hi, num_rollouts=8, rollout_seed=11, belief_fn=lambda _o: 0.85,
            win_weight=0.70, challenge_hit_weight=0.15,
        )
        for vals in (q_no_chal, q_with_chal):
            self.assertTrue(all(0.0 <= v <= 1.0 + 1e-12 for v in vals.values()))
        self.assertGreater(q_with_chal["A0"] - max(v for k, v in q_with_chal.items() if k != "A0"),
                           q_no_chal["A0"] - max(v for k, v in q_no_chal.items() if k != "A0"))

    def test_v5_rl_reward_shaping_and_inline_belief_decode(self) -> None:
        # Test new RL shaping terms
        ep = RLEpisodeResult(
            game_id="g1",
            seat=0,
            won=True,
            round_penalized_seat={1: 1, 2: 0, 3: 1},
            steps=(
                RLStepRecord(1, 1, (1,), (2,), (-0.1,), "CHALLENGE", False, challenge_succeeded=True, had_truth_card=True, inline_p_bluff=0.80),
                RLStepRecord(2, 1, (1,), (2,), (-0.1,), "CHALLENGE", False, challenge_succeeded=False, had_truth_card=False, inline_p_bluff=0.20),
                RLStepRecord(3, 1, (1,), (2,), (-0.1,), "PLAY", False, had_truth_card=True, claim_count=2, cleared_hand=True, forced_trap_succeeded=True),
            ),
        )
        base_rets = compute_step_returns(
            ep,
            win_weight=0.85,
            round_survival_weight=0.15,
            gamma=0.90,
            challenge_hit_bonus=0.08,
            caught_bluff_penalty=0.0,
        )
        v5_rets = compute_step_returns(
            ep,
            win_weight=0.85,
            round_survival_weight=0.15,
            gamma=0.90,
            challenge_hit_bonus=0.08,
            caught_bluff_penalty=0.0,
            truth_challenge_hit_bonus=0.20,
            low_belief_panic_miss_penalty=-0.10,
            forced_trap_bonus=0.10,
        )
        self.assertAlmostEqual(v5_rets[0] - base_rets[0], 0.20)
        self.assertAlmostEqual(v5_rets[1] - base_rets[1], -0.10)
        self.assertAlmostEqual(v5_rets[2] - base_rets[2], 0.10)

        # Test LLMAgent._decode inline belief extraction in fast mode (include_belief=False)
        class _DummyBackend:
            base_model = "Qwen/Qwen3.5-9B"
            rates = {"prefill": 0.30, "sample": 0.807}

        class _DummySample:
            text = '{"p_bluff": 0.75, "chosen_action_id": "A0"}'
            stop_reason = "stop"
            latency_ms = 123.0
            prompt_tokens = 100
            completion_tokens = 12

        agent = LLMAgent(
            name="v5_test",
            mode="zero_shot",
            backend=_DummyBackend(),
            method_version="adaptive_v5",
            include_belief_in_select=False,
        )
        obs_claim = _make_obs(("A", "K", "Q"), last_claim=ClaimEvent(7, 1, 1, "A", 2, 2))
        act, rec = agent._decode(obs_claim, _DummySample(), belief=None)
        self.assertEqual(act.action_id, "A0")
        self.assertFalse(rec.was_fallback)
        self.assertEqual(rec.belief_source, "model_inline")
        self.assertAlmostEqual(rec.belief_bluff_prob, 0.75)

    def test_v5_end_to_end_local_pipeline_smoke(self) -> None:
        config = load_config(Path("configs/sft_qwen35_9b_lora_v5_adaptive.yaml"))
        self.assertEqual(config["method_version"], "adaptive_v5")
        self.assertEqual(config["contract"], current_contract("adaptive_v5"))
        config["dataset"].update(
            total_target_samples=12,
            belief_target_samples=12,
            num_games=6,
            max_games=12,
            workers=1,
            batch_games=6,
            rollout_trajectories_per_state=4,
            min_advantage_margin=0.0,
            counterfactual_train_pairs=4,
        )
        config["evaluation"].update(num_blocks=1, unseen_belief_samples=12, unseen_belief_max_games=6)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "v5_smoke"
            status = run_pipeline(config, out, stage="local")
            self.assertEqual(status["stages"]["data"], "complete")
            self.assertEqual(status["stages"]["evaluate"], "complete")
            post_path = out / "models/v5_calibrated_posterior.json"
            self.assertTrue(post_path.exists())
            cal = CalibratedPosteriorBelief.load(post_path, method_version="adaptive_v5")
            self.assertEqual(len(cal.archetypes), len(V5_TRAIN_ARCHETYPES))

            # Verify every generated sample validates strictly under adaptive_v5 contract
            action_train = [
                json.loads(line)
                for line in (out / "dataset/action_train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertTrue(any(r.get("source") == "v5_counterfactual_history_pair" for r in action_train))
            for row in action_train:
                validate_training_sample(row, method_version="adaptive_v5")
                parsed = json.loads(row["completion"])
                self.assertEqual(list(parsed.keys()), ["p_bluff", "chosen_action_id"])

            # Verify no counterfactual leakage into val or test
            for split in ("val", "test"):
                rows = [
                    json.loads(line)
                    for line in (out / f"dataset/action_{split}.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertFalse(any(r.get("source") == "v5_counterfactual_history_pair" for r in rows))

    def test_module_a_habit_focus_and_v4_isolation(self) -> None:
        # Multi-step past round: R1 ends on Seat 1 clear-hand PLAY (step 3, remaining=0) followed by CHALLENGE (step 4)
        past_actions = (
            PublicEvent(1, 1, 0, "PLAY", 1, "Q", 4),
            PublicEvent(1, 2, 1, "PLAY", 2, "Q", 3),
            PublicEvent(1, 3, 1, "PLAY", 3, "Q", 0),
            PublicEvent(1, 4, 0, "CHALLENGE", None, None, 4, forced_challenge=False),
            PublicEvent(2, 1, 0, "PLAY", 1, "K", 4),
            PublicEvent(2, 2, 1, "CHALLENGE", None, None, 5, forced_challenge=False),
            PublicEvent(3, 1, 0, "PLAY", 2, "A", 3),
            PublicEvent(3, 2, 1, "PLAY", 2, "A", 3),
        )
        past_rounds = (
            RoundResolution(1, "Q", 1, 0, 3, ("Q", "Q", "Q"), False, False, 0, 0, 1, False),
            RoundResolution(2, "K", 0, 1, 1, ("A",), True, True, 0, 1, 2, False),
        )
        obs_claim = _make_obs(
            ("A", "K", "Q", "Q"),
            target_rank="A",
            last_claim=ClaimEvent(7, 1, 1, "A", 2, 2),
            past_rounds=past_rounds,
            past_actions=past_actions,
        )
        prof = extract_count_conditioned_profile(obs_claim)
        self.assertEqual(prof["1"]["clear_reveals"], 1)
        self.assertEqual(prof["1"]["clear_bluffs"], 0)

        focus = render_v5_habit_focus(obs_claim)
        self.assertIn("【上家习惯焦点】Seat 1", focus)
        self.assertIn("近3次亮牌:0诈/1亮", focus)
        self.assertIn("清牌亮牌:0诈/1亮", focus)
        self.assertIn("【下家质疑焦点】Seat 1", focus)
        self.assertIn("对1张:1/2", focus)
        self.assertIn("对2~3张:0/2", focus)

        # Lead turn & empty-actions with reveals (total_plays == 0 guard)
        obs_lead = _make_obs(("A", "K", "Q"), last_claim=None, past_actions=(), past_rounds=())
        focus_lead = render_v5_habit_focus(obs_lead)
        self.assertNotIn("【上家习惯焦点】", focus_lead)
        self.assertIn("【下家质疑焦点】", focus_lead)

        obs_no_plays = PlayerObservation.from_dict({
            **_make_obs(
                ("A", "K", "Q"),
                last_claim=ClaimEvent(7, 1, 1, "A", 1, 4),
                past_actions=(),
                past_rounds=(RoundResolution(1, "Q", 1, 0, 1, ("K",), True, True, 1, 0, 1, False),),
            ).to_dict(),
            "current_round_history": [],
        })
        focus_np = render_v5_habit_focus(obs_no_plays)
        self.assertIn("多张占比=无", focus_np)
        self.assertIn("清牌亮牌:无", focus_np)

        # v5 full prompt includes focus; v5 ablated prompt and v4 full prompt do NOT
        _, v5_full = action_prompt_for_method(obs_claim, "adaptive_v5")
        _, v4_full = action_prompt_for_method(obs_claim, "adaptive_v4")
        self.assertIn("【上家习惯焦点】", v5_full)
        self.assertNotIn("【上家习惯焦点】", v4_full)
        self.assertNotIn("【下家质疑焦点】", v4_full)

        obs_ab = PlayerObservation.from_dict({**obs_claim.to_dict(), "ablation_mode": "current_round_only"})
        _, v5_ab = action_prompt_for_method(obs_ab, "adaptive_v5")
        self.assertNotIn("【上家习惯焦点】", v5_ab)
        self.assertNotIn("【下家质疑焦点】", v5_ab)

    def test_module_b_p0_1_archetype_challenge_calibration_and_capacity_zero(self) -> None:
        # 1. Capacity == 0 (impossible claim: we hold 6 A's + 2 JOKERs... wait: 5 truth cards -> only 3 left,
        # or hold 5 truth cards + played 2 truth cards -> only 1 truth left vs 2-card claim!) must ALWAYS challenge
        obs_imp = PlayerObservation(
            round_id=2,
            step_id=3,
            observer_seat=0,
            target_rank="A",
            own_hand=("A", "A", "A", "A", "JOKER"),
            own_played_cards_this_round=("A", "A", "JOKER"),  # 8/8 truth accounted for!
            players_public_status=(
                PlayerPublicInfo(0, True, 5, 0),
                PlayerPublicInfo(1, True, 3, 0),
                PlayerPublicInfo(2, True, 5, 0),
                PlayerPublicInfo(3, True, 5, 0),
            ),
            last_claim=ClaimEvent(2, 2, 1, "A", 2, 3),
            current_round_history=(PublicEvent(2, 2, 1, "PLAY", 2, "A", 3),),
            past_rounds_history=(),
            legal_actions=(
                CandidateAction("A0", "CHALLENGE"),
                CandidateAction("A1", "PLAY", ("A",)),
            ),
            past_public_actions=(),
            ablation_mode="full",
        )
        self.assertEqual(obs_imp.hand_capacity_prior, 0.0)
        for aid in ("junk_dumper_clearer", "single_hunter", "paranoid_sheriff"):
            bot = ParameterizedArchetypeBot(ARCHETYPE_BY_ID[aid], seed=123)
            act, _ = bot.select_action(obs_imp)
            self.assertEqual(act.action_type, "CHALLENGE")

        # 2. Simulate 40 games: verify single_hunter hunts 1c >> 2~3c, paranoid_sheriff hunts 2~3c >> 1c,
        # and junk_dumper_clearer does NOT blindly challenge 2~3c claims!
        specs = (
            ARCHETYPE_BY_ID["junk_dumper_clearer"],
            ARCHETYPE_BY_ID["single_hunter"],
            ARCHETYPE_BY_ID["paranoid_sheriff"],
            ARCHETYPE_BY_ID["balanced_mixed"],
        )
        counts = {s.archetype_id: [0, 0, 0, 0] for s in specs}  # s_ch, s_opp, m_ch, m_opp
        for g in range(50):
            bots = [ParameterizedArchetypeBot(sp, seed=_derive_seed(77, g, idx)) for idx, sp in enumerate(specs)]
            eng = LiarsBarEngine(game_id=f"p01_{g}", game_seed=_derive_seed(77, "env", g))
            while not eng.is_game_over():
                obs = eng.get_observation()
                act, rec = bots[obs.observer_seat].select_action(obs)
                if obs.last_claim is not None and len(obs.legal_actions) > 1:
                    c = counts[specs[obs.observer_seat].archetype_id]
                    if obs.last_claim.claimed_count == 1:
                        c[1] += 1
                        c[0] += int(act.action_type == "CHALLENGE")
                    else:
                        c[3] += 1
                        c[2] += int(act.action_type == "CHALLENGE")
                eng.step(act, rec)
        jd = counts["junk_dumper_clearer"]
        sh = counts["single_hunter"]
        ps = counts["paranoid_sheriff"]
        self.assertLess(jd[2] / max(1, jd[3]), 0.35)
        self.assertGreater(sh[0] / max(1, sh[1]), 0.55)
        self.assertLess(sh[2] / max(1, sh[3]), 0.35)
        self.assertLess(ps[0] / max(1, ps[1]), 0.35)
        self.assertGreater(ps[2] / max(1, ps[3]), 0.55)

    def test_module_c_switcher_replays_clear_retention_and_five_regime_cf(self) -> None:
        # 1. Switcher replays validation & determinism
        with self.assertRaises(ValueError):
            generate_adaptive_v5_replays(1, 42, adaptive_seat_prob=0.8, switcher_seat_prob=0.3)
        with self.assertRaises(ValueError):
            generate_adaptive_v5_replays(1, 42, archetypes=(JUNK_DUMPER_CLEARER,), switcher_seat_prob=0.15)
        reps1 = generate_adaptive_v5_replays(8, 101, adaptive_seat_prob=0.20, switcher_seat_prob=0.30)
        reps2 = generate_adaptive_v5_replays(8, 101, adaptive_seat_prob=0.20, switcher_seat_prob=0.30)
        self.assertEqual([r.seat_agent_names for r in reps1], [r.seat_agent_names for r in reps2])
        all_names = [n for r in reps1 for n in r.seat_agent_names]
        self.assertTrue(any(n.startswith("v5_switcher_") for n in all_names))

        # 2. P1-4 all-truth clear retention (spread > 1e-9 kept; all-tie spread == 0 dropped)
        obs_clear = _make_obs(("A", "A"), target_rank="A", last_claim=None, num_alive=2)
        fake_bundle = {
            "game_id": "g_clear",
            "steps": [{"observation": obs_clear.to_dict()}],
        }
        clear_id = next(a.action_id for a in obs_clear.legal_actions if len(a.cards) == 2)
        # Small positive spread (0.015 < 0.03): previously dropped, now retained!
        with patch(
            "liars_agent.training.adaptive_teacher.evaluate_v5_posterior_teacher_values",
            return_value={a.action_id: (0.915 if a.action_id == clear_id else 0.900) for a in obs_clear.legal_actions},
        ):
            kept = extract_v5_action_samples([fake_bundle], target_samples=1, margin=0.04, num_rollouts=2)
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0]["decision_regime"], "endgame_clear")
        # Flat zero-signal tie (spread == 0): cleanly rejected!
        with patch(
            "liars_agent.training.adaptive_teacher.evaluate_v5_posterior_teacher_values",
            return_value={a.action_id: 0.900 for a in obs_clear.legal_actions},
        ):
            dropped = extract_v5_action_samples([fake_bundle], target_samples=1, margin=0.04, num_rollouts=2)
            self.assertEqual(len(dropped), 0)

        # 3. 5-regime counterfactuals (num_pairs=20 -> 40 samples)
        cf_samples, cf_gids = build_v5_counterfactual_train_samples(20, seed=42, num_rollouts=24)
        self.assertEqual(len(cf_samples), 40)
        self.assertEqual(len(cf_gids), 40)
        regime_counts: dict[str, int] = {}
        for row in cf_samples:
            validate_training_sample(row, method_version="adaptive_v5")
            reg = row["decision_regime"]
            regime_counts[reg] = regime_counts.get(reg, 0) + 1
        self.assertEqual(
            regime_counts,
            {
                "cf_truth_challenge_flip": 16,
                "cf_zero_truth_antipanic": 8,
                "cf_mirror_count_tell": 6,
                "cf_next_seat_exploit": 6,
                "cf_midgame_switch": 4,
            },
        )
        # Verify cf_midgame_switch significant positive delta_p under v5 recency-weighted shrinkage
        ms_rows = [r for r in cf_samples if r["decision_regime"] == "cf_midgame_switch"]
        for i in range(0, len(ms_rows), 2):
            self.assertGreaterEqual(ms_rows[i]["teacher_p_bluff"] - ms_rows[i + 1]["teacher_p_bluff"], 0.25)

        # Verify cf_next_seat_exploit lead turn schema and 0T+4J hide-bluff flip
        ns_rows = [r for r in cf_samples if r["decision_regime"] == "cf_next_seat_exploit"]
        found_0t_flip = False
        for i in range(0, len(ns_rows), 2):
            r_sh, r_mh = ns_rows[i], ns_rows[i + 1]
            self.assertEqual(r_sh["step_id"], 0)
            self.assertIsNone(r_sh["observation"]["last_claim"])
            self.assertIsNone(r_sh["teacher_p_bluff"])
            self.assertIsNone(json.loads(r_sh["completion"])["p_bluff"])
            obs_sh = PlayerObservation.from_dict(r_sh["observation"])
            if not any(c == obs_sh.target_rank or c == "JOKER" for c in obs_sh.own_hand):
                leg = {a.action_id: a for a in obs_sh.legal_actions}
                act_sh = leg[json.loads(r_sh["completion"])["chosen_action_id"]]
                act_mh = leg[json.loads(r_mh["completion"])["chosen_action_id"]]
                self.assertGreaterEqual(len(act_sh.cards), 2)
                self.assertEqual(len(act_mh.cards), 1)
                found_0t_flip = True
        self.assertTrue(found_0t_flip)

    def test_module_d_mrtpo_brier_gdpo_grpo_and_dual_buffer(self) -> None:
        # 1. Token boundary localization: clean BPE + EOS, lead null, merged colon/key, and constant dummy tokenizer
        class _PieceTok:
            eos_token_id = 999

            def __init__(self, pieces: list[str]) -> None:
                self._id_to_piece = {i + 1: p for i, p in enumerate(pieces)}
                self._piece_to_id = {p: i + 1 for i, p in enumerate(pieces)}

            def encode_pieces(self, pieces: list[str], add_eos: bool = True) -> list[int]:
                ids = [self._piece_to_id[p] for p in pieces]
                if add_eos:
                    ids.append(self.eos_token_id)
                return ids

            def decode(self, ids, skip_special_tokens: bool = True) -> str:
                out = []
                for t in ids:
                    if t == self.eos_token_id:
                        if not skip_special_tokens:
                            out.append("<|im_end|>")
                        continue
                    out.append(self._id_to_piece.get(int(t), ""))
                return "".join(out)

        pieces_claim = ['{"', 'p_bluff', '":', ' 0', '.', '75', ', ', '"chosen_action_id"', ': ', '"A0"', '}']
        tok_claim = _PieceTok(pieces_claim)
        ids_claim = tok_claim.encode_pieces(pieces_claim, add_eos=True)
        self.assertEqual(find_action_token_start(ids_claim, tok_claim), 9)
        self.assertEqual(find_p_bluff_value_span(ids_claim, tok_claim), (3, 6))

        # Lead turn with null p_bluff: action_start > 0, val_span is None
        pieces_null = ['{"', 'p_bluff', '":', ' null', ', ', '"chosen_action_id"', ': ', '"A1"', '}']
        tok_null = _PieceTok(pieces_null)
        ids_null = tok_null.encode_pieces(pieces_null, add_eos=True)
        self.assertEqual(find_action_token_start(ids_null, tok_null), 7)
        self.assertIsNone(find_p_bluff_value_span(ids_null, tok_null))

        # Merged colon+value token '": 0.75': rejected by colon-merge guard!
        pieces_merged_colon = ['{"', 'p_bluff', '": 0.75', ', ', '"chosen_action_id"', ': ', '"A0"', '}']
        tok_mc = _PieceTok(pieces_merged_colon)
        ids_mc = tok_mc.encode_pieces(pieces_merged_colon, add_eos=True)
        self.assertIsNone(find_p_bluff_value_span(ids_mc, tok_mc))
        self.assertEqual(find_action_token_start(ids_mc, tok_mc), 6)

        # Merged value+key token '0.75, "chosen_action_id"': rejected by key-merge guard!
        pieces_merged_key = ['{"', 'p_bluff', '": ', '0.75, "chosen_action_id"', ': ', '"A0"', '}']
        tok_mk = _PieceTok(pieces_merged_key)
        ids_mk = tok_mk.encode_pieces(pieces_merged_key, add_eos=True)
        self.assertIsNone(find_p_bluff_value_span(ids_mk, tok_mk))

        # Constant/non-monotonic dummy tokenizer safely falls back
        class _ConstTok:
            def decode(self, ids, skip_special_tokens: bool = True) -> str:
                return '{"p_bluff": 0.75, "chosen_action_id": "A0"}'

        self.assertEqual(find_action_token_start([1, 2, 3, 4], _ConstTok()), 0)
        self.assertIsNone(find_p_bluff_value_span([1, 2, 3, 4], _ConstTok()))

        # 2. LOO GDPO Brier advantages
        st_good = RLStepRecord(1, 1, (1,), (2,), (-0.1,), "PLAY", False, inline_p_bluff=0.90, pending_claim_was_bluff=True)
        st_bad = RLStepRecord(1, 2, (1,), (2,), (-0.1,), "PLAY", False, inline_p_bluff=0.90, pending_claim_was_bluff=False)
        st_fb = RLStepRecord(1, 3, (1,), (2,), (-0.1,), "PLAY", True, inline_p_bluff=0.10, pending_claim_was_bluff=True)
        st_lead = RLStepRecord(1, 4, (1,), (2,), (-0.1,), "PLAY", False, inline_p_bluff=None, pending_claim_was_bluff=None)
        b_advs = compute_belief_brier_advantages([st_good, st_bad, st_fb, st_lead])
        self.assertGreater(b_advs[0], 0.0)
        self.assertLess(b_advs[1], 0.0)
        self.assertEqual(b_advs[2], 0.0)
        self.assertEqual(b_advs[3], 0.0)
        # Single eligible or zero-variance -> all 0.0
        self.assertEqual(compute_belief_brier_advantages([st_good, st_lead]), [0.0, 0.0])
        self.assertEqual(compute_belief_brier_advantages([st_good, st_good]), [0.0, 0.0])

        # 3. build_rl_datum token_advantages alignment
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

        class _FakeBackend:
            sdk = _FakeSDK()

        datum = build_rl_datum(
            [10, 11, 12],
            [20, 21, 22],
            [-0.1, -0.2, -0.3],
            1.5,
            _FakeBackend(),  # type: ignore[arg-type]
            64,
            token_advantages=[0.0, 0.4, 1.5],
        )
        self.assertEqual(datum.loss_fn_inputs["advantages"], [0.0, 0.0, 0.0, 0.4, 1.5])
        with self.assertRaises(ValueError):
            build_rl_datum([10, 11], [20, 21], [-0.1, -0.1], 1.0, _FakeBackend(), 64, token_advantages=[1.0])  # type: ignore[arg-type]

        # 4. P0-3 GRPO episode-centered win advantage: 12-round win in 2W/2L group has NO sign inversion
        win_steps_12 = tuple(
            RLStepRecord(r, 1, (1,), (2,), (-0.1,), "PLAY", False)
            for r in range(1, 13)
        )
        lose_steps_2 = tuple(
            RLStepRecord(r, 1, (1,), (2,), (-0.1,), "PLAY", False)
            for r in range(1, 3)
        )
        ep_w1 = RLEpisodeResult("w1", 0, True, {r: 1 for r in range(1, 13)}, win_steps_12)
        ep_w2 = RLEpisodeResult("w2", 0, True, {r: 1 for r in range(1, 13)}, win_steps_12)
        ep_l1 = RLEpisodeResult("l1", 0, False, {1: 1, 2: 0}, lose_steps_2)
        ep_l2 = RLEpisodeResult("l2", 0, False, {1: 1, 2: 0}, lose_steps_2)
        pairs_12, _ = compute_group_relative_advantages(
            [ep_w1, ep_w2, ep_l1, ep_l2], win_weight=0.85, round_survival_weight=0.15, gamma=0.90
        )
        r1_adv = pairs_12[0][1]
        r12_adv = pairs_12[11][1]
        self.assertGreater(r1_adv, 0.0)
        self.assertGreater(r12_adv, r1_adv)

        # Empty-step episode in group does not crash or divide by zero
        ep_empty = RLEpisodeResult("empty", 0, False, {1: 0}, ())
        pairs_empty, _ = compute_group_relative_advantages([ep_w1, ep_empty], win_weight=0.85, round_survival_weight=0.15)
        self.assertTrue(len(pairs_empty) == 12)
        self.assertTrue(all(math.isfinite(a) for _, a in pairs_empty))

        # 5. End-to-end _run_single_rl_episode + run_tinker_lora_rl (v5 MRTPO + LOO Brier + dual buffer + empty belief_datums guard)
        class _CharTok:
            eos_token_id = 1000

            def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=False,
                                    enable_thinking=False, return_dict=False):
                text = "\n".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
                return self.encode(text) if tokenize else text

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                if text in ("0", "1"):
                    return [ord(text)]
                return [ord(ch) for ch in text[:64]]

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

        class _MockRLBackend:
            sdk = _FakeSDK()
            tokenizer = _CharTok()
            ledger = _MockLedger()
            service = _MockService()

            def __init__(self) -> None:
                self.calls: list[dict] = []

            def preflight(self) -> None:
                return None

            def sample(self, messages, **kwargs):
                user_msg = messages[-1]["content"]
                rng = random.Random(int(kwargs.get("seed", 0)))
                has_claim = "当前待应对声称: 上家" in user_msg
                if has_claim:
                    p = 0.85 if rng.random() < 0.5 else 0.15
                    aid = "A0" if p > 0.5 else "A1"
                    text = f'{{"p_bluff": {p:.2f}, "chosen_action_id": "{aid}"}}'
                else:
                    text = '{"p_bluff": null, "chosen_action_id": "A0"}'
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

            def run_training_batch(self, client, datums, *, learning_rate=None, loss_fn="cross_entropy",
                                   loss_fn_config=None, step_optimizer=True):
                if not datums:
                    raise ValueError("No data provided")
                self.calls.append({
                    "loss_fn": loss_fn,
                    "step_optimizer": step_optimizer,
                    "datums": list(datums),
                })
                return {"loss": 0.1}

        mock_backend = _MockRLBackend()
        opps = [
            lambda s: ParameterizedArchetypeBot(JUNK_DUMPER_CLEARER, seed=s),
            lambda s: ParameterizedArchetypeBot(ARCHETYPE_BY_ID["single_hunter"], seed=s),
            lambda s: ParameterizedArchetypeBot(ARCHETYPE_BY_ID["balanced_mixed"], seed=s),
        ]
        # Verify CHALLENGE AND PLAY steps both keep pending_claim_was_bluff
        found_chal_label = False
        found_play_label = False
        for g_idx in range(10):
            ep = _run_single_rl_episode(
                mock_backend,  # type: ignore[arg-type]
                "mock_sampler",
                opps,
                env_seed=100 + g_idx,
                seat=g_idx % 4,
                actor_seed=200 + g_idx,
                group_seed=300 + g_idx,
                game_id=f"ep_{g_idx}",
                method_version="adaptive_v5",
                temperature=0.8,
                top_p=0.95,
                max_new_tokens=64,
            )
            for st in ep.steps:
                if st.action_type == "CHALLENGE" and isinstance(st.pending_claim_was_bluff, bool):
                    found_chal_label = True
                if st.action_type == "PLAY" and st.inline_p_bluff is not None and isinstance(st.pending_claim_was_bluff, bool):
                    found_play_label = True
        self.assertTrue(found_chal_label)
        self.assertTrue(found_play_label)

        src_meta = {
            "contract": current_contract("adaptive_v5"),
            "base_model": "Qwen/Qwen3.5-9B",
            "state_path": "tinker://sft/state",
            "sampler_path": "tinker://sft/sampler",
            "lora_config": {"r": 16, "train_mlp": True, "train_attn": True, "train_unembed": False},
        }
        with tempfile.TemporaryDirectory() as tmp:
            # Case A: belief_reward_scale=0.50 with empty belief_train_path and on_policy_belief_ratio=0.0
            # must pre-build empty belief_datums and set step_optimizer=True on rl_datums (zero crash!)
            b_empty = _MockRLBackend()
            run_tinker_lora_rl(
                output_dir=Path(tmp) / "rl_no_aux",
                source_metadata=src_meta,
                opponent_pool_sampler=lambda _s: opps,
                belief_train_path=None,
                num_steps=1,
                groups_per_step=2,
                group_size=2,
                belief_aux_batch_size=8,
                belief_aux_weight=0.25,
                on_policy_belief_ratio=0.0,
                belief_reward_scale=0.50,
                rollout_workers=1,
                eval_every_steps=1,
                eval_blocks=1,
                checkpoint_every_steps=1,
                method_version="adaptive_v5",
                backend=b_empty,  # type: ignore[arg-type]
            )
            self.assertTrue(len(b_empty.calls) >= 1)
            self.assertTrue(b_empty.calls[0]["step_optimizer"])
            # Verify MRTPO token-segment masking & Brier injection actually happened on rl_datums
            saw_mrtpo_zero_prefix = False
            saw_brier_value = False
            for d in b_empty.calls[0]["datums"]:
                comp_advs = d.loss_fn_inputs["advantages"][3:]  # pad_len = 4 - 1 = 3
                if comp_advs[0] == 0.0 and any(a != 0.0 for a in comp_advs):
                    saw_mrtpo_zero_prefix = True
                distinct_nz = {round(a, 6) for a in comp_advs if a != 0.0}
                if len(distinct_nz) >= 2:
                    saw_brier_value = True
            self.assertTrue(saw_mrtpo_zero_prefix)
            self.assertTrue(saw_brier_value)

            # Verify validation inline_brier / inline_auc recorded in metrics
            m_row = json.loads((Path(tmp) / "rl_no_aux/rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertIsNotNone(m_row["validation"]["inline_brier"])
            self.assertGreater(m_row["validation"]["inline_belief_count"], 0)
            self.assertGreater(m_row["mrtpo_masked_steps"], 0)

            # Case B: belief_reward_scale == 0.0 ablation STILL masks [0:action_start] to 0.0
            b_abl = _MockRLBackend()
            run_tinker_lora_rl(
                output_dir=Path(tmp) / "rl_scale0",
                source_metadata=src_meta,
                opponent_pool_sampler=lambda _s: opps,
                belief_train_path=None,
                num_steps=1,
                groups_per_step=2,
                group_size=2,
                belief_aux_batch_size=4,
                belief_aux_weight=0.25,
                on_policy_belief_ratio=1.0,
                belief_reward_scale=0.0,
                rollout_workers=1,
                eval_every_steps=0,
                checkpoint_every_steps=1,
                method_version="adaptive_v5",
                backend=b_abl,  # type: ignore[arg-type]
            )
            ppo_call = next(c for c in b_abl.calls if c["loss_fn"] == "ppo")
            for d in ppo_call["datums"]:
                comp_advs = d.loss_fn_inputs["advantages"][3:]
                self.assertEqual(comp_advs[0], 0.0)
                distinct_nz = {round(a, 6) for a in comp_advs if a != 0.0}
                self.assertLessEqual(len(distinct_nz), 1)
            m_abl = json.loads((Path(tmp) / "rl_scale0/rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(m_abl["brier_routed_steps"], 0)
            self.assertGreater(m_abl["on_policy_beliefs_used"], 0)
            self.assertEqual(
                m_abl["on_policy_beliefs_used"],
                m_abl["on_policy_early_used"] + m_abl["on_policy_late_used"],
            )

            # Case C: adaptive_v4 with eval_every_steps=1 (inline_brier/inline_auc are None) logs safely without crash
            class _MockV4Backend(_MockRLBackend):
                def sample(self, messages, **kwargs):
                    text = '{"chosen_action_id": "A0"}'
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

            v4_meta = {**src_meta, "contract": current_contract("adaptive_v4")}
            run_tinker_lora_rl(
                output_dir=Path(tmp) / "rl_v4_none_safe",
                source_metadata=v4_meta,
                opponent_pool_sampler=lambda _s: opps,
                belief_train_path=None,
                num_steps=1,
                groups_per_step=1,
                group_size=2,
                belief_aux_batch_size=0,
                rollout_workers=1,
                eval_every_steps=1,
                eval_blocks=1,
                checkpoint_every_steps=1,
                method_version="adaptive_v4",
                backend=_MockV4Backend(),  # type: ignore[arg-type]
            )
            m_v4 = json.loads(
                (Path(tmp) / "rl_v4_none_safe/rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertIsNone(m_v4["validation"]["inline_brier"])
            self.assertIsNone(m_v4["validation"]["inline_auc"])

    def test_module_e_inline_calibration_and_v5_pipeline_defaults(self) -> None:
        # 1. compute_inline_belief_calibration defensive edge cases & denominator parity
        replay = {
            "seat_agent_names": ["v5_llm", "opp1", "opp2", "opp3"],
            "steps": [
                # Valid via model_inline
                {
                    "actor_seat": 0,
                    "pending_claim_was_bluff": True,
                    "decision_record": {"belief_source": "model_inline", "belief_bluff_prob": 0.90, "was_fallback": False},
                },
                # Valid via raw_output JSON (even when belief_source == 'model')
                {
                    "actor_seat": 0,
                    "pending_claim_was_bluff": False,
                    "decision_record": {
                        "belief_source": "model",
                        "belief_bluff_prob": 0.50,
                        "was_fallback": False,
                        "raw_output": '{"p_bluff": 0.10, "chosen_action_id": "A1"}',
                    },
                },
                # Fallback rejected
                {
                    "actor_seat": 0,
                    "pending_claim_was_bluff": True,
                    "decision_record": {
                        "belief_source": "model_inline",
                        "belief_bluff_prob": 0.80,
                        "was_fallback": True,
                        "raw_output": '{"p_bluff": 0.80, "chosen_action_id": "A0"}',
                    },
                },
                # Bool trap in model_inline + non-dict JSON in raw_output -> must safely yield None (no crash!)
                {
                    "actor_seat": 0,
                    "pending_claim_was_bluff": False,
                    "decision_record": {
                        "belief_source": "model_inline",
                        "belief_bluff_prob": True,
                        "was_fallback": False,
                        "raw_output": "[1, 2, 3]",
                    },
                },
                # Out-of-range & bool in raw_output -> safely None
                {
                    "actor_seat": 0,
                    "pending_claim_was_bluff": True,
                    "decision_record": {
                        "belief_source": "model",
                        "was_fallback": False,
                        "raw_output": '{"p_bluff": true, "chosen_action_id": "A0"}',
                    },
                },
                # Malformed JSON -> safely None
                {
                    "actor_seat": 0,
                    "pending_claim_was_bluff": False,
                    "decision_record": {"belief_source": "model", "was_fallback": False, "raw_output": "{broken"},
                },
                # Lead turn (pending_claim_was_bluff=None) -> excluded from denominator
                {
                    "actor_seat": 0,
                    "pending_claim_was_bluff": None,
                    "decision_record": {"belief_source": "none", "was_fallback": False},
                },
            ],
        }
        base_cal = compute_belief_calibration([replay], "v5_llm", belief_source="model")
        inl_cal = compute_inline_belief_calibration([replay], "v5_llm")
        self.assertEqual(inl_cal["num_candidates"], base_cal["num_candidates"])
        self.assertEqual(inl_cal["num_candidates"], 6)
        self.assertEqual(inl_cal["num_samples"], 2)
        self.assertAlmostEqual(inl_cal["brier_score"], 0.01)
        self.assertAlmostEqual(inl_cal["roc_auc"], 1.0)

        # 2. V5_DEFAULT_MODEL_KEYS & UI legacy label
        self.assertIn("lora_rl", V5_DEFAULT_MODEL_KEYS)
        self.assertNotIn("lora_rs", V5_DEFAULT_MODEL_KEYS)
        self.assertIn("旧版v2/v3规则基线", AGENT_LABELS["honest_conservative"])

        # 3. Mock run_pipeline(stage="all") for adaptive_v5 runs data->sft_trial->sft->rl->evaluate->figures
        config = load_config(Path("configs/sft_qwen35_9b_lora_v5_adaptive.yaml"))
        seen_stages: list[str] = []
        seen_eval_models: list[str] = []

        def _fake_data(_cfg, out_dir):
            seen_stages.append("data")
            (out_dir / "dataset").mkdir(parents=True, exist_ok=True)
            (out_dir / "dataset/data_summary.json").write_text(
                json.dumps({"contract": current_contract("adaptive_v5"), "shortfall": 0}), encoding="utf-8"
            )
            return {"shortfall": 0}

        def _fake_train(_cfg, _out, _b, stage="sft", max_train_steps=None):
            seen_stages.append(stage)
            return {}

        def _fake_rl(_cfg, _out, _b, variant="rl"):
            seen_stages.append(variant)
            return {}

        def _fake_eval(_cfg, out_dir, _b, mkeys):
            seen_stages.append("evaluate")
            seen_eval_models.extend(mkeys)
            (out_dir / "experiment_summary.json").write_text(
                json.dumps({"contract": current_contract("adaptive_v5"), "models_evaluated": list(mkeys)}),
                encoding="utf-8",
            )
            return {}

        def _fake_figs(_out, *, method_version="v2"):
            seen_stages.append("figures")
            return []

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "v5_all"
            with (
                patch("liars_agent.experiment.make_backend", return_value=object()),
                patch("liars_agent.experiment.generate_data", side_effect=_fake_data),
                patch("liars_agent.experiment.train_model", side_effect=_fake_train),
                patch("liars_agent.experiment.train_rl", side_effect=_fake_rl),
                patch("liars_agent.experiment.evaluate", side_effect=_fake_eval),
                patch("liars_agent.experiment.generate_figures", side_effect=_fake_figs),
            ):
                status = run_pipeline(config, out, stage="all")
        self.assertEqual(seen_stages, ["data", "sft_trial", "sft", "rl", "evaluate", "figures"])
        self.assertEqual(tuple(seen_eval_models), V5_DEFAULT_MODEL_KEYS)
        self.assertEqual(status["real_experiments"], "complete")


if __name__ == "__main__":
    unittest.main()
