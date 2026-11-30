import json
from pathlib import Path
import tempfile
import unittest

from liars_agent.agents.llm_agent import LLMAgent
from liars_agent.agents.prompt_builder import (
    action_prompt_for_method,
    belief_prompt_for_method,
    format_action_completion,
    quantize_bluff_prob,
    validate_action_decision,
)
from liars_agent.contracts import current_contract, detect_method_version, require_contract
from liars_agent.engine.observation import PlayerObservation
from liars_agent.engine.types import CandidateAction, ClaimEvent, PlayerPublicInfo, PublicEvent, RoundResolution, sort_cards
from liars_agent.experiment import load_config, run_pipeline
from liars_agent.training.action_supervision import action_target_completions
from liars_agent.training.action_validation import candidate_completion
from liars_agent.training.adaptive_opponents import (
    JUNK_DUMPER_CLEARER,
    ParameterizedArchetypeBot,
    V5_TRAIN_ARCHETYPES,
)
from liars_agent.training.adaptive_teacher import (
    CalibratedPosteriorBelief,
    PosteriorAdaptiveBotV5,
    build_v5_counterfactual_train_samples,
    evaluate_v5_posterior_teacher_values,
    extract_v5_action_samples,
    extract_v5_belief_samples,
    generate_adaptive_v5_replays,
    make_v5_action_sample,
)
from liars_agent.training.tinker_rl import (
    RLEpisodeResult,
    RLStepRecord,
    compute_step_returns,
)
from liars_agent.training.tinker_train import validate_training_sample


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


if __name__ == "__main__":
    unittest.main()
