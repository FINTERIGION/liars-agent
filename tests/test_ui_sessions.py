import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import asdict
from unittest.mock import patch

from liars_agent.agents.base import BaseAgent
from liars_agent.agents.rule_bots import CardCounterBot
from liars_agent.contracts import current_contract
from liars_agent.ui.app import (
    InteractiveSessionManager,
    build_agent_by_spec,
    configured_agent_factory,
    create_ui,
    load_human_game_logs,
    parse_auth_credentials,
    render_replay_markdown,
    render_table_html,
    summarize_human_game_logs,
)


class FailOnceAgent(BaseAgent):
    def __init__(self, seed):
        super().__init__("fail_once")
        self.failed = False
        self.policy = CardCounterBot(seed=seed)

    def select_action(self, obs):
        if not self.failed:
            self.failed = True
            raise ConnectionError("Temporary model service error")
        return self.policy.select_action(obs)


class SessionTests(unittest.TestCase):
    def test_pipeline_sampling_config_maps_to_model_arguments(self):
        config = {"contract": current_contract(), "base_model": "Qwen/Qwen3.5-9B", "budget_path": "/tmp/ui-test-budget.json",
                  "budget_limit_usd": 10, "sampling": {"temperature": 0.1, "top_p": 0.8,
                  "max_new_tokens": 128, "fallback_strategy": "card_counter_safe"}}
        with patch("liars_agent.training.tinker_backend.TinkerBackend"), patch("liars_agent.agents.llm_agent.LLMAgent") as agent:
            configured_agent_factory(config)("qwen35_9b_zero_shot", 42)
        kwargs = agent.call_args.kwargs
        self.assertEqual(kwargs["temperature"], 0.1)
        self.assertEqual(kwargs["max_new_tokens"], 128)
        self.assertNotIn("fallback_strategy", kwargs)
        with self.assertRaisesRegex(ValueError, "incompatible method contract"):
            configured_agent_factory({"base_model": "old-model"})

    def finish_human_game(self, session):
        for _ in range(2000):
            if session.engine.is_game_over():
                return
            choices = session.human_action_choices()
            self.assertTrue(choices)
            session.submit_human_action(choices[0][1])
        self.fail("Game did not terminate")

    def test_human_game_hides_truth_until_completion(self):
        session = InteractiveSessionManager()
        session.start_game(game_seed=2026)
        self.assertTrue(session.human_action_choices())
        view = session.inspect_replay_step(0)
        self.assertNotIn("post_hoc_ground_truth", view)
        self.assertNotIn("fatal_chamber", json.dumps(view))
        self.assertEqual(view["current_view"]["observation"]["observer_seat"], 0)
        self.finish_human_game(session)
        last = session.inspect_replay_step(10**6)
        self.assertEqual(last["step_index"], len(session.engine.step_truth_logs) - 1)
        self.assertIn("post_hoc_ground_truth", last)
        self.assertTrue(all(isinstance(seat, str) for seat in last["post_hoc_ground_truth"]["all_players_true_hands"]))
        self.assertTrue(session.get_session_profiles()["replay_deterministic_verified"])
        for step in session.engine.step_truth_logs:
            if step.actor_seat == 0:
                self.assertEqual(step.decision_record["estimated_opponent_style"], "unknown")
                self.assertIsNone(step.decision_record["belief_bluff_prob"])
                self.assertEqual(step.decision_record["rationale_source"], "action_description")
                self.assertTrue(step.decision_record["rationale"])
        self.assertEqual(session.human_action_choices(), [])

    def test_new_game_clears_replay_and_sessions_are_independent(self):
        a, b = InteractiveSessionManager(), InteractiveSessionManager()
        a.start_game(seat0_spec="card_counter", game_seed=20)
        self.assertTrue(a.get_session_profiles())
        a.start_game(game_seed=21)
        self.assertIsNone(a.latest_replay)
        self.assertEqual(a.get_session_profiles(), {})
        b.start_game(game_seed=21)
        before = b.get_current_view()
        a.submit_human_action(a.human_action_choices()[0][1])
        self.assertEqual(b.get_current_view(), before)

    def test_invalid_human_action_does_not_advance_state(self):
        session = InteractiveSessionManager()
        session.start_game(game_seed=5)
        before = session.get_current_view()
        with self.assertRaises(ValueError):
            session.submit_human_action("not_a_legal_action")
        self.assertEqual(session.get_current_view(), before)

    def test_default_seed_is_private_random_and_fixed_seed_is_debug_only(self):
        a, b = InteractiveSessionManager(), InteractiveSessionManager()
        a.start_game()
        b.start_game()
        self.assertNotEqual(a.engine.game_seed, b.engine.game_seed)
        self.assertFalse(a.get_current_view()["debug_seed_enabled"])
        view = json.dumps(a.get_current_view())
        self.assertNotIn(str(a.engine.game_seed), view)
        self.assertNotIn("game_id", a.get_current_view()["observation"])
        a.start_game(game_seed=81)
        self.assertEqual(a.engine.game_seed, 81)
        self.assertTrue(a.get_current_view()["debug_seed_enabled"])

    def test_failed_ai_preserves_human_step_and_can_resume(self):
        def factory(spec, seed):
            return FailOnceAgent(seed) if spec == "flaky" else build_agent_by_spec(spec, seed)
        session = InteractiveSessionManager(factory)
        session.start_game(seat1_spec="flaky", game_seed=2)
        result = session.submit_human_action(session.human_action_choices()[0][1])
        self.assertEqual(result["status"], "paused_ai")
        self.assertIn("ConnectionError", result["ai_error"])
        self.assertEqual(len(session.engine.step_truth_logs), 1)
        preserved_step = asdict(session.engine.step_truth_logs[0])
        self.assertFalse(session.human_action_choices())
        self.assertNotIn("post_hoc_ground_truth", session.inspect_replay_step(0))
        session.resume_ai_turns()
        self.assertIsNone(session.ai_error)
        self.assertEqual(asdict(session.engine.step_truth_logs[0]), preserved_step)
        self.assertGreater(len(session.engine.step_truth_logs), 1)
        self.finish_human_game(session)
        self.assertTrue(session.get_session_profiles()["replay_deterministic_verified"])

    def test_ui_has_human_action_and_replay_events(self):
        try:
            import gradio  # noqa: F401
        except ImportError:
            self.skipTest("Install the UI extra to exercise Gradio construction")
        demo = create_ui()
        endpoints = {dependency["api_name"] for dependency in demo.config["dependencies"]}
        self.assertTrue({"start_game", "submit_action", "inspect_replay", "resume_ai"} <= endpoints)
        states = [component for component in demo.config["components"] if component["type"] == "state"]
        self.assertEqual(len(states), 1)
        self.assertIsNone(states[0]["props"].get("value"))

    def test_human_can_sit_in_any_seat_and_rejects_multiple_humans(self):
        session = InteractiveSessionManager()
        with self.assertRaisesRegex(ValueError, "At most one seat"):
            session.start_game(seat0_spec="human", seat2_spec="human", game_seed=7)
        view = session.start_game(
            seat0_spec="card_counter",
            seat1_spec="honest_conservative",
            seat2_spec="human",
            seat3_spec="aggressive_bluffer",
            game_seed=19,
        )
        self.assertEqual(session.human_seat, 2)
        self.assertEqual(view["observation"]["observer_seat"], 2)
        html_out = render_table_html(view)
        self.assertIn("Seat 2", html_out)
        self.assertNotIn("fatal_chamber", html_out)
        self.finish_human_game(session)
        replay_md = render_replay_markdown(session.inspect_replay_step(0))
        self.assertIn("全场真实底牌", replay_md)

    def test_completed_human_game_persists_once_to_jsonl_and_summarizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "human_games.jsonl"
            session = InteractiveSessionManager(log_path=log_file)
            session.start_game(seat0_spec="card_counter", seat1_spec="human", game_seed=31)
            self.finish_human_game(session)
            records = load_human_game_logs(log_file)
            self.assertEqual(len(records), 1)
            rec = records[0]
            self.assertEqual(rec["human_seat"], 1)
            self.assertEqual(rec["game_id"], session.engine.game_id)
            self.assertTrue(rec["replay_deterministic_verified"])
            self.assertIn("replay", rec)
            summary = summarize_human_game_logs(log_file)
            self.assertIn("真人胜率", summary)
            self.assertIn("Seat 1", summary)

    def test_parse_auth_credentials_and_rl_adapter_mapping(self):
        self.assertIsNone(parse_auth_credentials(None))
        self.assertIsNone(parse_auth_credentials("   "))
        self.assertEqual(parse_auth_credentials("alice:sec:ret"), [("alice", "sec:ret")])
        self.assertEqual(parse_auth_credentials("u1:p1, u2:p2"), [("u1", "p1"), ("u2", "p2")])
        with self.assertRaises(ValueError):
            parse_auth_credentials("no_colon")
        with self.assertRaises(ValueError):
            parse_auth_credentials("user:")
        config = {
            "contract": current_contract("adaptive_v4"),
            "base_model": "Qwen/Qwen3.5-9B",
            "budget_path": "/tmp/ui-test-budget.json",
            "budget_limit_usd": 10,
            "sft_adapter": "/tmp/sft.json",
            "rl_adapter": "/tmp/rl.json",
            "rl_v2_adapter": "/tmp/rl_v2.json",
            "sampling": {"temperature": 0.2, "top_p": 0.9, "max_new_tokens": 256, "fallback_strategy": "card_counter_safe"},
        }
        with patch("liars_agent.training.tinker_backend.TinkerBackend"), patch("liars_agent.agents.llm_agent.LLMAgent") as agent:
            factory = configured_agent_factory(config)
            factory("qwen35_9b_lora_rl", 1)
            self.assertEqual(agent.call_args.kwargs["mode"], "lora_rl")
            self.assertEqual(agent.call_args.kwargs["adapter_path"], "/tmp/rl.json")
            factory("qwen35_9b_lora_rl_v2", 2)
            self.assertEqual(agent.call_args.kwargs["mode"], "lora_rl_v2")
            self.assertEqual(agent.call_args.kwargs["adapter_path"], "/tmp/rl_v2.json")

    def test_step_one_ai_turn_streaming_matches_sync_play(self):
        s_sync = InteractiveSessionManager()
        s_stream = InteractiveSessionManager()
        s_sync.start_game(seat0_spec="card_counter", seat1_spec="human", game_seed=42)
        s_stream.start_game(seat0_spec="card_counter", seat1_spec="human", game_seed=42, auto_advance=False)
        steps = 0
        while s_stream.needs_ai_turn():
            s_stream.step_one_ai_turn()
            steps += 1
        self.assertGreaterEqual(steps, 0)
        self.assertEqual(s_stream.get_current_view()["observation"], s_sync.get_current_view()["observation"])


if __name__ == "__main__":
    unittest.main()
