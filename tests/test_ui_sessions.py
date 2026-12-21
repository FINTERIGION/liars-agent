import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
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

    def test_prewarm_constructs_backend_on_caller_thread_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter_path = Path(tmp) / "rl_meta.json"
            adapter_path.write_text(
                json.dumps({"sampler_path": "tinker://run:train:0/sampler_weights/rl-step-0030"}),
                encoding="utf-8",
            )
            config = {
                "contract": current_contract("adaptive_v6"),
                "method_version": "adaptive_v6",
                "base_model": "Qwen/Qwen3.5-9B",
                "budget_path": str(Path(tmp) / "budget.jsonl"),
                "budget_limit_usd": 10,
                "rl_adapter": str(adapter_path),
                "sampling": {
                    "temperature": 0.45,
                    "top_p": 0.9,
                    "max_new_tokens": 256,
                    "fallback_strategy": "card_counter_safe",
                },
            }
            events: list[tuple[str, int]] = []
            done = threading.Event()
            caller_tid = threading.get_ident()
            fail_once = {"fail": True}

            class FakeBackend:
                def __init__(self, **kwargs):
                    if fail_once["fail"]:
                        fail_once["fail"] = False
                        raise RuntimeError("transient backend init error")
                    events.append(("init", threading.get_ident()))

                @property
                def tokenizer(self):
                    events.append(("tokenizer", threading.get_ident()))
                    return object()

                def preflight(self):
                    events.append(("preflight", threading.get_ident()))

                def sampling_client(self, sp):
                    events.append((f"sampling_client:{sp}", threading.get_ident()))
                    done.set()

            with patch("liars_agent.training.tinker_backend.TinkerBackend", FakeBackend):
                factory = configured_agent_factory(config, prewarm=False)
                # First call fails during backend construction and must release the latch.
                self.assertIsNone(factory.start_prewarm())
                # Second call succeeds, spawns a daemon worker thread, and third call is idempotent.
                worker = factory.start_prewarm()
                self.assertIsInstance(worker, threading.Thread)
                self.assertIsNone(factory.start_prewarm())
                self.assertTrue(done.wait(timeout=5.0), "Background prewarm did not finish in time")
                worker.join(timeout=5.0)
                self.assertFalse(worker.is_alive())

            event_names = [name for name, _ in events]
            self.assertEqual(
                event_names,
                [
                    "init",
                    "tokenizer",
                    "preflight",
                    "sampling_client:tinker://run:train:0/sampler_weights/rl-step-0030",
                ],
            )
            self.assertEqual(events[0][1], caller_tid)
            for _, tid in events[1:]:
                self.assertNotEqual(tid, caller_tid)

    def test_create_ui_prewarm_defers_until_after_blocks_and_avoids_import_deadlock(self):
        try:
            import gradio as gr
        except ImportError:
            self.skipTest("Install the UI extra to exercise Gradio construction")

        with tempfile.TemporaryDirectory() as tmp:
            config = {
                "contract": current_contract("adaptive_v6"),
                "method_version": "adaptive_v6",
                "base_model": "Qwen/Qwen3.5-9B",
                "budget_path": str(Path(tmp) / "budget.jsonl"),
                "budget_limit_usd": 10,
                "sampling": {
                    "temperature": 0.45,
                    "top_p": 0.9,
                    "max_new_tokens": 256,
                    "fallback_strategy": "card_counter_safe",
                },
            }
            order: list[str] = []
            prewarm_done = threading.Event()
            orig_exit = gr.Blocks.__exit__

            def tracked_exit(self_blk, *args, **kwargs):
                res = orig_exit(self_blk, *args, **kwargs)
                order.append("blocks_exit")
                return res

            class FakeBackend:
                def __init__(self, **kwargs):
                    order.append("backend_init")

                @property
                def tokenizer(self):
                    return object()

                def preflight(self):
                    prewarm_done.set()

            with patch.dict(os.environ, {"GRADIO_ANALYTICS_ENABLED": "False"}), patch.object(
                gr.Blocks, "__exit__", tracked_exit
            ), patch("liars_agent.training.tinker_backend.TinkerBackend", FakeBackend):
                demo = create_ui(config, prewarm=True)
                self.assertTrue(prewarm_done.wait(timeout=5.0), "Background prewarm did not finish")
            self.assertIsNotNone(demo)
            self.assertEqual(order, ["blocks_exit", "backend_init"])

            # Fresh-process check reproducing true cold-start gradio + tinker + transformers
            # imports with prewarm=True, strict offline/no-credential isolation, and
            # non-vacuous assertions verifying eager module loading + worker completion.
            cold_probe = "\n".join(
                [
                    "import importlib, sys, threading",
                    "from unittest.mock import patch",
                    "from liars_agent.contracts import current_contract",
                    "import liars_agent.training.tinker_backend as tb",
                    "from liars_agent.ui.app import create_ui",
                    "assert 'tinker' not in sys.modules",
                    "assert 'gradio' not in sys.modules",
                    "assert 'pydantic.v1' not in sys.modules",
                    "assert 'transformers.models.auto.tokenization_auto' not in sys.modules",
                    "spawned = []",
                    "orig_start = threading.Thread.start",
                    "def tracked_start(self):",
                    "    spawned.append(self)",
                    "    return orig_start(self)",
                    "worker_hits = []",
                    "def fake_tokenizer(self):",
                    "    assert 'transformers.models.auto.tokenization_auto' in sys.modules",
                    "    worker_hits.append('tokenizer')",
                    "    return object()",
                    "def fake_preflight(self):",
                    "    worker_hits.append('preflight')",
                    "    raise RuntimeError('offline-probe-stop')",
                    "cfg = {",
                    "    'contract': current_contract('adaptive_v6'),",
                    "    'method_version': 'adaptive_v6',",
                    "    'base_model': 'Qwen/Qwen3.5-9B',",
                    f"    'budget_path': {repr(str(Path(tmp) / 'b.jsonl'))},",
                    "    'budget_limit_usd': 10,",
                    "    'sampling': {'temperature': 0.45, 'top_p': 0.9, 'max_new_tokens': 256, 'fallback_strategy': 'card_counter_safe'},",
                    "}",
                    "with patch.object(threading.Thread, 'start', tracked_start), \\",
                    "     patch.object(tb.TinkerBackend, 'tokenizer', property(fake_tokenizer)), \\",
                    "     patch.object(tb.TinkerBackend, 'preflight', fake_preflight):",
                    "    demo = create_ui(cfg, prewarm=True)",
                    "    assert 'gradio' in sys.modules",
                    "    assert 'pydantic.v1' in sys.modules",
                    "    assert 'tinker' in sys.modules",
                    "    assert 'tinker.lib.retry_handler' in sys.modules",
                    "    assert 'transformers.models.auto.tokenization_auto' in sys.modules",
                    "    assert len(spawned) == 1, f'expected 1 prewarm thread, got {len(spawned)}'",
                    "    importlib.import_module('gradio.http_server')",
                    "    importlib.import_module('uvicorn')",
                    "    demo.queue(default_concurrency_limit=8)",
                    "    spawned[0].join(timeout=15.0)",
                    "    assert not spawned[0].is_alive(), 'prewarm thread hung'",
                    "assert worker_hits == ['tokenizer', 'preflight'], f'unexpected worker_hits={worker_hits}'",
                ]
            )
            env = dict(os.environ)
            env["HOME"] = tmp
            env["TINKER_API_KEY"] = ""
            env["TINKER_CREDENTIAL_CMD"] = ""
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["HF_HUB_DISABLE_TELEMETRY"] = "1"
            env["GRADIO_ANALYTICS_ENABLED"] = "False"
            proc = subprocess.run(
                [sys.executable, "-c", cold_probe],
                capture_output=True,
                text=True,
                env=env,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}")
            self.assertNotIn("_DeadlockError", proc.stderr)

    def test_interactive_card_selection_cap_duplicate_ranks_and_challenge(self):
        session = InteractiveSessionManager()
        session.start_game(
            seat0_spec="human",
            seat1_spec="card_counter",
            seat2_spec="card_counter",
            seat3_spec="card_counter",
            game_seed=2026,
            auto_advance=True,
        )
        # Ensure we are on human turn with at least 4 cards in hand.
        self.assertTrue(session.is_human_turn())
        obs = session.engine.get_observation(0)
        self.assertGreaterEqual(len(obs.own_hand), 4)

        # Toggle 3 cards, verify 4th is capped at 3, then untoggle index 1.
        self.assertEqual(session.toggle_card_selection(0), [0])
        self.assertEqual(session.toggle_card_selection(2), [0, 2])
        self.assertEqual(session.toggle_card_selection(1), [0, 1, 2])
        self.assertEqual(session.toggle_card_selection(3), [0, 1, 2])
        self.assertEqual(session.toggle_card_selection(1), [0, 2])

        resolved = session.resolve_selected_play_action()
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.action_type, "PLAY")
        self.assertEqual(
            sorted(resolved.cards),
            sorted([obs.own_hand[0], obs.own_hand[2]]),
        )

        # Out-of-range indices are ignored safely.
        self.assertEqual(session.toggle_card_selection(99), [0, 2])
        self.assertEqual(session.toggle_card_selection(-1), [0, 2])

        # Submitting the resolved play action clears selection automatically.
        session.submit_human_action(resolved.action_id, auto_advance=False)
        self.assertEqual(session.selected_card_indices, [])
        self.assertIsNone(session.resolve_selected_play_action())

        # Start a game where human sits at Seat 1 so Seat 0 opens with a PLAY -> Seat 1 has legal CHALLENGE.
        session2 = InteractiveSessionManager()
        session2.start_game(
            seat0_spec="card_counter",
            seat1_spec="human",
            seat2_spec="card_counter",
            seat3_spec="card_counter",
            game_seed=42,
            auto_advance=True,
        )
        self.assertFalse(session2.engine.is_game_over())
        self.assertTrue(session2.is_human_turn())
        self.assertIsNotNone(session2.engine.get_observation(1).last_claim)
        chal = session2.get_challenge_action()
        self.assertIsNotNone(chal)
        self.assertEqual(chal.action_type, "CHALLENGE")

        # Clear selection explicitly works.
        session2.toggle_card_selection(0)
        self.assertEqual(session2.selected_card_indices, [0])
        self.assertEqual(session2.clear_card_selection(), [])

    def test_bilingual_renderers_isolation_and_replay_board(self):
        from liars_agent.ui.presentation import (
            build_ui_launch_kwargs,
            render_hero_html,
            render_lineup_strip_html,
            render_persona_reveal_html,
            render_replay_board_html,
            render_rules_guide_html,
            render_selection_hint_html,
        )

        # Verify Gradio 6 launch kwargs (theme + dark CSS)
        launch_kw = build_ui_launch_kwargs()
        self.assertIn("theme", launch_kw)
        self.assertIn("css", launch_kw)
        self.assertIn(".lb-card-selected", launch_kw["css"])
        self.assertIn("color-scheme: dark", launch_kw["css"])

        # Hero, guide, and lineup strip render cleanly in ZH and EN
        self.assertIn("骗子酒馆 AI", render_hero_html("zh", is_hf_demo=True, adapter_repo_id="org/repo"))
        self.assertIn("Liar's Bar AI", render_hero_html("en", is_hf_demo=True, adapter_repo_id="org/repo"))
        self.assertIn("规则速览", render_rules_guide_html("zh", is_hf_demo=True))
        self.assertIn("Rules (60s)", render_rules_guide_html("en", is_hf_demo=True))
        self.assertIn("当前阵容", render_lineup_strip_html(["human", "card_counter", "card_counter", "card_counter"], "zh"))
        self.assertIn("Lineup", render_lineup_strip_html(["human", "card_counter", "card_counter", "card_counter"], "en"))

        # Strict mid-game isolation across all renderers + hand widget payload + logs
        from liars_agent.ui.presentation import build_hand_widget_payload, render_logs_html
        session = InteractiveSessionManager()
        view = session.start_game(game_seed=2026)
        for lang in ("zh", "en"):
            tbl = render_table_html(view, lang)
            hint = render_selection_hint_html(view, [0], lang)
            logs = render_logs_html(view, lang)
            hand_json = build_hand_widget_payload(view, lang)
            locked_board = render_replay_board_html(session.inspect_replay_step(0), lang)
            for payload_str in (tbl, hint, logs, hand_json, locked_board):
                self.assertNotIn("fatal_chamber", payload_str)
            self.assertIn("Seat 0", tbl)
            parsed_hand = json.loads(hand_json)
            self.assertTrue(parsed_hand["can_play"])
            self.assertEqual(parsed_hand["own_hand"], view["observation"]["own_hand"])
            self.assertGreater(len(parsed_hand["legal_play_actions"]), 0)

        # Complete game and check visual replay board + minimal fixture safety + 1-indexed fatal slot
        self.finish_human_game(session)
        step0 = session.inspect_replay_step(0)
        zh_board = render_replay_board_html(step0, "zh")
        en_board = render_replay_board_html(step0, "en")
        self.assertIn("实弹：第", zh_board)
        self.assertIn("Bullet: #", en_board)
        self.assertIn("True Hands & Lethal Chambers", render_replay_markdown(step0, "en"))
        self.assertEqual(render_persona_reveal_html(session.latest_replay, "en"), "")

        # Minimal fixture with missing optional observation keys + 1-indexed fatal_slot=6
        minimal_step = {
            "step_index": 0,
            "total_steps": 1,
            "round_id": 1,
            "step_id": 0,
            "actor_seat": 1,
            "actor_agent": "qwen35_9b_lora_rl_blind_box",
            "decision_time_visible": {"target_rank": "A"},
            "agent_decision_and_belief": {
                "chosen_action": {"action_type": "PLAY", "cards": ["A"]},
                "belief_bluff_prob": 0.42,
                "belief_source": "inline_llm",
                "estimated_opponent_style": "persona:tempo_clearer",
                "latency_ms": 120.0,
                "was_fallback": False,
            },
            "post_hoc_ground_truth": {
                "all_players_true_hands": {"0": ["Q"], "1": ["A"], "2": ["K"], "3": ["JOKER"]},
                "all_players_fatal_chambers": {"0": 1, "1": 6, "2": 3, "3": 4},
                "pending_claim_actual_cards": None,
                "pending_claim_was_bluff": None,
                "round_resolution": None,
            },
        }
        min_zh = render_replay_board_html(minimal_step, "zh")
        min_en = render_replay_board_html(minimal_step, "en")
        self.assertIn("第 6 枪", min_zh)
        self.assertIn("42.0%", min_zh)
        self.assertIn("Bullet: #6", min_en)
        self.assertIn("Tempo Clearer", min_en)

    def test_unique_api_names_and_paused_language_switch_preserves_resume(self):
        try:
            import gradio  # noqa: F401
        except ImportError:
            self.skipTest("Install the UI extra to exercise Gradio construction")

        demo = create_ui(log_path=None, max_ai_steps_per_click=2, is_hf_demo=True)
        # Canonical public api_names must be strictly unique (no collision with auxiliary buttons).
        canonical = {"start_game", "submit_action", "inspect_replay", "resume_ai"}
        all_api_names = [
            dep["api_name"]
            for dep in demo.config["dependencies"]
            if dep.get("api_name")
        ]
        self.assertEqual(len(all_api_names), len(set(all_api_names)))
        public_api_names = [
            dep["api_name"]
            for dep in demo.config["dependencies"]
            if dep.get("api_visibility") == "public"
        ]
        self.assertEqual(set(public_api_names), canonical)
        self.assertEqual(len(public_api_names), len(canonical))

        # Find start_game, resume_ai, and lang_radio change handlers.
        fn_by_api = {
            dep["api_name"]: demo.fns[idx].fn
            for idx, dep in enumerate(demo.config["dependencies"])
            if dep.get("api_name")
        }
        lang_change_fn = next(
            demo.fns[idx].fn
            for idx, dep in enumerate(demo.config["dependencies"])
            if demo.fns[idx].fn.__name__ == "on_lang_change"
        )

        # Pause a 4-AI game at 2 steps, switch language to English, verify resume stays enabled.
        start_frames = list(
            fn_by_api["start_game"](
                "card_counter", "card_counter", "card_counter", "card_counter",
                False, 0.45, False, True, 2026, "zh",
            )
        )
        session = start_frames[-1][0]
        self.assertTrue(session.paused_by_step_limit)
        self.assertTrue(start_frames[-1][5].constructor_args["interactive"])
        self.assertTrue(start_frames[-1][5].constructor_args["visible"])

        lang_out = lang_change_fn(
            "en", session, "card_counter", "card_counter", "card_counter", "card_counter", 0.45, False, 0
        )
        self.assertEqual(session.ui_lang, "en")
        # Table HTML switched to English paused banner (index 20)
        table_en = lang_out[20]
        self.assertIn("Continue AI Turns", table_en)
        # Resume button in lang_out (index 22) stays interactive & visible
        resume_en = lang_out[22]
        self.assertTrue(resume_en.constructor_args["interactive"])
        self.assertTrue(resume_en.constructor_args["visible"])
        self.assertIn("Continue AI Turns", resume_en.constructor_args["value"])

        # Verify zero-lag client-side hand_action dependency collects EventData properly!
        hand_dep_idx = next(
            idx
            for idx, dep in enumerate(demo.config["dependencies"])
            if demo.fns[idx].fn.__name__ == "on_hand_widget_action"
        )
        self.assertTrue(demo.config["dependencies"][hand_dep_idx]["collects_event_data"])
        hand_action_fn = demo.fns[hand_dep_idx].fn

        # Resuming after language switch keeps English & advances 2 more steps.
        resume_frames = list(fn_by_api["resume_ai"](session, False, "en"))
        self.assertEqual(len(session.engine.step_truth_logs), 4)
        self.assertIn("Continue AI Turns", resume_frames[-1][1])

        # Finish the 4-AI game, verify post-game replay board unlocks, then start Game 2 and verify reset clears it.
        while not session.engine.is_game_over():
            resume_frames = list(fn_by_api["resume_ai"](session, False, "en"))
        final_frame = resume_frames[-1]
        self.assertTrue(session.engine.is_game_over())
        self.assertIn("Bullet: #", final_frame[17])
        self.assertTrue(final_frame[18].constructor_args["open"])

        game2_frames = list(
            fn_by_api["start_game"](
                "human", "card_counter", "card_counter", "card_counter",
                False, 0.45, False, True, 2027, "en",
            )
        )
        first_game2 = game2_frames[0]
        self.assertEqual(first_game2[16], "")
        self.assertNotIn("Bullet: #", first_game2[17])
        self.assertFalse(first_game2[18].constructor_args["open"])
        self.assertIsNone(first_game2[2])

        # Exercise client-side hand_widget submit via EventData on human's turn
        latest_frame = game2_frames[-1]
        hs = latest_frame[0]
        while hs.needs_ai_turn():
            latest_frame = list(fn_by_api["resume_ai"](hs, False, "en"))[-1]
            hs = latest_frame[0]
        self.assertTrue(hs.is_human_turn())
        hand_payload = json.loads(latest_frame[13])
        self.assertTrue(hand_payload["can_act"])
        self.assertEqual(hand_payload["human_seat"], 0)
        self.assertGreater(len(hand_payload["legal_play_actions"]), 0)
        chosen_id = hand_payload["legal_play_actions"][0]["action_id"]
        import gradio as gr
        evt = gr.EventData(None, {"action_id": chosen_id})
        steps_before = len(hs.engine.step_truth_logs)
        act_frames = list(hand_action_fn(hs, False, "en", evt))
        self.assertGreater(len(hs.engine.step_truth_logs), steps_before)
        next_payload = json.loads(act_frames[-1][13])
        self.assertIsInstance(next_payload, dict)
        self.assertEqual(next_payload["lang"], "en")

        # Invalid/empty EventData must raise gr.Error cleanly without advancing state
        with self.assertRaises(gr.Error):
            list(hand_action_fn(hs, False, "en", gr.EventData(None, {})))


if __name__ == "__main__":
    unittest.main()
