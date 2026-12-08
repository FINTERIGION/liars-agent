"""Unit and concurrency tests for multiplayer room state machine (zero paid API calls)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from liars_agent.agents.base import BaseAgent
from liars_agent.agents.rule_bots import CardCounterBot
from liars_agent.contracts import current_contract
from liars_agent.engine.replay import verify_replay_determinism
from liars_agent.training.adaptive_teacher import extract_v6_belief_samples
from liars_agent.training.tinker_backend import BudgetExceededError, BudgetLedger, TinkerBackend
from liars_agent.training.v6_personas import V6_PERSONA_IDS, SituationPersonaScheduler
from liars_agent.ui import app as legacy_app
from liars_agent.ui import common
from liars_agent.ui.common import (
    build_agent_by_spec,
    configured_agent_factory,
    validate_multiplayer_log_path,
)
from liars_agent.ui.rooms import (
    CHAT_RATE_LIMIT_MAX_EVENTS,
    CHAT_RATE_LIMIT_WINDOW_SEC,
    MAX_CHAT_HISTORY,
    MAX_CHAT_MESSAGE_LEN,
    MAX_SSE_QUEUE_SIZE,
    RoomAuthError,
    RoomConflictError,
    RoomForbiddenError,
    RoomManager,
    RoomNotFoundError,
    RoomRateLimitError,
    RoomValidationError,
    _enqueue_latest,
)


class _FailOnceAgent(BaseAgent):
    def __init__(self, seed: int) -> None:
        super().__init__("fail_once_ai")
        self.failed = False
        self.policy = CardCounterBot(seed=seed)

    def select_action(self, obs):
        if not self.failed:
            self.failed = True
            raise ConnectionError("Synthetic transient error with /secret/path/leak")
        return self.policy.select_action(obs)


class _MockBlindBoxAgent(BaseAgent):
    """Offline stand-in for v6 blind_box LLM agent (zero network/API calls)."""

    def __init__(self, spec: str, seed: int) -> None:
        super().__init__(spec, "lora_rl")
        self.persona_scheduler = SituationPersonaScheduler(mode="blind_box", seed=seed)
        self.include_belief_in_select = True
        self.temperature = 0.45
        self._policy = CardCounterBot(seed=seed)

    def select_action(self, obs):
        pid = self.persona_scheduler.resolve_persona(obs)
        act, rec = self._policy.select_action(obs)
        # Attach persona tag matching LLMAgent contract so replay persona chain is exercised.
        from dataclasses import replace

        return act, replace(rec, estimated_opponent_style=f"persona:{pid}")


class _CountingAgent(BaseAgent):
    def __init__(self, seed: int, counter: list[int], delay_sec: float = 0.0) -> None:
        super().__init__("counting_ai")
        self._policy = CardCounterBot(seed=seed)
        self._counter = counter
        self._delay_sec = delay_sec

    def select_action(self, obs):
        if self._delay_sec > 0:
            time.sleep(self._delay_sec)
        self._counter.append(1)
        return self._policy.select_action(obs)


def _play_room_to_completion(
    mgr: RoomManager,
    room_code: str,
    tokens_by_pid: dict[str, str],
    *,
    max_turns: int = 2000,
    on_step=None,
) -> dict:
    room = mgr.get_room(room_code)
    for _ in range(max_turns):
        assert mgr.wait_for_ai_idle(room_code, timeout=10.0), "AI worker did not settle in time"
        active_tokens = list(tokens_by_pid.values())
        assert active_tokens, "No human tokens remaining"
        sample_view = room.get_player_view(active_tokens[0])
        if on_step is not None:
            on_step(room, tokens_by_pid)
        if sample_view["status"] == "finished":
            return sample_view
        assert sample_view["status"] == "playing", f"Unexpected room status: {sample_view['status']}"
        turn_seat = sample_view["game"]["current_turn_seat"]
        acted = False
        for pid, tok in list(tokens_by_pid.items()):
            v = room.get_player_view(tok)
            if v["me"]["seat"] == turn_seat:
                legal = v["game"]["legal_actions"]
                assert legal, f"Seat {turn_seat} has no legal actions on its own turn"
                room.submit_action(tok, legal[0]["action_id"], expected_version=v["version"])
                acted = True
                break
        assert acted, f"Turn seat {turn_seat} is neither idle AI nor tracked human"
    raise AssertionError("Multiplayer game did not terminate within max_turns")


class MultiplayerRoomsTests(unittest.TestCase):
    def test_ssot_consistency_between_legacy_app_and_common(self):
        self.assertEqual(legacy_app.RULE_CHOICES, common.RULE_CHOICES)
        self.assertEqual(legacy_app.MODEL_MODES, common.MODEL_MODES)
        self.assertEqual(legacy_app.V6_PERSONA_SPEC_MAP, common.V6_PERSONA_SPEC_MAP)
        self.assertEqual(legacy_app.AGENT_LABELS, common.AGENT_LABELS)
        self.assertIs(legacy_app.configured_agent_factory, common.configured_agent_factory)
        self.assertIs(legacy_app.parse_auth_credentials, common.parse_auth_credentials)
        self.assertIs(legacy_app.append_game_log, common.append_game_log)

    def test_24_multi_human_and_ai_games_persist_and_verify_deterministically(self):
        """24 games across 1/2/3/4 humans + randomized seats + mock v6 blind_box personas."""
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "mp_games.jsonl"

            def mock_factory(spec: str, seed: int) -> BaseAgent:
                if spec == "qwen35_9b_lora_rl_blind_box":
                    return _MockBlindBoxAgent(spec, seed)
                return build_agent_by_spec(spec, seed)

            fake_cfg = {
                "method_version": "adaptive_v6",
                "contract": current_contract("adaptive_v6"),
                "rl_adapter": "/tmp/fake_rl.json",
            }
            mgr = RoomManager(
                agent_factory=mock_factory,
                model_config=fake_cfg,
                log_path=log_file,
                max_rooms=32,
                ai_pace_ms=0,
            )
            try:
                game_count = 0
                for num_humans in (1, 2, 3, 4):
                    for rep in range(6):
                        created = mgr.create_room(f"Host_{num_humans}_{rep}", auth_user="tester")
                        code = created["room_code"]
                        tokens = {created["player_id"]: created["player_token"]}
                        for h_idx in range(1, num_humans):
                            joined = mgr.join_room(code, nickname=f"P{h_idx}_{rep}", auth_user="tester")
                            tokens[joined["player_id"]] = joined["player_token"]
                        room = mgr.get_room(code)
                        if rep % 2 == 1:
                            room.update_config(created["player_token"], randomize_seats=True, temperature=0.55)
                        room.start_game(created["player_token"], game_seed=1000 + num_humans * 100 + rep)
                        final_view = _play_room_to_completion(mgr, code, tokens)
                        self.assertTrue(final_view["game"]["saved_to_disk"])
                        self.assertIsNone(final_view["game"]["save_error"])
                        # Clean up room so max_rooms stays well below cap.
                        for tok in list(tokens.values()):
                            if not room.closed:
                                mgr.leave_room(code, tok)
                        game_count += 1
                self.assertEqual(game_count, 24)
            finally:
                mgr.shutdown()

            lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), 24)
            replays = []
            for rec in lines:
                self.assertEqual(rec["schema_version"], "multiplayer_ui_game_v1")
                self.assertTrue(rec["replay_deterministic_verified"])
                self.assertTrue(verify_replay_determinism(rec["replay"], raise_on_error=True))
                self.assertEqual(len(rec["step_controllers"]), rec["total_steps"])
                self.assertEqual(set(rec["profiles_by_seat"].keys()), {"0", "1", "2", "3"})
                self.assertEqual(len(rec["seat_metadata"]), 4)
                for meta in rec["seat_metadata"]:
                    self.assertNotIn("token_hash", meta)
                    self.assertNotIn("player_token", meta)
                # Single-human backward compatibility fields.
                if len(rec["pure_human_seats"]) == 1:
                    self.assertEqual(rec["human_seat"], rec["pure_human_seats"][0])
                    self.assertEqual(rec["human_won"], rec["winner_seat"] == rec["human_seat"])
                else:
                    self.assertIsNone(rec["human_seat"])
                    self.assertIsNone(rec["human_won"])
                # Verify human steps record non-negative latency_ms.
                for step, ctrl in zip(rec["replay"]["steps"], rec["step_controllers"]):
                    if ctrl == "human":
                        self.assertGreaterEqual(step["decision_record"]["latency_ms"], 0.0)
                replays.append(rec["replay"])

            # Verify direct compatibility with v6 belief sample extractor.
            belief_rows = extract_v6_belief_samples(replays, target_samples=64, seed=42)
            self.assertGreater(len(belief_rows), 0)

    def test_strict_information_isolation_every_step_and_gameover(self):
        with tempfile.TemporaryDirectory() as tmp:
            def mock_factory(spec: str, seed: int) -> BaseAgent:
                if spec == "qwen35_9b_lora_rl_blind_box":
                    return _MockBlindBoxAgent(spec, seed)
                return build_agent_by_spec(spec, seed)

            fake_cfg = {
                "method_version": "adaptive_v6",
                "contract": current_contract("adaptive_v6"),
                "rl_adapter": "/tmp/fake_rl.json",
            }
            mgr = RoomManager(
                agent_factory=mock_factory,
                model_config=fake_cfg,
                log_path=Path(tmp) / "iso.jsonl",
                ai_pace_ms=0,
            )
            try:
                c = mgr.create_room("Alice", auth_user="secret_auth_user")
                code = c["room_code"]
                j1 = mgr.join_room(code, nickname="Bob", auth_user="secret_auth_user_2")
                j2 = mgr.join_room(code, nickname="Carol", auth_user="secret_auth_user_3")
                tokens = {
                    c["player_id"]: c["player_token"],
                    j1["player_id"]: j1["player_token"],
                    j2["player_id"]: j2["player_token"],
                }
                room = mgr.get_room(code)
                room.start_game(c["player_token"], game_seed=202607)
                hidden_ai_persona = room._seat_runtime[3].v6_initial_persona
                self.assertIn(hidden_ai_persona, V6_PERSONA_IDS)

                checked_steps = 0

                def check_isolation(rm, toks):
                    nonlocal checked_steps
                    checked_steps += 1
                    for pid, tok in toks.items():
                        v = rm.get_player_view(tok)
                        blob = json.dumps(v, ensure_ascii=False)
                        for forbidden in (
                            "fatal_chamber",
                            "game_seed",
                            "202607",
                            "pending_claim_actual_cards",
                            "step_truth_logs",
                            "token_hash",
                            "v6_initial_persona",
                            "secret_auth_user",
                            hidden_ai_persona,
                        ):
                            self.assertNotIn(forbidden, blob)
                        for raw_t in toks.values():
                            self.assertNotIn(raw_t, blob)
                        if v["status"] == "playing":
                            my_seat = v["me"]["seat"]
                            self.assertEqual(v["game"]["own_hand"], list(rm.engine.hands[my_seat]))
                            if v["game"]["current_turn_seat"] != my_seat:
                                self.assertEqual(v["game"]["legal_actions"], [])
                            else:
                                self.assertTrue(v["game"]["legal_actions"])

                final_view = _play_room_to_completion(mgr, code, tokens, on_step=check_isolation)
                self.assertGreater(checked_steps, 5)
                self.assertEqual(final_view["status"], "finished")
                # Also verify no ground truth leaked in finished payload.
                final_blob = json.dumps(final_view, ensure_ascii=False)
                self.assertNotIn("fatal_chamber", final_blob)
                self.assertNotIn("step_truth_logs", final_blob)
                self.assertNotIn("game_seed", final_blob)
            finally:
                mgr.shutdown()

    def test_version_conflict_double_submit_and_illegal_action(self):
        mgr = RoomManager(log_path=None, ai_pace_ms=0)
        try:
            c = mgr.create_room("Host")
            code = c["room_code"]
            j1 = mgr.join_room(code, nickname="P1")
            j2 = mgr.join_room(code, nickname="P2")
            j3 = mgr.join_room(code, nickname="P3")
            all_toks = [c["player_token"], j1["player_token"], j2["player_token"], j3["player_token"]]
            room = mgr.get_room(code)
            room.start_game(c["player_token"], game_seed=55)

            turn_seat = room.engine.current_turn_seat
            actor_tok = all_toks[turn_seat]
            other_tok = all_toks[(turn_seat + 1) % 4]
            view = room.get_player_view(actor_tok)
            legal_id = view["game"]["legal_actions"][0]["action_id"]

            # Wrong turn rejected.
            with self.assertRaises(RoomConflictError) as ctx_turn:
                room.submit_action(other_tok, legal_id)
            self.assertEqual(ctx_turn.exception.code, "not_your_turn")

            # Stale version rejected without advancing state.
            with self.assertRaises(RoomConflictError) as ctx_ver:
                room.submit_action(actor_tok, legal_id, expected_version=view["version"] - 1)
            self.assertEqual(ctx_ver.exception.code, "version_conflict")
            self.assertEqual(len(room.engine.step_truth_logs), 0)

            # Illegal action rejected.
            with self.assertRaises(RoomValidationError) as ctx_ill:
                room.submit_action(actor_tok, "ILLEGAL_ID", expected_version=view["version"])
            self.assertEqual(ctx_ill.exception.code, "illegal_action")
            self.assertEqual(len(room.engine.step_truth_logs), 0)

            # Concurrent double-submit: exactly 1 succeeds, 1 raises conflict.
            barrier = threading.Barrier(2)
            outcomes: list[str] = []
            out_lock = threading.Lock()

            def _submit():
                barrier.wait()
                try:
                    room.submit_action(actor_tok, legal_id, expected_version=view["version"])
                    with out_lock:
                        outcomes.append("ok")
                except RoomConflictError:
                    with out_lock:
                        outcomes.append("conflict")

            t1 = threading.Thread(target=_submit)
            t2 = threading.Thread(target=_submit)
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            self.assertEqual(sorted(outcomes), ["conflict", "ok"])
            self.assertEqual(len(room.engine.step_truth_logs), 1)
        finally:
            mgr.shutdown()

    def test_failed_ai_pauses_sanitizes_error_and_resumes_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "flaky.jsonl"

            def flaky_factory(spec: str, seed: int) -> BaseAgent:
                if spec == "honest_conservative":
                    return _FailOnceAgent(seed)
                return build_agent_by_spec(spec, seed)

            mgr = RoomManager(agent_factory=flaky_factory, log_path=log_file, ai_pace_ms=0)
            try:
                c = mgr.create_room("Host")
                code = c["room_code"]
                room = mgr.get_room(code)
                room.update_config(
                    c["player_token"],
                    seat_ai_specs={1: "honest_conservative", 2: "card_counter", 3: "card_counter"},
                )
                room.start_game(c["player_token"], game_seed=2)
                self.assertTrue(mgr.wait_for_ai_idle(code, timeout=5.0))
                v = room.get_player_view(c["player_token"])
                if v["status"] == "playing" and v["game"]["is_my_turn"]:
                    room.submit_action(c["player_token"], v["game"]["legal_actions"][0]["action_id"])
                    self.assertTrue(mgr.wait_for_ai_idle(code, timeout=5.0))
                v = room.get_player_view(c["player_token"])
                self.assertEqual(v["status"], "paused_ai")
                self.assertFalse(v["game"]["ai_thinking"])
                self.assertIsNotNone(v["game"]["ai_error"])
                # Raw server path MUST be sanitized out.
                self.assertNotIn("/secret/path/leak", v["game"]["ai_error"])
                steps_before_resume = len(room.engine.step_truth_logs)

                # Concurrent resume_ai calls: only one resumes, duplicate gets 409.
                barrier = threading.Barrier(2)
                res_results: list[str] = []
                res_lock = threading.Lock()

                def _do_resume():
                    barrier.wait()
                    try:
                        room.resume_ai(c["player_token"])
                        with res_lock:
                            res_results.append("ok")
                    except RoomConflictError:
                        with res_lock:
                            res_results.append("conflict")

                t1 = threading.Thread(target=_do_resume)
                t2 = threading.Thread(target=_do_resume)
                t1.start()
                t2.start()
                t1.join(timeout=5.0)
                t2.join(timeout=5.0)
                self.assertEqual(sorted(res_results), ["conflict", "ok"])
                self.assertTrue(mgr.wait_for_ai_idle(code, timeout=5.0))
                self.assertGreater(len(room.engine.step_truth_logs), steps_before_resume)

                _play_room_to_completion(mgr, code, {c["player_id"]: c["player_token"]})
            finally:
                mgr.shutdown()

            recs = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(recs), 1)
            self.assertTrue(verify_replay_determinism(recs[0]["replay"], raise_on_error=True))

    def test_midgame_takeover_revokes_token_avoids_blindbox_collision_and_records_steps(self):
        """Deterministic fixture: takeover happens ON target seat's turn so AI executes >=1 step."""
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "takeover.jsonl"

            def mock_factory(spec: str, seed: int) -> BaseAgent:
                if spec == "qwen35_9b_lora_rl_blind_box":
                    return _MockBlindBoxAgent(spec, seed)
                return build_agent_by_spec(spec, seed)

            fake_cfg = {
                "method_version": "adaptive_v6",
                "contract": current_contract("adaptive_v6"),
                "rl_adapter": "/tmp/fake_rl.json",
            }
            mgr = RoomManager(
                agent_factory=mock_factory,
                model_config=fake_cfg,
                log_path=log_file,
                ai_pace_ms=0,
            )
            try:
                c = mgr.create_room("Host")
                code = c["room_code"]
                g = mgr.join_room(code, nickname="Guest")
                room = mgr.get_room(code)
                room.update_config(
                    c["player_token"],
                    takeover_ai_spec="qwen35_9b_lora_rl_blind_box",
                )
                room.start_game(c["player_token"], game_seed=2026)

                # Advance until it is Guest's (Seat 1) turn deterministically.
                tokens = {c["player_id"]: c["player_token"], g["player_id"]: g["player_token"]}
                reached_guest_turn = False
                for _ in range(50):
                    self.assertTrue(mgr.wait_for_ai_idle(code, timeout=5.0))
                    v_host = room.get_player_view(c["player_token"])
                    if v_host["game"]["current_turn_seat"] == 1:
                        reached_guest_turn = True
                        break
                    if v_host["game"]["is_my_turn"]:
                        room.submit_action(
                            c["player_token"],
                            v_host["game"]["legal_actions"][0]["action_id"],
                            expected_version=v_host["version"],
                        )
                self.assertTrue(reached_guest_turn, "Deterministic fixture must reach Seat 1 turn")

                existing_personas = {
                    room._seat_runtime[2].v6_initial_persona,
                    room._seat_runtime[3].v6_initial_persona,
                }
                self.assertEqual(len(existing_personas), 2)

                # Non-host cannot takeover another seat.
                with self.assertRaises(RoomForbiddenError):
                    mgr.takeover_seat(code, g["player_token"], 0)

                # Host takes over Seat 1 while it is Seat 1's turn!
                view_after, closed = mgr.takeover_seat(code, c["player_token"], 1)
                self.assertFalse(closed)
                self.assertIsNotNone(view_after)

                # Guest's old token MUST be revoked immediately.
                with self.assertRaises(RoomAuthError):
                    room.get_player_view(g["player_token"])

                # Blind-box takeover persona MUST NOT collide with existing AI personas on seats 2 & 3.
                takeover_pid = room._seat_runtime[1].v6_initial_persona
                self.assertIn(takeover_pid, V6_PERSONA_IDS)
                self.assertNotIn(takeover_pid, existing_personas)

                # Finish game with Host alone vs 3 AIs.
                _play_room_to_completion(mgr, code, {c["player_id"]: c["player_token"]})
            finally:
                mgr.shutdown()

            recs = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(recs), 1)
            rec = recs[0]
            self.assertTrue(verify_replay_determinism(rec["replay"], raise_on_error=True))
            self.assertEqual(len(rec["takeover_events"]), 1)
            self.assertGreaterEqual(rec["takeover_events"][0]["ai_steps_after_takeover"], 1)
            self.assertEqual(rec["seat_agent_names"][1], "human_player_then_qwen35_9b_lora_rl_blind_box")
            self.assertEqual(rec["human_seats"], [0, 1])
            self.assertEqual(rec["pure_human_seats"], [0])
            self.assertIn("qwen35_9b_lora_rl_blind_box", rec["step_controllers"])

    def test_eliminated_human_leave_preserves_pure_human_label(self):
        """Deterministic fixture: eliminated human leaves -> 0 AI steps -> keeps pure_human status."""
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "elim_leave.jsonl"
            mgr = RoomManager(log_path=log_file, ai_pace_ms=0)
            try:
                # Find a deterministic seed where one of Seat 0 / Seat 1 dies while the other lives.
                found = False
                for seed in range(1, 30):
                    c = mgr.create_room("H0")
                    code = c["room_code"]
                    g = mgr.join_room(code, nickname="H1")
                    room = mgr.get_room(code)
                    room.start_game(c["player_token"], game_seed=seed)
                    tokens = {c["player_id"]: c["player_token"], g["player_id"]: g["player_token"]}
                    elim_pid = None
                    elim_seat = None
                    for _ in range(400):
                        self.assertTrue(mgr.wait_for_ai_idle(code, timeout=5.0))
                        vh = room.get_player_view(c["player_token"])
                        if vh["status"] == "finished":
                            break
                        alive0 = room.engine.alive[0]
                        alive1 = room.engine.alive[1]
                        if alive0 != alive1:
                            elim_pid = g["player_id"] if not alive1 else c["player_id"]
                            elim_seat = 1 if not alive1 else 0
                            break
                        turn = vh["game"]["current_turn_seat"]
                        tok = c["player_token"] if turn == 0 else g["player_token"]
                        v_act = room.get_player_view(tok)
                        room.submit_action(tok, v_act["game"]["legal_actions"][0]["action_id"])

                    if elim_pid is not None:
                        # Eliminated player leaves while surviving human continues!
                        elim_tok = tokens.pop(elim_pid)
                        closed = mgr.leave_room(code, elim_tok)
                        self.assertFalse(closed)
                        _play_room_to_completion(mgr, code, tokens)
                        found = True
                        break
                    else:
                        room.close()
                        mgr.remove_if_closed(code)
                self.assertTrue(found, "Deterministic seed search must trigger eliminated-human leave")
            finally:
                mgr.shutdown()

            recs = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(recs), 1)
            rec = recs[0]
            self.assertTrue(verify_replay_determinism(rec["replay"], raise_on_error=True))
            self.assertEqual(rec["takeover_events"][0]["ai_steps_after_takeover"], 0)
            self.assertEqual(rec["seat_agent_names"][elim_seat], "human_player")
            self.assertEqual(rec["seat_metadata"][elim_seat]["final_kind"], "human")
            self.assertIn(elim_seat, rec["pure_human_seats"])

    def test_zero_human_leave_aborts_immediately_without_burning_ai_or_writing_partial_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "zero_human.jsonl"
            ai_calls: list[int] = []

            def counting_factory(spec: str, seed: int) -> BaseAgent:
                return _CountingAgent(seed, ai_calls, delay_sec=0.05)

            mgr = RoomManager(agent_factory=counting_factory, log_path=log_file, ai_pace_ms=0)
            try:
                c = mgr.create_room("Solo")
                code = c["room_code"]
                room = mgr.get_room(code)
                room.start_game(c["player_token"], game_seed=77)
                # Leave immediately (mid-game): room must abort and stop scheduling AI.
                closed = mgr.leave_room(code, c["player_token"])
                self.assertTrue(closed)
                self.assertEqual(mgr.active_room_count(), 0)
                calls_right_after_leave = len(ai_calls)
                time.sleep(0.25)
                # At most the single in-flight call could finish; no further chain of AI calls.
                self.assertLessEqual(len(ai_calls) - calls_right_after_leave, 1)
                self.assertFalse(log_file.exists())
            finally:
                mgr.shutdown()

    def test_reconnect_host_migration_claim_host_limits_and_ttl_cleanup(self):
        mgr = RoomManager(
            log_path=None,
            max_rooms=2,
            host_transfer_grace_sec=0.05,
            empty_room_ttl_sec=0.1,
            idle_room_ttl_sec=0.2,
            ai_pace_ms=0,
        )
        try:
            r1 = mgr.create_room("HostA", room_password="secret")
            code1 = r1["room_code"]
            # Wrong password rejected.
            with self.assertRaises(RoomAuthError):
                mgr.join_room(code1, nickname="Guest", room_password="wrong")
            g1 = mgr.join_room(code1, nickname="Guest", room_password="secret")

            # Reconnect works with valid token.
            rec = mgr.join_room(code1, reconnect_token=g1["player_token"])
            self.assertTrue(rec["reconnected"])
            self.assertEqual(rec["player_id"], g1["player_id"])

            # Host never opened SSE -> disconnected_at initialized on create -> claim_host works after grace.
            time.sleep(0.08)
            room1 = mgr.get_room(code1)
            claimed = room1.claim_host(g1["player_token"])
            self.assertTrue(claimed["me"]["is_host"])

            # Max rooms enforced.
            r2 = mgr.create_room("HostB")
            with self.assertRaises(RoomConflictError) as ctx_cap:
                mgr.create_room("HostC")
            self.assertEqual(ctx_cap.exception.code, "room_limit_reached")

            # TTL cleanup reaps expired rooms.
            removed = mgr.cleanup_expired_rooms(now=time.monotonic() + 10.0)
            self.assertEqual(set(removed), {code1, r2["room_code"]})
            self.assertEqual(mgr.active_room_count(), 0)
        finally:
            mgr.shutdown()

    def test_session_budget_incremental_guard_on_nonzero_historical_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "budget.jsonl"
            # Pre-seed historical cumulative spend of $432.38 + $5.00 abandoned reservation.
            hist = BudgetLedger(ledger_path, limit_usd=5000.0)
            rid = hist.reserve("sample", 432.38)
            hist.complete(rid, 432.38, prompt_tokens=1000, completion_tokens=500)
            hist.reserve("sample", 5.00)  # Unreleased historical reservation must NOT break fresh session budget!

            cfg = {
                "contract": current_contract("adaptive_v6"),
                "method_version": "adaptive_v6",
                "base_model": "Qwen/Qwen3.5-9B",
                "budget_path": str(ledger_path),
                "budget_limit_usd": 5000.0,
                "sampling": {"temperature": 0.45, "top_p": 0.9, "max_new_tokens": 256, "fallback_strategy": "card_counter_safe"},
            }

            class _FakeLedgerBackend:
                def __init__(self, **kwargs):
                    self.base_model = kwargs["base_model"]
                    self.rates = {"prefill": 0.30, "sample": 0.807, "train": 1.463}
                    self.ledger = BudgetLedger(kwargs["budget_path"], kwargs["budget_limit_usd"])

            with patch("liars_agent.training.tinker_backend.TinkerBackend", _FakeLedgerBackend):
                factory = configured_agent_factory(cfg, prewarm=False, session_budget_usd=1.0)
                self.assertFalse(factory.is_backend_initialized())
                agent = factory("qwen35_9b_zero_shot", 42)
                self.assertTrue(factory.is_backend_initialized())
                # Within incremental $1.00 budget -> passes even though historical spend is $432.38!
                factory.check_session_budget()
                # Spend $1.05 incrementally -> session budget MUST block!
                rid2 = agent.backend.ledger.reserve("sample", 1.05)
                agent.backend.ledger.complete(rid2, 1.05, prompt_tokens=10, completion_tokens=10)
                with self.assertRaises(BudgetExceededError):
                    factory.check_session_budget()

    def test_tinker_backend_preflight_is_thread_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            service_inits: list[int] = []
            init_lock = threading.Lock()

            class _FakeSDK:
                class RestClient:
                    def __init__(self, **_kwargs):
                        pass

                    def get_server_capabilities(self):
                        time.sleep(0.03)
                        return type(
                            "Caps",
                            (),
                            {"supported_models": [type("M", (), {"model_name": "Qwen/Qwen3.5-9B"})()]},
                        )()

                class ServiceClient:
                    def __init__(self, **_kwargs):
                        with init_lock:
                            service_inits.append(1)

            backend = TinkerBackend(
                base_model="Qwen/Qwen3.5-9B",
                budget_path=Path(tmp) / "b.jsonl",
                budget_limit_usd=10.0,
                sdk=_FakeSDK(),
            )
            barrier = threading.Barrier(6)
            threads = [
                threading.Thread(target=lambda: (barrier.wait(), backend.preflight()))
                for _ in range(6)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
            self.assertEqual(len(service_inits), 1)

    def test_validate_multiplayer_log_path_blocks_frozen_holdout_dirs(self):
        with self.assertRaises(ValueError):
            validate_multiplayer_log_path("results/adaptive_v6_20261203/human_eval/new.jsonl")
        with self.assertRaises(ValueError):
            validate_multiplayer_log_path("outputs/runs/adaptive_v6_20261203/human_eval/new.jsonl")
        ok_path = validate_multiplayer_log_path("outputs/multiplayer_games/demo.jsonl")
        self.assertEqual(ok_path, Path("outputs/multiplayer_games/demo.jsonl"))

    def test_unrelated_human_leave_during_ai_thinking_does_not_stall_table(self):
        """P0 regression: leaving/takeover on another seat while AI thinks MUST NOT stall the game."""
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "no_stall.jsonl"
            entered = threading.Event()
            release = threading.Event()
            seat2_calls: list[int] = []

            class _GatedAgent(BaseAgent):
                def __init__(self, seed: int) -> None:
                    super().__init__("gated_ai")
                    self._policy = CardCounterBot(seed=seed)

                def select_action(self, obs):
                    seat2_calls.append(1)
                    if len(seat2_calls) == 1:
                        entered.set()
                        assert release.wait(timeout=5.0), "Test gate release timed out"
                    return self._policy.select_action(obs)

            def gated_factory(spec: str, seed: int) -> BaseAgent:
                if spec == "aggressive_bluffer":
                    return _GatedAgent(seed)
                return build_agent_by_spec(spec, seed)

            mgr = RoomManager(agent_factory=gated_factory, log_path=log_file, ai_pace_ms=0)
            try:
                c = mgr.create_room("Host")
                code = c["room_code"]
                g = mgr.join_room(code, nickname="Guest")
                room = mgr.get_room(code)
                room.update_config(
                    c["player_token"],
                    seat_ai_specs={2: "aggressive_bluffer", 3: "card_counter"},
                )
                # Find a deterministic seed where Seat 2 acts before game ends.
                room.start_game(c["player_token"], game_seed=2026)

                # Drive human turns until Seat 2 enters gated select_action().
                for _ in range(30):
                    if entered.wait(timeout=0.05):
                        break
                    self.assertTrue(mgr.wait_for_ai_idle(code, timeout=2.0))
                    vh = room.get_player_view(c["player_token"])
                    turn = vh["game"]["current_turn_seat"]
                    if turn == 0:
                        room.submit_action(c["player_token"], vh["game"]["legal_actions"][0]["action_id"])
                    elif turn == 1:
                        vg = room.get_player_view(g["player_token"])
                        room.submit_action(g["player_token"], vg["game"]["legal_actions"][0]["action_id"])
                self.assertTrue(entered.is_set(), "Fixture must reach gated AI turn on Seat 2")

                steps_before_leave = len(room.engine.step_truth_logs)
                # While Seat 2 AI is actively thinking, Guest (Seat 1) leaves!
                closed = mgr.leave_room(code, g["player_token"])
                self.assertFalse(closed)

                # Release Seat 2 AI -> its in-flight decision MUST be committed (NOT dropped/stalled)!
                release.set()
                self.assertTrue(mgr.wait_for_ai_idle(code, timeout=5.0))
                self.assertGreater(len(room.engine.step_truth_logs), steps_before_leave)
                vh_after = room.get_player_view(c["player_token"])
                self.assertIn(vh_after["status"], ("playing", "finished"))
                if vh_after["status"] == "playing":
                    self.assertEqual(vh_after["game"]["current_turn_seat"], 0)
                _play_room_to_completion(mgr, code, {c["player_id"]: c["player_token"]})
            finally:
                release.set()
                mgr.shutdown()

            recs = [json.loads(l) for l in log_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(recs), 1)
            self.assertTrue(verify_replay_determinism(recs[0]["replay"], raise_on_error=True))

    def test_single_flight_and_stale_epoch_isolation(self):
        """Verify single-flight prevents concurrent double AI calls and stale epochs cannot corrupt state."""
        in_flight = 0
        max_concurrent = 0
        counter_lock = threading.Lock()
        entered = threading.Event()
        release = threading.Event()

        class _SlowCheckedAgent(BaseAgent):
            def __init__(self, seed: int) -> None:
                super().__init__("slow_checked")
                self._policy = CardCounterBot(seed=seed)

            def select_action(self, obs):
                nonlocal in_flight, max_concurrent
                with counter_lock:
                    in_flight += 1
                    max_concurrent = max(max_concurrent, in_flight)
                entered.set()
                release.wait(timeout=2.0)
                try:
                    return self._policy.select_action(obs)
                finally:
                    with counter_lock:
                        in_flight -= 1

        mgr = RoomManager(
            agent_factory=lambda spec, seed: _SlowCheckedAgent(seed),
            log_path=None,
            ai_pace_ms=0,
        )
        try:
            c = mgr.create_room("Host")
            code = c["room_code"]
            room = mgr.get_room(code)
            room.start_game(c["player_token"], game_seed=19)
            # Advance to first AI turn if Host is starter.
            if not entered.wait(timeout=0.1):
                vh = room.get_player_view(c["player_token"])
                if vh["game"]["is_my_turn"]:
                    room.submit_action(c["player_token"], vh["game"]["legal_actions"][0]["action_id"])
            self.assertTrue(entered.wait(timeout=2.0), "AI must enter slow select_action")

            # While AI worker is active, _prepare_ai_step_locked MUST refuse a second concurrent task.
            with room._lock:
                self.assertTrue(room._ai_worker_active)
                self.assertIsNone(room._prepare_ai_step_locked())

            release.set()
            self.assertTrue(mgr.wait_for_ai_idle(code, timeout=5.0))
            self.assertEqual(max_concurrent, 1)

            # Stale turn_epoch result AND stale turn_epoch exception MUST NOT mutate active room state.
            vh_now = room.get_player_view(c["player_token"])
            snap_version = vh_now["version"]
            snap_steps = len(room.engine.step_truth_logs)
            stale_epoch = room._turn_epoch - 1
            obs_dummy = room.engine.get_observation(room.engine.current_turn_seat)

            class _CrashAgent(BaseAgent):
                def __init__(self) -> None:
                    super().__init__("crash_stale")

                def select_action(self, obs):
                    raise RuntimeError("stale boom")

            room._run_single_ai_step(
                room.engine.game_id, stale_epoch, 1, obs_dummy, CardCounterBot(seed=1), "card_counter"
            )
            room._run_single_ai_step(
                room.engine.game_id, stale_epoch, 1, obs_dummy, _CrashAgent(), "card_counter"
            )
            vh_check = room.get_player_view(c["player_token"])
            self.assertEqual(vh_check["status"], vh_now["status"])
            self.assertEqual(vh_check["version"], snap_version)
            self.assertEqual(len(room.engine.step_truth_logs), snap_steps)
            self.assertIsNone(room.ai_error)
        finally:
            release.set()
            mgr.shutdown()

    def test_playing_finished_reconnect_lobby_switch_kick_host_leave_and_classifier_only_cfg(self):
        # 1. Classifier-only config without budget_limit_usd MUST construct factory cleanly.
        cls_cfg = {
            "contract": current_contract("adaptive_v6"),
            "method_version": "adaptive_v6",
            "classifier_weights": "/tmp/nonexistent_classifier.json",
        }
        fac = configured_agent_factory(cls_cfg, prewarm=False)
        self.assertEqual(fac("card_counter", 7).name, "card_counter")

        # 2. Lobby switch_seat, kick_seat, host leave migration, self-takeover reason, playing/finished reconnect.
        mgr = RoomManager(log_path=None, ai_pace_ms=0)
        try:
            c = mgr.create_room("Host")
            code = c["room_code"]
            g1 = mgr.join_room(code, nickname="Guest1")
            g2 = mgr.join_room(code, nickname="Guest2")
            room = mgr.get_room(code)

            # Switch Guest2 from Seat 2 -> Seat 3.
            sw = room.switch_seat(g2["player_token"], 3)
            self.assertEqual(sw["me"]["seat"], 3)

            # Kick Guest2 in lobby -> token revoked.
            room.kick_seat(c["player_token"], 3)
            with self.assertRaises(RoomAuthError):
                room.get_player_view(g2["player_token"])

            # Host leaves in lobby -> Guest1 becomes Host!
            self.assertFalse(mgr.leave_room(code, c["player_token"]))
            v_g1 = room.get_player_view(g1["player_token"])
            self.assertTrue(v_g1["me"]["is_host"])

            # Join Guest3 and start game -> verify reconnect works during playing & finished.
            g3 = mgr.join_room(code, nickname="Guest3")
            room.start_game(g1["player_token"], game_seed=101)
            self.assertTrue(mgr.wait_for_ai_idle(code, timeout=5.0))

            rec_playing = mgr.join_room(code, reconnect_token=g3["player_token"])
            self.assertTrue(rec_playing["reconnected"])
            self.assertEqual(rec_playing["state"]["status"], "playing")

            # Guest3 calls takeover on OWN seat -> recorded as player_leave (not host_takeover).
            g3_seat = rec_playing["state"]["me"]["seat"]
            _, closed = mgr.takeover_seat(code, g3["player_token"], g3_seat)
            self.assertFalse(closed)
            self.assertEqual(room._takeover_events[-1].reason, "player_leave")

            _play_room_to_completion(mgr, code, {g1["player_id"]: g1["player_token"]})
            rec_finished = mgr.join_room(code, reconnect_token=g1["player_token"])
            self.assertTrue(rec_finished["reconnected"])
            self.assertEqual(rec_finished["state"]["status"], "finished")
        finally:
            mgr.shutdown()

    def test_chat_lifecycle_version_isolation_ring_buffer_and_no_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "chat_games.jsonl"
            mgr = RoomManager(
                log_path=log_file,
                ai_pace_ms=0,
                chat_rate_limit_max=500,
                chat_rate_limit_window_sec=1.0,
            )
            try:
                # 1. Create, join, reconnect (no duplicate join notice), kick, leave, lobby chat.
                c = mgr.create_room("Alice", auth_user="secret_auth_u1")
                code = c["room_code"]
                room = mgr.get_room(code)
                self.assertEqual(
                    [m["text"] for m in c["state"]["chat_messages"]],
                    ["Alice 创建了房间"],
                )
                self.assertEqual(c["state"]["chat_messages"][0]["kind"], "system")

                b = mgr.join_room(code, nickname="Bob", auth_user="secret_auth_u2")
                c2 = mgr.join_room(code, nickname="Carol", auth_user="secret_auth_u3")
                d = mgr.join_room(code, nickname="Dave", auth_user="secret_auth_u4")

                # Reconnect MUST NOT emit a duplicate join system message.
                msg_count_before_reconn = len(room.get_player_view(c["player_token"])["chat_messages"])
                reconn = mgr.join_room(code, reconnect_token=b["player_token"])
                self.assertTrue(reconn["reconnected"])
                self.assertEqual(len(reconn["state"]["chat_messages"]), msg_count_before_reconn)

                # Kick Dave -> system notice emitted & Dave cannot chat anymore.
                room.kick_seat(c["player_token"], d["state"]["me"]["seat"])
                with self.assertRaises(RoomAuthError):
                    room.send_chat(d["player_token"], "kicked user")

                # Carol leaves in lobby -> system notice emitted.
                self.assertFalse(mgr.leave_room(code, c2["player_token"]))

                # Lobby chat does NOT bump room.version.
                ver_before_lobby_chat = room.get_player_view(c["player_token"])["version"]
                lobby_msg = room.send_chat(c["player_token"], "大家好，准备开局！")
                self.assertEqual(lobby_msg["kind"], "user")
                self.assertEqual(lobby_msg["sender_name"], "Alice")
                self.assertEqual(lobby_msg["sender_seat"], 0)
                self.assertIsNone(lobby_msg["sender_alive"])
                self.assertEqual(
                    room.get_player_view(c["player_token"])["version"],
                    ver_before_lobby_chat,
                )

                # 2. Deterministic seed search on an isolated no-log manager:
                # find a seed where Guest H1 dies while Host H0 lives.
                mgr_elim = RoomManager(log_path=None, ai_pace_ms=0)
                try:
                    found_elim_seed = None
                    for seed in range(1, 40):
                        r_tmp = mgr_elim.create_room("H0")
                        tmp_code = r_tmp["room_code"]
                        r_guest = mgr_elim.join_room(tmp_code, nickname="H1")
                        tmp_room = mgr_elim.get_room(tmp_code)
                        tmp_room.start_game(r_tmp["player_token"], game_seed=seed)

                        # Verify chat mid-game NEVER bumps version and NEVER breaks submit_action(expected_version).
                        self.assertTrue(mgr_elim.wait_for_ai_idle(tmp_code, timeout=5.0))
                        v_check = tmp_room.get_player_view(r_tmp["player_token"])
                        turn0 = v_check["game"]["current_turn_seat"]
                        act_tok0 = r_tmp["player_token"] if turn0 == 0 else r_guest["player_token"]
                        v_act0 = tmp_room.get_player_view(act_tok0)
                        ver_before_act = v_act0["version"]
                        tmp_room.send_chat(r_tmp["player_token"], "心理战开始")
                        tmp_room.send_chat(r_guest["player_token"], "我不信")
                        self.assertEqual(tmp_room.get_player_view(act_tok0)["version"], ver_before_act)
                        tmp_room.submit_action(
                            act_tok0,
                            v_act0["game"]["legal_actions"][0]["action_id"],
                            expected_version=ver_before_act,
                        )

                        reached_h1_dead = False
                        for _ in range(400):
                            self.assertTrue(mgr_elim.wait_for_ai_idle(tmp_code, timeout=5.0))
                            vh = tmp_room.get_player_view(r_tmp["player_token"])
                            if vh["status"] == "finished":
                                break
                            if tmp_room.engine.alive[0] and not tmp_room.engine.alive[1]:
                                reached_h1_dead = True
                                break
                            turn = vh["game"]["current_turn_seat"]
                            tok = r_tmp["player_token"] if turn == 0 else r_guest["player_token"]
                            va = tmp_room.get_player_view(tok)
                            tmp_room.submit_action(tok, va["game"]["legal_actions"][0]["action_id"])

                        if reached_h1_dead:
                            # Eliminated spectator can still chat with sender_alive == False; alive player has True.
                            spec_msg = tmp_room.send_chat(r_guest["player_token"], "我被淘汰了，继续观战")
                            self.assertIs(spec_msg["sender_alive"], False)
                            alive_msg = tmp_room.send_chat(r_tmp["player_token"], "稳住")
                            self.assertIs(alive_msg["sender_alive"], True)

                            # Eliminated self-leave notice MUST NOT claim AI takeover.
                            self.assertFalse(mgr_elim.leave_room(tmp_code, r_guest["player_token"]))
                            vh_after_elim_leave = tmp_room.get_player_view(r_tmp["player_token"])
                            self.assertEqual(
                                vh_after_elim_leave["chat_messages"][-1]["text"],
                                "H1（Seat 1）离开了房间",
                            )
                            found_elim_seed = seed
                            tmp_room.close()
                            mgr_elim.remove_if_closed(tmp_code)
                            break
                        tmp_room.close()
                        mgr_elim.remove_if_closed(tmp_code)
                    self.assertIsNotNone(
                        found_elim_seed,
                        "Deterministic seed search must reach Host-alive / Guest-eliminated state",
                    )

                    # Replay exact winning seed to also verify host removing an eliminated seat (not seat_alive, not is_self).
                    r_tmp2 = mgr_elim.create_room("H0")
                    tmp2_code = r_tmp2["room_code"]
                    r_guest2 = mgr_elim.join_room(tmp2_code, nickname="H1")
                    tmp2_room = mgr_elim.get_room(tmp2_code)
                    tmp2_room.start_game(r_tmp2["player_token"], game_seed=found_elim_seed)
                    reached_h1_dead_2 = False
                    for _ in range(400):
                        self.assertTrue(mgr_elim.wait_for_ai_idle(tmp2_code, timeout=5.0))
                        vh2 = tmp2_room.get_player_view(r_tmp2["player_token"])
                        if vh2["status"] == "finished":
                            break
                        if tmp2_room.engine.alive[0] and not tmp2_room.engine.alive[1]:
                            reached_h1_dead_2 = True
                            break
                        turn = vh2["game"]["current_turn_seat"]
                        tok = r_tmp2["player_token"] if turn == 0 else r_guest2["player_token"]
                        va = tmp2_room.get_player_view(tok)
                        tmp2_room.submit_action(tok, va["game"]["legal_actions"][0]["action_id"])
                    self.assertTrue(reached_h1_dead_2)
                    v_elim_rm, closed_elim_rm = mgr_elim.takeover_seat(tmp2_code, r_tmp2["player_token"], 1)
                    self.assertFalse(closed_elim_rm)
                    self.assertIsNotNone(v_elim_rm)
                    self.assertEqual(
                        v_elim_rm["chat_messages"][-1]["text"],
                        "Seat 1（H1）已被房主移出对局",
                    )
                    tmp2_room.close()
                    mgr_elim.remove_if_closed(tmp2_code)
                finally:
                    mgr_elim.shutdown()

                # 3. Play main room (Alice + Bob) to completion, verify finish notice, finished chat, ring buffer & rematch.
                room.start_game(c["player_token"], game_seed=2026)
                tokens = {c["player_id"]: c["player_token"], b["player_id"]: b["player_token"]}
                final_view = _play_room_to_completion(mgr, code, tokens)
                self.assertEqual(final_view["status"], "finished")
                sys_texts = [m["text"] for m in final_view["chat_messages"] if m["kind"] == "system"]
                self.assertIn("Alice 创建了房间", sys_texts)
                self.assertIn("Bob 加入了房间（Seat 1）", sys_texts)
                self.assertIn("Dave 已被房主移出房间", sys_texts)
                self.assertIn("Carol 离开了房间", sys_texts)
                self.assertIn("游戏开始！", sys_texts)
                self.assertTrue(any(t.startswith("本局结束：Seat ") and t.endswith("获胜！") for t in sys_texts))

                # Finished-state chat keeps room.version unchanged.
                ver_finished = room.get_player_view(c["player_token"])["version"]
                room.send_chat(b["player_token"], "GG，再来一局！")
                self.assertEqual(room.get_player_view(c["player_token"])["version"], ver_finished)

                # Ring buffer cap at MAX_CHAT_HISTORY (100) with strictly monotonic seq.
                for idx in range(MAX_CHAT_HISTORY + 25):
                    room.send_chat(c["player_token"], f"msg-{idx}")
                view_capped = room.get_player_view(b["player_token"])
                msgs_capped = view_capped["chat_messages"]
                self.assertEqual(len(msgs_capped), MAX_CHAT_HISTORY)
                seqs = [m["seq"] for m in msgs_capped]
                self.assertEqual(seqs, list(range(seqs[0], seqs[0] + MAX_CHAT_HISTORY)))
                self.assertEqual(msgs_capped[-1]["text"], f"msg-{MAX_CHAT_HISTORY + 24}")

                # Strict information isolation check on chat_messages payload.
                chat_blob = json.dumps(msgs_capped, ensure_ascii=False)
                for forbidden in (
                    "token_hash",
                    c["player_token"],
                    b["player_token"],
                    "secret_auth_u1",
                    "secret_auth_u2",
                    "fatal_chamber",
                    "game_seed",
                    "v6_initial_persona",
                ):
                    self.assertNotIn(forbidden, chat_blob)

                # Rematch preserves chat history and appends lobby-return notice.
                rem_view = room.rematch(c["player_token"])
                self.assertEqual(len(rem_view["chat_messages"]), MAX_CHAT_HISTORY)
                self.assertEqual(rem_view["chat_messages"][-1]["kind"], "system")
                self.assertEqual(rem_view["chat_messages"][-1]["text"], "房主已返回大厅，准备开启下一局")
                self.assertEqual(rem_view["chat_messages"][-2]["text"], f"msg-{MAX_CHAT_HISTORY + 24}")

                # Closing room clears in-memory chat buffer.
                room.close()
                self.assertEqual(len(room._chat_messages), 0)
            finally:
                mgr.shutdown()

            # Verify JSONL persistence does NOT contain chat messages and keeps v1 schema & determinism.
            recs = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(recs), 1)
            rec = recs[0]
            self.assertEqual(rec["schema_version"], "multiplayer_ui_game_v1")
            self.assertNotIn("chat_messages", rec)
            self.assertNotIn("chat", rec)
            self.assertTrue(verify_replay_determinism(rec["replay"], raise_on_error=True))

        # 4. Deterministic paused_ai chat + host migration notices (leave, claim_host, takeover_seat).
        def flaky_factory(spec: str, seed: int) -> BaseAgent:
            if spec == "honest_conservative":
                return _FailOnceAgent(seed)
            return build_agent_by_spec(spec, seed)

        mgr2 = RoomManager(
            agent_factory=flaky_factory,
            log_path=None,
            ai_pace_ms=0,
            host_transfer_grace_sec=0.02,
        )
        try:
            # paused_ai chat
            rp = mgr2.create_room("HostPause")
            p_room = mgr2.get_room(rp["room_code"])
            p_room.update_config(
                rp["player_token"],
                seat_ai_specs={1: "honest_conservative", 2: "card_counter", 3: "card_counter"},
            )
            p_room.start_game(rp["player_token"], game_seed=2)
            self.assertTrue(mgr2.wait_for_ai_idle(rp["room_code"], timeout=5.0))
            vp = p_room.get_player_view(rp["player_token"])
            if vp["status"] == "playing" and vp["game"]["is_my_turn"]:
                p_room.submit_action(rp["player_token"], vp["game"]["legal_actions"][0]["action_id"])
                self.assertTrue(mgr2.wait_for_ai_idle(rp["room_code"], timeout=5.0))
            vp = p_room.get_player_view(rp["player_token"])
            self.assertEqual(vp["status"], "paused_ai")
            ver_paused = vp["version"]
            paused_msg = p_room.send_chat(rp["player_token"], "AI 暂停中也能聊天")
            self.assertEqual(paused_msg["text"], "AI 暂停中也能聊天")
            self.assertEqual(p_room.get_player_view(rp["player_token"])["version"], ver_paused)
            p_room.close()
            mgr2.remove_if_closed(rp["room_code"])

            # Lobby host leave migration -> claim_host -> mid-game host takeover & self leave migration.
            rh = mgr2.create_room("H0")
            h_code = rh["room_code"]
            g1 = mgr2.join_room(h_code, nickname="H1")
            g2 = mgr2.join_room(h_code, nickname="H2")
            g3 = mgr2.join_room(h_code, nickname="H3")
            h_room = mgr2.get_room(h_code)

            # Host H0 leaves in lobby -> H1 automatically becomes host.
            self.assertFalse(mgr2.leave_room(h_code, rh["player_token"]))
            v_g1 = h_room.get_player_view(g1["player_token"])
            self.assertTrue(v_g1["me"]["is_host"])
            sys_after_leave = [m["text"] for m in v_g1["chat_messages"] if m["kind"] == "system"]
            self.assertIn("H0 离开了房间", sys_after_leave)
            self.assertIn("H1 已成为新房主", sys_after_leave)

            # H2 claims host after grace period -> system notice emitted.
            time.sleep(0.05)
            v_claim = h_room.claim_host(g2["player_token"])
            self.assertTrue(v_claim["me"]["is_host"])
            self.assertEqual(v_claim["chat_messages"][-1]["text"], "H2 已接任房主")

            # Start game with randomize_seats=True -> verify randomized-start notice,
            # host AI takeover on H3, and mid-game host voluntary leave migration to H1.
            h_room.update_config(
                g2["player_token"],
                seat_ai_specs={0: "card_counter", 1: "card_counter", 2: "card_counter", 3: "card_counter"},
                takeover_ai_spec="card_counter",
                randomize_seats=True,
            )
            v_start_rand = h_room.start_game(g2["player_token"], game_seed=55)
            self.assertEqual(v_start_rand["chat_messages"][-1]["text"], "游戏开始！（座位已随机打乱）")
            self.assertTrue(mgr2.wait_for_ai_idle(h_code, timeout=5.0))
            h3_seat = h_room.get_player_view(g3["player_token"])["me"]["seat"]
            v_tk, closed_tk = mgr2.takeover_seat(h_code, g2["player_token"], h3_seat)
            self.assertFalse(closed_tk)
            self.assertIsNotNone(v_tk)
            self.assertEqual(
                v_tk["chat_messages"][-1]["text"],
                f"Seat {h3_seat}（H3）已由房主交由 AI 接管",
            )

            self.assertTrue(mgr2.wait_for_ai_idle(h_code, timeout=5.0))
            h2_seat = h_room.get_player_view(g2["player_token"])["me"]["seat"]
            self.assertFalse(mgr2.leave_room(h_code, g2["player_token"]))
            v_g1_mid = h_room.get_player_view(g1["player_token"])
            sys_mid = [m["text"] for m in v_g1_mid["chat_messages"] if m["kind"] == "system"]
            self.assertEqual(
                sys_mid[-2:],
                [f"H2（Seat {h2_seat}）离开了房间，已由 AI 接管", "H1 已成为新房主"],
            )
        finally:
            mgr2.shutdown()

    def test_chat_validation_auth_and_per_player_rate_limit(self):
        mgr = RoomManager(
            log_path=None,
            ai_pace_ms=0,
            chat_rate_limit_max=3,
            chat_rate_limit_window_sec=0.15,
        )
        try:
            opts = mgr.options_payload()
            self.assertEqual(
                opts["chat"],
                {
                    "max_message_len": MAX_CHAT_MESSAGE_LEN,
                    "max_history": MAX_CHAT_HISTORY,
                    "rate_limit_max_events": 3,
                    "rate_limit_window_sec": 0.15,
                },
            )
            c = mgr.create_room("Alice")
            code = c["room_code"]
            b = mgr.join_room(code, nickname="Bob")
            room = mgr.get_room(code)

            # Invalid token rejected with 401.
            with self.assertRaises(RoomAuthError):
                room.send_chat("bad-token", "hello")

            # Validation failures (400) MUST NOT consume rate-limit quota.
            for bad_input, expected_code in (
                (None, "empty_chat_message"),
                (123, "empty_chat_message"),
                ("", "empty_chat_message"),
                ("   \r\n\t\x00\u202e\u2066  ", "empty_chat_message"),
                ("a" * (MAX_CHAT_MESSAGE_LEN + 1), "chat_too_long"),
            ):
                with self.assertRaises(RoomValidationError) as ctx:
                    room.send_chat(c["player_token"], bad_input)  # type: ignore[arg-type]
                self.assertEqual(ctx.exception.code, expected_code)

            # Normalization: whitespace/line separators collapse, BiDi/controls stripped, ZWJ Emoji preserved.
            m1 = room.send_chat(c["player_token"], "  你好\r\n\t\u2028世界\u202e\x07 👨‍👩‍👧‍👦 🃏  ")
            self.assertEqual(m1["text"], "你好 世界 👨‍👩‍👧‍👦 🃏")

            # Exact boundary MAX_CHAT_MESSAGE_LEN accepted.
            exact = "字" * MAX_CHAT_MESSAGE_LEN
            m2 = room.send_chat(c["player_token"], exact)
            self.assertEqual(len(m2["text"]), MAX_CHAT_MESSAGE_LEN)

            # 3rd message succeeds (confirming earlier 400s did not consume quota).
            m3 = room.send_chat(c["player_token"], "第三条")
            self.assertEqual(m3["text"], "第三条")

            # 4th message within window raises 429 RoomRateLimitError.
            with self.assertRaises(RoomRateLimitError) as ctx_rl:
                room.send_chat(c["player_token"], "第四条应限流")
            self.assertEqual(ctx_rl.exception.status_code, 429)
            self.assertEqual(ctx_rl.exception.code, "chat_rate_limited")

            # Per-player isolation: Bob in the same room can still send all 3 messages immediately.
            for idx in range(3):
                mb = room.send_chat(b["player_token"], f"bob-{idx}")
                self.assertEqual(mb["sender_name"], "Bob")

            # Window expiration restores Alice's quota.
            time.sleep(0.18)
            m4 = room.send_chat(c["player_token"], "恢复发言")
            self.assertEqual(m4["text"], "恢复发言")

            # Closed room raises 404.
            room.close()
            with self.assertRaises(RoomNotFoundError):
                room.send_chat(c["player_token"], "after close")
        finally:
            mgr.shutdown()

    def test_sse_queue_chat_burst_never_evicts_state_or_termination(self):
        def _drain(q: asyncio.Queue) -> list:
            items = []
            while not q.empty():
                items.append(q.get_nowait())
            return items

        # 1. Standard queue: burst of chats NEVER evicts a pending state snapshot.
        q1: asyncio.Queue = asyncio.Queue(maxsize=MAX_SSE_QUEUE_SIZE)
        _enqueue_latest(q1, {"event": "state", "data": {"version": 1}})
        for i in range(MAX_SSE_QUEUE_SIZE * 2):
            _enqueue_latest(q1, {"event": "chat", "data": {"seq": i + 1}})
        items1 = _drain(q1)
        self.assertEqual(len(items1), MAX_SSE_QUEUE_SIZE)
        states1 = [x for x in items1 if x is not None and x.get("event") == "state"]
        chats1 = [x for x in items1 if x is not None and x.get("event") == "chat"]
        self.assertEqual(len(states1), 1)
        self.assertEqual(states1[0]["data"]["version"], 1)
        self.assertEqual(len(chats1), MAX_SSE_QUEUE_SIZE - 1)
        self.assertEqual(chats1[-1]["data"]["seq"], MAX_SSE_QUEUE_SIZE * 2)

        # 2. Newer state coalesces older state, and state arriving on chat-full queue evicts oldest chat.
        q2: asyncio.Queue = asyncio.Queue(maxsize=4)
        _enqueue_latest(q2, {"event": "state", "data": {"version": 1}})
        _enqueue_latest(q2, {"event": "chat", "data": {"seq": 1}})
        _enqueue_latest(q2, {"event": "chat", "data": {"seq": 2}})
        _enqueue_latest(q2, {"event": "chat", "data": {"seq": 3}})
        _enqueue_latest(q2, {"event": "state", "data": {"version": 2}})
        items2 = _drain(q2)
        states2 = [x for x in items2 if x is not None and x.get("event") == "state"]
        self.assertEqual(len(states2), 1)
        self.assertEqual(states2[0]["data"]["version"], 2)

        q2_full: asyncio.Queue = asyncio.Queue(maxsize=4)
        for seq in (1, 2, 3, 4):
            _enqueue_latest(q2_full, {"event": "chat", "data": {"seq": seq}})
        _enqueue_latest(q2_full, {"event": "state", "data": {"version": 3}})
        items2_full = _drain(q2_full)
        self.assertEqual(
            items2_full,
            [
                {"event": "chat", "data": {"seq": 2}},
                {"event": "chat", "data": {"seq": 3}},
                {"event": "chat", "data": {"seq": 4}},
                {"event": "state", "data": {"version": 3}},
            ],
        )

        # 3. Termination event blocks subsequent state/chat, and None sentinel blocks everything after it.
        q3: asyncio.Queue = asyncio.Queue(maxsize=4)
        _enqueue_latest(q3, {"event": "state", "data": {"version": 1}})
        _enqueue_latest(q3, {"event": "closed", "reason": "room_closed"})
        _enqueue_latest(q3, {"event": "chat", "data": {"seq": 99}})
        _enqueue_latest(q3, {"event": "state", "data": {"version": 2}})
        _enqueue_latest(q3, None)
        _enqueue_latest(q3, {"event": "chat", "data": {"seq": 100}})
        _enqueue_latest(q3, {"event": "closed", "reason": "dup"})
        items3 = _drain(q3)
        self.assertEqual(items3, [{"event": "closed", "reason": "room_closed"}, None])

        # 4. Small queue boundaries: maxsize=1 and maxsize=2 preserve None sentinel cleanly.
        q_small1: asyncio.Queue = asyncio.Queue(maxsize=1)
        _enqueue_latest(q_small1, {"event": "state", "data": {"version": 1}})
        _enqueue_latest(q_small1, {"event": "chat", "data": {"seq": 1}})
        self.assertEqual(_drain(q_small1), [{"event": "state", "data": {"version": 1}}])
        _enqueue_latest(q_small1, {"event": "closed", "reason": "bye"})
        _enqueue_latest(q_small1, None)
        self.assertEqual(_drain(q_small1), [None])

        q_small2: asyncio.Queue = asyncio.Queue(maxsize=2)
        _enqueue_latest(q_small2, {"event": "kicked", "reason": "k"})
        _enqueue_latest(q_small2, {"event": "closed", "reason": "c"})
        _enqueue_latest(q_small2, None)
        self.assertEqual(_drain(q_small2), [{"event": "closed", "reason": "c"}, None])


if __name__ == "__main__":
    unittest.main()
