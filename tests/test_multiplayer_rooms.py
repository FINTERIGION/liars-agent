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
    RoomAuthError,
    RoomConflictError,
    RoomForbiddenError,
    RoomManager,
    RoomValidationError,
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


if __name__ == "__main__":
    unittest.main()
