"""FastAPI + SSE integration, auth/security, and cold-start tests (zero paid API calls)."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from starlette.testclient import TestClient

from liars_agent.contracts import current_contract
from liars_agent.engine.replay import verify_replay_determinism
from liars_agent.ui.server import (
    AUTH_COOKIE_NAME,
    _resolve_session_secret,
    _sign_auth_cookie,
    _verify_auth_cookie,
    create_multiplayer_app,
    main as server_main,
)


def _basic_header(user: str, password: str) -> str:
    tok = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
    return f"Basic {tok}"


def _read_first_sse_event_from_iter(lines_iter) -> tuple[str, dict]:
    event_name = "message"
    data_lines: list[str] = []
    for raw_line in lines_iter:
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
        if line == "":
            if data_lines:
                return event_name, json.loads("\n".join(data_lines))
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
    raise AssertionError("SSE stream closed before yielding an event")


def _read_first_sse_event(response) -> tuple[str, dict]:
    return _read_first_sse_event_from_iter(response.iter_lines())


class MultiplayerServerTests(unittest.TestCase):
    def test_auth_security_headers_csrf_rate_limits_and_cookie_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = create_multiplayer_app(
                model_config=None,
                log_path=Path(tmp) / "games.jsonl",
                auth=[("alice", "pw123"), ("bob", "pw456")],
                session_secret="test-secret-at-least-16-bytes",
                ai_pace_ms=0,
                login_rate_limit=3,
                create_room_rate_limit=2,
                join_fail_rate_limit=2,
            )
            with TestClient(app) as client:
                # Health is public, returns security headers, and never initializes backend.
                h = client.get("/api/health")
                self.assertEqual(h.status_code, 200)
                self.assertEqual(h.json()["status"], "ok")
                self.assertTrue(h.json()["auth_required"])
                self.assertEqual(h.headers["x-content-type-options"], "nosniff")
                self.assertEqual(h.headers["x-frame-options"], "DENY")
                self.assertIn("default-src 'self'", h.headers["content-security-policy"])

                # Unauthenticated API blocked.
                r_unauth = client.post("/api/rooms", json={"nickname": "Hacker"})
                self.assertEqual(r_unauth.status_code, 401)

                # Non-JSON write rejected (CSRF form defense).
                r_ct = client.post(
                    "/api/auth/login",
                    content="username=alice&password=pw123",
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                self.assertEqual(r_ct.status_code, 415)

                # Cross-origin write rejected.
                r_csrf = client.post(
                    "/api/auth/login",
                    json={"username": "alice", "password": "pw123"},
                    headers={"Origin": "https://evil.example.com"},
                )
                self.assertEqual(r_csrf.status_code, 403)

                # Failed logins hit rate limit (limit=3 -> 4th gets 429).
                for _ in range(3):
                    r_bad = client.post("/api/auth/login", json={"username": "alice", "password": "wrong"})
                    self.assertEqual(r_bad.status_code, 401)
                r_rl = client.post("/api/auth/login", json={"username": "alice", "password": "pw123"})
                self.assertEqual(r_rl.status_code, 429)

                # Programmatic Basic Auth still works and create_room rate limiter applies.
                auth_hdr = {"Authorization": _basic_header("alice", "pw123")}
                c1 = client.post("/api/rooms", json={"nickname": "A1"}, headers=auth_hdr)
                self.assertEqual(c1.status_code, 200)
                c2 = client.post("/api/rooms", json={"nickname": "A2"}, headers=auth_hdr)
                self.assertEqual(c2.status_code, 200)
                c3 = client.post("/api/rooms", json={"nickname": "A3"}, headers=auth_hdr)
                self.assertEqual(c3.status_code, 429)

                # Join failure rate limit triggers 429 after 2 misses.
                for _ in range(2):
                    jf = client.post("/api/rooms/AAAAAA/join", json={"nickname": "X"}, headers=auth_hdr)
                    self.assertEqual(jf.status_code, 404)
                jf3 = client.post("/api/rooms/AAAAAA/join", json={"nickname": "X"}, headers=auth_hdr)
                self.assertEqual(jf3.status_code, 429)

            # Password rotation invalidates previously signed cookies immediately.
            secret = b"fixed-secret-more-than-16-bytes"
            cookie = _sign_auth_cookie(secret, "alice", "old_pw")
            self.assertEqual(_verify_auth_cookie(cookie, secret, [("alice", "old_pw")]), "alice")
            self.assertIsNone(_verify_auth_cookie(cookie, secret, [("alice", "new_pw")]))
            self.assertIsNone(_verify_auth_cookie(cookie, secret, [("bob", "old_pw")]))

    def test_health_endpoint_has_zero_backend_init_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_cfg = {
                "contract": current_contract("adaptive_v6"),
                "method_version": "adaptive_v6",
                "base_model": "Qwen/Qwen3.5-9B",
                "budget_path": str(Path(tmp) / "budget.jsonl"),
                "budget_limit_usd": 10.0,
                "sampling": {
                    "temperature": 0.45,
                    "top_p": 0.9,
                    "max_new_tokens": 256,
                    "fallback_strategy": "card_counter_safe",
                },
            }
            with patch("liars_agent.training.tinker_backend.TinkerBackend") as mock_backend:
                app = create_multiplayer_app(
                    model_config=model_cfg,
                    log_path=None,
                    prewarm=False,
                    ai_pace_ms=0,
                )
                with TestClient(app) as client:
                    self.assertFalse(app.state.agent_factory.is_backend_initialized())
                    resp = client.get("/api/health")
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(resp.json()["model_mode"], "adaptive_v6")
                    self.assertFalse(app.state.agent_factory.is_backend_initialized())
                mock_backend.assert_not_called()

    def test_two_humans_http_and_sse_full_game_rematch_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "server_e2e.jsonl"
            app = create_multiplayer_app(
                model_config=None,
                log_path=log_file,
                auth=[("u1", "p1"), ("u2", "p2")],
                ai_pace_ms=0,
            )
            hdr1 = {"Authorization": _basic_header("u1", "p1")}
            hdr2 = {"Authorization": _basic_header("u2", "p2")}

            with TestClient(app) as client:
                # Login cookie flow also works cleanly.
                login = client.post("/api/auth/login", json={"username": "u1", "password": "p1"})
                self.assertEqual(login.status_code, 200)
                self.assertIn(AUTH_COOKIE_NAME, login.cookies)

                # Player A creates room, Player B joins by 6-char code.
                created = client.post("/api/rooms", json={"nickname": "Alice"}, headers=hdr1)
                self.assertEqual(created.status_code, 200)
                c_data = created.json()
                code = c_data["room_code"]
                tok_a = c_data["player_token"]

                joined = client.post(
                    f"/api/rooms/{code}/join",
                    json={"nickname": "Bob"},
                    headers=hdr2,
                )
                self.assertEqual(joined.status_code, 200)
                j_data = joined.json()
                tok_b = j_data["player_token"]
                self.assertEqual(j_data["state"]["me"]["seat"], 1)

                # Host configures AI seats & starts game.
                cfg = client.patch(
                    f"/api/rooms/{code}/config",
                    json={"preset": "rule", "temperature": 0.5},
                    headers={**hdr1, "X-Player-Token": tok_a},
                )
                self.assertEqual(cfg.status_code, 200)

                started = client.post(
                    f"/api/rooms/{code}/start",
                    json={},
                    headers={**hdr1, "X-Player-Token": tok_a},
                )
                self.assertEqual(started.status_code, 200)
                self.assertTrue(app.state.room_manager.wait_for_ai_idle(code, timeout=5.0))

                # Single-use SSE tickets: bound to auth_user & consumed once.
                t_a = client.post(
                    f"/api/rooms/{code}/sse-ticket",
                    json={},
                    headers={**hdr1, "X-Player-Token": tok_a},
                ).json()["ticket"]
                t_b = client.post(
                    f"/api/rooms/{code}/sse-ticket",
                    json={},
                    headers={**hdr2, "X-Player-Token": tok_b},
                ).json()["ticket"]

                # Cross-user ticket consumption MUST fail (u2 trying to consume u1's ticket).
                wrong_user = client.get(f"/api/rooms/{code}/events?ticket={t_a}", headers=hdr2)
                self.assertEqual(wrong_user.status_code, 401)
                # Ticket was consumed/invalidated on attempt; issue fresh ticket for A.
                t_a = client.post(
                    f"/api/rooms/{code}/sse-ticket",
                    json={},
                    headers={**hdr1, "X-Player-Token": tok_a},
                ).json()["ticket"]

                with client.stream("GET", f"/api/rooms/{code}/events?ticket={t_a}", headers=hdr1) as s_a:
                    self.assertEqual(s_a.status_code, 200)
                    ev_a, view_a = _read_first_sse_event(s_a)
                    self.assertEqual(ev_a, "state")
                    self.assertEqual(view_a["me"]["seat"], 0)
                    self.assertIn("own_hand", view_a["game"])

                # Reusing consumed ticket MUST return 401.
                reused = client.get(f"/api/rooms/{code}/events?ticket={t_a}", headers=hdr1)
                self.assertEqual(reused.status_code, 401)

                with client.stream("GET", f"/api/rooms/{code}/events?ticket={t_b}", headers=hdr2) as s_b:
                    self.assertEqual(s_b.status_code, 200)
                    ev_b, view_b = _read_first_sse_event(s_b)
                    self.assertEqual(ev_b, "state")
                    self.assertEqual(view_b["me"]["seat"], 1)
                    self.assertIn("own_hand", view_b["game"])

                # Play full game over HTTP REST until finished.
                players = [(0, tok_a, hdr1), (1, tok_b, hdr2)]
                finished_view = None
                for _ in range(1500):
                    self.assertTrue(app.state.room_manager.wait_for_ai_idle(code, timeout=5.0))
                    st = client.get(
                        f"/api/rooms/{code}/state",
                        headers={**hdr1, "X-Player-Token": tok_a},
                    ).json()
                    if st["status"] == "finished":
                        finished_view = st
                        break
                    turn = st["game"]["current_turn_seat"]
                    for seat_idx, tok, hdr in players:
                        if seat_idx == turn:
                            pv = client.get(
                                f"/api/rooms/{code}/state",
                                headers={**hdr, "X-Player-Token": tok},
                            ).json()
                            act_id = pv["game"]["legal_actions"][0]["action_id"]
                            sub = client.post(
                                f"/api/rooms/{code}/action",
                                json={"action_id": act_id, "expected_version": pv["version"]},
                                headers={**hdr, "X-Player-Token": tok},
                            )
                            self.assertEqual(sub.status_code, 200)
                            break

                self.assertIsNotNone(finished_view)
                self.assertTrue(finished_view["game"]["saved_to_disk"])
                pre_rematch_version = finished_view["version"]

                # Host triggers rematch -> returns to lobby with strictly monotonic version.
                rem = client.post(
                    f"/api/rooms/{code}/rematch",
                    json={},
                    headers={**hdr1, "X-Player-Token": tok_a},
                )
                self.assertEqual(rem.status_code, 200)
                rem_data = rem.json()
                self.assertEqual(rem_data["status"], "lobby")
                self.assertGreater(rem_data["version"], pre_rematch_version)

            # Verify persisted JSONL record & deterministic replay.
            recs = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["human_seats"], [0, 1])
            self.assertEqual(recs[0]["pure_human_seats"], [0, 1])
            self.assertTrue(verify_replay_determinism(recs[0]["replay"], raise_on_error=True))

    def test_begin_shutdown_terminates_active_sse_stream_immediately(self):
        app = create_multiplayer_app(model_config=None, log_path=None, auth=None, ai_pace_ms=0)
        with TestClient(app) as client:
            created = client.post("/api/rooms", json={"nickname": "Alice"}).json()
            code = created["room_code"]
            tok = created["player_token"]
            ticket = client.post(
                f"/api/rooms/{code}/sse-ticket",
                json={},
                headers={"X-Player-Token": tok},
            ).json()["ticket"]

            t0 = time.monotonic()
            with client.stream("GET", f"/api/rooms/{code}/events?ticket={ticket}") as resp:
                self.assertEqual(resp.status_code, 200)
                lines_iter = resp.iter_lines()
                ev, _ = _read_first_sse_event_from_iter(lines_iter)
                self.assertEqual(ev, "state")

                # Trigger shutdown from background thread while SSE stream is open.
                threading.Timer(0.1, app.state.room_manager.begin_shutdown).start()
                tail_events = []
                for raw_line in lines_iter:
                    line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
                    if line.startswith("event:"):
                        tail_events.append(line[6:].strip())
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 3.0, "Active SSE stream hung on begin_shutdown()")
            self.assertIn("closed", tail_events)

    def test_cli_fail_closed_public_host_and_empty_env_vars(self):
        # Empty session secret falls back to 32-byte random secret (never b"").
        with patch.dict(os.environ, {"LIARS_UI_SESSION_SECRET": ""}, clear=False):
            sec = _resolve_session_secret()
            self.assertEqual(len(sec), 32)
        with patch.dict(os.environ, {"LIARS_UI_SESSION_SECRET": "short"}, clear=False):
            sec2 = _resolve_session_secret()
            self.assertEqual(len(sec2), 32)

        # Public non-loopback host without auth MUST fail closed.
        with patch.dict(os.environ, {"LIARS_UI_AUTH": ""}, clear=False):
            with self.assertRaises(SystemExit) as ctx:
                server_main(["--host", "0.0.0.0", "--port", "7860"])
            self.assertEqual(ctx.exception.code, 2)

        # Empty EnvironmentFile strings must NOT crash CLI parsing.
        empty_env = {
            "LIARS_MODEL_CONFIG": "",
            "LIARS_LOG_PATH": "",
            "LIARS_BUDGET_LIMIT_USD": "",
            "LIARS_SESSION_BUDGET_USD": "",
            "LIARS_UI_SESSION_SECRET": "",
            "LIARS_UI_AUTH": "demo:pass123",
        }
        with patch.dict(os.environ, empty_env, clear=False), patch(
            "liars_agent.ui.server.launch_multiplayer_server"
        ) as mock_launch:
            server_main(["--host", "0.0.0.0", "--port", "7860"])
            mock_launch.assert_called_once()
            kwargs = mock_launch.call_args.kwargs
            self.assertIsNone(kwargs["model_config"])
            self.assertIsNone(kwargs["budget_limit_override"])
            self.assertIsNone(kwargs["session_budget_usd"])
            self.assertEqual(kwargs["auth"], [("demo", "pass123")])

    def test_cold_start_lazy_ui_init_and_prewarm_no_deadlock_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            probe = "\n".join(
                [
                    "import sys, threading",
                    "from unittest.mock import patch",
                    "from liars_agent.ui.app import create_ui",
                    "# PEP 562 lazy export in ui/__init__.py MUST NOT eagerly import fastapi/pydantic/tinker",
                    "assert 'fastapi' not in sys.modules",
                    "assert 'pydantic.v1' not in sys.modules",
                    "assert 'tinker' not in sys.modules",
                    "assert 'gradio' not in sys.modules",
                    "from starlette.testclient import TestClient",
                    "from liars_agent.contracts import current_contract",
                    "import liars_agent.training.tinker_backend as tb",
                    "from liars_agent.ui.server import create_multiplayer_app",
                    "spawned = []",
                    "orig_start = threading.Thread.start",
                    "def tracked_start(self):",
                    "    if 'prewarm' in (self.name or '') or self._target.__name__ == '_warm':",
                    "        spawned.append(self)",
                    "    return orig_start(self)",
                    "worker_hits = []",
                    "def fake_tokenizer(self):",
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
                    "    app = create_multiplayer_app(cfg, log_path=None, prewarm=True)",
                    "    with TestClient(app) as client:",
                    "        resp = client.get('/api/health')",
                    "        assert resp.status_code == 200",
                    "        assert len(spawned) == 1, f'expected 1 prewarm thread, got {len(spawned)}'",
                    "        spawned[0].join(timeout=15.0)",
                    "        assert not spawned[0].is_alive(), 'prewarm thread hung'",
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
            proc = subprocess.run(
                [sys.executable, "-c", probe],
                capture_output=True,
                text=True,
                env=env,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}")
            self.assertNotIn("_DeadlockError", proc.stderr)


if __name__ == "__main__":
    unittest.main()
