"""FastAPI + SSE multiplayer server for Liar's Bar AI demo."""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import deque
from contextlib import asynccontextmanager
import hashlib
import hmac
import importlib
import json
import logging
import math
import os
from pathlib import Path
import secrets
import threading
import time
from typing import Any
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from liars_agent.ui.common import (
    DEFAULT_MULTIPLAYER_LOG_PATH,
    build_agent_by_spec,
    configured_agent_factory,
    parse_auth_credentials,
    validate_multiplayer_log_path,
)
from liars_agent.ui.rooms import (
    CHAT_RATE_LIMIT_MAX_EVENTS,
    CHAT_RATE_LIMIT_WINDOW_SEC,
    MAX_CHAT_MESSAGE_LEN,
    RoomAuthError,
    RoomError,
    RoomManager,
    RoomNotFoundError,
)

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
AUTH_COOKIE_NAME = "liars_auth"
AUTH_COOKIE_MAX_AGE_SEC = 24 * 3600
SSE_KEEPALIVE_SEC = 15.0
JANITOR_INTERVAL_SEC = 30.0
SECURITY_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; "
    "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
)


def _env_nonempty(name: str) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


def _env_optional_float(name: str) -> float | None:
    raw = _env_nonempty(name)
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a valid number, got {raw!r}.") from exc
    if not math.isfinite(value):
        raise ValueError(f"Environment variable {name} must be finite.")
    return value


def _is_loopback_host(host: str) -> bool:
    return host.strip().lower() in ("127.0.0.1", "localhost", "::1")


def _resolve_session_secret(raw_secret: str | None = None) -> bytes:
    candidate = raw_secret if raw_secret is not None else _env_nonempty("LIARS_UI_SESSION_SECRET")
    if candidate:
        encoded = candidate.encode("utf-8")
        if len(encoded) >= 16:
            return encoded
        logger.warning(
            "LIARS_UI_SESSION_SECRET is shorter than 16 bytes; using ephemeral random secret instead."
        )
    return secrets.token_bytes(32)


def _password_fingerprint(secret: bytes, username: str, password: str) -> str:
    msg = f"pw:{username}:{password}".encode("utf-8")
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()[:16]


def _sign_auth_cookie(secret: bytes, username: str, password: str, *, ttl_sec: int = AUTH_COOKIE_MAX_AGE_SEC) -> str:
    payload = {
        "u": username,
        "exp": int(time.time()) + int(ttl_sec),
        "fp": _password_fingerprint(secret, username, password),
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii")
    sig = hmac.new(secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def _verify_auth_cookie(
    cookie_val: str | None,
    secret: bytes,
    auth_pairs: list[tuple[str, str]],
) -> str | None:
    if not cookie_val or "." not in cookie_val:
        return None
    b64, sig = cookie_val.rsplit(".", 1)
    expected_sig = hmac.new(secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return None
    try:
        padded = b64 + "=" * (-len(b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    exp = payload.get("exp")
    user = payload.get("u")
    fp = payload.get("fp")
    if not isinstance(exp, int) or exp <= int(time.time()):
        return None
    if not isinstance(user, str) or not isinstance(fp, str):
        return None
    for pair_user, pair_pass in auth_pairs:
        if hmac.compare_digest(pair_user, user):
            expected_fp = _password_fingerprint(secret, pair_user, pair_pass)
            if hmac.compare_digest(expected_fp, fp):
                return pair_user
    return None


def _verify_basic_auth_header(
    header_val: str | None,
    auth_pairs: list[tuple[str, str]],
) -> str | None:
    if not header_val or not header_val.startswith("Basic "):
        return None
    try:
        decoded = base64.b64decode(header_val[6:].strip()).decode("utf-8")
    except Exception:
        return None
    if ":" not in decoded:
        return None
    user, password = decoded.split(":", 1)
    for pair_user, pair_pass in auth_pairs:
        if hmac.compare_digest(pair_user, user) and hmac.compare_digest(pair_pass, password):
            return pair_user
    return None


class SlidingWindowRateLimiter:
    """Bounded per-IP sliding window limiter (strictly keyed on request.client.host)."""

    def __init__(self, *, max_events: int, window_sec: float, max_keys: int = 4096) -> None:
        self.max_events = max(1, int(max_events))
        self.window_sec = max(1.0, float(window_sec))
        self.max_keys = max(64, int(max_keys))
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self.window_sec
        empty_keys = []
        for key, dq in self._buckets.items():
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if not dq:
                empty_keys.append(key)
        for key in empty_keys:
            self._buckets.pop(key, None)
        while len(self._buckets) >= self.max_keys:
            oldest_key = next(iter(self._buckets))
            self._buckets.pop(oldest_key, None)

    def is_limited(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_sec
        with self._lock:
            dq = self._buckets.get(key)
            if not dq:
                return False
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if not dq:
                self._buckets.pop(key, None)
                return False
            return len(dq) >= self.max_events

    def record(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_sec
        with self._lock:
            if len(self._buckets) >= self.max_keys and key not in self._buckets:
                self._prune_locked(now)
            dq = self._buckets.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            dq.append(now)

    def check_and_record(self, key: str) -> bool:
        """Return True if allowed (and records the event); False if rate-limited."""
        now = time.monotonic()
        cutoff = now - self.window_sec
        with self._lock:
            if len(self._buckets) >= self.max_keys and key not in self._buckets:
                self._prune_locked(now)
            dq = self._buckets.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_events:
                return False
            dq.append(now)
            return True


def _client_ip(request: Request) -> str:
    return request.client.host if request.client and request.client.host else "unknown"


# ---- Pydantic Request Schemas ----


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=1, max_length=256)


class CreateRoomRequest(BaseModel):
    nickname: str = Field(..., min_length=1, max_length=32)
    room_password: str | None = Field(default=None, max_length=64)


class JoinRoomRequest(BaseModel):
    nickname: str | None = Field(default=None, max_length=32)
    room_password: str | None = Field(default=None, max_length=64)
    player_token: str | None = Field(default=None, max_length=128)


class SeatTargetRequest(BaseModel):
    seat: int = Field(..., ge=0, le=3)


class UpdateConfigRequest(BaseModel):
    seat_ai_specs: dict[int, str] | None = None
    seat_locked_ai: dict[int, bool] | None = None
    preset: str | None = None
    temperature: float | None = None
    randomize_seats: bool | None = None
    takeover_ai_spec: str | None = None


class SubmitActionRequest(BaseModel):
    action_id: str = Field(..., min_length=1, max_length=32)
    expected_version: int | None = None


class SendChatRequest(BaseModel):
    text: str = Field(..., max_length=MAX_CHAT_MESSAGE_LEN * 4)


def _format_sse(event_name: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return f"event: {event_name}\ndata: {data}\n\n"


def create_multiplayer_app(
    model_config: dict[str, Any] | None = None,
    *,
    log_path: str | Path | None = DEFAULT_MULTIPLAYER_LOG_PATH,
    auth: list[tuple[str, str]] | None = None,
    session_secret: str | None = None,
    prewarm: bool = False,
    max_rooms: int = 16,
    max_concurrent_ai: int = 8,
    budget_limit_override: float | None = None,
    session_budget_usd: float | None = None,
    ai_pace_ms: int = 450,
    host_transfer_grace_sec: float = 45.0,
    empty_room_ttl_sec: float = 900.0,
    idle_room_ttl_sec: float = 3600.0,
    agent_factory_override: Any = None,
    login_rate_limit: int = 20,
    create_room_rate_limit: int = 10,
    join_fail_rate_limit: int = 30,
    chat_rate_limit_max: int = CHAT_RATE_LIMIT_MAX_EVENTS,
    chat_rate_limit_window_sec: float = CHAT_RATE_LIMIT_WINDOW_SEC,
    sse_keepalive_sec: float = SSE_KEEPALIVE_SEC,
) -> FastAPI:
    """Build the FastAPI multiplayer application without binding a socket."""
    validated_log_path = validate_multiplayer_log_path(log_path) if log_path is not None else None
    config = dict(model_config or {})

    if agent_factory_override is not None:
        agent_factory = agent_factory_override
    elif config:
        agent_factory = configured_agent_factory(
            config,
            prewarm=False,
            budget_limit_override=budget_limit_override,
            session_budget_usd=session_budget_usd,
        )
    else:
        agent_factory = build_agent_by_spec

    manager = RoomManager(
        agent_factory=agent_factory,
        model_config=config,
        log_path=validated_log_path,
        max_rooms=max_rooms,
        max_concurrent_ai=max_concurrent_ai,
        ai_pace_ms=ai_pace_ms,
        host_transfer_grace_sec=host_transfer_grace_sec,
        empty_room_ttl_sec=empty_room_ttl_sec,
        idle_room_ttl_sec=idle_room_ttl_sec,
        chat_rate_limit_max=chat_rate_limit_max,
        chat_rate_limit_window_sec=chat_rate_limit_window_sec,
    )

    auth_pairs = list(auth) if auth else None
    cookie_secret = _resolve_session_secret(session_secret)
    login_fail_limiter = SlidingWindowRateLimiter(max_events=login_rate_limit, window_sec=300.0)
    create_room_limiter = SlidingWindowRateLimiter(max_events=create_room_rate_limit, window_sec=60.0)
    join_fail_limiter = SlidingWindowRateLimiter(max_events=join_fail_rate_limit, window_sec=300.0)

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI):
        janitor_task: asyncio.Task[None] | None = None
        if prewarm and hasattr(agent_factory, "start_prewarm"):
            agent_factory.start_prewarm()

        async def _janitor_loop() -> None:
            while True:
                await asyncio.sleep(JANITOR_INTERVAL_SEC)
                try:
                    manager.cleanup_expired_rooms()
                except Exception:
                    logger.exception("Room janitor sweep failed")

        janitor_task = asyncio.create_task(_janitor_loop())
        try:
            yield
        finally:
            if janitor_task is not None:
                janitor_task.cancel()
                try:
                    await janitor_task
                except asyncio.CancelledError:
                    pass
            manager.shutdown()

    app = FastAPI(title="Liar's Bar AI Multiplayer Demo", lifespan=lifespan)
    app.state.room_manager = manager
    app.state.agent_factory = agent_factory
    app.state.auth_enabled = bool(auth_pairs)

    @app.exception_handler(RoomError)
    async def _handle_room_error(_request: Request, exc: RoomError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": str(exc), "code": exc.code},
        )

    @app.middleware("http")
    async def _security_middleware(request: Request, call_next):
        if request.url.path.startswith("/api/") and request.method in ("POST", "PATCH", "PUT", "DELETE"):
            origin = request.headers.get("origin")
            if origin:
                parsed = urlparse(origin)
                req_host = request.headers.get("host", "")
                if not parsed.netloc or parsed.netloc.lower() != req_host.lower():
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "跨源写请求已被拒绝。", "code": "csrf_origin_mismatch"},
                    )
            ctype = request.headers.get("content-type", "")
            if not ctype.lower().startswith("application/json"):
                return JSONResponse(
                    status_code=415,
                    content={"detail": "写接口要求 Content-Type: application/json。", "code": "unsupported_media_type"},
                )

        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", SECURITY_CSP)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    def _resolve_authenticated_user(request: Request) -> str | None:
        if not auth_pairs:
            return None
        auth_header = request.headers.get("authorization")
        if auth_header:
            return _verify_basic_auth_header(auth_header, auth_pairs)
        return _verify_auth_cookie(
            request.cookies.get(AUTH_COOKIE_NAME), cookie_secret, auth_pairs
        )

    def require_site_auth(request: Request) -> str | None:
        if not auth_pairs:
            return None
        user = _resolve_authenticated_user(request)
        if user is None:
            raise HTTPException(status_code=401, detail="请先登录访问口令。")
        return user

    # ---- Static & Health ----

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend assets missing.")
        return FileResponse(
            index_file,
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/health")
    async def health():
        # Strictly zero side effects: never triggers TinkerBackend initialization or ledger reads.
        return {
            "status": "ok",
            "rooms_active": manager.active_room_count(),
            "max_rooms": manager.max_rooms,
            "auth_required": bool(auth_pairs),
            "model_mode": config.get("method_version") or "rule_only",
            "logging_enabled": validated_log_path is not None,
        }

    # ---- Auth ----

    @app.get("/api/auth/status")
    async def auth_status(request: Request):
        user = _resolve_authenticated_user(request)
        return {
            "auth_required": bool(auth_pairs),
            "authenticated": (not auth_pairs) or (user is not None),
            "username": user,
        }

    @app.post("/api/auth/login")
    async def auth_login(body: LoginRequest, request: Request, response: Response):
        if not auth_pairs:
            return {"authenticated": True, "username": None}
        ip = _client_ip(request)
        if login_fail_limiter.is_limited(ip):
            raise HTTPException(status_code=429, detail="登录失败次数过多，请稍后再试。")
        matched: tuple[str, str] | None = None
        for pair_user, pair_pass in auth_pairs:
            if hmac.compare_digest(pair_user, body.username.strip()) and hmac.compare_digest(
                pair_pass, body.password
            ):
                matched = (pair_user, pair_pass)
                break
        if matched is None:
            login_fail_limiter.record(ip)
            raise HTTPException(status_code=401, detail="账号或密码错误。")
        token = _sign_auth_cookie(cookie_secret, matched[0], matched[1])
        response.set_cookie(
            key=AUTH_COOKIE_NAME,
            value=token,
            max_age=AUTH_COOKIE_MAX_AGE_SEC,
            httponly=True,
            samesite="lax",
            secure=(request.url.scheme == "https"),
            path="/",
        )
        return {"authenticated": True, "username": matched[0]}

    @app.post("/api/auth/logout")
    async def auth_logout(response: Response, _user: str | None = Depends(require_site_auth)):
        response.delete_cookie(key=AUTH_COOKIE_NAME, path="/")
        return {"authenticated": False}

    # ---- Options & Rooms ----

    @app.get("/api/options")
    async def options(_user: str | None = Depends(require_site_auth)):
        return manager.options_payload()

    @app.post("/api/rooms")
    async def create_room(
        body: CreateRoomRequest,
        request: Request,
        auth_user: str | None = Depends(require_site_auth),
    ):
        ip = _client_ip(request)
        if not create_room_limiter.check_and_record(ip):
            raise HTTPException(status_code=429, detail="创建房间过于频繁，请稍后再试。")
        return manager.create_room(
            body.nickname,
            room_password=body.room_password,
            auth_user=auth_user,
        )

    @app.post("/api/rooms/{code}/join")
    async def join_room(
        code: str,
        body: JoinRoomRequest,
        request: Request,
        auth_user: str | None = Depends(require_site_auth),
    ):
        ip = _client_ip(request)
        if join_fail_limiter.is_limited(ip):
            raise HTTPException(status_code=429, detail="加入房间失败次数过多，请稍后再试。")
        try:
            return manager.join_room(
                code,
                nickname=body.nickname,
                room_password=body.room_password,
                reconnect_token=body.player_token,
                auth_user=auth_user,
            )
        except (RoomNotFoundError, RoomAuthError):
            join_fail_limiter.record(ip)
            raise

    @app.get("/api/rooms/{code}/state")
    async def room_state(
        code: str,
        _user: str | None = Depends(require_site_auth),
        x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
    ):
        room = manager.get_room(code)
        return room.get_player_view(x_player_token)

    @app.post("/api/rooms/{code}/sse-ticket")
    async def issue_sse_ticket(
        code: str,
        auth_user: str | None = Depends(require_site_auth),
        x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
    ):
        room = manager.get_room(code)
        ticket = room.issue_sse_ticket(x_player_token, auth_user=auth_user)
        return {"ticket": ticket}

    @app.get("/api/rooms/{code}/events")
    async def room_events(
        code: str,
        request: Request,
        ticket: str = Query(..., min_length=1),
        auth_user: str | None = Depends(require_site_auth),
    ):
        room = manager.get_room(code)
        player_id = room.consume_sse_ticket(ticket, auth_user=auth_user)
        loop = asyncio.get_running_loop()
        sub, initial_view = room.subscribe_sse(player_id, loop)

        async def _event_stream():
            try:
                yield _format_sse("state", initial_view)
                while True:
                    try:
                        item = await asyncio.wait_for(sub.queue.get(), timeout=sse_keepalive_sec)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            break
                        yield ": ping\n\n"
                        continue
                    if item is None:
                        break
                    ev_name = item.get("event", "state")
                    payload = item["data"] if "data" in item else item
                    yield _format_sse(ev_name, payload)
            finally:
                room.unsubscribe_sse(sub)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/rooms/{code}/seat")
    async def switch_seat(
        code: str,
        body: SeatTargetRequest,
        _user: str | None = Depends(require_site_auth),
        x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
    ):
        room = manager.get_room(code)
        return room.switch_seat(x_player_token, body.seat)

    @app.patch("/api/rooms/{code}/config")
    async def update_config(
        code: str,
        body: UpdateConfigRequest,
        _user: str | None = Depends(require_site_auth),
        x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
    ):
        room = manager.get_room(code)
        return room.update_config(
            x_player_token,
            seat_ai_specs=body.seat_ai_specs,
            seat_locked_ai=body.seat_locked_ai,
            preset=body.preset,
            temperature=body.temperature,
            randomize_seats=body.randomize_seats,
            takeover_ai_spec=body.takeover_ai_spec,
        )

    @app.post("/api/rooms/{code}/kick")
    async def kick_seat(
        code: str,
        body: SeatTargetRequest,
        _user: str | None = Depends(require_site_auth),
        x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
    ):
        room = manager.get_room(code)
        return room.kick_seat(x_player_token, body.seat)

    @app.post("/api/rooms/{code}/start")
    async def start_game(
        code: str,
        _user: str | None = Depends(require_site_auth),
        x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
    ):
        room = manager.get_room(code)
        return room.start_game(x_player_token)

    @app.post("/api/rooms/{code}/action")
    async def submit_action(
        code: str,
        body: SubmitActionRequest,
        _user: str | None = Depends(require_site_auth),
        x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
    ):
        room = manager.get_room(code)
        return room.submit_action(
            x_player_token,
            body.action_id,
            expected_version=body.expected_version,
        )

    @app.post("/api/rooms/{code}/resume-ai")
    async def resume_ai(
        code: str,
        _user: str | None = Depends(require_site_auth),
        x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
    ):
        room = manager.get_room(code)
        return room.resume_ai(x_player_token)

    @app.post("/api/rooms/{code}/takeover")
    async def takeover_seat(
        code: str,
        body: SeatTargetRequest,
        _user: str | None = Depends(require_site_auth),
        x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
    ):
        view, closed = manager.takeover_seat(code, x_player_token, body.seat)
        return {"room_closed": closed, "state": view}

    @app.post("/api/rooms/{code}/claim-host")
    async def claim_host(
        code: str,
        _user: str | None = Depends(require_site_auth),
        x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
    ):
        room = manager.get_room(code)
        return room.claim_host(x_player_token)

    @app.post("/api/rooms/{code}/rematch")
    async def rematch(
        code: str,
        _user: str | None = Depends(require_site_auth),
        x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
    ):
        room = manager.get_room(code)
        return room.rematch(x_player_token)

    @app.post("/api/rooms/{code}/chat")
    async def send_chat(
        code: str,
        body: SendChatRequest,
        _user: str | None = Depends(require_site_auth),
        x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
    ):
        room = manager.get_room(code)
        message = room.send_chat(x_player_token, body.text)
        return {"message": message}

    @app.post("/api/rooms/{code}/leave")
    async def leave_room(
        code: str,
        _user: str | None = Depends(require_site_auth),
        x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
    ):
        closed = manager.leave_room(code, x_player_token)
        return {"left": True, "room_closed": closed}

    return app


def launch_multiplayer_server(
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    model_config: dict[str, Any] | None = None,
    log_path: str | Path | None = DEFAULT_MULTIPLAYER_LOG_PATH,
    auth: list[tuple[str, str]] | None = None,
    prewarm: bool = True,
    max_rooms: int = 16,
    max_concurrent_ai: int = 8,
    budget_limit_override: float | None = None,
    session_budget_usd: float | None = None,
    ai_pace_ms: int = 450,
) -> None:
    """Start single-worker Uvicorn server with immediate SSE shutdown hook on SIGTERM/SIGINT."""
    import uvicorn

    for mod_name in ("uvicorn.lifespan.on", "uvicorn.protocols.http.h11_impl"):
        try:
            importlib.import_module(mod_name)
        except Exception:
            pass

    app = create_multiplayer_app(
        model_config,
        log_path=log_path,
        auth=auth,
        prewarm=prewarm,
        max_rooms=max_rooms,
        max_concurrent_ai=max_concurrent_ai,
        budget_limit_override=budget_limit_override,
        session_budget_usd=session_budget_usd,
        ai_pace_ms=ai_pace_ms,
    )

    class _GracefulMultiplayerUvicornServer(uvicorn.Server):
        def __init__(self, uv_config: uvicorn.Config, room_manager: RoomManager) -> None:
            super().__init__(uv_config)
            self._room_manager = room_manager

        def handle_exit(self, sig: int, frame: Any) -> None:
            # Avoid acquiring room/manager locks directly inside POSIX signal frame.
            threading.Thread(target=self._room_manager.begin_shutdown, daemon=True).start()
            super().handle_exit(sig, frame)

    uv_config = uvicorn.Config(
        app,
        host=host,
        port=int(port),
        workers=1,
        timeout_graceful_shutdown=5,
    )
    server = _GracefulMultiplayerUvicornServer(uv_config, app.state.room_manager)
    server.run()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch Liar's Bar AI Multiplayer WebUI Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--model-config",
        default=None,
        help="Pipeline-generated model/checkpoint YAML (defaults to LIARS_MODEL_CONFIG env var)",
    )
    parser.add_argument(
        "--log-path",
        default=None,
        help=(
            "JSONL file to auto-save completed multiplayer games "
            f"(defaults to LIARS_LOG_PATH or {DEFAULT_MULTIPLAYER_LOG_PATH})"
        ),
    )
    parser.add_argument("--no-log", action="store_true", help="Disable automatic game log saving")
    parser.add_argument(
        "--auth",
        default=None,
        help="Site auth credentials `user:pass` (comma-separated); defaults to LIARS_UI_AUTH env var",
    )
    parser.add_argument(
        "--allow-anonymous",
        action="store_true",
        help="Explicitly allow non-loopback host without --auth (not recommended when a paid API is attached)",
    )
    parser.add_argument("--max-rooms", type=int, default=16, help="Maximum concurrent rooms")
    parser.add_argument(
        "--max-concurrent-ai", type=int, default=8, help="Threadpool size for parallel AI inference"
    )
    parser.add_argument(
        "--budget-limit-usd",
        type=float,
        default=None,
        help="Optional stricter global cumulative ledger limit (defaults to LIARS_BUDGET_LIMIT_USD)",
    )
    parser.add_argument(
        "--session-budget-usd",
        type=float,
        default=None,
        help="Recommended: incremental LLM spend cap for this server run (defaults to LIARS_SESSION_BUDGET_USD)",
    )
    parser.add_argument(
        "--ai-pace-ms",
        type=int,
        default=450,
        help="Minimum visual pacing interval per AI turn in milliseconds (0 to disable)",
    )
    parser.add_argument("--no-prewarm", action="store_true", help="Disable background model prewarm")
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    raw_model_cfg = (args.model_config or "").strip() or _env_nonempty("LIARS_MODEL_CONFIG")
    config = None
    if raw_model_cfg:
        import yaml

        cfg_path = Path(raw_model_cfg)
        if not cfg_path.is_file():
            parser.error(f"--model-config file not found: {cfg_path}")
        config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    raw_log_path = (args.log_path or "").strip() or _env_nonempty("LIARS_LOG_PATH")
    if args.no_log:
        log_path: Path | None = None
    else:
        log_path = Path(raw_log_path) if raw_log_path else DEFAULT_MULTIPLAYER_LOG_PATH
        try:
            validate_multiplayer_log_path(log_path)
        except ValueError as exc:
            parser.error(str(exc))

    raw_auth = args.auth if args.auth is not None else _env_nonempty("LIARS_UI_AUTH")
    try:
        auth_pairs = parse_auth_credentials(raw_auth)
    except ValueError as exc:
        parser.error(str(exc))

    if not _is_loopback_host(args.host) and not auth_pairs and not args.allow_anonymous:
        parser.error(
            f"Binding non-loopback host {args.host!r} requires --auth user:pass (or LIARS_UI_AUTH) "
            "unless --allow-anonymous is explicitly set."
        )

    try:
        budget_limit_override = (
            args.budget_limit_usd
            if args.budget_limit_usd is not None
            else _env_optional_float("LIARS_BUDGET_LIMIT_USD")
        )
        session_budget_usd = (
            args.session_budget_usd
            if args.session_budget_usd is not None
            else _env_optional_float("LIARS_SESSION_BUDGET_USD")
        )
    except ValueError as exc:
        parser.error(str(exc))

    if budget_limit_override is not None and (
        not math.isfinite(budget_limit_override) or not (0.0 < budget_limit_override <= 5000.0)
    ):
        parser.error("--budget-limit-usd must be finite and in (0, 5000].")
    if session_budget_usd is not None and (
        not math.isfinite(session_budget_usd) or session_budget_usd <= 0.0
    ):
        parser.error("--session-budget-usd must be finite and > 0.")

    if config and budget_limit_override is not None:
        ledger_path = Path(str(config.get("budget_path", "")))
        if ledger_path.is_file():
            try:
                from liars_agent.training.tinker_backend import BudgetLedger

                snap = BudgetLedger(ledger_path, limit_usd=5000.0).snapshot()
                if snap["estimated_cost_usd"] >= budget_limit_override:
                    logger.warning(
                        "Ledger %s already has cumulative spend $%.2f >= --budget-limit-usd $%.2f; "
                        "consider using --session-budget-usd for incremental demo caps.",
                        ledger_path,
                        snap["estimated_cost_usd"],
                        budget_limit_override,
                    )
            except Exception:
                pass

    launch_multiplayer_server(
        host=args.host,
        port=args.port,
        model_config=config,
        log_path=log_path,
        auth=auth_pairs,
        prewarm=not args.no_prewarm,
        max_rooms=args.max_rooms,
        max_concurrent_ai=args.max_concurrent_ai,
        budget_limit_override=budget_limit_override,
        session_budget_usd=session_budget_usd,
        ai_pace_ms=args.ai_pace_ms,
    )


if __name__ == "__main__":
    main()
