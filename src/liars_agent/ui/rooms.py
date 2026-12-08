"""Thread-safe multiplayer room & game state machine for Liar's Bar (1-4 humans + AI).

Architecture invariants:
1. Strict one-way lock order: RoomManager._lock -> release -> GameRoom._lock.
   GameRoom NEVER acquires RoomManager._lock (eliminates AB-BA deadlocks).
2. Single-flight, single-step AI scheduling: each threadpool task executes at most
   one AI decision outside GameRoom._lock, re-verifies (not closed, game_id,
   turn_epoch, seat) under lock, and schedules the next step if needed.
3. Zero-human stop-bleeding: if all non-left humans leave or are taken over
   mid-game, the room aborts immediately without burning LLM calls or writing an
   incomplete replay.
4. Strict allowlist seat projection: build_player_view() only calls
   engine.get_observation(my_seat) and never exposes other hands, fatal chambers,
   pending actual cards, game_seed, step_truth_logs, player tokens, or v6 hidden
   blind-box persona IDs.
"""

from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import hmac
import logging
import math
from pathlib import Path
import random
import re
import secrets
import threading
import time
from typing import Any, Literal
from uuid import uuid4

from liars_agent.agents.base import BaseAgent, describe_action, public_opponent_profile
from liars_agent.engine.replay import GameReplayBundle, verify_replay_determinism
from liars_agent.engine.state import LiarsBarEngine, _derive_seed
from liars_agent.engine.types import AgentDecisionRecord
from liars_agent.evaluation.metrics import compute_behavioral_profile
from liars_agent.ui.common import (
    DEFAULT_MULTIPLAYER_LOG_PATH,
    MODEL_MODES,
    AgentFactory,
    _HumanPlayer,
    agent_label,
    append_game_log,
    assign_blind_box_personas_to_agents,
    build_agent_by_spec,
    extract_v6_persona_chains,
    resolve_ai_preset,
    resolve_available_ai_choices,
    resolve_default_ai_seats,
    resolve_default_temperature,
)

logger = logging.getLogger(__name__)

RoomStatus = Literal["lobby", "playing", "paused_ai", "finished"]
ROOM_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
ROOM_CODE_LENGTH = 6
MAX_NICKNAME_LEN = 20
MAX_SSE_QUEUE_SIZE = 32
MAX_STREAMS_PER_PLAYER = 4
MAX_TICKETS_PER_PLAYER = 8
SSE_TICKET_TTL_SEC = 30.0
DEFAULT_HOST_TRANSFER_GRACE_SEC = 45.0
DEFAULT_EMPTY_ROOM_TTL_SEC = 900.0
DEFAULT_IDLE_ROOM_TTL_SEC = 3600.0
SCHEMA_VERSION = "multiplayer_ui_game_v1"
MAX_CHAT_HISTORY = 100
MAX_CHAT_MESSAGE_LEN = 200
CHAT_RATE_LIMIT_MAX_EVENTS = 8
CHAT_RATE_LIMIT_WINDOW_SEC = 10.0
_TERMINATION_EVENTS = frozenset({"kicked", "taken_over", "left", "closed"})
_CHAT_WS_RE = re.compile(r"[\r\n\t\u2028\u2029]+")
_CHAT_CTRL_RE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u200e\u200f\u061c\u202a-\u202e\u2066-\u2069]"
)


class RoomError(Exception):
    """Domain error mapped cleanly to HTTP status codes by the web server."""

    def __init__(self, message: str, *, status_code: int = 400, code: str = "room_error") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class RoomNotFoundError(RoomError):
    def __init__(self, message: str = "房间不存在或已关闭。") -> None:
        super().__init__(message, status_code=404, code="room_not_found")


class RoomAuthError(RoomError):
    def __init__(self, message: str = "玩家身份校验失败。", *, code: str = "invalid_token") -> None:
        super().__init__(message, status_code=401, code=code)


class RoomForbiddenError(RoomError):
    def __init__(self, message: str = "无权执行此操作。", *, code: str = "forbidden") -> None:
        super().__init__(message, status_code=403, code=code)


class RoomConflictError(RoomError):
    def __init__(self, message: str, *, code: str = "conflict") -> None:
        super().__init__(message, status_code=409, code=code)


class RoomValidationError(RoomError):
    def __init__(self, message: str, *, code: str = "invalid_input") -> None:
        super().__init__(message, status_code=400, code=code)


class RoomRateLimitError(RoomError):
    def __init__(
        self,
        message: str = "发言过于频繁，请稍后再试。",
        *,
        code: str = "chat_rate_limited",
    ) -> None:
        super().__init__(message, status_code=429, code=code)


def _hash_secret(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _normalize_nickname(raw: str) -> str:
    text = " ".join(str(raw or "").strip().split())
    if not text:
        raise RoomValidationError("请输入玩家昵称。")
    if len(text) > MAX_NICKNAME_LEN:
        text = text[:MAX_NICKNAME_LEN].strip()
    if not text:
        raise RoomValidationError("请输入有效的玩家昵称。")
    return text


def _normalize_room_code(raw: str) -> str:
    code = str(raw or "").strip().upper()
    if len(code) != ROOM_CODE_LENGTH or any(ch not in ROOM_CODE_ALPHABET for ch in code):
        raise RoomNotFoundError("房间码格式无效或房间不存在。")
    return code


def _normalize_chat_text(raw: Any) -> str:
    if not isinstance(raw, str):
        raise RoomValidationError("消息内容必须是文本。", code="empty_chat_message")
    collapsed = _CHAT_WS_RE.sub(" ", raw)
    cleaned = _CHAT_CTRL_RE.sub("", collapsed).strip()
    if not cleaned:
        raise RoomValidationError("消息内容不能为空。", code="empty_chat_message")
    if len(cleaned) > MAX_CHAT_MESSAGE_LEN:
        raise RoomValidationError(
            f"消息长度不能超过 {MAX_CHAT_MESSAGE_LEN} 字。",
            code="chat_too_long",
        )
    return cleaned


def _sanitize_ai_error(exc: Exception, seat: int) -> str:
    name = type(exc).__name__
    if name == "BudgetExceededError":
        return f"Seat {seat} AI 推理暂停：已达到本服务预设预算上限，请联系管理员调整预算后重试。"
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return f"Seat {seat} AI 推理服务连接超时或波动，已保留当前进度，可点击「继续 AI 回合」重试。"
    return f"Seat {seat} AI 推理暂时异常（{name}），已保留当前进度，可点击「继续 AI 回合」重试。"


def _sanitize_save_error(exc: Exception) -> str:
    return f"本地对局保存失败（{type(exc).__name__}），请检查服务端磁盘日志。"


def _pop_oldest_event(buf: list[dict[str, Any] | None], predicate) -> bool:
    for idx, entry in enumerate(buf):
        if entry is not None and predicate(entry):
            buf.pop(idx)
            return True
    return False


def _enqueue_latest(queue: asyncio.Queue[dict[str, Any] | None], item: dict[str, Any] | None) -> None:
    """Threadsafe priority-aware queue push preserving state snapshots & shutdown sentinels."""
    buf: list[dict[str, Any] | None] = []
    while not queue.empty():
        try:
            buf.append(queue.get_nowait())
        except asyncio.QueueEmpty:
            break

    # Once a shutdown sentinel (None) is queued, never enqueue anything after it.
    if any(entry is None for entry in buf):
        for entry in buf:
            try:
                queue.put_nowait(entry)
            except asyncio.QueueFull:
                break
        return

    cap = queue.maxsize
    has_cap = cap > 0

    if item is None:
        buf = [
            entry
            for entry in buf
            if entry is not None and entry.get("event") in _TERMINATION_EVENTS
        ]
        if has_cap:
            max_terms = max(0, cap - 1)
            if max_terms == 0:
                buf = []
            elif len(buf) > max_terms:
                buf = buf[-max_terms:]
        buf.append(None)
    else:
        ev = item.get("event", "state")
        has_termination = any(
            entry is not None and entry.get("event") in _TERMINATION_EVENTS for entry in buf
        )
        if ev in _TERMINATION_EVENTS:
            if has_cap:
                while len(buf) >= cap:
                    if _pop_oldest_event(buf, lambda e: e.get("event") == "chat"):
                        continue
                    if _pop_oldest_event(buf, lambda e: e.get("event", "state") == "state"):
                        continue
                    buf.pop(0)
            buf.append(item)
        elif has_termination:
            # Drop post-termination state/chat frames interleaved before None sentinel.
            pass
        elif ev == "state":
            buf = [
                entry
                for entry in buf
                if entry is None or entry.get("event", "state") != "state"
            ]
            if has_cap:
                while len(buf) >= cap:
                    if not _pop_oldest_event(buf, lambda e: e.get("event") == "chat"):
                        break
            if not has_cap or len(buf) < cap:
                buf.append(item)
        elif ev == "chat":
            if has_cap and len(buf) >= cap:
                if _pop_oldest_event(buf, lambda e: e.get("event") == "chat"):
                    buf.append(item)
                # Else queue is full of higher-priority state/termination items; drop incoming chat.
            else:
                buf.append(item)
        else:
            if has_cap and len(buf) >= cap:
                if not _pop_oldest_event(buf, lambda e: e.get("event") == "chat"):
                    buf.pop(0)
            buf.append(item)

    for entry in buf:
        try:
            queue.put_nowait(entry)
        except asyncio.QueueFull:
            break


@dataclass
class _Subscriber:
    sub_id: str
    player_id: str
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[dict[str, Any] | None]


@dataclass
class _SseTicket:
    ticket: str
    player_id: str
    auth_user: str | None
    expires_at: float


ChatKind = Literal["user", "system"]


@dataclass(frozen=True)
class ChatMessage:
    seq: int
    kind: ChatKind
    text: str
    created_at: str
    sender_player_id: str | None = None
    sender_seat: int | None = None
    sender_name: str | None = None
    sender_alive: bool | None = None


@dataclass
class RoomMember:
    player_id: str
    token_hash: str
    nickname: str
    auth_user: str | None
    seat: int
    active_streams: int = 0
    disconnected_at: float | None = None
    last_seen_at: float = field(default_factory=time.monotonic)
    chat_timestamps: deque[float] = field(default_factory=deque)


@dataclass
class SeatSlot:
    seat: int
    ai_spec: str
    locked_ai: bool = False
    occupant_id: str | None = None


@dataclass
class SeatRuntimeInfo:
    seat: int
    initial_kind: Literal["human", "ai"]
    final_kind: Literal["human", "ai"]
    initial_player_id: str | None
    initial_nickname: str | None
    auth_user: str | None
    initial_agent_spec: str
    final_agent_spec: str
    taken_over_at_step: int | None = None
    ai_steps_after_takeover: int = 0
    v6_initial_persona: str | None = None


@dataclass
class TakeoverEvent:
    step_index: int
    round_id: int
    step_id: int
    seat: int
    previous_nickname: str
    new_agent_spec: str
    reason: str
    at: str
    ai_steps_after_takeover: int = 0


class GameRoom:
    """One 4-seat multiplayer table supporting 1-4 humans + AI opponents."""

    def __init__(
        self,
        room_code: str,
        *,
        agent_factory: AgentFactory,
        allowed_ai_choices: list[str],
        default_ai_seats: tuple[str, str, str],
        default_temperature: float,
        model_config: dict[str, Any] | None,
        executor: ThreadPoolExecutor,
        log_path: Path | None,
        room_password: str | None = None,
        ai_pace_ms: int = 450,
        host_transfer_grace_sec: float = DEFAULT_HOST_TRANSFER_GRACE_SEC,
        chat_rate_limit_max: int = CHAT_RATE_LIMIT_MAX_EVENTS,
        chat_rate_limit_window_sec: float = CHAT_RATE_LIMIT_WINDOW_SEC,
    ) -> None:
        self.room_code = room_code
        self.agent_factory = agent_factory
        self.allowed_ai_choices = list(allowed_ai_choices)
        self.model_config = dict(model_config or {})
        self._executor = executor
        self.log_path = log_path
        self.ai_pace_ms = max(0, int(ai_pace_ms))
        self.host_transfer_grace_sec = max(0.0, float(host_transfer_grace_sec))
        self.chat_rate_limit_max = max(1, int(chat_rate_limit_max))
        self.chat_rate_limit_window_sec = max(0.01, float(chat_rate_limit_window_sec))

        self._lock = threading.RLock()
        self._idle_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()

        self.status: RoomStatus = "lobby"
        self.closed: bool = False
        self.version: int = 1
        self._turn_epoch: int = 0
        self._ai_worker_active: bool = False
        self.created_at: float = time.monotonic()
        self.last_activity_at: float = self.created_at

        self._password_hash: str | None = _hash_secret(room_password) if room_password else None
        self.host_player_id: str | None = None
        self.members: dict[str, RoomMember] = {}

        # Default AI specs for all 4 slots (slot 0 falls back to default_ai_seats[0] if host moves).
        slot_defaults = (
            default_ai_seats[0],
            default_ai_seats[0],
            default_ai_seats[1],
            default_ai_seats[2],
        )
        self.slots: list[SeatSlot] = [SeatSlot(seat=i, ai_spec=slot_defaults[i]) for i in range(4)]

        self.temperature: float = default_temperature
        self.randomize_seats: bool = False
        self.takeover_ai_spec: str = (
            "card_counter" if "card_counter" in self.allowed_ai_choices else self.allowed_ai_choices[0]
        )

        # Active game runtime state
        self.engine: LiarsBarEngine | None = None
        self.agents: list[BaseAgent] = []
        self._seat_runtime: list[SeatRuntimeInfo] = []
        self._takeover_events: list[TakeoverEvent] = []
        self._step_controllers: list[str] = []
        self._debug_seed_enabled: bool = False
        self._turn_started_monotonic: float = self.created_at
        self.ai_error: str | None = None
        self.latest_replay: GameReplayBundle | None = None
        self.last_saved_game_id: str | None = None
        self.last_log_error: str | None = None
        self.last_game_saved: bool = False

        # SSE subscribers, single-use tickets, and in-memory room chat ring buffer
        self._subscribers: dict[str, list[_Subscriber]] = {}
        self._sse_tickets: dict[str, _SseTicket] = {}
        self._chat_messages: deque[ChatMessage] = deque(maxlen=MAX_CHAT_HISTORY)
        self._chat_seq: int = 0

    @property
    def has_password(self) -> bool:
        return self._password_hash is not None

    def _check_password_locked(self, password: str | None) -> None:
        if self._password_hash is None:
            return
        candidate = _hash_secret(password or "")
        if not hmac.compare_digest(candidate, self._password_hash):
            raise RoomAuthError("房间密码错误。", code="invalid_room_password")

    def _authenticate_member_locked(self, player_token: str | None) -> RoomMember:
        if not player_token or not isinstance(player_token, str):
            raise RoomAuthError("缺少玩家身份令牌。")
        digest = _hash_secret(player_token)
        for member in self.members.values():
            if hmac.compare_digest(member.token_hash, digest):
                member.last_seen_at = time.monotonic()
                return member
        raise RoomAuthError("玩家身份无效、已被踢出或已被 AI 接管。")

    def authenticate_player_id(self, player_token: str | None) -> str:
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            return self._authenticate_member_locked(player_token).player_id

    def _require_host_locked(self, player_token: str | None) -> RoomMember:
        member = self._authenticate_member_locked(player_token)
        if member.player_id != self.host_player_id:
            raise RoomForbiddenError("只有房主可以执行此操作。", code="host_only")
        return member

    def _find_free_slot_locked(self) -> SeatSlot | None:
        for slot in self.slots:
            if slot.occupant_id is None and not slot.locked_ai:
                return slot
        return None

    def _is_seat_human_controlled_locked(self, seat: int) -> bool:
        if seat < 0 or seat >= 4:
            return False
        occ = self.slots[seat].occupant_id
        return occ is not None and occ in self.members

    def _has_active_humans_locked(self) -> bool:
        return len(self.members) > 0

    def _elect_next_host_locked(self) -> None:
        if not self.members:
            self.host_player_id = None
            return
        # Prefer connected human with lowest seat index, else any remaining human.
        ordered = sorted(
            self.members.values(),
            key=lambda m: (0 if m.active_streams > 0 else 1, m.seat),
        )
        self.host_player_id = ordered[0].player_id

    def _host_claim_remaining_ms_locked(self, now: float) -> int | None:
        if self.host_player_id is None or self.host_player_id not in self.members:
            return 0 if self.members else None
        host = self.members[self.host_player_id]
        if host.active_streams > 0:
            return None
        if host.disconnected_at is None:
            return int(self.host_transfer_grace_sec * 1000)
        elapsed = now - host.disconnected_at
        rem = max(0.0, self.host_transfer_grace_sec - elapsed)
        return int(math.ceil(rem * 1000))

    def _revoke_player_tickets_locked(self, player_id: str) -> None:
        stale = [k for k, t in self._sse_tickets.items() if t.player_id == player_id]
        for k in stale:
            self._sse_tickets.pop(k, None)

    def _collect_player_termination_locked(
        self, player_id: str, event_name: str, reason: str
    ) -> list[tuple[_Subscriber, dict[str, Any]]]:
        subs = self._subscribers.pop(player_id, [])
        payload = {"event": event_name, "reason": reason, "room_code": self.room_code}
        return [(sub, payload) for sub in subs]

    def _append_system_chat_locked(self, text: str) -> ChatMessage:
        self._chat_seq += 1
        msg = ChatMessage(
            seq=self._chat_seq,
            kind="system",
            text=text,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._chat_messages.append(msg)
        return msg

    def _collect_chat_broadcasts_locked(
        self, msg: ChatMessage
    ) -> list[tuple[_Subscriber, dict[str, Any]]]:
        deliveries: list[tuple[_Subscriber, dict[str, Any]]] = []
        payload = {"event": "chat", "data": asdict(msg)}
        for pid, subs in list(self._subscribers.items()):
            if pid not in self.members or not subs:
                continue
            for sub in subs:
                deliveries.append((sub, payload))
        return deliveries

    def _collect_broadcasts_locked(self) -> list[tuple[_Subscriber, dict[str, Any]]]:
        deliveries: list[tuple[_Subscriber, dict[str, Any]]] = []
        for pid, subs in list(self._subscribers.items()):
            if pid not in self.members or not subs:
                continue
            view = self._build_player_view_locked(pid)
            payload = {"event": "state", "data": view}
            for sub in subs:
                deliveries.append((sub, payload))
        return deliveries

    def _dispatch_deliveries(
        self,
        deliveries: list[tuple[_Subscriber, dict[str, Any]]],
        *,
        close_after: bool = False,
    ) -> None:
        for sub, payload in deliveries:
            try:
                sub.loop.call_soon_threadsafe(_enqueue_latest, sub.queue, payload)
                if close_after:
                    sub.loop.call_soon_threadsafe(_enqueue_latest, sub.queue, None)
            except RuntimeError:
                pass

    def _close_locked(self, reason: str = "room_closed") -> list[tuple[_Subscriber, dict[str, Any]]]:
        if self.closed:
            return []
        self.closed = True
        self._turn_epoch += 1
        self._stop_event.set()
        self._sse_tickets.clear()
        self._chat_messages.clear()
        terminations: list[tuple[_Subscriber, dict[str, Any]]] = []
        payload = {"event": "closed", "reason": reason, "room_code": self.room_code}
        for subs in self._subscribers.values():
            for sub in subs:
                terminations.append((sub, payload))
        self._subscribers.clear()
        self._idle_cond.notify_all()
        return terminations

    def close(self, reason: str = "room_closed") -> None:
        with self._lock:
            terminations = self._close_locked(reason=reason)
        self._dispatch_deliveries(terminations, close_after=True)

    # ---- Lobby & Membership ----

    def add_initial_host(self, nickname: str, *, auth_user: str | None = None) -> tuple[str, str, dict[str, Any]]:
        clean_name = _normalize_nickname(nickname)
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            now = time.monotonic()
            player_id = f"p_{secrets.token_hex(4)}"
            raw_token = secrets.token_urlsafe(32)
            member = RoomMember(
                player_id=player_id,
                token_hash=_hash_secret(raw_token),
                nickname=clean_name,
                auth_user=auth_user,
                seat=0,
                active_streams=0,
                disconnected_at=now,
                last_seen_at=now,
            )
            self.members[player_id] = member
            self.slots[0].occupant_id = player_id
            self.host_player_id = player_id
            self.last_activity_at = now
            self._append_system_chat_locked(f"{clean_name} 创建了房间")
            view = self._build_player_view_locked(player_id)
            return player_id, raw_token, view

    def join(
        self,
        nickname: str | None = None,
        *,
        room_password: str | None = None,
        reconnect_token: str | None = None,
        auth_user: str | None = None,
    ) -> tuple[str, str, dict[str, Any], bool]:
        """Join an existing room as a new human or reconnect using an existing player_token."""
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            now = time.monotonic()
            # Reconnect path takes precedence across all room states.
            if reconnect_token:
                member = self._authenticate_member_locked(reconnect_token)
                member.last_seen_at = now
                self.last_activity_at = now
                view = self._build_player_view_locked(member.player_id)
                return member.player_id, reconnect_token, view, True

            self._check_password_locked(room_password)
            if self.status != "lobby":
                raise RoomConflictError("该房间对局已开始，无法中途加入。", code="game_already_started")
            clean_name = _normalize_nickname(nickname or "")
            slot = self._find_free_slot_locked()
            if slot is None:
                raise RoomConflictError("房间座位已满。", code="room_full")

            player_id = f"p_{secrets.token_hex(4)}"
            raw_token = secrets.token_urlsafe(32)
            member = RoomMember(
                player_id=player_id,
                token_hash=_hash_secret(raw_token),
                nickname=clean_name,
                auth_user=auth_user,
                seat=slot.seat,
                active_streams=0,
                disconnected_at=now,
                last_seen_at=now,
            )
            self.members[player_id] = member
            slot.occupant_id = player_id
            if self.host_player_id is None:
                self.host_player_id = player_id
            self._append_system_chat_locked(f"{clean_name} 加入了房间（Seat {slot.seat}）")
            self.version += 1
            self.last_activity_at = now
            view = self._build_player_view_locked(player_id)
            deliveries = self._collect_broadcasts_locked()
        self._dispatch_deliveries(deliveries)
        return player_id, raw_token, view, False

    def switch_seat(self, player_token: str | None, target_seat: int) -> dict[str, Any]:
        if not isinstance(target_seat, int) or isinstance(target_seat, bool) or not (0 <= target_seat < 4):
            raise RoomValidationError("座位号必须在 0~3 之间。")
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            member = self._authenticate_member_locked(player_token)
            if self.status != "lobby":
                raise RoomConflictError("仅等待大厅阶段允许更换座位。", code="invalid_state")
            if member.seat == target_seat:
                return self._build_player_view_locked(member.player_id)
            target_slot = self.slots[target_seat]
            if target_slot.occupant_id is not None:
                raise RoomConflictError("目标座位已有玩家入座。", code="seat_occupied")
            if target_slot.locked_ai:
                raise RoomConflictError("该座位已被房主锁定为 AI 席位。", code="seat_locked")
            self.slots[member.seat].occupant_id = None
            target_slot.occupant_id = member.player_id
            member.seat = target_seat
            self.version += 1
            self.last_activity_at = time.monotonic()
            view = self._build_player_view_locked(member.player_id)
            deliveries = self._collect_broadcasts_locked()
        self._dispatch_deliveries(deliveries)
        return view

    def update_config(
        self,
        player_token: str | None,
        *,
        seat_ai_specs: dict[int, str] | None = None,
        seat_locked_ai: dict[int, bool] | None = None,
        preset: str | None = None,
        temperature: float | None = None,
        randomize_seats: bool | None = None,
        takeover_ai_spec: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            host = self._require_host_locked(player_token)
            if self.status != "lobby":
                raise RoomConflictError("仅等待大厅阶段可修改房间配置。", code="invalid_state")

            if preset is not None:
                try:
                    p1, p2, p3 = resolve_ai_preset(preset, self.allowed_ai_choices)
                except ValueError as exc:
                    raise RoomValidationError(str(exc)) from exc
                preset_cycle = [p1, p2, p3]
                empty_slots = [s for s in self.slots if s.occupant_id is None]
                for idx, slot in enumerate(empty_slots):
                    slot.ai_spec = preset_cycle[idx % len(preset_cycle)]

            if seat_ai_specs is not None:
                for raw_seat, spec in seat_ai_specs.items():
                    seat = int(raw_seat)
                    if not (0 <= seat < 4):
                        raise RoomValidationError(f"无效座位号：{seat}")
                    if spec not in self.allowed_ai_choices:
                        raise RoomValidationError(f"不支持或未配置的 AI 类型：{spec}")
                    self.slots[seat].ai_spec = spec

            if seat_locked_ai is not None:
                for raw_seat, locked in seat_locked_ai.items():
                    seat = int(raw_seat)
                    if not (0 <= seat < 4):
                        raise RoomValidationError(f"无效座位号：{seat}")
                    if locked and self.slots[seat].occupant_id is not None:
                        raise RoomConflictError(f"Seat {seat} 已有真人入座，无法锁定为 AI 席位。")
                    self.slots[seat].locked_ai = bool(locked)

            if temperature is not None:
                try:
                    t_val = float(temperature)
                except (TypeError, ValueError) as exc:
                    raise RoomValidationError("温度必须是数字。") from exc
                if not math.isfinite(t_val) or not (0.2 <= t_val <= 0.9):
                    raise RoomValidationError("采样温度必须在 0.20 ~ 0.90 之间。")
                self.temperature = round(t_val, 2)

            if randomize_seats is not None:
                self.randomize_seats = bool(randomize_seats)

            if takeover_ai_spec is not None:
                if takeover_ai_spec not in self.allowed_ai_choices:
                    raise RoomValidationError(f"不支持的接管 AI 类型：{takeover_ai_spec}")
                self.takeover_ai_spec = takeover_ai_spec

            self.version += 1
            self.last_activity_at = time.monotonic()
            view = self._build_player_view_locked(host.player_id)
            deliveries = self._collect_broadcasts_locked()
        self._dispatch_deliveries(deliveries)
        return view

    def kick_seat(self, player_token: str | None, target_seat: int) -> dict[str, Any]:
        if not isinstance(target_seat, int) or isinstance(target_seat, bool) or not (0 <= target_seat < 4):
            raise RoomValidationError("座位号必须在 0~3 之间。")
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            host = self._require_host_locked(player_token)
            if self.status != "lobby":
                raise RoomConflictError("对局已开始，请改用「AI 接管」。", code="invalid_state")
            occ_id = self.slots[target_seat].occupant_id
            if occ_id is None or occ_id not in self.members:
                raise RoomValidationError("该座位当前没有真人玩家。")
            if occ_id == host.player_id:
                raise RoomValidationError("房主不能踢出自己，如需离开请点击退出房间。")
            kicked_name = self.members[occ_id].nickname
            self.slots[target_seat].occupant_id = None
            self.members.pop(occ_id, None)
            self._revoke_player_tickets_locked(occ_id)
            terminations = self._collect_player_termination_locked(
                occ_id, "kicked", "你已被房主移出房间。"
            )
            self._append_system_chat_locked(f"{kicked_name} 已被房主移出房间")
            self.version += 1
            self.last_activity_at = time.monotonic()
            view = self._build_player_view_locked(host.player_id)
            deliveries = self._collect_broadcasts_locked()
        self._dispatch_deliveries(terminations, close_after=True)
        self._dispatch_deliveries(deliveries)
        return view

    def claim_host(self, player_token: str | None) -> dict[str, Any]:
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            member = self._authenticate_member_locked(player_token)
            if member.player_id == self.host_player_id:
                return self._build_player_view_locked(member.player_id)
            now = time.monotonic()
            rem_ms = self._host_claim_remaining_ms_locked(now)
            if rem_ms is None or rem_ms > 0:
                raise RoomConflictError(
                    "当前房主仍在线或尚未超过离线接任宽限期。", code="host_still_active"
                )
            self.host_player_id = member.player_id
            self._append_system_chat_locked(f"{member.nickname} 已接任房主")
            self.version += 1
            self.last_activity_at = now
            view = self._build_player_view_locked(member.player_id)
            deliveries = self._collect_broadcasts_locked()
        self._dispatch_deliveries(deliveries)
        return view

    def send_chat(self, player_token: str | None, text: str) -> dict[str, Any]:
        """Send a real-time human chat message without bumping room version or interrupting turns."""
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            member = self._authenticate_member_locked(player_token)
            clean_text = _normalize_chat_text(text)
            now = time.monotonic()
            cutoff = now - self.chat_rate_limit_window_sec
            while member.chat_timestamps and member.chat_timestamps[0] <= cutoff:
                member.chat_timestamps.popleft()
            if len(member.chat_timestamps) >= self.chat_rate_limit_max:
                raise RoomRateLimitError()
            member.chat_timestamps.append(now)

            self._chat_seq += 1
            sender_alive = (
                bool(self.engine.alive[member.seat]) if self.engine is not None else None
            )
            msg = ChatMessage(
                seq=self._chat_seq,
                kind="user",
                text=clean_text,
                created_at=datetime.now(timezone.utc).isoformat(),
                sender_player_id=member.player_id,
                sender_seat=member.seat,
                sender_name=member.nickname,
                sender_alive=sender_alive,
            )
            self._chat_messages.append(msg)
            self.last_activity_at = now
            deliveries = self._collect_chat_broadcasts_locked(msg)
            msg_dict = asdict(msg)
        self._dispatch_deliveries(deliveries)
        return msg_dict

    # ---- Game Start, Human Actions, AI Stepping ----

    def start_game(
        self,
        player_token: str | None,
        *,
        game_seed: int | None = None,
    ) -> dict[str, Any]:
        ai_task = None
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            host = self._require_host_locked(player_token)
            if self.status != "lobby":
                raise RoomConflictError("当前不在等待大厅状态，无法开局。", code="invalid_state")
            if not self.members:
                raise RoomConflictError("至少需要 1 名真人玩家入座才能开局。", code="no_humans")

            self._debug_seed_enabled = game_seed is not None
            environment_seed = secrets.randbits(128) if game_seed is None else int(game_seed)

            # Build tentative seat ordering before mutating state so factory errors leave lobby clean.
            slot_order = list(range(4))
            if self.randomize_seats:
                rng = random.Random(environment_seed) if game_seed is not None else random.SystemRandom()
                rng.shuffle(slot_order)

            ordered_slots = [
                SeatSlot(
                    seat=new_idx,
                    ai_spec=self.slots[old_idx].ai_spec,
                    locked_ai=self.slots[old_idx].locked_ai,
                    occupant_id=self.slots[old_idx].occupant_id,
                )
                for new_idx, old_idx in enumerate(slot_order)
            ]

            agents: list[BaseAgent] = []
            for idx, slot in enumerate(ordered_slots):
                if slot.occupant_id is not None and slot.occupant_id in self.members:
                    agents.append(_HumanPlayer())
                else:
                    ag_seed = secrets.randbits(64) if game_seed is None else int(game_seed) + idx
                    ag = self.agent_factory(slot.ai_spec, ag_seed)
                    if hasattr(ag, "include_belief_in_select"):
                        ag.include_belief_in_select = False
                    if hasattr(ag, "temperature"):
                        ag.temperature = float(self.temperature)
                    agents.append(ag)

            assigned_personas = assign_blind_box_personas_to_agents(agents, environment_seed)

            # Commit shuffled slots & member seat indices atomically.
            self.slots = ordered_slots
            for slot in self.slots:
                if slot.occupant_id is not None and slot.occupant_id in self.members:
                    self.members[slot.occupant_id].seat = slot.seat

            runtime_info: list[SeatRuntimeInfo] = []
            for idx, slot in enumerate(self.slots):
                if slot.occupant_id is not None and slot.occupant_id in self.members:
                    m = self.members[slot.occupant_id]
                    runtime_info.append(
                        SeatRuntimeInfo(
                            seat=idx,
                            initial_kind="human",
                            final_kind="human",
                            initial_player_id=m.player_id,
                            initial_nickname=m.nickname,
                            auth_user=m.auth_user,
                            initial_agent_spec="human",
                            final_agent_spec="human",
                            v6_initial_persona=None,
                        )
                    )
                else:
                    runtime_info.append(
                        SeatRuntimeInfo(
                            seat=idx,
                            initial_kind="ai",
                            final_kind="ai",
                            initial_player_id=None,
                            initial_nickname=None,
                            auth_user=None,
                            initial_agent_spec=slot.ai_spec,
                            final_agent_spec=slot.ai_spec,
                            v6_initial_persona=assigned_personas[idx],
                        )
                    )

            self.engine = LiarsBarEngine(game_id=f"mp_{uuid4().hex}", game_seed=environment_seed)
            self.agents = agents
            self._seat_runtime = runtime_info
            self._takeover_events = []
            self._step_controllers = []
            self.latest_replay = None
            self.ai_error = None
            self.last_log_error = None
            self.last_game_saved = False
            self.status = "playing"
            self._turn_epoch += 1
            self.version += 1
            self._turn_started_monotonic = time.monotonic()
            self.last_activity_at = self._turn_started_monotonic
            self._append_system_chat_locked(
                "游戏开始！（座位已随机打乱）" if self.randomize_seats else "游戏开始！"
            )

            ai_task = self._prepare_ai_step_locked()
            view = self._build_player_view_locked(host.player_id)
            deliveries = self._collect_broadcasts_locked()

        self._dispatch_deliveries(deliveries)
        self._submit_ai_task(ai_task)
        return view

    def submit_action(
        self,
        player_token: str | None,
        action_id: str,
        *,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        ai_task = None
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            member = self._authenticate_member_locked(player_token)
            if self.status != "playing" or self.engine is None or self.engine.is_game_over():
                raise RoomConflictError("当前没有进行中的对局。", code="game_not_active")
            if expected_version is not None and int(expected_version) != self.version:
                raise RoomConflictError("牌桌状态已更新，请以最新画面为准后重试。", code="version_conflict")
            if self.engine.current_turn_seat != member.seat:
                raise RoomConflictError("当前尚未轮到你行动。", code="not_your_turn")
            if not self._is_seat_human_controlled_locked(member.seat):
                raise RoomForbiddenError("你的座位已交由 AI 托管。", code="seat_taken_over")

            obs = self.engine.get_observation(member.seat)
            action = next((a for a in obs.legal_actions if a.action_id == action_id), None)
            if action is None:
                raise RoomValidationError("该动作在当前局势下不合法。", code="illegal_action")

            now = time.monotonic()
            latency_ms = round(max(0.0, (now - self._turn_started_monotonic) * 1000.0), 2)
            record = AgentDecisionRecord(
                rationale=describe_action(obs, action),
                rationale_source="action_description",
                belief_source="not_requested",
                opponent_profile=public_opponent_profile(obs),
                latency_ms=latency_ms,
            )
            self._step_controllers.append("human")
            self.engine.step(action, decision_record=record)
            self._turn_epoch += 1
            self.version += 1
            self._turn_started_monotonic = now
            self.last_activity_at = now

            if self.engine.is_game_over():
                self._finalize_game_locked()
            else:
                ai_task = self._prepare_ai_step_locked()

            view = self._build_player_view_locked(member.player_id)
            deliveries = self._collect_broadcasts_locked()

        self._dispatch_deliveries(deliveries)
        self._submit_ai_task(ai_task)
        return view

    def resume_ai(self, player_token: str | None) -> dict[str, Any]:
        ai_task = None
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            member = self._authenticate_member_locked(player_token)
            if self.status != "paused_ai" or self.engine is None or self.engine.is_game_over():
                raise RoomConflictError("当前 AI 回合并未处于暂停状态。", code="ai_not_paused")
            if self._is_seat_human_controlled_locked(self.engine.current_turn_seat):
                raise RoomConflictError("当前已轮到真人行动。", code="not_ai_turn")
            self.ai_error = None
            self.status = "playing"
            self.version += 1
            self.last_activity_at = time.monotonic()
            ai_task = self._prepare_ai_step_locked()
            view = self._build_player_view_locked(member.player_id)
            deliveries = self._collect_broadcasts_locked()

        self._dispatch_deliveries(deliveries)
        self._submit_ai_task(ai_task)
        return view

    def _build_takeover_agent_locked(self, target_seat: int) -> tuple[BaseAgent, str, str | None]:
        assert self.engine is not None
        spec = self.takeover_ai_spec
        ag_seed = (
            _derive_seed(self.engine.game_seed, "takeover_agent", target_seat, len(self.engine.step_truth_logs))
            if self._debug_seed_enabled
            else secrets.randbits(64)
        )
        new_agent = self.agent_factory(spec, ag_seed)
        if hasattr(new_agent, "include_belief_in_select"):
            new_agent.include_belief_in_select = False
        if hasattr(new_agent, "temperature"):
            new_agent.temperature = float(self.temperature)

        assigned_pid: str | None = None
        sched = getattr(new_agent, "persona_scheduler", None)
        if getattr(sched, "mode", None) == "blind_box":
            from liars_agent.training.v6_personas import V6_PERSONA_IDS

            used = {
                rt.v6_initial_persona
                for idx, rt in enumerate(self._seat_runtime)
                if idx != target_seat and rt.v6_initial_persona is not None
            }
            remaining = [pid for pid in V6_PERSONA_IDS if pid not in used]
            pool = remaining if remaining else list(V6_PERSONA_IDS)
            rng = random.Random(_derive_seed(self.engine.game_seed, "v6_takeover_persona", target_seat))
            assigned_pid = rng.choice(pool)
            new_agent.persona_scheduler = replace(
                sched,
                initial_persona_id=assigned_pid,
                seed=self.engine.game_seed + target_seat,
            )
        return new_agent, spec, assigned_pid

    def takeover_seat(
        self,
        player_token: str | None,
        target_seat: int,
        *,
        reason: str = "host_takeover",
    ) -> tuple[dict[str, Any] | None, bool]:
        """Replace a human seat with AI mid-game (host takeover or voluntary leave).

        Returns (requester_view_or_None_if_self_left, room_was_closed).
        """
        if not isinstance(target_seat, int) or isinstance(target_seat, bool) or not (0 <= target_seat < 4):
            raise RoomValidationError("座位号必须在 0~3 之间。")
        ai_task = None
        terminations: list[tuple[_Subscriber, dict[str, Any]]] = []
        deliveries: list[tuple[_Subscriber, dict[str, Any]]] = []
        requester_view: dict[str, Any] | None = None
        room_closed = False

        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            requester = self._authenticate_member_locked(player_token)
            if self.status not in ("playing", "paused_ai") or self.engine is None or self.engine.is_game_over():
                raise RoomConflictError("仅对局进行中可执行 AI 接管。", code="invalid_state")

            occ_id = self.slots[target_seat].occupant_id
            if occ_id is None or occ_id not in self.members:
                raise RoomValidationError("目标座位当前不是真人控制。")

            is_self = occ_id == requester.player_id
            if not is_self and requester.player_id != self.host_player_id:
                raise RoomForbiddenError("只有房主可以对其他玩家发起 AI 接管。", code="host_only")

            target_member = self.members[occ_id]
            seat_alive = bool(self.engine.alive[target_seat])
            new_agent: BaseAgent | None = None
            new_spec = self.takeover_ai_spec
            assigned_pid: str | None = None

            # Construct takeover AI BEFORE mutating any state so factory failures leave room intact.
            if seat_alive:
                new_agent, new_spec, assigned_pid = self._build_takeover_agent_locked(target_seat)

            # Commit takeover mutations.
            self.slots[target_seat].occupant_id = None
            self.members.pop(occ_id, None)
            self._revoke_player_tickets_locked(occ_id)

            rt = self._seat_runtime[target_seat]
            effective_reason = "player_leave" if (is_self and reason == "host_takeover") else reason
            if seat_alive and new_agent is not None:
                rt.final_kind = "ai"
                self.agents[target_seat] = new_agent
                rt.final_agent_spec = new_spec
                rt.taken_over_at_step = len(self.engine.step_truth_logs)
                rt.v6_initial_persona = assigned_pid
                ev_reason = effective_reason
            else:
                ev_reason = "player_leave_eliminated" if is_self else f"{effective_reason}_eliminated"

            self._takeover_events.append(
                TakeoverEvent(
                    step_index=len(self.engine.step_truth_logs),
                    round_id=self.engine.round_id,
                    step_id=self.engine.step_id,
                    seat=target_seat,
                    previous_nickname=target_member.nickname,
                    new_agent_spec=new_spec if seat_alive else "none_eliminated",
                    reason=ev_reason,
                    at=datetime.now(timezone.utc).isoformat(),
                    ai_steps_after_takeover=0,
                )
            )

            term_event = "left" if is_self else "taken_over"
            term_msg = "你已退出房间，座位已交由 AI 托管。" if is_self else "你的座位已由房主交由 AI 接管。"
            terminations = self._collect_player_termination_locked(occ_id, term_event, term_msg)

            was_host = self.host_player_id == occ_id
            if was_host:
                self._elect_next_host_locked()

            # Zero-human stop-bleeding: never run unwatched AI games burning paid tokens.
            if not self._has_active_humans_locked():
                terminations.extend(self._close_locked(reason="no_humans_remaining"))
                room_closed = True
            else:
                if seat_alive and is_self:
                    self._append_system_chat_locked(
                        f"{target_member.nickname}（Seat {target_seat}）离开了房间，已由 AI 接管"
                    )
                elif seat_alive:
                    self._append_system_chat_locked(
                        f"Seat {target_seat}（{target_member.nickname}）已由房主交由 AI 接管"
                    )
                elif is_self:
                    self._append_system_chat_locked(
                        f"{target_member.nickname}（Seat {target_seat}）离开了房间"
                    )
                else:
                    self._append_system_chat_locked(
                        f"Seat {target_seat}（{target_member.nickname}）已被房主移出对局"
                    )
                if was_host and self.host_player_id is not None and self.host_player_id in self.members:
                    self._append_system_chat_locked(
                        f"{self.members[self.host_player_id].nickname} 已成为新房主"
                    )
                # Only advance turn_epoch when taking over the currently acting seat;
                # an unrelated seat or eliminated spectator leaving MUST NOT discard
                # an in-flight AI decision on another seat!
                if self.engine.current_turn_seat == target_seat:
                    self._turn_epoch += 1
                    if self.status == "playing":
                        ai_task = self._prepare_ai_step_locked()
                self.version += 1
                self.last_activity_at = time.monotonic()
                if not is_self and requester.player_id in self.members:
                    requester_view = self._build_player_view_locked(requester.player_id)
                deliveries = self._collect_broadcasts_locked()

        self._dispatch_deliveries(terminations, close_after=True)
        self._dispatch_deliveries(deliveries)
        self._submit_ai_task(ai_task)
        return requester_view, room_closed

    def leave(self, player_token: str | None) -> bool:
        """Leave room across all states. Returns True if the room was closed/emptied."""
        for _ in range(2):
            terminations: list[tuple[_Subscriber, dict[str, Any]]] = []
            deliveries: list[tuple[_Subscriber, dict[str, Any]]] = []
            takeover_seat_idx: int | None = None
            closed = False
            with self._lock:
                if self.closed:
                    return True
                member = self._authenticate_member_locked(player_token)
                if self.status in ("playing", "paused_ai"):
                    takeover_seat_idx = member.seat
                else:
                    self.slots[member.seat].occupant_id = None
                    self.members.pop(member.player_id, None)
                    self._revoke_player_tickets_locked(member.player_id)
                    terminations = self._collect_player_termination_locked(
                        member.player_id, "left", "你已离开房间。"
                    )
                    was_host = self.host_player_id == member.player_id
                    if was_host:
                        self._elect_next_host_locked()
                    if not self.members:
                        terminations.extend(self._close_locked(reason="room_empty"))
                        closed = True
                    else:
                        self._append_system_chat_locked(f"{member.nickname} 离开了房间")
                        if (
                            was_host
                            and self.host_player_id is not None
                            and self.host_player_id in self.members
                        ):
                            self._append_system_chat_locked(
                                f"{self.members[self.host_player_id].nickname} 已成为新房主"
                            )
                        self.version += 1
                        self.last_activity_at = time.monotonic()
                        deliveries = self._collect_broadcasts_locked()

            if takeover_seat_idx is not None:
                try:
                    _, closed = self.takeover_seat(
                        player_token, takeover_seat_idx, reason="player_leave"
                    )
                    return closed
                except RoomConflictError as exc:
                    if exc.code == "invalid_state":
                        # Game finished between lock release and takeover_seat; retry as finished leave.
                        continue
                    raise

            self._dispatch_deliveries(terminations, close_after=True)
            self._dispatch_deliveries(deliveries)
            return closed
        return self.closed

    def rematch(self, player_token: str | None) -> dict[str, Any]:
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            host = self._require_host_locked(player_token)
            if self.status != "finished":
                raise RoomConflictError("只有对局结束后才能返回大厅开启下一局。", code="invalid_state")
            self.engine = None
            self.agents = []
            self._seat_runtime = []
            self._takeover_events = []
            self._step_controllers = []
            self.latest_replay = None
            self.ai_error = None
            self.last_log_error = None
            self.last_game_saved = False
            self.status = "lobby"
            self._turn_epoch += 1
            self.version += 1
            self.last_activity_at = time.monotonic()
            self._append_system_chat_locked("房主已返回大厅，准备开启下一局")
            view = self._build_player_view_locked(host.player_id)
            deliveries = self._collect_broadcasts_locked()
        self._dispatch_deliveries(deliveries)
        return view

    # ---- Single-Flight Single-Step AI Execution ----

    def _prepare_ai_step_locked(self):
        if (
            self.closed
            or self._stop_event.is_set()
            or self._ai_worker_active
            or self.status != "playing"
            or self.engine is None
            or self.engine.is_game_over()
            or not self._has_active_humans_locked()
        ):
            return None
        turn = self.engine.current_turn_seat
        if self._is_seat_human_controlled_locked(turn):
            return None
        self._ai_worker_active = True
        snap_game_id = self.engine.game_id
        snap_epoch = self._turn_epoch
        snap_seat = turn
        obs = self.engine.get_observation(turn)
        agent = self.agents[turn]
        agent_spec = self._seat_runtime[turn].final_agent_spec
        return lambda: self._run_single_ai_step(
            snap_game_id, snap_epoch, snap_seat, obs, agent, agent_spec
        )

    def _submit_ai_task(self, task) -> None:
        if task is None:
            return
        try:
            self._executor.submit(task)
        except RuntimeError:
            with self._lock:
                self._ai_worker_active = False
                self._idle_cond.notify_all()

    def _run_single_ai_step(
        self,
        snap_game_id: str,
        snap_epoch: int,
        snap_seat: int,
        obs: Any,
        agent: BaseAgent,
        agent_spec: str,
    ) -> None:
        next_task = None
        deliveries: list[tuple[_Subscriber, dict[str, Any]]] = []
        try:
            if self._stop_event.is_set():
                return
            check_budget = getattr(self.agent_factory, "check_session_budget", None)
            if callable(check_budget) and agent_spec in MODEL_MODES:
                check_budget()

            t0 = time.monotonic()
            act, rec = agent.select_action(obs)
            if self.ai_pace_ms > 0:
                rem = (self.ai_pace_ms / 1000.0) - (time.monotonic() - t0)
                if rem > 0:
                    self._stop_event.wait(rem)
            if self._stop_event.is_set():
                return

            with self._lock:
                if (
                    self.closed
                    or self._stop_event.is_set()
                    or self.status != "playing"
                    or self.engine is None
                    or self.engine.game_id != snap_game_id
                    or self._turn_epoch != snap_epoch
                    or self.engine.is_game_over()
                    or self.engine.current_turn_seat != snap_seat
                    or not self._has_active_humans_locked()
                ):
                    return

                self._step_controllers.append(agent_spec)
                rt = self._seat_runtime[snap_seat]
                if rt.taken_over_at_step is not None:
                    rt.ai_steps_after_takeover += 1
                    for ev in reversed(self._takeover_events):
                        if ev.seat == snap_seat:
                            ev.ai_steps_after_takeover += 1
                            break

                self.engine.step(act, decision_record=rec)
                now = time.monotonic()
                self._turn_epoch += 1
                self.version += 1
                self._turn_started_monotonic = now
                self.last_activity_at = now

                if self.engine.is_game_over():
                    self._finalize_game_locked()

                self._ai_worker_active = False
                if not self.engine.is_game_over():
                    next_task = self._prepare_ai_step_locked()
                if next_task is None:
                    self._idle_cond.notify_all()
                deliveries = self._collect_broadcasts_locked()
        except Exception as exc:
            logger.warning("AI step error in room %s seat %s: %s", self.room_code, snap_seat, exc)
            with self._lock:
                if (
                    not self.closed
                    and self.status == "playing"
                    and self.engine is not None
                    and self.engine.game_id == snap_game_id
                    and self._turn_epoch == snap_epoch
                ):
                    self._ai_worker_active = False
                    self.status = "paused_ai"
                    self.ai_error = _sanitize_ai_error(exc, snap_seat)
                    self.version += 1
                    self.last_activity_at = time.monotonic()
                    self._idle_cond.notify_all()
                    deliveries = self._collect_broadcasts_locked()
        finally:
            with self._lock:
                if self._ai_worker_active and next_task is None:
                    self._ai_worker_active = False
                    # Defensive invariant: if an earlier step exited early (e.g. stale epoch)
                    # while the room is still actively waiting on an AI seat, re-arm AI so
                    # the table can never stall permanently.
                    next_task = self._prepare_ai_step_locked()
                    if next_task is None:
                        self._idle_cond.notify_all()

        self._dispatch_deliveries(deliveries)
        self._submit_ai_task(next_task)

    def wait_for_ai_idle(self, timeout: float = 10.0) -> bool:
        """Test/sync helper: block until no AI step is running or scheduled."""
        deadline = time.monotonic() + timeout
        with self._idle_cond:
            while self._ai_worker_active:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._idle_cond.wait(timeout=rem)
            return True

    # ---- Completion & Durable Local Persistence ----

    def _compute_final_seat_agent_names_locked(self) -> list[str]:
        names: list[str] = []
        for rt in self._seat_runtime:
            if rt.initial_kind == "human":
                if rt.taken_over_at_step is not None and rt.ai_steps_after_takeover > 0:
                    names.append(f"human_player_then_{rt.final_agent_spec}")
                else:
                    names.append("human_player")
            else:
                names.append(rt.initial_agent_spec)
        return names

    def _compute_profiles_by_seat_locked(self, replay_dict: dict[str, Any]) -> dict[str, dict[str, Any]]:
        synthetic_names = [f"__seat_{i}__" for i in range(4)]
        patched = {**replay_dict, "seat_agent_names": synthetic_names}
        return {
            str(i): compute_behavioral_profile([patched], synthetic_names[i])
            for i in range(4)
        }

    def _finalize_game_locked(self) -> None:
        assert self.engine is not None and self.engine.is_game_over()
        self.status = "finished"
        self.ai_error = None
        seat_agent_names = self._compute_final_seat_agent_names_locked()
        if self.latest_replay is None:
            self.latest_replay = GameReplayBundle.from_engine(
                self.engine, seat_agent_names=seat_agent_names
            )
            if self.engine.winner_seat is not None:
                winner_label = self._display_name_for_seat_locked(self.engine.winner_seat)
                self._append_system_chat_locked(
                    f"本局结束：Seat {self.engine.winner_seat}（{winner_label}）获胜！"
                )
        self._persist_completed_game_locked()

    def _persist_completed_game_locked(self) -> None:
        if self.log_path is None or self.engine is None or self.latest_replay is None:
            return
        if self.last_saved_game_id == self.engine.game_id:
            return
        try:
            verify_replay_determinism(self.latest_replay, raise_on_error=True)
            replay_dict = self.latest_replay.to_dict()
            trajectory_hash = self.latest_replay.compute_trajectory_hash()
            profiles = {
                name: compute_behavioral_profile([replay_dict], name)
                for name in sorted(set(self.latest_replay.seat_agent_names))
            }
            profiles_by_seat = self._compute_profiles_by_seat_locked(replay_dict)
            persona_chains = extract_v6_persona_chains(self.latest_replay)

            human_seats = [rt.seat for rt in self._seat_runtime if rt.initial_kind == "human"]
            pure_human_seats = [
                rt.seat
                for rt in self._seat_runtime
                if rt.initial_kind == "human"
                and not (rt.taken_over_at_step is not None and rt.ai_steps_after_takeover > 0)
            ]
            single_human_seat = pure_human_seats[0] if len(pure_human_seats) == 1 else None
            winner_seat = self.engine.winner_seat
            winner_rt = self._seat_runtime[winner_seat] if winner_seat is not None else None

            seat_metadata = []
            for rt in self._seat_runtime:
                chain = [
                    {"round_id": r_id, "persona_id": pid}
                    for r_id, pid in persona_chains.get(rt.seat, [])
                ]
                pid_hash = (
                    _hash_secret(f"{self.engine.game_id}:{rt.initial_player_id}")[:16]
                    if rt.initial_player_id is not None
                    else None
                )
                seat_metadata.append(
                    {
                        "seat": rt.seat,
                        "initial_kind": rt.initial_kind,
                        "final_kind": rt.final_kind,
                        "nickname": rt.initial_nickname,
                        "player_id_hash": pid_hash,
                        "auth_user": rt.auth_user,
                        "initial_agent_spec": rt.initial_agent_spec,
                        "final_agent_spec": rt.final_agent_spec,
                        "taken_over_at_step": rt.taken_over_at_step,
                        "ai_steps_after_takeover": rt.ai_steps_after_takeover,
                        "v6_initial_persona": rt.v6_initial_persona,
                        "v6_persona_chain": chain,
                    }
                )

            record = {
                "schema_version": SCHEMA_VERSION,
                "mode": "multiplayer",
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "room_code": self.room_code,
                "game_id": self.engine.game_id,
                "human_seats": human_seats,
                "pure_human_seats": pure_human_seats,
                "human_seat": single_human_seat,
                "seat_agent_names": list(self.latest_replay.seat_agent_names),
                "winner_seat": winner_seat,
                "human_won": (
                    winner_seat == single_human_seat
                    if single_human_seat is not None
                    else None
                ),
                "winner_is_human": bool(
                    winner_rt is not None
                    and winner_rt.initial_kind == "human"
                    and winner_rt.taken_over_at_step is None
                ),
                "winner_is_pure_human": bool(
                    winner_seat is not None and winner_seat in pure_human_seats
                ),
                "total_rounds": self.latest_replay.total_rounds,
                "total_steps": self.latest_replay.total_steps,
                "debug_seed_enabled": self._debug_seed_enabled,
                "trajectory_hash": trajectory_hash,
                "replay_deterministic_verified": True,
                "step_controllers": list(self._step_controllers),
                "room_config": {
                    "temperature": self.temperature,
                    "randomize_seats": self.randomize_seats,
                    "takeover_ai_spec": self.takeover_ai_spec,
                    "include_belief_head": False,
                    "model_method_version": self.model_config.get("method_version"),
                    "contract": self.model_config.get("contract"),
                },
                "seat_metadata": seat_metadata,
                "takeover_events": [asdict(ev) for ev in self._takeover_events],
                "profiles": profiles,
                "profiles_by_seat": profiles_by_seat,
                "replay": replay_dict,
            }
            append_game_log(self.log_path, record)
            self.last_saved_game_id = self.engine.game_id
            self.last_log_error = None
            self.last_game_saved = True
        except Exception as exc:
            logger.exception("Failed to persist multiplayer game %s", self.engine.game_id)
            self.last_log_error = _sanitize_save_error(exc)
            self.last_game_saved = False

    # ---- Strict Whitelist Seat Projection ----

    def _display_name_for_seat_locked(self, seat: int) -> str:
        slot = self.slots[seat]
        if slot.occupant_id is not None and slot.occupant_id in self.members:
            return self.members[slot.occupant_id].nickname
        if self._seat_runtime and seat < len(self._seat_runtime):
            rt = self._seat_runtime[seat]
            if rt.initial_kind == "human" and rt.taken_over_at_step is not None:
                return f"{rt.initial_nickname or '玩家'}（AI接管）"
            if rt.initial_kind == "human":
                return f"{rt.initial_nickname or '玩家'}（已离场）"
            return agent_label(rt.final_agent_spec)
        return agent_label(slot.ai_spec)

    def _build_player_view_locked(self, player_id: str) -> dict[str, Any]:
        if player_id not in self.members:
            raise RoomAuthError("玩家不在房间中。")
        me = self.members[player_id]
        now = time.monotonic()
        host_claim_after_ms = self._host_claim_remaining_ms_locked(now)
        can_claim_host = (
            me.player_id != self.host_player_id
            and host_claim_after_ms is not None
            and host_claim_after_ms <= 0
        )

        seats_info = []
        for slot in self.slots:
            occ = self.members.get(slot.occupant_id) if slot.occupant_id else None
            rt = self._seat_runtime[slot.seat] if self._seat_runtime else None
            taken_over = bool(rt is not None and rt.initial_kind == "human" and rt.taken_over_at_step is not None)
            seats_info.append(
                {
                    "seat": slot.seat,
                    "is_human": occ is not None,
                    "player_id": occ.player_id if occ else None,
                    "nickname": occ.nickname if occ else None,
                    "display_name": self._display_name_for_seat_locked(slot.seat),
                    "is_host": bool(occ is not None and occ.player_id == self.host_player_id),
                    "is_me": bool(occ is not None and occ.player_id == me.player_id),
                    "connected": bool(occ is not None and occ.active_streams > 0),
                    "ai_spec": rt.final_agent_spec if (rt is not None and occ is None) else slot.ai_spec,
                    "ai_label": agent_label(
                        rt.final_agent_spec if (rt is not None and occ is None) else slot.ai_spec
                    ),
                    "locked_ai": slot.locked_ai,
                    "taken_over": taken_over,
                }
            )

        base_view: dict[str, Any] = {
            "room_code": self.room_code,
            "status": self.status,
            "version": self.version,
            "host_player_id": self.host_player_id,
            "host_claim_after_ms": host_claim_after_ms,
            "has_password": self.has_password,
            "config": {
                "temperature": self.temperature,
                "randomize_seats": self.randomize_seats,
                "takeover_ai_spec": self.takeover_ai_spec,
            },
            "seats": seats_info,
            "me": {
                "player_id": me.player_id,
                "nickname": me.nickname,
                "seat": me.seat,
                "is_host": me.player_id == self.host_player_id,
                "can_claim_host": can_claim_host,
                "alive": bool(self.engine.alive[me.seat]) if self.engine is not None else True,
                "hand_count": len(self.engine.hands[me.seat]) if self.engine is not None else 0,
            },
            "chat_messages": [asdict(m) for m in self._chat_messages],
            "game": None,
        }

        if self.engine is None:
            return base_view

        obs = self.engine.get_observation(me.seat)
        is_over = self.engine.is_game_over()
        my_turn = (
            not is_over
            and self.status == "playing"
            and self.engine.current_turn_seat == me.seat
            and self._is_seat_human_controlled_locked(me.seat)
        )
        legal_actions = [a.to_dict() for a in obs.legal_actions] if my_turn else []
        public_status = []
        for p in obs.players_public_status:
            item = p.to_dict()
            seat_idx = int(item["seat"])
            item["display_name"] = self._display_name_for_seat_locked(seat_idx)
            item["is_human"] = self._is_seat_human_controlled_locked(seat_idx)
            occ_id = self.slots[seat_idx].occupant_id
            occ = self.members.get(occ_id) if occ_id else None
            item["connected"] = bool(occ is not None and occ.active_streams > 0)
            item["is_me"] = seat_idx == me.seat
            item["is_host"] = bool(occ is not None and occ.player_id == self.host_player_id)
            rt = self._seat_runtime[seat_idx] if self._seat_runtime else None
            item["taken_over"] = bool(
                rt is not None and rt.initial_kind == "human" and rt.taken_over_at_step is not None
            )
            public_status.append(item)

        if is_over:
            winner_seat = self.engine.winner_seat
            base_view["game"] = {
                "game_id": self.engine.game_id,
                "is_game_over": True,
                "round_id": self.engine.round_id,
                "total_rounds": self.engine.round_id,
                "total_steps": len(self.engine.step_truth_logs),
                "winner_seat": winner_seat,
                "winner_label": (
                    self._display_name_for_seat_locked(winner_seat)
                    if winner_seat is not None
                    else "未知"
                ),
                "players_public_status": public_status,
                "past_rounds_history": [r.to_dict() for r in obs.past_rounds_history[-4:]],
                "saved_to_disk": self.last_game_saved,
                "save_error": self.last_log_error,
            }
        else:
            base_view["game"] = {
                "game_id": self.engine.game_id,
                "is_game_over": False,
                "round_id": obs.round_id,
                "step_id": obs.step_id,
                "target_rank": obs.target_rank,
                "current_turn_seat": self.engine.current_turn_seat,
                "current_turn_label": self._display_name_for_seat_locked(self.engine.current_turn_seat),
                "is_my_turn": my_turn,
                "ai_thinking": self._ai_worker_active,
                "ai_error": self.ai_error,
                "players_public_status": public_status,
                "last_claim": obs.last_claim.to_dict() if obs.last_claim is not None else None,
                "own_hand": list(obs.own_hand),
                "own_played_cards_this_round": list(obs.own_played_cards_this_round),
                "legal_actions": legal_actions,
                "forced_challenge": (
                    len(legal_actions) == 1 and legal_actions[0]["action_type"] == "CHALLENGE"
                ),
                "current_round_history": [ev.to_dict() for ev in obs.current_round_history],
                "past_rounds_history": [r.to_dict() for r in obs.past_rounds_history[-4:]],
            }
        return base_view

    def get_player_view(self, player_token: str | None) -> dict[str, Any]:
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            member = self._authenticate_member_locked(player_token)
            return self._build_player_view_locked(member.player_id)

    # ---- SSE Tickets & Subscription ----

    def issue_sse_ticket(
        self, player_token: str | None, *, auth_user: str | None = None
    ) -> str:
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            member = self._authenticate_member_locked(player_token)
            now = time.monotonic()
            # Prune expired tickets globally and cap per-player tickets.
            expired = [k for k, t in self._sse_tickets.items() if t.expires_at <= now]
            for k in expired:
                self._sse_tickets.pop(k, None)
            player_tickets = sorted(
                (t for t in self._sse_tickets.values() if t.player_id == member.player_id),
                key=lambda t: t.expires_at,
            )
            while len(player_tickets) >= MAX_TICKETS_PER_PLAYER:
                oldest = player_tickets.pop(0)
                self._sse_tickets.pop(oldest.ticket, None)

            ticket_val = secrets.token_urlsafe(24)
            self._sse_tickets[ticket_val] = _SseTicket(
                ticket=ticket_val,
                player_id=member.player_id,
                auth_user=auth_user,
                expires_at=now + SSE_TICKET_TTL_SEC,
            )
            return ticket_val

    def consume_sse_ticket(
        self,
        ticket_val: str | None,
        *,
        auth_user: str | None = None,
    ) -> str:
        if not ticket_val:
            raise RoomAuthError("缺少 SSE 订阅票据。", code="invalid_sse_ticket")
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            entry = self._sse_tickets.pop(ticket_val, None)
            if entry is None:
                raise RoomAuthError("SSE 订阅票据无效或已被使用。", code="invalid_sse_ticket")
            if entry.expires_at <= time.monotonic():
                raise RoomAuthError("SSE 订阅票据已过期。", code="expired_sse_ticket")
            if entry.auth_user != auth_user:
                raise RoomAuthError("SSE 订阅票据账号不匹配。", code="invalid_sse_ticket")
            if entry.player_id not in self.members:
                raise RoomAuthError("玩家已离开房间。", code="invalid_sse_ticket")
            return entry.player_id

    def subscribe_sse(
        self,
        player_id: str,
        loop: asyncio.AbstractEventLoop,
    ) -> tuple[_Subscriber, dict[str, Any]]:
        evicted: list[_Subscriber] = []
        with self._lock:
            if self.closed:
                raise RoomNotFoundError()
            if player_id not in self.members:
                raise RoomAuthError("玩家不在房间中。")
            member = self.members[player_id]
            queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=MAX_SSE_QUEUE_SIZE)
            sub = _Subscriber(sub_id=uuid4().hex, player_id=player_id, loop=loop, queue=queue)
            subs = self._subscribers.setdefault(player_id, [])
            while len(subs) >= MAX_STREAMS_PER_PLAYER:
                evicted.append(subs.pop(0))
            subs.append(sub)
            was_offline = member.active_streams == 0
            member.active_streams = len(subs)
            member.disconnected_at = None
            member.last_seen_at = time.monotonic()
            initial_view = self._build_player_view_locked(player_id)
            deliveries = self._collect_broadcasts_locked() if was_offline else []

        for old_sub in evicted:
            try:
                old_sub.loop.call_soon_threadsafe(_enqueue_latest, old_sub.queue, None)
            except RuntimeError:
                pass
        if deliveries:
            self._dispatch_deliveries(deliveries)
        return sub, initial_view

    def unsubscribe_sse(self, sub: _Subscriber) -> None:
        deliveries: list[tuple[_Subscriber, dict[str, Any]]] = []
        with self._lock:
            subs = self._subscribers.get(sub.player_id)
            if subs:
                self._subscribers[sub.player_id] = [s for s in subs if s.sub_id != sub.sub_id]
                if not self._subscribers[sub.player_id]:
                    self._subscribers.pop(sub.player_id, None)
            member = self.members.get(sub.player_id)
            if member is not None:
                remaining = len(self._subscribers.get(sub.player_id, []))
                member.active_streams = remaining
                if remaining == 0:
                    member.disconnected_at = time.monotonic()
                    if not self.closed:
                        deliveries = self._collect_broadcasts_locked()
        if deliveries:
            self._dispatch_deliveries(deliveries)

    def is_expired(
        self,
        now: float,
        *,
        empty_ttl_sec: float,
        idle_ttl_sec: float,
    ) -> bool:
        with self._lock:
            if self.closed:
                return True
            if not self.members:
                return True
            all_disconnected = all(m.active_streams == 0 for m in self.members.values())
            if all_disconnected:
                latest_disc = max(
                    (m.disconnected_at if m.disconnected_at is not None else m.last_seen_at)
                    for m in self.members.values()
                )
                if now - latest_disc >= empty_ttl_sec:
                    return True
            if self.status in ("lobby", "finished") and (now - self.last_activity_at) >= idle_ttl_sec:
                return True
            return False


class RoomManager:
    """In-memory manager for all active multiplayer rooms and shared AI thread pool."""

    def __init__(
        self,
        *,
        agent_factory: AgentFactory = build_agent_by_spec,
        model_config: dict[str, Any] | None = None,
        log_path: str | Path | None = DEFAULT_MULTIPLAYER_LOG_PATH,
        max_rooms: int = 16,
        max_concurrent_ai: int = 8,
        ai_pace_ms: int = 450,
        host_transfer_grace_sec: float = DEFAULT_HOST_TRANSFER_GRACE_SEC,
        empty_room_ttl_sec: float = DEFAULT_EMPTY_ROOM_TTL_SEC,
        idle_room_ttl_sec: float = DEFAULT_IDLE_ROOM_TTL_SEC,
        chat_rate_limit_max: int = CHAT_RATE_LIMIT_MAX_EVENTS,
        chat_rate_limit_window_sec: float = CHAT_RATE_LIMIT_WINDOW_SEC,
    ) -> None:
        self.agent_factory = agent_factory
        self.model_config = dict(model_config or {})
        self.log_path = Path(log_path) if log_path is not None else None
        self.max_rooms = max(1, int(max_rooms))
        self.max_concurrent_ai = max(1, int(max_concurrent_ai))
        self.ai_pace_ms = max(0, int(ai_pace_ms))
        self.host_transfer_grace_sec = float(host_transfer_grace_sec)
        self.empty_room_ttl_sec = float(empty_room_ttl_sec)
        self.idle_room_ttl_sec = float(idle_room_ttl_sec)
        self.chat_rate_limit_max = max(1, int(chat_rate_limit_max))
        self.chat_rate_limit_window_sec = max(0.01, float(chat_rate_limit_window_sec))

        self.allowed_ai_choices = resolve_available_ai_choices(self.model_config)
        self.default_ai_seats = resolve_default_ai_seats(self.model_config)
        self.default_temperature = resolve_default_temperature(self.model_config)

        self._lock = threading.RLock()
        self._rooms: dict[str, GameRoom] = {}
        self._shutting_down = False
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_concurrent_ai,
            thread_name_prefix="liars-mp-ai",
        )

    def _generate_room_code_locked(self) -> str:
        for _ in range(64):
            code = "".join(secrets.choice(ROOM_CODE_ALPHABET) for _ in range(ROOM_CODE_LENGTH))
            if code not in self._rooms:
                return code
        raise RoomConflictError("无法分配房间码，请稍后重试。", code="room_code_exhausted")

    def active_room_count(self) -> int:
        with self._lock:
            return len(self._rooms)

    def options_payload(self) -> dict[str, Any]:
        return {
            "ai_choices": [
                {"spec": spec, "label": agent_label(spec)} for spec in self.allowed_ai_choices
            ],
            "default_ai_seats": list(self.default_ai_seats),
            "default_temperature": self.default_temperature,
            "default_takeover_ai": (
                "card_counter" if "card_counter" in self.allowed_ai_choices else self.allowed_ai_choices[0]
            ),
            "presets": [
                {"id": "blindbox", "label": "盲盒陪玩桌"},
                {"id": "mixed", "label": "综合体验桌"},
                {"id": "hard", "label": "强模型高压桌"},
                {"id": "rule", "label": "纯规则离线桌"},
            ],
            "method_version": self.model_config.get("method_version") or "rule_only",
            "chat": {
                "max_message_len": MAX_CHAT_MESSAGE_LEN,
                "max_history": MAX_CHAT_HISTORY,
                "rate_limit_max_events": self.chat_rate_limit_max,
                "rate_limit_window_sec": self.chat_rate_limit_window_sec,
            },
        }

    def create_room(
        self,
        nickname: str,
        *,
        room_password: str | None = None,
        auth_user: str | None = None,
    ) -> dict[str, Any]:
        clean_name = _normalize_nickname(nickname)
        clean_pw = (room_password or "").strip() or None
        with self._lock:
            if self._shutting_down:
                raise RoomConflictError("服务正在重启中，请稍后再试。", code="shutting_down")
            if len(self._rooms) >= self.max_rooms:
                raise RoomConflictError(
                    f"当前活跃房间数已达上限（{self.max_rooms}），请加入已有房间或稍后再试。",
                    code="room_limit_reached",
                )
            code = self._generate_room_code_locked()
            room = GameRoom(
                code,
                agent_factory=self.agent_factory,
                allowed_ai_choices=self.allowed_ai_choices,
                default_ai_seats=self.default_ai_seats,
                default_temperature=self.default_temperature,
                model_config=self.model_config,
                executor=self._executor,
                log_path=self.log_path,
                room_password=clean_pw,
                ai_pace_ms=self.ai_pace_ms,
                host_transfer_grace_sec=self.host_transfer_grace_sec,
                chat_rate_limit_max=self.chat_rate_limit_max,
                chat_rate_limit_window_sec=self.chat_rate_limit_window_sec,
            )
            # Seat initial host on the private unshared room BEFORE publishing to self._rooms
            # so janitor/begin_shutdown can never observe an empty newborn room.
            player_id, raw_token, view = room.add_initial_host(clean_name, auth_user=auth_user)
            self._rooms[code] = room

        return {
            "room_code": code,
            "invite_path": f"/?room={code}",
            "player_id": player_id,
            "player_token": raw_token,
            "state": view,
        }

    def get_room(self, room_code: str) -> GameRoom:
        code = _normalize_room_code(room_code)
        with self._lock:
            room = self._rooms.get(code)
        if room is None or room.closed:
            raise RoomNotFoundError()
        return room

    def remove_if_closed(self, room_code: str) -> None:
        code = str(room_code).strip().upper()
        with self._lock:
            room = self._rooms.get(code)
            if room is not None and room.closed:
                self._rooms.pop(code, None)

    def join_room(
        self,
        room_code: str,
        *,
        nickname: str | None = None,
        room_password: str | None = None,
        reconnect_token: str | None = None,
        auth_user: str | None = None,
    ) -> dict[str, Any]:
        room = self.get_room(room_code)
        player_id, token, view, reconnected = room.join(
            nickname=nickname,
            room_password=room_password,
            reconnect_token=reconnect_token,
            auth_user=auth_user,
        )
        return {
            "room_code": room.room_code,
            "invite_path": f"/?room={room.room_code}",
            "player_id": player_id,
            "player_token": token,
            "reconnected": reconnected,
            "state": view,
        }

    def leave_room(self, room_code: str, player_token: str | None) -> bool:
        room = self.get_room(room_code)
        closed = room.leave(player_token)
        if closed:
            self.remove_if_closed(room.room_code)
        return closed

    def takeover_seat(
        self, room_code: str, player_token: str | None, target_seat: int
    ) -> tuple[dict[str, Any] | None, bool]:
        room = self.get_room(room_code)
        view, closed = room.takeover_seat(player_token, target_seat, reason="host_takeover")
        if closed:
            self.remove_if_closed(room.room_code)
        return view, closed

    def wait_for_ai_idle(self, room_code: str, timeout: float = 10.0) -> bool:
        code = _normalize_room_code(room_code)
        with self._lock:
            room = self._rooms.get(code)
        if room is None:
            return True
        return room.wait_for_ai_idle(timeout=timeout)

    def cleanup_expired_rooms(self, *, now: float | None = None) -> list[str]:
        check_now = time.monotonic() if now is None else float(now)
        with self._lock:
            snapshot = list(self._rooms.items())
        expired_rooms: list[tuple[str, GameRoom]] = []
        for code, room in snapshot:
            if room.is_expired(
                check_now,
                empty_ttl_sec=self.empty_room_ttl_sec,
                idle_ttl_sec=self.idle_room_ttl_sec,
            ):
                expired_rooms.append((code, room))
        removed: list[str] = []
        for code, room in expired_rooms:
            room.close(reason="room_expired")
            with self._lock:
                if self._rooms.get(code) is room:
                    self._rooms.pop(code, None)
                    removed.append(code)
        return removed

    def begin_shutdown(self) -> None:
        """Immediately wake/close all rooms and active SSE streams before Uvicorn waits on tasks."""
        with self._lock:
            self._shutting_down = True
            rooms = list(self._rooms.values())
            self._rooms.clear()
        for room in rooms:
            room.close(reason="server_shutdown")

    def shutdown(self) -> None:
        self.begin_shutdown()
        self._executor.shutdown(wait=False, cancel_futures=True)
