"""交互式对局与联机房间 WebUI 模块."""

from __future__ import annotations

from liars_agent.ui.app import InteractiveSessionManager, create_ui, launch_ui

__all__ = [
    "InteractiveSessionManager",
    "create_ui",
    "launch_ui",
    "RoomManager",
    "create_multiplayer_app",
]


def __getattr__(name: str):
    """PEP 562 lazy exports so importing `liars_agent.ui.app` never pulls FastAPI/Pydantic."""
    if name == "RoomManager":
        from liars_agent.ui.rooms import RoomManager

        return RoomManager
    if name == "create_multiplayer_app":
        from liars_agent.ui.server import create_multiplayer_app

        return create_multiplayer_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
