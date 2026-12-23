from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.headless.messages import content_text

DEFAULT_HEADLESS_TIMEOUT_SECONDS = 45.0
DEFAULT_HEADLESS_BUDGET_SECONDS = 25.0
DEFAULT_HEADLESS_COOLDOWN_SECONDS = 300.0


def _message_text(message: Mapping[str, Any]) -> str | None:
    role = str(message.get("role") or "user")
    text = content_text(message.get("content"))
    return f"{role.upper()}:\n{text}" if text else None


def render_prompt_for_headless(payload: Mapping[str, Any]) -> str:
    """Flatten OpenAI-style messages into a single prompt for a headless CLI."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return ""
    parts = []
    for message in messages:
        if isinstance(message, dict):
            part = _message_text(message)
            if part:
                parts.append(part)
    return "\n\n".join(parts).strip()


def classify_headless_error(message: str | None) -> int:
    msg = (message or "").lower()
    if (
        "rate limit" in msg
        or "usage limit" in msg
        or "limit reached" in msg
        or "quota" in msg
        or "429" in msg
    ):
        return 429
    if "unauthorized" in msg or "forbidden" in msg or "401" in msg or "403" in msg:
        return 401
    if "503" in msg or "service unavailable" in msg:
        return 503
    if (
        "not found" in msg
        or "unavailable" in msg
        or ("model" in msg and "unknown" in msg)
    ):
        return 404
    return 502
