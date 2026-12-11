from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

DEFAULT_HEADLESS_TIMEOUT_SECONDS = 45.0
DEFAULT_HEADLESS_BUDGET_SECONDS = 25.0
DEFAULT_HEADLESS_COOLDOWN_SECONDS = 300.0
OPENCODE_STDERR_ERROR_RE = re.compile(r'error\.error="((?:[^"\\]|\\.)*)"')
FATAL_HEADLESS_ERROR_MARKERS = (
    "ai_retryerror",
    "free usage limit",
    "usage limit",
    "limit reached",
    "quota",
    "rate limit",
    "model is unavailable",
    "not found",
    "unauthorized",
    "forbidden",
    "401",
    "402",
    "403",
    "404",
    "429",
)


def _content_chunks(content: Any) -> list[str]:
    chunks = []
    for item in content:
        if (
            isinstance(item, dict)
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
        ):
            chunks.append(item["text"])
        elif isinstance(item, str):
            chunks.append(item)
    return chunks


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        return "\n".join(_content_chunks(content))
    return json.dumps(content, ensure_ascii=False)


def _message_text(message: Mapping[str, Any]) -> str | None:
    role = str(message.get("role") or "user")
    text = _content_text(message.get("content"))
    return f"{role.upper()}:\n{text}" if text else None


def render_prompt_for_headless(payload: Mapping[str, Any]) -> str:
    """Flatten OpenAI-style messages into a single prompt for `opencode run`."""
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


def _parse_event(line: str) -> dict[str, Any] | None:
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return None
    return event if isinstance(event, dict) else None


def _event_text(event: Mapping[str, Any]) -> str | None:
    part = event.get("part")
    if isinstance(part, dict) and isinstance(part.get("text"), str):
        return part["text"]
    return None


def _event_error(event: Mapping[str, Any]) -> str | None:
    error = event.get("error")
    if isinstance(error, dict):
        return error.get("message") or error.get("name") or str(error)
    return str(error) if error else None


def parse_opencode_json_output(stdout: str | None) -> tuple[str | None, str | None]:
    """Extract final assistant text/error from `opencode run --format json` output."""
    text = None
    error_message = None
    for line in (stdout or "").splitlines():
        event = _parse_event(line.strip())
        if event is None:
            continue
        if event.get("type") == "text":
            text = _event_text(event) or text
        if event.get("type") == "error":
            error_message = _event_error(event) or error_message
    return text, error_message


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
    if (
        "not found" in msg
        or "unavailable" in msg
        or ("model" in msg and "unknown" in msg)
    ):
        return 404
    return 502


def extract_fatal_opencode_stderr_error(line: str | None) -> str | None:
    """Return an error message if a stderr log line indicates a terminal failure."""
    if not line or "level=ERROR" not in line:
        return None
    if "small=true" in line and "agent=title" in line:
        return None
    match = OPENCODE_STDERR_ERROR_RE.search(line)
    if match:
        message = match.group(1).replace('\\"', '"').replace("\\\\", "\\")
    elif 'message="stream error"' in line:
        message = line.strip()
    else:
        return None
    lowered = message.lower()
    if any(marker in lowered for marker in FATAL_HEADLESS_ERROR_MARKERS):
        return message
    return None
