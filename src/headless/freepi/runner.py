from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

FATAL_EVENT_TYPES = {"error", "response_error", "turn_error"}

# Port of free-pi-cli's provider registration (see register-provider.js); the
# headless pi CLI needs it to serve the free-pi backend.
DEFAULT_EXTENSION = Path(__file__).with_name("register-provider.js")


def build_command(
    command: str,
    model: str,
    agent_dir: str | None = None,
    provider: str | None = None,
    no_builtin_tools: bool = False,
    extension: str | Path | None = None,
) -> list[str]:
    """Build the `pi` argv for one headless request.

    The prompt is not part of argv: `pi --print` reads piped stdin (see
    `prompt_stdin`).
    """
    argv = [command, "--print", "--mode", "json", "--no-session"]
    if agent_dir:
        argv.extend(["--agent-dir", agent_dir])
    if provider:
        argv.extend(["--provider", provider])
    argv.extend(["--model", model])
    if no_builtin_tools:
        argv.append("--no-builtin-tools")
    if extension is not None:
        argv.extend(["--extension", str(extension)])
    return argv


def _parse_event(line: str) -> dict[str, Any] | None:
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return None
    return event if isinstance(event, dict) else None


def _content_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content or None
    if not isinstance(content, list):
        return None
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
    text = "".join(parts)
    return text or None


def _message_text(message: Any) -> str | None:
    if not isinstance(message, dict):
        return None
    return _content_text(message.get("content"))


def _error_message(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    if not isinstance(value, dict):
        return None
    for key in ("errorMessage", "message", "error", "detail"):
        nested = value.get(key)
        if isinstance(nested, str) and nested.strip():
            return nested
        if isinstance(nested, dict):
            message = nested.get("message") or nested.get("error")
            if isinstance(message, str) and message.strip():
                return message
    return None


def _assistant_error(event: Mapping[str, Any]) -> str | None:
    message = event.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return None
    if message.get("stopReason") != "error":
        return None
    return _error_message(message) or "pi headless request failed"


def parse_json_output(stdout: str | None) -> tuple[str | None, str | None]:
    """Extract final assistant text/error from `pi --mode json` output."""
    text = None
    error_message = None
    for line in (stdout or "").splitlines():
        event = _parse_event(line.strip())
        if event is None:
            continue
        event_type = str(event.get("type") or "")
        if event_type == "message_end":
            message = event.get("message")
            if isinstance(message, dict) and message.get("role") == "assistant":
                text = _message_text(message) or text
                error_message = _assistant_error(event) or error_message
        if event_type in FATAL_EVENT_TYPES:
            error_message = _error_message(event) or error_message
        if event_type == "agent_end":
            agent_error = _error_message(event)
            if agent_error:
                error_message = agent_error
    if error_message:
        return text, error_message
    return text, None
