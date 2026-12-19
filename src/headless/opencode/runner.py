from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

STDERR_ERROR_RE = re.compile(r'error\.error="((?:[^"\\]|\\.)*)"')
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


def build_command(command: str, model: str, agent: Any = None) -> list[str]:
    """Build the `opencode run` argv for one headless request.

    `--log-level` takes a lowercase level (2.4+); an upper-case `ERROR` is
    rejected and the CLI prints its help instead of running the request. The
    prompt is not part of argv: `opencode run` reads it from stdin (see
    `prompt_stdin`).
    """
    argv = [
        command,
        "run",
        "--format",
        "json",
        "--model",
        f"opencode/{model}",
        "--print-logs",
        "--log-level",
        "error",
    ]
    if agent:
        argv.extend(["--agent", str(agent)])
    return argv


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


def parse_json_output(stdout: str | None) -> tuple[str | None, str | None]:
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


def extract_fatal_stderr_error(line: str | None) -> str | None:
    """Return an error message if a stderr log line indicates a terminal failure."""
    if not line or "level=ERROR" not in line:
        return None
    if "small=true" in line and "agent=title" in line:
        return None
    match = STDERR_ERROR_RE.search(line)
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
