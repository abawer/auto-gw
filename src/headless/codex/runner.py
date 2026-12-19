from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


def build_command(command: str, model: str) -> list[str]:
    """Build the `codex exec` argv for one headless request.

    `--json` streams JSONL events on stdout; `--skip-git-repo-check` lets the
    CLI run from the gateway's container directory, which is not a git repo.
    Sandbox/approval policy is left to the CLI's own config, like opencode.
    The startup update check is switched off through the deploy-managed
    `codex-home/config.toml` (`check_for_update_on_startup = false`), which is
    the documented setting; the prompt is not part of argv because
    `codex exec` reads it from stdin (see `prompt_stdin`).
    """
    return [
        command,
        "exec",
        "--json",
        "--skip-git-repo-check",
        "--model",
        model,
    ]


def _parse_event(line: str) -> dict[str, Any] | None:
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return None
    return event if isinstance(event, dict) else None


def _event_error(event: Mapping[str, Any]) -> str | None:
    error = event.get("error")
    if isinstance(error, dict):
        return error.get("message") or error.get("name") or str(error)
    return str(error) if error else None


def _agent_message_text(event: Mapping[str, Any]) -> str | None:
    item = event.get("item")
    if (
        isinstance(item, dict)
        and item.get("type") == "agent_message"
        and isinstance(item.get("text"), str)
    ):
        return item["text"]
    return None


def parse_json_output(stdout: str | None) -> tuple[str | None, str | None]:
    """Extract final assistant text/error from `codex exec --json` output."""
    text = None
    error_message = None
    for line in (stdout or "").splitlines():
        event = _parse_event(line.strip())
        if event is None:
            continue
        event_type = event.get("type")
        if event_type == "item.completed":
            text = _agent_message_text(event) or text
        if event_type in {"turn.failed", "error"}:
            error_message = _event_error(event) or error_message
    return text, error_message
