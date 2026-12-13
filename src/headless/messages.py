from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any


def content_text(content: Any) -> str:
    """Flatten OpenAI message content (string or part list) into plain text."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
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
        return "\n".join(chunks)
    return json.dumps(content, ensure_ascii=False)


def digest(value: Any) -> str:
    """Stable digest of a JSON-serialisable value."""
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def request_key(messages: Any, tools: Any) -> str:
    """Digest identifying one client request (history plus tool declarations)."""
    return digest({"messages": messages, "tools": tools})


def tool_results(messages: Sequence[Any]) -> list[tuple[str, str]]:
    """Return tool results that answer the latest assistant tool-call message.

    Completed turns keep their old tool messages in the client history; those
    must not re-enter a bridge continuation path on a later user turn.
    """
    last_assistant = -1
    for index, message in enumerate(messages):
        if isinstance(message, dict) and message.get("role") == "assistant":
            last_assistant = index
    if last_assistant < 0:
        return []
    assistant = messages[last_assistant]
    if not isinstance(assistant, dict) or not assistant.get("tool_calls"):
        return []
    results = []
    for message in messages[last_assistant + 1 :]:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        call_id = message.get("tool_call_id")
        if isinstance(call_id, str) and call_id:
            results.append((call_id, content_text(message.get("content"))))
    return results
