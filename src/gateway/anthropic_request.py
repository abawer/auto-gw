"""Translate Anthropic Messages requests into gateway (OpenAI) payloads."""

from __future__ import annotations

import json
from collections.abc import Mapping

# Anthropic extended-thinking budgets at or above this map to a high effort.
HIGH_REASONING_BUDGET = 16000


def to_openai_payload(payload: Mapping[str, object]) -> dict[str, object]:
    """Translate one Anthropic ``/v1/messages`` body into a chat payload."""
    body: dict[str, object] = {
        "model": str(payload.get("model") or ""),
        "messages": _messages(payload),
    }
    _copy_sampling(payload, body)
    tools = _tools(payload.get("tools"))
    if tools:
        body["tools"] = tools
        choice = _tool_choice(payload.get("tool_choice"))
        if choice is not None:
            body["tool_choice"] = choice
    effort = _reasoning_effort(payload.get("thinking"))
    if effort is not None:
        body["reasoning_effort"] = effort
    return body


def estimate_input_tokens(payload: Mapping[str, object]) -> int:
    """Rough prompt size for ``/v1/messages/count_tokens`` (~4 chars/token)."""
    text = json.dumps(
        {
            "system": payload.get("system"),
            "messages": payload.get("messages"),
            "tools": payload.get("tools"),
        },
        ensure_ascii=False,
    )
    return max(1, len(text) // 4)


def _copy_sampling(payload: Mapping[str, object], body: dict[str, object]) -> None:
    for field in ("max_tokens", "temperature", "top_p"):
        value = payload.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            body[field] = value
    stops = payload.get("stop_sequences")
    if isinstance(stops, list) and stops:
        body["stop"] = [str(stop) for stop in stops]
    if payload.get("stream") is True:
        body["stream"] = True


def _messages(payload: Mapping[str, object]) -> list[dict[str, object]]:
    messages: list[dict[str, object]] = []
    system = _text_of(payload.get("system"))
    if system:
        messages.append({"role": "system", "content": system})
    raw = payload.get("messages")
    for message in raw if isinstance(raw, list) else []:
        if isinstance(message, Mapping):
            messages.extend(_convert_message(message))
    return messages


def _convert_message(message: Mapping[str, object]) -> list[dict[str, object]]:
    if message.get("role") == "assistant":
        assistant = _assistant(message.get("content"))
        return [assistant] if assistant is not None else []
    return _user(message.get("content"))


def _user(content: object) -> list[dict[str, object]]:
    if isinstance(content, str):
        return [{"role": "user", "content": content}]
    blocks = (
        [block for block in content if isinstance(block, Mapping)]
        if isinstance(content, list)
        else []
    )
    results = [
        _tool_message(block) for block in blocks if block.get("type") == "tool_result"
    ]
    parts = _user_parts(blocks)
    messages = [message for message in results if message is not None]
    if parts:
        messages.append({"role": "user", "content": parts})
    return messages


def _assistant(content: object) -> dict[str, object] | None:
    blocks = _blocks(content)
    texts = [_text_part(block) for block in blocks if block.get("type") == "text"]
    calls = [_call(block) for block in blocks if block.get("type") == "tool_use"]
    calls = [call for call in calls if call is not None]
    # Preserve thinking (the gateway's hidden-hint channel, e.g. collapsed
    # <details> answers) as reasoning_content so the next turn still sees
    # what it hid. The Anthropic signature is ours, so it is dropped.
    thinkings = [
        str(block.get("thinking") or "")
        for block in blocks
        if block.get("type") == "thinking"
    ]
    thinkings = [text for text in thinkings if text]
    if not any(texts) and not calls and not thinkings:
        return None
    message: dict[str, object] = {
        "role": "assistant",
        "content": "\n\n".join(text for text in texts if text),
    }
    if thinkings:
        message["reasoning_content"] = "\n\n".join(thinkings)
    if calls:
        message["tool_calls"] = calls
    return message


def _tool_message(block: Mapping[str, object]) -> dict[str, object] | None:
    identifier = block.get("tool_use_id")
    if not isinstance(identifier, str) or not identifier:
        return None
    return {
        "role": "tool",
        "tool_call_id": identifier,
        "content": _tool_result_text(block.get("content")),
    }


def _tool_result_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    return "\n\n".join(_text_part(block) for block in content if _text_part(block))


def _user_parts(blocks: list[Mapping[str, object]]) -> str | list[dict[str, object]]:
    texts = [_text_part(block) for block in blocks if block.get("type") == "text"]
    images = [_image_part(block) for block in blocks if block.get("type") == "image"]
    images = [part for part in images if part is not None]
    if images:
        parts = [{"type": "text", "text": text} for text in texts if text]
        return parts + images
    return "\n\n".join(text for text in texts if text)


def _image_part(block: Mapping[str, object]) -> dict[str, object] | None:
    source = block.get("source")
    if not isinstance(source, Mapping):
        return None
    if source.get("type") == "base64" and source.get("data"):
        media = source.get("media_type") or "image/png"
        url = f"data:{media};base64,{source['data']}"
        return {"type": "image_url", "image_url": {"url": url}}
    if source.get("type") == "url" and source.get("url"):
        return {"type": "image_url", "image_url": {"url": str(source["url"])}}
    return None


def _call(block: Mapping[str, object]) -> dict[str, object] | None:
    name = block.get("name")
    identifier = block.get("id")
    if not isinstance(name, str) or not name or not isinstance(identifier, str):
        return None
    arguments = block.get("input")
    if not isinstance(arguments, (dict, list)):
        arguments = {}
    return {
        "id": identifier,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(
                arguments, separators=(",", ":"), ensure_ascii=False
            ),
        },
    }


def _blocks(content: object) -> list[Mapping[str, object]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return (
        [block for block in content if isinstance(block, Mapping)]
        if isinstance(content, list)
        else []
    )


def _text_of(content: object) -> str:
    if isinstance(content, str):
        return content
    return "\n\n".join(
        _text_part(block) for block in _blocks(content) if _text_part(block)
    )


def _text_part(block: object) -> str:
    if isinstance(block, Mapping) and block.get("type") == "text":
        return str(block.get("text") or "")
    return ""


def _tools(raw: object) -> list[dict[str, object]]:
    tools = []
    for tool in raw if isinstance(raw, list) else []:
        if not isinstance(tool, Mapping) or not isinstance(tool.get("name"), str):
            continue
        if not tool["name"]:
            continue
        function: dict[str, object] = {
            "name": tool["name"],
            "parameters": _schema(tool.get("input_schema")),
        }
        if isinstance(tool.get("description"), str) and tool["description"]:
            function["description"] = tool["description"]
        tools.append({"type": "function", "function": function})
    return tools


def _schema(raw: object) -> dict[str, object]:
    return raw if isinstance(raw, dict) else {"type": "object", "properties": {}}


def _tool_choice(raw: object) -> object:
    if not isinstance(raw, Mapping):
        return None
    kind = raw.get("type")
    if kind == "auto":
        return "auto"
    if kind == "any":
        return "required"
    if kind == "none":
        return "none"
    if kind == "tool" and isinstance(raw.get("name"), str) and raw["name"]:
        return {"type": "function", "function": {"name": raw["name"]}}
    return None


def _reasoning_effort(thinking: object) -> str | None:
    if not isinstance(thinking, Mapping) or thinking.get("type") != "enabled":
        return None
    budget = thinking.get("budget_tokens")
    if isinstance(budget, int) and budget >= HIGH_REASONING_BUDGET:
        return "high"
    return "medium"
