from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterable, Mapping

_TOOL_CALL_START_RE = re.compile(r"```[ \t]*tool_call\b", re.IGNORECASE)
_TOOL_CALL_END_RE = re.compile(r"\s*```")
_JSON_DECODER = json.JSONDecoder()


def _normalize_tool_call(value: object) -> dict[str, object] | None:
    if not isinstance(value, dict):
        return None
    # Accept both flat {"name": ..., "arguments": ...} and nested
    # OpenAI {"function": {"name": ..., "arguments": ...}} shapes.
    function = value.get("function")
    source = function if isinstance(function, dict) else value
    name = source.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    arguments = source.get("arguments")
    if arguments is None:
        arguments = source.get("parameters")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    call_id = value.get("id")
    if not isinstance(call_id, str) or not call_id:
        call_id = f"call_{uuid.uuid4().hex[:24]}"
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name.strip(),
            "arguments": arguments,
        },
    }


def _decode_fence_value(text: str, start: int) -> tuple[object, int | None]:
    """Decode the JSON value after a ```tool_call marker.

    A regex match up to the next ``` truncates calls whose arguments contain
    markdown fences, which Gemini emits for file content. Decoding the value
    lets the JSON parser find the real end, closing fence or not.
    """
    offset = start
    while offset < len(text) and text[offset] in " \t\r\n":
        offset += 1
    try:
        return _JSON_DECODER.raw_decode(text, offset)
    except json.JSONDecodeError:
        return None, None


def _scan_text_tool_calls(
    text: str,
) -> tuple[list[dict[str, object]], list[tuple[int, int]]]:
    """Return (calls, spans) for ```tool_call fences in text."""
    calls = []
    spans = []
    position = 0
    while True:
        match = _TOOL_CALL_START_RE.search(text, position)
        if not match:
            break
        value, end = _decode_fence_value(text, match.end())
        if value is None:
            position = match.end()
            continue
        closing = _TOOL_CALL_END_RE.match(text, end)
        if closing is not None:
            end = closing.end()
        items = value if isinstance(value, list) else [value]
        found = [call for call in map(_normalize_tool_call, items) if call]
        if found:
            calls.extend(found)
            spans.append((match.start(), end))
            position = end
        else:
            position = match.end()
    return calls, spans


def parse_text_tool_calls(text: object) -> list[dict[str, object]]:
    """Parse textual tool calls emitted as ```tool_call fences."""
    if not isinstance(text, str) or "tool_call" not in text.lower():
        return []
    calls, _ = _scan_text_tool_calls(text)
    return calls


def _strip_tool_call_text(text: object) -> object:
    if not isinstance(text, str):
        return text
    _, spans = _scan_text_tool_calls(text)
    if not spans:
        return text.strip()
    pieces = []
    cursor = 0
    for start, end in spans:
        pieces.append(text[cursor:start])
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces).strip()


def repair_openai_message(message: object) -> tuple[object, bool]:
    """Convert textual tool_call blocks in assistant content into tool_calls."""
    if not isinstance(message, dict):
        return message, False
    if message.get("role") != "assistant" or message.get("tool_calls"):
        return message, False
    content = message.get("content")
    if not isinstance(content, str):
        return message, False
    calls = parse_text_tool_calls(content)
    if not calls:
        return message, False
    updated = dict(message)
    updated["content"] = _strip_tool_call_text(content) or None
    updated["tool_calls"] = calls
    return updated, True


def repair_openai_response_body(body: bytes) -> tuple[bytes, bool]:
    """Repair a non-stream OpenAI chat completion JSON body."""
    try:
        payload = json.loads(body)
    except Exception:
        return body, False
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return body, False
    changed = False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        repaired, did = repair_openai_message(choice.get("message"))
        if not did:
            continue
        choice["message"] = repaired
        if choice.get("finish_reason") in (None, "stop"):
            choice["finish_reason"] = "tool_calls"
        changed = True
    if not changed:
        return body, False
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    ), True


def _extract_sse_payloads(body_text: str) -> list[str]:
    events = []
    for block in body_text.replace("\r\n", "\n").split("\n\n"):
        data_lines = [
            line[5:].lstrip() for line in block.split("\n") if line.startswith("data:")
        ]
        if data_lines:
            events.append("\n".join(data_lines))
    return events


def _choice_content(choice: Mapping[str, object]) -> str:
    for key in ("delta", "message"):
        part = choice.get(key)
        if isinstance(part, dict) and isinstance(part.get("content"), str):
            return part["content"]
    return ""


def _sse_chunk(
    completion_id: str,
    created: object,
    model: object,
    delta: Mapping[str, object],
    finish_reason: str | None = None,
) -> dict[str, object]:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _sse_payloads_or_none(body: bytes) -> list[str] | None:
    """Decoded SSE payloads from body, or None when it cannot be repaired."""
    try:
        text = body.decode("utf-8")
    except Exception:
        return None
    if "tool_call" not in text.lower():
        return None
    return _extract_sse_payloads(text) or None


def _collect_sse_content(
    payloads: Iterable[str],
) -> tuple[dict[str, object] | None, str] | None:
    """(template, content) from SSE payloads, or None on malformed JSON."""
    template = None
    content_parts = []
    for raw in payloads:
        if raw.strip() == "[DONE]":
            continue
        try:
            event = json.loads(raw)
        except Exception:
            return None
        if not isinstance(event, dict):
            continue
        template = template or event
        for choice in event.get("choices") or []:
            if isinstance(choice, dict):
                content_parts.append(_choice_content(choice))
    return template, "".join(content_parts)


def _tool_call_chunks(
    template: Mapping[str, object] | None, calls: Iterable[Mapping[str, object]]
) -> list[dict[str, object]]:
    template = template or {}
    model = template.get("model")
    created = template.get("created", 0)
    completion_id = template.get("id") or f"chatcmpl-{uuid.uuid4().hex[:24]}"
    chunks = [
        _sse_chunk(
            completion_id, created, model, {"role": "assistant", "content": None}
        )
    ]
    for index, call in enumerate(calls):
        chunks.append(
            _sse_chunk(
                completion_id,
                created,
                model,
                {
                    "tool_calls": [
                        {
                            "index": index,
                            "id": call["id"],
                            "type": "function",
                            "function": call["function"],
                        }
                    ]
                },
            )
        )
    chunks.append(_sse_chunk(completion_id, created, model, {}, "tool_calls"))
    return chunks


def _render_sse_chunks(chunks: Iterable[Mapping[str, object]]) -> bytes:
    out = "".join(
        f"data: {json.dumps(chunk, ensure_ascii=False, separators=(',', ':'))}\n\n"
        for chunk in chunks
    )
    return (out + "data: [DONE]\n\n").encode("utf-8")


def repair_sse_body(body: bytes) -> tuple[bytes, bool]:
    """Repair an SSE chat completion stream where tool calls were emitted as text."""
    payloads = _sse_payloads_or_none(body)
    if payloads is None:
        return body, False
    collected = _collect_sse_content(payloads)
    if collected is None:
        return body, False
    template, content = collected
    calls = parse_text_tool_calls(content)
    if not calls:
        return body, False
    return _render_sse_chunks(_tool_call_chunks(template, calls)), True
