"""Translate gateway (OpenAI) responses into Anthropic Messages shapes."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Mapping

from src.gateway.forwarding import write_chunk

STOP_REASONS = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "end_turn",
}

# Anthropic thinking blocks carry a signature the client must echo back.
# This gateway is the server, so a stable placeholder is enough for the
# round trip; the request translator ignores it.
THINKING_SIGNATURE = "auto-gateway"

_DETAILS_RE = re.compile(
    r"<details\b[^>]*>(.*?)</details\s*>", re.IGNORECASE | re.DOTALL
)
_DETAILS_OPEN_RE = re.compile(r"<details\b[^>]*>", re.IGNORECASE)
_SUMMARY_RE = re.compile(r"<summary\b[^>]*>.*?</summary\s*>", re.IGNORECASE | re.DOTALL)

ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
    500: "api_error",
    502: "api_error",
    503: "api_error",
    504: "api_error",
    529: "overloaded_error",
}


def message_from_response(
    response: Mapping[str, object], model: str
) -> dict[str, object]:
    """Collapse one buffered OpenAI completion into an Anthropic message."""
    choices = response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    if not isinstance(choice, Mapping):
        choice = {}
    translator = _Translator(model)
    translator.feed(
        {
            "choices": [
                {
                    "delta": choice.get("message") or {},
                    "finish_reason": choice.get("finish_reason"),
                }
            ],
            "usage": response.get("usage"),
        }
    )
    return translator.message()


def events_from_stream(body: bytes, model: str) -> list[tuple[str, dict[str, object]]]:
    """Replay a buffered OpenAI SSE body as Anthropic stream events."""
    translator = _Translator(model)
    for chunk in _stream_payloads(body):
        if "error" in chunk:
            return _error_events(chunk["error"])
        translator.feed(chunk)
    return translator.events()


def message_from_stream(body: bytes, model: str) -> dict[str, object]:
    """Collapse a buffered OpenAI SSE body into an Anthropic message."""
    translator = _Translator(model)
    for chunk in _stream_payloads(body):
        if "error" in chunk:
            break
        translator.feed(chunk)
    return translator.message()


def events_from_message(
    message: Mapping[str, object],
) -> list[tuple[str, dict[str, object]]]:
    """Synthesize Anthropic stream events for an already-built message."""
    content = message.get("content")
    blocks = content if isinstance(content, list) else []
    usage = message.get("usage")
    input_tokens = (
        _as_int(usage.get("input_tokens")) if isinstance(usage, Mapping) else 0
    )
    events: list[tuple[str, dict[str, object]]] = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": message.get("id"),
                    "type": "message",
                    "role": "assistant",
                    "model": message.get("model"),
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": input_tokens, "output_tokens": 0},
                },
            },
        )
    ]
    for index, block in enumerate(blocks):
        events.extend(_block_events(index, block))
    output_tokens = (
        _as_int(usage.get("output_tokens")) if isinstance(usage, Mapping) else 0
    )
    events.append(
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": message.get("stop_reason") or "end_turn",
                    "stop_sequence": None,
                },
                "usage": {"output_tokens": output_tokens},
            },
        )
    )
    events.append(("message_stop", {"type": "message_stop"}))
    return events


def send_error(
    handler: object,
    status: int,
    message: str,
    retry_after: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> None:
    """Write an Anthropic-shaped error response."""
    payload = {
        "type": "error",
        "error": {"type": error_type(status), "message": message},
    }
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    encoded = body.encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(encoded)))
    if retry_after:
        handler.send_header("Retry-After", retry_after)
    if headers:
        for name, value in headers.items():
            handler.send_header(name, value)
    handler.end_headers()
    handler.wfile.write(encoded)


def error_type(status: int) -> str:
    """Map an HTTP status onto an Anthropic error type."""
    return ERROR_TYPES.get(status, "api_error")


def upstream_error_message(body: bytes) -> str:
    """Extract a human message from an upstream error body."""
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "Upstream request failed"
    if not isinstance(parsed, Mapping):
        return "Upstream request failed"
    error = parsed.get("error")
    if isinstance(error, str) and error:
        return error
    if isinstance(error, Mapping) and isinstance(error.get("message"), str):
        return error["message"]
    if isinstance(parsed.get("message"), str) and parsed["message"]:
        return parsed["message"]
    return "Upstream request failed"


def write_events(
    events: list[tuple[str, dict[str, object]]],
    handler: object,
    provider: str | None = None,
    model: str | None = None,
) -> None:
    """Stream translated events to the client as Anthropic SSE."""
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    if provider:
        handler.send_header("X-Fallback-Provider", provider)
    if model is not None:
        handler.send_header("X-Fallback-Model", model)
    handler.send_header("Connection", "close")
    handler.send_header("Transfer-Encoding", "chunked")
    handler.end_headers()
    handler.close_connection = True
    for name, data in events:
        payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
        write_chunk(handler, f"event: {name}\ndata: {payload}\n\n".encode())
    handler.wfile.write(b"0\r\n\r\n")
    handler.wfile.flush()


def _block_events(index: int, block: object) -> list[tuple[str, dict[str, object]]]:
    if not isinstance(block, Mapping):
        return []
    if block.get("type") == "tool_use":
        arguments = block.get("input")
        serialized = json.dumps(
            arguments if isinstance(arguments, (dict, list)) else {},
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return [
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {
                        "type": "tool_use",
                        "id": block.get("id") or f"toolu_{index}",
                        "name": block.get("name") or "tool",
                        "input": {},
                    },
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "input_json_delta", "partial_json": serialized},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": index}),
        ]
    if block.get("type") == "thinking":
        return _thinking_events(index, block)
    text = str(block.get("text") or "")
    events: list[tuple[str, dict[str, object]]] = [
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": index,
                "content_block": {"type": "text", "text": ""},
            },
        )
    ]
    if text:
        events.append(
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "text_delta", "text": text},
                },
            )
        )
    events.append(
        ("content_block_stop", {"type": "content_block_stop", "index": index})
    )
    return events


def _thinking_events(
    index: int, block: Mapping[str, object]
) -> list[tuple[str, dict[str, object]]]:
    text = str(block.get("thinking") or "")
    signature = str(block.get("signature") or THINKING_SIGNATURE)
    events: list[tuple[str, dict[str, object]]] = [
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": index,
                "content_block": {"type": "thinking", "thinking": ""},
            },
        )
    ]
    if text:
        events.append(
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "thinking_delta", "thinking": text},
                },
            )
        )
    events.append(
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "signature_delta", "signature": signature},
            },
        )
    )
    events.append(
        ("content_block_stop", {"type": "content_block_stop", "index": index})
    )
    return events


def _error_events(error: object) -> list[tuple[str, dict[str, object]]]:
    message = "Upstream stream error"
    if isinstance(error, str) and error:
        message = error
    elif isinstance(error, Mapping) and isinstance(error.get("message"), str):
        message = error["message"]
    return [
        ("error", {"type": "error", "error": {"type": "api_error", "message": message}})
    ]


def _stream_payloads(body: bytes) -> list[dict[str, object]]:
    payloads = []
    for line in body.decode("utf-8", "replace").splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if not data or data == "[DONE]":
            continue
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            payloads.append(parsed)
    return payloads


def _tool_input(raw: str) -> dict[str, object]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _as_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def _thinking_block(text: str) -> dict[str, object]:
    return {"type": "thinking", "thinking": text, "signature": THINKING_SIGNATURE}


def _text_block(text: str) -> dict[str, object]:
    return {"type": "text", "text": text}


def _is_empty_text(block: Mapping[str, object]) -> bool:
    return block.get("type") == "text" and not block.get("text")


def _reasoning_text(source: Mapping[str, object]) -> str:
    """Plaintext reasoning from an OpenAI delta/message, deduplicated.

    Providers such as Kilo send the same summary twice: once in
    ``reasoning`` and again in ``reasoning_details``. Prefer the structured
    details and ignore encrypted entries, which must never surface.
    """
    summaries = []
    details = source.get("reasoning_details")
    for item in details if isinstance(details, list) else []:
        if not isinstance(item, Mapping) or item.get("type") == "reasoning.encrypted":
            continue
        for field in ("summary", "text"):
            value = item.get(field)
            if isinstance(value, str) and value:
                summaries.append(value)
                break
    if summaries:
        return "".join(summaries)
    for field in ("reasoning_content", "reasoning"):
        value = source.get(field)
        if isinstance(value, str) and value:
            return value
    return ""


def _strip_summary(inner: str) -> str:
    return _SUMMARY_RE.sub("", inner).strip()


def _split_details(text: str) -> list[dict[str, object]]:
    """Split text on collapsible ``<details>`` spans into text/thinking blocks.

    Terminal clients (Claude Code) cannot render collapsible HTML, so hidden
    answer/hint sections would otherwise show as raw tags with the answer
    spoiled. Anthropic thinking blocks are the native hidden channel there.
    An unclosed ``<details>`` (truncated reply) hides the remainder too.
    """
    blocks: list[dict[str, object]] = []
    position = 0
    for match in _DETAILS_RE.finditer(text):
        if match.start() > position:
            blocks.append(_text_block(text[position : match.start()]))
        inner = _strip_summary(match.group(1))
        if inner:
            blocks.append(_thinking_block(inner))
        position = match.end()
    tail = text[position:]
    opening = _DETAILS_OPEN_RE.search(tail)
    if opening is None:
        if tail:
            blocks.append(_text_block(tail))
        return blocks
    if opening.start() > 0:
        blocks.append(_text_block(tail[: opening.start()]))
    inner = _strip_summary(tail[opening.end() :])
    if inner:
        blocks.append(_thinking_block(inner))
    return blocks


def _merge_adjacent(blocks: list[dict[str, object]]) -> list[dict[str, object]]:
    merged: list[dict[str, object]] = []
    for block in blocks:
        if (
            merged
            and block.get("type") in ("text", "thinking")
            and merged[-1].get("type") == block["type"]
        ):
            field = "text" if block["type"] == "text" else "thinking"
            merged[-1][field] = str(merged[-1].get(field) or "") + str(
                block.get(field) or ""
            )
        else:
            merged.append(dict(block))
    return merged


class _Translator:
    """Accumulate OpenAI deltas into an Anthropic message.

    Blocks are buffered raw (text may still carry ``<details>`` spans) and
    split into text/thinking blocks only at finalization, so streamed
    chunks can be classified regardless of where chunk boundaries fall.
    Events are synthesized from that final message.
    """

    def __init__(self, model: str) -> None:
        self.model = model
        self.identifier = f"msg_{uuid.uuid4().hex}"
        self.blocks: list[dict[str, object]] = []
        self.arguments: dict[int, str] = {}
        self.tool_blocks: dict[int, int] = {}
        self.stop_reason: str | None = None
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self.open_index: int | None = None

    def feed(self, chunk: Mapping[str, object]) -> None:
        usage = chunk.get("usage")
        if isinstance(usage, Mapping):
            self._set_usage(usage)
        choices = chunk.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        if not isinstance(choice, Mapping):
            return
        delta = choice.get("delta")
        if isinstance(delta, Mapping):
            self._thinking(_reasoning_text(delta))
            self._content(delta.get("content"))
            calls = delta.get("tool_calls")
            for call in calls if isinstance(calls, list) else []:
                if isinstance(call, Mapping):
                    self._tool(call)
            legacy = delta.get("function_call")
            if isinstance(legacy, Mapping):
                self._tool({"index": 0, "function": legacy})
        finish = choice.get("finish_reason")
        if isinstance(finish, str) and finish:
            self.stop_reason = finish

    def message(self) -> dict[str, object]:
        final: list[dict[str, object]] = []
        for index, block in enumerate(self.blocks):
            final.extend(self._final_blocks(index, block))
        content = _merge_adjacent(
            [block for block in final if not _is_empty_text(block)]
        )
        if not content:
            content = [{"type": "text", "text": ""}]
        return {
            "id": self.identifier,
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": content,
            "stop_reason": self._stop(),
            "stop_sequence": None,
            "usage": dict(self.usage),
        }

    def events(self) -> list[tuple[str, dict[str, object]]]:
        return events_from_message(self.message())

    def _content(self, content: object) -> None:
        if isinstance(content, str):
            self._text(content)
            return
        for part in content if isinstance(content, list) else []:
            if not isinstance(part, Mapping):
                continue
            kind = part.get("type")
            if kind == "text":
                self._text(part.get("text"))
            elif kind in ("thinking", "reasoning"):
                self._thinking(
                    part.get("thinking") or part.get("text") or part.get("reasoning")
                )

    def _text(self, text: object) -> None:
        if not isinstance(text, str) or not text:
            return
        if self.open_index is None or self.blocks[self.open_index]["type"] != "text":
            self._close()
            self._open({"type": "text", "text": ""})
        self.blocks[self.open_index]["text"] += text

    def _thinking(self, text: object) -> None:
        if not isinstance(text, str) or not text:
            return
        if (
            self.open_index is None
            or self.blocks[self.open_index]["type"] != "thinking"
        ):
            self._close()
            self._open(_thinking_block(""))
        self.blocks[self.open_index]["thinking"] += text

    def _tool(self, call: Mapping[str, object]) -> None:
        function = call.get("function")
        function = function if isinstance(function, Mapping) else {}
        raw_index = call.get("index")
        key = (
            raw_index
            if isinstance(raw_index, int) and not isinstance(raw_index, bool)
            else 0
        )
        if key not in self.tool_blocks:
            self._close()
            block = {
                "type": "tool_use",
                "id": str(call.get("id") or f"toolu_{len(self.blocks)}"),
                "name": str(function.get("name") or "tool"),
                "input": {},
            }
            self.tool_blocks[key] = len(self.blocks)
            self._open(block)
        index = self.tool_blocks[key]
        arguments = function.get("arguments")
        if isinstance(arguments, str) and arguments:
            self.arguments[index] = self.arguments.get(index, "") + arguments

    def _open(self, block: dict[str, object]) -> None:
        self.open_index = len(self.blocks)
        self.blocks.append(block)

    def _close(self) -> None:
        self.open_index = None

    def _final_blocks(
        self, index: int, block: dict[str, object]
    ) -> list[dict[str, object]]:
        if block.get("type") == "text":
            return _split_details(str(block.get("text") or ""))
        final = dict(block)
        if final.get("type") == "tool_use":
            final["input"] = _tool_input(self.arguments.get(index, ""))
        if final.get("type") == "thinking" and not final.get("thinking"):
            return []
        return [final]

    def _stop(self) -> str:
        if self.stop_reason in STOP_REASONS:
            return STOP_REASONS[self.stop_reason]
        if any(block.get("type") == "tool_use" for block in self.blocks):
            return "tool_use"
        return "end_turn"

    def _set_usage(self, usage: Mapping[str, object]) -> None:
        self.usage["input_tokens"] = _as_int(usage.get("prompt_tokens"))
        self.usage["output_tokens"] = _as_int(usage.get("completion_tokens"))
