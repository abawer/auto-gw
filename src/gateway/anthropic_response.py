"""Translate gateway (OpenAI) responses into Anthropic Messages shapes."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from typing import Any

from src.gateway.forwarding import write_chunk

STOP_REASONS = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "end_turn",
}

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


def message_from_response(response: Mapping[str, Any], model: str) -> dict[str, Any]:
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


def events_from_stream(body: bytes, model: str) -> list[tuple[str, dict[str, Any]]]:
    """Replay a buffered OpenAI SSE body as Anthropic stream events."""
    translator = _Translator(model)
    for chunk in _stream_payloads(body):
        if "error" in chunk:
            return _error_events(chunk["error"])
        translator.feed(chunk)
    return translator.events()


def message_from_stream(body: bytes, model: str) -> dict[str, Any]:
    """Collapse a buffered OpenAI SSE body into an Anthropic message."""
    translator = _Translator(model)
    for chunk in _stream_payloads(body):
        if "error" in chunk:
            break
        translator.feed(chunk)
    return translator.message()


def events_from_message(message: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Synthesize Anthropic stream events for an already-built message."""
    content = message.get("content")
    blocks = content if isinstance(content, list) else []
    usage = message.get("usage")
    input_tokens = (
        _as_int(usage.get("input_tokens")) if isinstance(usage, Mapping) else 0
    )
    events: list[tuple[str, dict[str, Any]]] = [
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
    handler: Any, status: int, message: str, retry_after: str | None = None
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
    events: list[tuple[str, dict[str, Any]]], handler: Any, provider: str | None = None
) -> None:
    """Stream translated events to the client as Anthropic SSE."""
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    if provider:
        handler.send_header("X-Fallback-Provider", provider)
    handler.send_header("Connection", "close")
    handler.send_header("Transfer-Encoding", "chunked")
    handler.end_headers()
    handler.close_connection = True
    for name, data in events:
        payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
        write_chunk(handler, f"event: {name}\ndata: {payload}\n\n".encode("utf-8"))
    handler.wfile.write(b"0\r\n\r\n")
    handler.wfile.flush()


def _block_events(index: int, block: Any) -> list[tuple[str, dict[str, Any]]]:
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
    text = str(block.get("text") or "")
    events: list[tuple[str, dict[str, Any]]] = [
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


def _error_events(error: Any) -> list[tuple[str, dict[str, Any]]]:
    message = "Upstream stream error"
    if isinstance(error, str) and error:
        message = error
    elif isinstance(error, Mapping) and isinstance(error.get("message"), str):
        message = error["message"]
    return [
        ("error", {"type": "error", "error": {"type": "api_error", "message": message}})
    ]


def _stream_payloads(body: bytes) -> list[dict[str, Any]]:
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


def _tool_input(raw: str) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _as_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


class _Translator:
    """Accumulate OpenAI deltas into both Anthropic events and a message."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.identifier = f"msg_{uuid.uuid4().hex}"
        self.blocks: list[dict[str, Any]] = []
        self.emitted: list[tuple[str, dict[str, Any]]] = []
        self.arguments: dict[int, str] = {}
        self.tool_blocks: dict[int, int] = {}
        self.stop_reason: str | None = None
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self.open_index: int | None = None

    def feed(self, chunk: Mapping[str, Any]) -> None:
        usage = chunk.get("usage")
        if isinstance(usage, Mapping):
            self._set_usage(usage)
        choices = chunk.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        if not isinstance(choice, Mapping):
            return
        delta = choice.get("delta")
        if isinstance(delta, Mapping):
            self._text(delta.get("content"))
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

    def message(self) -> dict[str, Any]:
        content = [
            self._final_block(index, block) for index, block in enumerate(self.blocks)
        ]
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

    def events(self) -> list[tuple[str, dict[str, Any]]]:
        if not self.blocks:
            self._open({"type": "text", "text": ""})
        self._close()
        head = (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": self.identifier,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": self.usage["input_tokens"],
                        "output_tokens": 0,
                    },
                },
            },
        )
        tail = [
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": self._stop(), "stop_sequence": None},
                    "usage": {"output_tokens": self.usage["output_tokens"]},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
        return [head, *self.emitted, *tail]

    def _text(self, text: Any) -> None:
        if not isinstance(text, str) or not text:
            return
        if self.open_index is None or self.blocks[self.open_index]["type"] != "text":
            self._close()
            self._open({"type": "text", "text": ""})
        self.blocks[self.open_index]["text"] += text
        self._delta({"type": "text_delta", "text": text})

    def _tool(self, call: Mapping[str, Any]) -> None:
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
            self.emitted.append(
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": arguments,
                        },
                    },
                )
            )

    def _open(self, block: dict[str, Any]) -> None:
        self.open_index = len(self.blocks)
        self.blocks.append(block)
        self.emitted.append(
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": self.open_index,
                    "content_block": dict(block),
                },
            )
        )

    def _close(self) -> None:
        if self.open_index is None:
            return
        self.emitted.append(
            (
                "content_block_stop",
                {"type": "content_block_stop", "index": self.open_index},
            )
        )
        self.open_index = None

    def _delta(self, delta: dict[str, Any]) -> None:
        self.emitted.append(
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": self.open_index,
                    "delta": delta,
                },
            )
        )

    def _final_block(self, index: int, block: dict[str, Any]) -> dict[str, Any]:
        final = dict(block)
        if final.get("type") == "tool_use":
            final["input"] = _tool_input(self.arguments.get(index, ""))
        return final

    def _stop(self) -> str:
        if self.stop_reason in STOP_REASONS:
            return STOP_REASONS[self.stop_reason]
        if any(block.get("type") == "tool_use" for block in self.blocks):
            return "tool_use"
        return "end_turn"

    def _set_usage(self, usage: Mapping[str, Any]) -> None:
        self.usage["input_tokens"] = _as_int(usage.get("prompt_tokens"))
        self.usage["output_tokens"] = _as_int(usage.get("completion_tokens"))
