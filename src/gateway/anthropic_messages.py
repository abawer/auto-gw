# Server logs intentionally use print(..., flush=True) for container stdout.
# ruff: noqa: T201
"""Serve the Anthropic ``/v1/messages`` surface over the fallback chain.

The gateway routes chat completions; Anthropic clients speak a different
protocol. This module translates a Messages request into the OpenAI payload
the fallback chain already understands, captures the gateway's response, and
translates it back — so Claude Code reaches the same providers, rotation
policy, and stats as every other client without a second proxy process.
"""

from __future__ import annotations

import json
import traceback

from src.gateway.anthropic_request import estimate_input_tokens, to_openai_payload
from src.gateway.anthropic_response import (
    events_from_message,
    events_from_stream,
    message_from_response,
    message_from_stream,
    send_error,
    upstream_error_message,
    write_events,
)
from src.gateway.forwarding import forward, send_json
from src.gateway.thought_signatures import request_session_key


def serve_messages(handler: object, server: object, payload: dict[str, object]) -> None:
    """Answer one Anthropic Messages request from the fallback chain."""
    openai_payload = to_openai_payload(payload)
    model = _resolve_model(server, str(openai_payload["model"]))
    if model is None:
        send_error(
            handler,
            400,
            "Model is not enabled on this gateway; set ANTHROPIC_MODEL=auto",
        )
        return
    openai_payload["model"] = model
    captured = _CaptureHandler(_session_headers(handler, openai_payload))
    try:
        forward(captured, server, openai_payload)
    except (BrokenPipeError, ConnectionResetError):
        return
    except Exception as error:
        print(
            f"[gateway] anthropic forwarding failed: {type(error).__name__}: {error}",
            flush=True,
        )
        print(traceback.format_exc().rstrip(), flush=True)
        if captured.status == 0:
            send_error(handler, 502, "Fallback upstream request failed")
            return
    if captured.status == 0:
        send_error(handler, 502, "Fallback upstream request failed")
        return
    _relay(handler, captured, payload, str(payload.get("model") or model))


def serve_count_tokens(
    handler: object, server: object, payload: dict[str, object]
) -> None:
    """Answer ``/v1/messages/count_tokens`` with a rough estimate."""
    del server
    send_json(handler, 200, {"input_tokens": estimate_input_tokens(payload)})


def _resolve_model(server: object, requested: str) -> str | None:
    models = list(getattr(server, "models", []))
    if requested in models:
        return requested
    # Anthropic clients hardcode their own model names. A gateway serving a
    # single model (the standard ``auto`` deploy) routes every request to it.
    if len(models) == 1:
        return models[0]
    return None


def _session_headers(handler: object, payload: dict[str, object]) -> _Headers:
    headers = _Headers(handler.headers)
    if not headers.get("X-OpenCode-Session"):
        # Claude Code has no session header of its own. Deriving one from the
        # conversation prefix keeps provider-side sessions and the Codex bridge
        # thread stable across turns instead of minting a new one per request.
        headers.set("X-OpenCode-Session", request_session_key({}, payload))
    return headers


def _relay(
    handler: object, captured: _CaptureHandler, payload: dict[str, object], model: str
) -> None:
    body = decode_chunked(captured.body) if captured.chunked else captured.body
    status = captured.status
    if status >= 400:
        send_error(
            handler,
            status,
            upstream_error_message(body),
            captured.header("retry-after") or None,
            headers=_captured_fallback_headers(captured),
        )
        return
    if "text/event-stream" in captured.header("content-type").lower():
        _relay_stream(handler, captured, body, payload, model)
        return
    _relay_json(handler, captured, body, payload, model)


def _captured_fallback_headers(captured: _CaptureHandler) -> dict[str, str]:
    """Copy the fallback provider/model headers the chain sent."""
    headers: dict[str, str] = {}
    provider = captured.header("x-fallback-provider")
    if provider:
        headers["X-Fallback-Provider"] = provider
    model = captured.header("x-fallback-model")
    if model:
        headers["X-Fallback-Model"] = model
    return headers


def _relay_stream(
    handler: object,
    captured: _CaptureHandler,
    body: bytes,
    payload: dict[str, object],
    model: str,
) -> None:
    headers = _captured_fallback_headers(captured)
    if payload.get("stream"):
        write_events(
            events_from_stream(body, model),
            handler,
            headers.get("X-Fallback-Provider"),
            headers.get("X-Fallback-Model"),
        )
        return
    send_json(
        handler,
        200,
        message_from_stream(body, model),
        headers=headers or None,
    )


def _relay_json(
    handler: object,
    captured: _CaptureHandler,
    body: bytes,
    payload: dict[str, object],
    model: str,
) -> None:
    headers = _captured_fallback_headers(captured)
    try:
        response = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        send_error(handler, 502, "Upstream returned an invalid response")
        return
    if not isinstance(response, dict):
        send_error(handler, 502, "Upstream returned an invalid response")
        return
    message = message_from_response(response, model)
    if payload.get("stream"):
        write_events(
            events_from_message(message),
            handler,
            headers.get("X-Fallback-Provider"),
            headers.get("X-Fallback-Model"),
        )
        return
    send_json(
        handler,
        200,
        message,
        headers=headers or None,
    )


def decode_chunked(raw: bytes) -> bytes:
    """Decode an HTTP/1.1 chunked body captured from the fallback relay."""
    decoded = bytearray()
    position = 0
    while True:
        end = raw.find(b"\r\n", position)
        if end < 0:
            break
        try:
            size = int(raw[position:end].split(b";", 1)[0].strip(), 16)
        except ValueError:
            break
        if size == 0:
            break
        start = end + 2
        stop = start + size
        decoded.extend(raw[start:stop])
        if stop > len(raw):
            break
        position = stop + 2
    return bytes(decoded)


class _Headers:
    """Case-insensitive header view with shim-owned overrides."""

    def __init__(self, headers: object) -> None:
        self._headers = headers
        self._extra: dict[str, str] = {}

    def set(self, name: str, value: str) -> None:
        self._extra[name.lower()] = value

    def get(self, name: str, default: object = None) -> object:
        value = self._extra.get(name.lower())
        if value is not None:
            return value
        return self._headers.get(name, default)


class _CaptureWFile:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def write(self, data: bytes) -> None:
        self._chunks.append(data)

    def flush(self) -> None:
        pass


class _CaptureHandler:
    """Duck-typed handler that records what the fallback chain would send."""

    def __init__(self, headers: _Headers) -> None:
        self.headers = headers
        self.status = 0
        self.response_headers: dict[str, str] = {}
        self.chunks: list[bytes] = []
        self.wfile = _CaptureWFile(self.chunks)
        self.close_connection = False

    def send_response(self, status: int) -> None:
        self.status = status

    def send_header(self, name: str, value: str) -> None:
        self.response_headers[name] = value

    def end_headers(self) -> None:
        pass

    @property
    def body(self) -> bytes:
        return b"".join(self.chunks)

    @property
    def chunked(self) -> bool:
        return "chunked" in self.header("transfer-encoding").lower()

    def header(self, name: str) -> str:
        for key, value in self.response_headers.items():
            if key.lower() == name.lower():
                return value
        return ""
