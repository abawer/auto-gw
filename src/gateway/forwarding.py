# Server logs intentionally use print(..., flush=True) for container stdout.
# ruff: noqa: T201
from __future__ import annotations

import http.client
import json
import time
import traceback
import uuid
from collections.abc import Callable, Mapping

from src.gateway.gateway_errors import GatewayRequestError
from src.gateway.thought_signatures import request_session_key
from src.gateway.tool_arguments import (
    repair_response_arguments,
    repair_sse_arguments,
    tool_argument_schemas,
)
from src.gateway.tool_call_repair import repair_openai_response_body, repair_sse_body
from src.headless.runner import DEFAULT_HEADLESS_BUDGET_SECONDS

MAX_BODY_BYTES = 20 * 1024 * 1024
RESPONSE_HEADERS = ("Content-Type", "Cache-Control", "Retry-After", "X-Request-Id")
FORWARD_TIMEOUT_SECONDS = 180


def _truncate_error(value: object, limit: int = 240) -> str | None:
    text = " ".join(str(value or "").split())
    if not text:
        return None
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _error_from_body(body: object) -> str | None:
    if not isinstance(body, (bytes, bytearray)) or not body:
        return None
    raw = bytes(body)
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _truncate_error(raw.decode("utf-8", errors="replace"))
    if isinstance(parsed, Mapping):
        error = parsed.get("error")
        if isinstance(error, Mapping):
            message = error.get("message")
            if isinstance(message, str) and message:
                return _truncate_error(message)
        if isinstance(error, str) and error:
            return _truncate_error(error)
        for key in ("message", "detail"):
            value = parsed.get(key)
            if isinstance(value, str) and value:
                return _truncate_error(value)
    return None


def _result_error(result: Mapping[str, object]) -> str | None:
    detail = result.get("error_detail")
    if isinstance(detail, str) and detail.strip():
        return _truncate_error(detail)
    body_detail = _error_from_body(result.get("body"))
    if body_detail is not None:
        return body_detail
    status = result.get("status")
    if result.get("network_error"):
        return f"HTTP {status} (network error)" if status else "network error"
    if isinstance(status, int) and status >= 400:
        return f"HTTP {status}"
    return None


def read_request_body(handler: object) -> bytes:
    if "chunked" in handler.headers.get("Transfer-Encoding", "").lower():
        return _read_chunked_body(handler)
    return _read_sized_body(handler)


def _read_chunked_body(handler: object) -> bytes:
    chunks = []
    total = 0
    while True:
        size = _read_chunk_size(handler)
        if size == 0:
            _consume_trailers(handler)
            break
        total += size
        if total > MAX_BODY_BYTES:
            raise GatewayRequestError(413, "Request too large")
        chunks.append(_read_chunk(handler, size))
    return b"".join(chunks)


def _read_chunk_size(handler: object) -> int:
    line = handler.rfile.readline(8192)
    if not line:
        raise GatewayRequestError(400, "Invalid request body")
    try:
        return int(line.split(b";", 1)[0].strip(), 16)
    except ValueError as error:
        raise GatewayRequestError(400, "Invalid request body") from error


def _read_chunk(handler: object, size: int) -> bytes:
    chunk = handler.rfile.read(size)
    if len(chunk) != size or handler.rfile.read(2) != b"\r\n":
        raise GatewayRequestError(400, "Invalid request body")
    return chunk


def _consume_trailers(handler: object) -> None:
    while handler.rfile.readline(8192) not in (b"\r\n", b"\n", b""):
        pass


def _read_sized_body(handler: object) -> bytes:
    try:
        size = int(handler.headers.get("Content-Length", "0"))
    except ValueError as error:
        raise GatewayRequestError(400, "Invalid request body") from error
    if size < 0:
        raise GatewayRequestError(400, "Invalid request body")
    if size > MAX_BODY_BYTES:
        raise GatewayRequestError(413, "Request too large")
    body = handler.rfile.read(size)
    if len(body) != size:
        raise GatewayRequestError(400, "Invalid request body")
    return body


def relay_headers(headers: object) -> dict[str, object]:
    return {
        name.lower(): headers.get(name)
        for name in RESPONSE_HEADERS
        if headers.get(name) is not None
    }


def send_json(
    handler: object,
    status: int,
    value: object,
    headers: Mapping[str, str] | None = None,
) -> None:
    body = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    if headers:
        for name, header_value in headers.items():
            handler.send_header(name, header_value)
    handler.end_headers()
    handler.wfile.write(body)


def write_chunk(handler: object, data: bytes) -> None:
    handler.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
    handler.wfile.write(data)
    handler.wfile.write(b"\r\n")
    handler.wfile.flush()


class _ForwardContext:
    """Per-request fallback state: attempt deadlines, deferred rotation, capture."""

    def __init__(
        self, handler: object, server: object, payload: dict[str, object]
    ) -> None:
        self.handler = handler
        self.server = server
        self.payload = payload
        self.snapshot = list(server.provider_snapshot())
        self.deadline = time.monotonic() + FORWARD_TIMEOUT_SECONDS
        self.headless_budget = getattr(
            server, "headless_budget_seconds", DEFAULT_HEADLESS_BUDGET_SECONDS
        )
        self.headless_deadline = None
        self.last_retryable = None
        self.deferred = []
        self.skipped_budget_logged = False
        self.session_id = handler.headers.get("X-OpenCode-Session") or str(uuid.uuid4())
        self.session_key = request_session_key(handler.headers, payload)

    def attempt_deadline(self, index: int, adapter: object) -> float | None:
        if not adapter.headless:
            return self.deadline
        if self.headless_deadline is None:
            self.headless_deadline = min(
                self.deadline, time.monotonic() + self.headless_budget
            )
        has_non_headless_after = any(
            not provider.headless for provider in self.snapshot[index + 1 :]
        )
        if time.monotonic() >= self.headless_deadline and has_non_headless_after:
            self._log_skipped_budget()
            return None
        if has_non_headless_after:
            return min(self.deadline, self.headless_deadline)
        return self.deadline

    def _log_skipped_budget(self) -> None:
        if not self.skipped_budget_logged:
            print(
                "[fallback] headless budget exhausted; "
                "skipping remaining headless models",
                flush=True,
            )
            self.skipped_budget_logged = True

    def _record(
        self,
        adapter: object,
        outcome: str,
        *,
        is_non_transient: bool = False,
        error: str | None = None,
    ) -> None:
        record = getattr(self.server, "record_outcome", None)
        if not callable(record):
            return
        if error is None:
            record(adapter, outcome, is_non_transient=is_non_transient)
        else:
            record(
                adapter,
                outcome,
                is_non_transient=is_non_transient,
                error=error,
            )

    def _relay_attempt(
        self, index: int, adapter: object, result: dict[str, object]
    ) -> bool | None:
        """Relay an attempt; None means a pre-response timeout was noted as retryable."""
        try:
            return self.relay(index, result)
        except TimeoutError:
            # Pre-response-commit timeout during relay (e.g. while buffering for
            # tool-call repair). No bytes sent to client, so fallback is safe.
            self._record(adapter, "failure", error="relay timeout")
            self._note_retry(
                {
                    "provider": result["provider"],
                    "model": result.get("model"),
                    "status": 502,
                    "headers": {},
                    "body": b"",
                    "network_error": True,
                    "gateway_generated": True,
                }
            )
            self._demote(adapter)
            return None

    def _promote(self, adapter: object, index: int) -> None:
        promote_adapter = getattr(self.server, "promote_adapter", None)
        if callable(promote_adapter):
            promote_adapter(adapter)
        else:
            self.server.promote_provider(index)

    def _demote(self, adapter: object) -> None:
        """Rotate an errored candidate to the back; walking continues."""
        demote_provider = getattr(self.server, "demote_provider", None)
        if callable(demote_provider):
            demote_provider(adapter)

    def run_attempt(self, index: int, adapter: object) -> bool:
        attempt_deadline = self.attempt_deadline(index, adapter)
        if attempt_deadline is None:
            return False
        result = self._execute(adapter, attempt_deadline)
        if result is None:
            return False
        if result["kind"] == "retry":
            self._record(
                adapter,
                "failure",
                is_non_transient=not bool(result.get("is_transient")),
                error=_result_error(result),
            )
            self._note_retry(result)
            # The gateway rotates on its own errors: the failed candidate
            # goes to the back of the queue for subsequent requests.
            self._demote(adapter)
            return False
        self._log_served(adapter, result)
        completed = self._relay_attempt(index, adapter, result)
        if completed is None:
            return False
        if 200 <= result["status"] < 300:
            self._record(adapter, "success")
            if completed:
                self._promote(adapter, index)
        else:
            # Response was relayed but not a clean success.
            detail = _result_error(result)
            status = result.get("status")
            if detail is None and isinstance(status, int):
                detail = f"HTTP {status}"
            self._record(
                adapter,
                "failure",
                is_non_transient=isinstance(status, int)
                and status not in getattr(adapter, "retry_statuses", []),
                error=detail,
            )
        return True

    def _execute(
        self, adapter: object, attempt_deadline: float
    ) -> dict[str, object] | None:
        try:
            result = adapter.execute(
                self.payload,
                self.handler.headers,
                attempt_deadline,
                session_id=self.session_id,
                session_key=self.session_key,
            )
        except Exception as error:
            self._unexpected_failure(adapter, error)
            return None
        if isinstance(result, dict) and "model" not in result:
            # The adapter knows the candidate model even when its result
            # dict does not carry one.
            result["model"] = adapter.model
        return result

    def _unexpected_failure(self, adapter: object, error: Exception) -> None:
        print(
            f"[fallback] {adapter.name} ({adapter.model}) failed with "
            f"{type(error).__name__}: {error}",
            flush=True,
        )
        print(traceback.format_exc().rstrip(), flush=True)
        self._record(adapter, "failure", error=f"{type(error).__name__}: {error}")
        result = {
            "kind": "retry",
            "provider": adapter.name,
            "model": adapter.model,
            "status": 502,
            "headers": {"Content-Type": "application/json; charset=utf-8"},
            "body": b'{"error":{"message":"Fallback upstream request failed"}}',
            "network_error": False,
            "gateway_generated": True,
        }
        self._note_retry(result)
        self._demote(adapter)

    def _log_served(self, adapter: object, result: dict[str, object]) -> None:
        mode = "stream" if self.payload.get("stream") else "buffered"
        print(
            f"[gateway] served by {adapter.name} ({adapter.model}) "
            f"status={result['status']} mode={mode}",
            flush=True,
        )

    def _note_retry(self, result: dict[str, object]) -> None:
        self.last_retryable = result
        if result.get("network_error"):
            print(
                f"[fallback] {result['provider']} failed before response; continuing",
                flush=True,
            )

    def relay(self, _index: int, result: dict[str, object]) -> bool:
        if "body" in result and "upstream" not in result:
            # Store before sending so a fast follow-up request cannot race
            # ahead of capture finalization and miss restored signatures.
            capture = result.get("capture")
            if capture is not None:
                capture.feed(result.get("body") or b"")
                self._store_result_capture(result, capture)
            headers = result.get("headers") or {}
            content_type = (
                headers.get("Content-Type") or headers.get("content-type") or ""
            )
            streaming = "text/event-stream" in str(content_type).lower()
            self._send_buffered(result, streaming=streaming)
            return True
        # Non-stream request that upstream answered with an SSE stream (some
        # free/open proxies ignore the stream flag). Buffer it and reassemble
        # the deltas into a single JSON completion so the client gets the
        # documented object shape.
        if not self.payload.get("stream"):
            capture = result.get("capture")
            body = self._read_upstream_body(result["upstream"], capture)
            # Store before sending so a fast follow-up request cannot race
            # ahead of capture finalization and miss restored signatures.
            if capture is not None:
                self._store_result_capture(result, capture)
            reassembled, changed = _sse_to_json_completion(body)
            if reassembled is not None:
                if changed:
                    print(
                        f"[gateway] reassembled SSE stream from "
                        f"{result['provider']} into a JSON completion",
                        flush=True,
                    )
                self._send_buffered(
                    {
                        "status": result["status"],
                        "headers": {"Content-Type": "application/json; charset=utf-8"},
                        "provider": result["provider"],
                        "model": result.get("model"),
                        "body": reassembled,
                        "session_key": result.get("session_key"),
                        "store_signatures": result.get("store_signatures"),
                    }
                )
                return True
            # Not an SSE completion stream (e.g. a buffered JSON answer or an
            # error payload that is not SSE-shaped): serve the bytes we already
            # read so the non-stream client keeps a buffered, Content-Length
            # response instead of an empty pumped stream.
            self._send_buffered(
                {
                    "status": result["status"],
                    "headers": result["headers"],
                    "provider": result["provider"],
                    "model": result.get("model"),
                    "body": body,
                    "session_key": result.get("session_key"),
                    "store_signatures": result.get("store_signatures"),
                }
            )
            return True
        return self._relay_stream(result)

    def _send_buffered(
        self, result: dict[str, object], streaming: bool = False
    ) -> None:
        body = result.get("body") or b""
        repaired, changed = repair_openai_response_body(body)
        if changed:
            body = repaired
            print(
                f"[gateway] repaired textual tool_call response from {result['provider']}",
                flush=True,
            )
        body = self._repair_tool_arguments(body, result["provider"], streaming)
        self.handler.send_response(result["status"])
        self._send_headers(
            result["headers"],
            result["provider"],
            result.get("model"),
            buffered=len(body),
        )
        self.handler.end_headers()
        self.handler.wfile.write(body)

    def _repair_tool_arguments(
        self, body: bytes, provider: str, streaming: bool
    ) -> bytes:
        """Rename argument keys the client's schema does not declare."""
        schemas = tool_argument_schemas(self.payload.get("tools"))
        if not schemas or not body:
            return body
        repair = repair_sse_arguments if streaming else repair_response_arguments
        repaired, changed = repair(body, schemas)
        if not changed:
            return body
        print(
            f"[gateway] repaired tool arguments from {provider}",
            flush=True,
        )
        return repaired

    def _send_headers(
        self,
        headers: Mapping[str, object],
        provider: str,
        model: str | None = None,
        buffered: int | None = None,
    ) -> None:
        for header, value in headers.items():
            self.handler.send_header(header, value)
        self.handler.send_header("X-Fallback-Provider", provider)
        if model is not None:
            self.handler.send_header("X-Fallback-Model", str(model))
        if buffered is not None:
            self.handler.send_header("Content-Length", str(buffered))

    def _relay_repaired_stream(
        self, result: dict[str, object], upstream: object, capture: object
    ) -> bool:
        body = self._read_upstream_body(upstream, capture)
        # Store before sending the buffered body (Content-Length lets the
        # client finish as soon as it is written; see relay()).
        self._store_result_capture(result, capture)
        repaired, changed = repair_sse_body(body)
        if changed:
            body = repaired
            print(
                f"[gateway] repaired textual tool_call stream from {result['provider']}",
                flush=True,
            )
        self._send_buffered(
            {
                "status": result["status"],
                "headers": result["headers"],
                "provider": result["provider"],
                "model": result.get("model"),
                "body": body,
            },
            streaming=True,
        )
        return True

    def _relay_stream(self, result: dict[str, object]) -> bool:
        upstream = result["upstream"]
        capture = result.get("capture")
        status = result["status"]
        response_started = False
        completed = False
        try:
            if self._should_buffer_for_tool_repair(result):
                return self._relay_repaired_stream(result, upstream, capture)
            self._start_stream(
                status, result["headers"], result["provider"], result.get("model")
            )
            response_started = True
            if status not in (204, 304):
                self._pump_stream(upstream, capture, result)
            completed = True
        except (BrokenPipeError, ConnectionResetError, http.client.HTTPException):
            pass
        except TimeoutError:
            if not response_started:
                raise
            self._handle_stream_timeout(response_started, result["provider"])
        finally:
            upstream.close()
            self._store_result_capture(result, capture)
        return completed

    def _start_stream(
        self,
        status: int,
        headers: Mapping[str, object],
        provider: str,
        model: str | None = None,
    ) -> None:
        self.handler.send_response(status)
        self._send_headers(headers, provider, model)
        self.handler.send_header("Connection", "close")
        if status not in (204, 304):
            self.handler.send_header("Transfer-Encoding", "chunked")
        self.handler.end_headers()
        self.handler.close_connection = True

    def _should_buffer_for_tool_repair(self, result: dict[str, object]) -> bool:
        headers = result.get("headers") or {}
        content_type = headers.get("Content-Type") or headers.get("content-type") or ""
        if "text/event-stream" not in content_type.lower():
            return False
        # Buffer tool-related streams so malformed textual tool calls can be
        # converted into proper OpenAI tool_calls before reaching the client.
        if self.payload.get("tools"):
            return True
        messages = self.payload.get("messages")
        if not isinstance(messages, list):
            return False
        return any(
            isinstance(message, dict) and message.get("role") == "tool"
            for message in messages
        )

    def _read_upstream_body(self, upstream: object, capture: object) -> bytes:
        chunks = []
        read_chunk = getattr(upstream, "read1", upstream.read)
        while True:
            chunk = read_chunk(64 * 1024)
            if not chunk:
                break
            if capture is not None:
                capture.feed(chunk)
            chunks.append(chunk)
        return b"".join(chunks)

    def _pump_stream(
        self, upstream: object, capture: object, result: dict[str, object]
    ) -> None:
        read_chunk = getattr(upstream, "read1", upstream.read)
        while True:
            chunk = read_chunk(64 * 1024)
            if not chunk:
                break
            if capture is not None:
                capture.feed(chunk)
            write_chunk(self.handler, chunk)
        # Store before the terminating chunk: once it is flushed the client
        # may immediately issue the next request, which restores signatures
        # from the cache. Storing only in _relay_stream's finally races it.
        # (The finally store remains as an idempotent fallback; finalize()
        # recomputes the same mapping on a second call.)
        self._store_result_capture(result, capture)
        self._finish_chunked()

    def _finish_chunked(self) -> None:
        self.handler.wfile.write(b"0\r\n\r\n")
        self.handler.wfile.flush()

    def _handle_stream_timeout(self, response_started: bool, provider: str) -> None:
        if not response_started:
            return
        print(
            f"[gateway] upstream stream timed out after response commit: {provider}",
            flush=True,
        )
        # Case #2: response already committed to client; fail the request by
        # closing the connection (incomplete chunked stream) rather than falling
        # back or pretending success.
        self.handler.close_connection = True

    def _store_result_capture(self, result: dict[str, object], capture: object) -> None:
        self._store_captured(
            capture,
            result.get("session_key"),
            result.get("store_signatures"),
        )

    def _store_captured(
        self,
        capture: object,
        session_key: object,
        store_signatures: Callable[..., None] | None = None,
    ) -> None:
        if capture is None:
            return
        captured = capture.finalize()
        if captured and store_signatures is not None:
            store_signatures(session_key, captured)

    def retry_deferred(self) -> bool:
        if self.last_retryable is not None or not self.deferred:
            return False
        for index, adapter in self.deferred:
            if time.monotonic() >= self.deadline:
                break
            # Intentionally rotated-away adapters are never revived as a
            # last resort.
            if getattr(adapter, "intentionally_rotated", False):
                continue
            if self.run_attempt(index, adapter):
                return True
        return False


def _sse_to_json_completion(
    body: bytes,
) -> tuple[bytes | None, bool]:
    """Reassemble an SSE chat completion stream into a single JSON body.

    Returns (json_bytes, changed). Returns (None, False) when the body is not
    an SSE completion stream or cannot be parsed, so callers can fall back to
    streaming it through unchanged.
    """
    text = body.decode("utf-8", errors="replace")
    if b"data:" not in body.lower():
        return None, False
    template: dict[str, object] | None = None
    content_parts: list[str] = []
    tool_calls: list[dict[str, object]] = []
    finish_reason: str | None = None
    saw_done = False
    for block in text.replace("\r\n", "\n").split("\n\n"):
        data_lines = [
            line[5:].lstrip() for line in block.split("\n") if line.startswith("data:")
        ]
        if not data_lines:
            continue
        raw = "\n".join(data_lines)
        if raw.strip() == "[DONE]":
            saw_done = True
            continue
        try:
            event = json.loads(raw)
        except Exception:
            return None, False
        if not isinstance(event, dict):
            return None, False
        template = template or event
        reason = _accumulate_sse_choice(event, content_parts, tool_calls)
        finish_reason = reason or finish_reason
        if saw_done:
            break
    if template is None:
        return None, False
    if not content_parts and not tool_calls and not finish_reason:
        # Nothing meaningful; leave the original body untouched.
        return None, False
    return _sse_completion_bytes(
        template, "".join(content_parts), tool_calls, finish_reason
    ), True


def _accumulate_sse_choice(
    event: Mapping[str, object],
    content_parts: list[str],
    tool_calls: list[dict[str, object]],
) -> str | None:
    """Fold one SSE event's choices into the accumulated completion parts."""
    finish_reason: str | None = None
    for choice in event.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta") or {}
        if isinstance(delta.get("content"), str):
            content_parts.append(delta["content"])
        if isinstance(delta.get("tool_calls"), list):
            for call in delta["tool_calls"]:
                if isinstance(call, dict):
                    _merge_tool_call(tool_calls, call)
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]
    return finish_reason


def _sse_completion_bytes(
    template: Mapping[str, object],
    content: str,
    tool_calls: list[dict[str, object]],
    finish_reason: str | None,
) -> bytes:
    """Build the non-streaming JSON completion matching the SSE payload."""
    message: dict[str, object] = {"role": "assistant", "content": content or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    payload = {
        "id": template.get("id") or f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": template.get("created") or int(time.time()),
        "model": template.get("model") or "",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason or "stop",
            }
        ],
        "usage": template.get("usage"),
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )


def _merge_tool_call(
    target: list[dict[str, object]], delta: Mapping[str, object]
) -> None:
    """Merge an incremental tool_call delta into the target list by index."""
    index = delta.get("index")
    if not isinstance(index, int):
        return
    while len(target) <= index:
        target.append(
            {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            }
        )
    entry = target[index]
    if isinstance(delta.get("id"), str):
        entry["id"] = delta["id"]
    if delta.get("type") == "function":
        entry["type"] = "function"
    function = entry.setdefault("function", {"name": "", "arguments": ""})
    if not isinstance(function, dict):
        function = {}
        entry["function"] = function
    name = delta.get("function")
    if isinstance(name, dict):
        if isinstance(name.get("name"), str) and name["name"]:
            function["name"] = name["name"]
        if isinstance(name.get("arguments"), str):
            function["arguments"] = function.get("arguments", "") + name["arguments"]


# Statuses the gateway treats as rotation-causing: it rotates past them when it
# can, so the client should never receive the raw upstream body for them.
ROTATION_CAUSING_STATUSES = frozenset(
    {401, 402, 403, 408, 425, 429, 502, 503, 504, 507}
)


def _rotation_causing(status: int) -> bool:
    return status in ROTATION_CAUSING_STATUSES


def _send_last_retryable(handler: object, result: dict[str, object]) -> None:
    """Send the final failure once every candidate is exhausted.

    Rotation-causing upstream errors are suppressed: the gateway already rotated
    past every candidate, so echoing the provider body leaks internals the
    gateway chose to abstract away. The recognizable status is kept (clients
    still see rate limiting) and only the body is replaced with a
    gateway-generated error; non-rotation errors (e.g. a 400 the provider
    returned about the request itself) are relayed verbatim because the gateway
    cannot fix those.
    """
    status = int(result["status"])
    headers = dict(result.get("headers") or {})
    if not result.get("gateway_generated") and _rotation_causing(status):
        retained = {k: v for k, v in headers.items() if k.lower() == "retry-after"}
        message = (
            "All providers are temporarily unavailable"
            if status in (429, 408, 503, 504, 507)
            else "Provider request rejected"
        )
        headers = {"Content-Type": "application/json; charset=utf-8", **retained}
        result = {
            **result,
            "status": status,
            "headers": headers,
            "body": json.dumps(
                {"error": {"message": message}}, separators=(",", ":")
            ).encode("utf-8"),
        }
    handler.send_response(status)
    for header, value in result["headers"].items():
        handler.send_header(header, value)
    handler.send_header("X-Fallback-Provider", result["provider"])
    if result.get("model") is not None:
        handler.send_header("X-Fallback-Model", str(result["model"]))
    handler.send_header("Content-Length", str(len(result["body"])))
    handler.end_headers()
    handler.wfile.write(result["body"])


def forward(handler: object, server: object, payload: dict[str, object]) -> None:
    """Try providers in server order, promoting the first 2xx responder to index 0."""
    context = _ForwardContext(handler, server, payload)
    for index, adapter in enumerate(context.snapshot):
        if getattr(adapter, "intentionally_rotated", False):
            context.deferred.append((index, adapter))
            continue
        if context.run_attempt(index, adapter):
            return
    if context.retry_deferred():
        return
    if context.last_retryable is not None:
        _send_last_retryable(handler, context.last_retryable)
        return
    raise RuntimeError("No providers configured")
