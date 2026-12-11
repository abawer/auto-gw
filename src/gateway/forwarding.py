from __future__ import annotations

import http.client
import json
import time
import uuid
from collections.abc import Callable, Mapping
from typing import Any

from src.gateway.gateway_errors import GatewayRequestError
from src.gateway.thought_signatures import request_session_key
from src.gateway.tool_call_repair import repair_openai_response_body, repair_sse_body
from src.headless.opencode.runner import DEFAULT_HEADLESS_BUDGET_SECONDS

MAX_BODY_BYTES = 20 * 1024 * 1024
RESPONSE_HEADERS = ("Content-Type", "Cache-Control", "Retry-After", "X-Request-Id")
FORWARD_TIMEOUT_SECONDS = 180


def read_request_body(handler: Any) -> bytes:
    if "chunked" in handler.headers.get("Transfer-Encoding", "").lower():
        return _read_chunked_body(handler)
    return _read_sized_body(handler)


def _read_chunked_body(handler: Any) -> bytes:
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


def _read_chunk_size(handler: Any) -> int:
    line = handler.rfile.readline(8192)
    if not line:
        raise GatewayRequestError(400, "Invalid request body")
    try:
        return int(line.split(b";", 1)[0].strip(), 16)
    except ValueError as error:
        raise GatewayRequestError(400, "Invalid request body") from error


def _read_chunk(handler: Any, size: int) -> bytes:
    chunk = handler.rfile.read(size)
    if len(chunk) != size or handler.rfile.read(2) != b"\r\n":
        raise GatewayRequestError(400, "Invalid request body")
    return chunk


def _consume_trailers(handler: Any) -> None:
    while handler.rfile.readline(8192) not in (b"\r\n", b"\n", b""):
        pass


def _read_sized_body(handler: Any) -> bytes:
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


def relay_headers(headers: Any) -> dict[str, Any]:
    return {
        name.lower(): headers.get(name)
        for name in RESPONSE_HEADERS
        if headers.get(name) is not None
    }


def send_json(handler: Any, status: int, value: Any) -> None:
    body = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def write_chunk(handler: Any, data: bytes) -> None:
    handler.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
    handler.wfile.write(data)
    handler.wfile.write(b"\r\n")
    handler.wfile.flush()


class _ForwardContext:
    """Per-request fallback state: attempt deadlines, deferred cooldowns, capture."""

    def __init__(self, handler: Any, server: Any, payload: dict[str, Any]) -> None:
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
        self._cooldown_logged = set()
        self.skipped_budget_logged = False
        self.session_id = handler.headers.get("X-OpenCode-Session") or str(uuid.uuid4())
        self.session_key = request_session_key(handler.headers, payload)

    def attempt_deadline(self, index: int, adapter: Any) -> float | None:
        if not adapter.opencode_headless:
            return self.deadline
        if self.headless_deadline is None:
            self.headless_deadline = min(
                self.deadline, time.monotonic() + self.headless_budget
            )
        has_non_headless_after = any(
            not provider.opencode_headless for provider in self.snapshot[index + 1 :]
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
                "[fallback] opencode headless budget exhausted; "
                "skipping remaining headless models",
                flush=True,
            )
            self.skipped_budget_logged = True

    def _record(self, adapter: Any, outcome: str) -> None:
        stats = getattr(self.server, "stats", None)
        if stats is not None:
            getattr(stats, f"record_{outcome}")(adapter.name, adapter.model)

    def _relay_attempt(
        self, index: int, adapter: Any, result: dict[str, Any]
    ) -> bool | None:
        """Relay an attempt; None means a pre-response timeout was noted as retryable."""
        try:
            return self.relay(index, result)
        except TimeoutError:
            # Pre-response-commit timeout during relay (e.g. while buffering for
            # tool-call repair). No bytes sent to client, so fallback is safe.
            self._record(adapter, "failure")
            self._note_retry(
                {
                    "provider": result["provider"],
                    "status": 502,
                    "headers": {},
                    "body": b"",
                    "network_error": True,
                }
            )
            self._demote(adapter)
            return None

    def _promote(self, adapter: Any, index: int) -> None:
        promote_adapter = getattr(self.server, "promote_adapter", None)
        if callable(promote_adapter):
            promote_adapter(adapter)
        else:
            self.server.promote_provider(index)

    def _demote(self, adapter: Any) -> None:
        """Rotate an errored candidate to the back; walking continues."""
        demote_provider = getattr(self.server, "demote_provider", None)
        if callable(demote_provider):
            demote_provider(adapter)

    def run_attempt(self, index: int, adapter: Any) -> bool:
        attempt_deadline = self.attempt_deadline(index, adapter)
        if attempt_deadline is None:
            return False
        self._record(adapter, "attempt")
        result = adapter.execute(
            self.payload,
            self.handler.headers,
            attempt_deadline,
            session_id=self.session_id,
            session_key=self.session_key,
        )
        if result["kind"] == "retry":
            self._record(adapter, "failure")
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
            self._record(adapter, "failure")
        return True

    def _log_served(self, adapter: Any, result: dict[str, Any]) -> None:
        mode = "stream" if self.payload.get("stream") else "buffered"
        print(
            f"[gateway] served by {adapter.name} ({adapter.model}) "
            f"status={result['status']} mode={mode}",
            flush=True,
        )

    def _note_retry(self, result: dict[str, Any]) -> None:
        self.last_retryable = result
        if result.get("network_error"):
            print(
                f"[fallback] {result['provider']} failed before response; continuing",
                flush=True,
            )

    def relay(self, index: int, result: dict[str, Any]) -> bool:
        if "body" in result and "upstream" not in result:
            # Store before sending so a fast follow-up request cannot race
            # ahead of capture finalization and miss restored signatures.
            capture = result.get("capture")
            if capture is not None:
                capture.feed(result.get("body") or b"")
                self._store_result_capture(result, capture)
            self._send_buffered(result)
            return True
        return self._relay_stream(result)

    def _send_buffered(self, result: dict[str, Any]) -> None:
        body = result.get("body") or b""
        repaired, changed = repair_openai_response_body(body)
        if changed:
            body = repaired
            print(
                f"[gateway] repaired textual tool_call response from {result['provider']}",
                flush=True,
            )
        self.handler.send_response(result["status"])
        self._send_headers(result["headers"], result["provider"], buffered=len(body))
        self.handler.end_headers()
        self.handler.wfile.write(body)

    def _send_headers(
        self, headers: Mapping[str, Any], provider: str, buffered: int | None = None
    ) -> None:
        for header, value in headers.items():
            self.handler.send_header(header, value)
        self.handler.send_header("X-Fallback-Provider", provider)
        if buffered is not None:
            self.handler.send_header("Content-Length", str(buffered))

    def _relay_repaired_stream(
        self, result: dict[str, Any], upstream: Any, capture: Any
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
                "body": body,
            }
        )
        return True

    def _relay_stream(self, result: dict[str, Any]) -> bool:
        upstream = result["upstream"]
        capture = result.get("capture")
        status = result["status"]
        response_started = False
        completed = False
        try:
            if self._should_buffer_for_tool_repair(result):
                return self._relay_repaired_stream(result, upstream, capture)
            self._start_stream(status, result["headers"], result["provider"])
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
        self, status: int, headers: Mapping[str, Any], provider: str
    ) -> None:
        self.handler.send_response(status)
        self._send_headers(headers, provider)
        self.handler.send_header("Connection", "close")
        if status not in (204, 304):
            self.handler.send_header("Transfer-Encoding", "chunked")
        self.handler.end_headers()
        self.handler.close_connection = True

    def _should_buffer_for_tool_repair(self, result: dict[str, Any]) -> bool:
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

    def _read_upstream_body(self, upstream: Any, capture: Any) -> bytes:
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

    def _pump_stream(self, upstream: Any, capture: Any, result: dict[str, Any]) -> None:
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

    def _store_result_capture(self, result: dict[str, Any], capture: Any) -> None:
        self._store_captured(
            capture,
            result.get("session_key"),
            result.get("store_signatures"),
        )

    def _store_captured(
        self,
        capture: Any,
        session_key: Any,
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
            # last resort; failure-cooled ones still are.
            if getattr(adapter, "intentionally_rotated", False):
                continue
            if self.run_attempt(index, adapter):
                return True
        return False


def _send_last_retryable(handler: Any, result: dict[str, Any]) -> None:
    handler.send_response(result["status"])
    for header, value in result["headers"].items():
        handler.send_header(header, value)
    handler.send_header("X-Fallback-Provider", result["provider"])
    handler.send_header("Content-Length", str(len(result["body"])))
    handler.end_headers()
    handler.wfile.write(result["body"])


def forward(handler: Any, server: Any, payload: dict[str, Any]) -> None:
    """Try providers in server order, promoting the first 2xx responder to index 0."""
    context = _ForwardContext(handler, server, payload)
    for index, adapter in enumerate(context.snapshot):
        if adapter.in_cooldown() or getattr(adapter, "intentionally_rotated", False):
            if adapter.family not in context._cooldown_logged:
                print(
                    f"[fallback] skipping in-cooldown candidates for "
                    f"provider family {adapter.family} ({adapter.name}/{adapter.model})",
                    flush=True,
                )
                context._cooldown_logged.add(adapter.family)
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
