from __future__ import annotations

import json
from collections.abc import Mapping

from src.gateway.thought_signatures import (
    extract_google_thought_signature,
    extract_signatures_from_message,
)

MAX_SIGNATURE_CAPTURE_BYTES = 4 * 1024 * 1024


def _tool_calls_of(choice: Mapping[str, object]) -> object:
    container = choice.get("delta")
    if not isinstance(container, dict):
        container = choice.get("message")
    return container.get("tool_calls") if isinstance(container, dict) else None


class GoogleSignatureCapture:
    """Incrementally extract tool-call thought signatures from JSON or SSE payloads."""

    def __init__(self, headers: object) -> None:
        content_type = (headers.get("Content-Type") or "").lower()
        encoding = (headers.get("Content-Encoding") or "").strip().lower()
        self.is_sse = "text/event-stream" in content_type
        self.disabled = bool(encoding and encoding != "identity")
        self._captured_bytes = 0
        self._line_buffer = bytearray()
        self._body_buffer = bytearray()
        self._pending = {}

    def feed(self, chunk: bytes) -> None:
        if self.disabled or not chunk:
            return None
        self._captured_bytes += len(chunk)
        if self._captured_bytes > MAX_SIGNATURE_CAPTURE_BYTES:
            return self._disable()
        if not self.is_sse:
            self._body_buffer.extend(chunk)
            return None
        self._line_buffer.extend(chunk)
        self._drain_lines()
        return None

    def _disable(self) -> None:
        self.disabled = True
        self._line_buffer.clear()
        self._body_buffer.clear()
        self._pending.clear()

    def _drain_lines(self) -> None:
        while True:
            newline = self._line_buffer.find(b"\n")
            if newline < 0:
                return
            raw_line = bytes(self._line_buffer[:newline])
            del self._line_buffer[: newline + 1]
            self._process_sse_line(raw_line)

    def _process_sse_line(self, raw_line: bytes) -> None:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            return
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            return
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            return
        if isinstance(event, dict):
            self._capture_event(event)

    def _capture_event(self, event: dict[str, object]) -> None:
        choices = event.get("choices")
        if not isinstance(choices, list):
            return
        for choice_pos, choice in enumerate(choices):
            if isinstance(choice, dict):
                self._capture_choice(choice, choice_pos)

    def _capture_choice(self, choice: dict[str, object], choice_pos: int) -> None:
        tool_calls = _tool_calls_of(choice)
        if not isinstance(tool_calls, list):
            return
        choice_idx = choice.get("index", choice_pos)
        for tc_pos, call in enumerate(tool_calls):
            if isinstance(call, dict):
                self._capture_call(call, choice_idx, tc_pos)

    def _capture_call(
        self, call: dict[str, object], choice_idx: object, tc_pos: int
    ) -> None:
        slot = self._pending.setdefault((choice_idx, call.get("index", tc_pos)), {})
        call_id = call.get("id")
        if isinstance(call_id, str) and call_id:
            slot["id"] = call_id
        signature = extract_google_thought_signature(call)
        if signature:
            slot["sig"] = signature

    def finalize(self) -> dict[str, str]:
        if self.disabled:
            return {}
        if self.is_sse:
            return self._finalize_sse()
        return self._finalize_body()

    def _finalize_sse(self) -> dict[str, str]:
        if self._line_buffer:
            self._process_sse_line(bytes(self._line_buffer))
            self._line_buffer.clear()
        return {
            slot["id"]: slot["sig"]
            for slot in self._pending.values()
            if slot.get("id") and slot.get("sig")
        }

    def _finalize_body(self) -> dict[str, str]:
        try:
            parsed = json.loads(bytes(self._body_buffer).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {}
        if not isinstance(parsed, dict):
            return {}
        choices = parsed.get("choices")
        if not isinstance(choices, list):
            return {}
        extracted = {}
        for choice in choices:
            if isinstance(choice, dict):
                extracted.update(extract_signatures_from_message(choice.get("message")))
        return extracted
