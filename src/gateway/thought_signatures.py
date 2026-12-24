from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping, MutableMapping

SKIP_THOUGHT_SIGNATURE_VALIDATOR = "skip_thought_signature_validator"


def extract_google_thought_signature(call: object) -> str | None:
    if not isinstance(call, dict):
        return None
    metadata = call.get("extra_content")
    google = metadata.get("google") if isinstance(metadata, dict) else None
    signature = google.get("thought_signature") if isinstance(google, dict) else None
    if isinstance(signature, str) and signature:
        return signature
    direct = call.get("thought_signature")
    return direct if isinstance(direct, str) and direct else None


def extract_signatures_from_message(message: object) -> dict[str, str]:
    if not isinstance(message, dict):
        return {}
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        return {}
    extracted = {}
    for call in tool_calls:
        call_id = call.get("id") if isinstance(call, dict) else None
        signature = extract_google_thought_signature(call)
        if isinstance(call_id, str) and call_id and signature:
            extracted[call_id] = signature
    return extracted


def _valid_signature(call_id: object, signature: object) -> bool:
    return (
        isinstance(call_id, str)
        and bool(call_id)
        and isinstance(signature, str)
        and bool(signature)
    )


class ThoughtSignatureCache:
    """Thread-safe, bounded, session-scoped cache of Google thought signatures."""

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> ThoughtSignatureCache | None:
        if config.get("addMissingGoogleThoughtSignatures"):
            return cls()
        return None

    def __init__(
        self,
        max_sessions: int = 64,
        max_signatures_per_session: int = 256,
        ttl_seconds: float = 3600,
    ) -> None:
        self.max_sessions = max_sessions
        self.max_signatures_per_session = max_signatures_per_session
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._sessions = OrderedDict()

    def _prune_expired(self, now: float) -> None:
        expired = [
            key
            for key, entry in self._sessions.items()
            if now - entry["last_used"] > self.ttl_seconds
        ]
        for key in expired:
            del self._sessions[key]

    def flush_session(self, session_key: str) -> None:
        with self._lock:
            self._sessions.pop(session_key, None)

    def flush_all(self) -> None:
        with self._lock:
            self._sessions.clear()

    def clear(self) -> None:
        self.flush_all()

    def get_session_signatures(self, session_key: str) -> dict[str, str]:
        now = time.monotonic()
        with self._lock:
            self._prune_expired(now)
            entry = self._sessions.get(session_key)
            if entry is None:
                return {}
            entry["last_used"] = now
            self._sessions.move_to_end(session_key)
            return dict(entry["signatures"])

    def put(self, session_key: str, signatures: Mapping[str, object]) -> None:
        if not session_key or not signatures:
            return
        now = time.monotonic()
        with self._lock:
            self._prune_expired(now)
            entry = self._session_entry(session_key, now)
            self._store_signatures(entry["signatures"], signatures)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

    def fill_missing(self, payload: dict[str, object], session_key: str) -> bool:
        messages = payload.get("messages")
        if not isinstance(messages, list):
            return False
        cached = self.get_session_signatures(session_key)
        copied = list(messages)
        used_cached = False
        for index, message in enumerate(messages):
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            updated, from_cache = _fill_message_signatures(message, cached)
            copied[index] = updated
            used_cached = used_cached or from_cache
        payload["messages"] = copied
        return used_cached

    def _session_entry(self, session_key: str, now: float) -> dict[str, object]:
        entry = self._sessions.get(session_key)
        if entry is None:
            entry = {"last_used": now, "signatures": OrderedDict()}
            self._sessions[session_key] = entry
        else:
            entry["last_used"] = now
            self._sessions.move_to_end(session_key)
        return entry

    def _store_signatures(
        self, session_sigs: MutableMapping[str, str], signatures: Mapping[str, object]
    ) -> None:
        for call_id, signature in signatures.items():
            if not _valid_signature(call_id, signature):
                continue
            session_sigs[call_id] = signature
            session_sigs.move_to_end(call_id)
            while len(session_sigs) > self.max_signatures_per_session:
                session_sigs.popitem(last=False)


def has_assistant_history(payload: Mapping[str, object]) -> bool:
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return False
    return any(
        isinstance(msg, dict) and msg.get("role") == "assistant" for msg in messages
    )


def _header_lookup(headers: object, name: str) -> object:
    getter = getattr(headers, "get", None)
    if callable(getter):
        value = getter(name)
        if value is not None:
            return value
    items = headers.items() if hasattr(headers, "items") else headers
    lowered = name.lower()
    for key, value in items:
        if str(key).lower() == lowered:
            return value
    return None


def _conversation_prefix(messages: Iterable[object]) -> list[dict[str, object]]:
    prefix = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role in {"assistant", "tool"}:
            break
        prefix.append(message)
        if role == "user":
            break
    return prefix


def request_session_key(headers: object, payload: Mapping[str, object]) -> str:
    """Derive a stable session key from request headers or conversation prefix."""
    for header_name in ("X-OpenCode-Session", "X-Session-Id"):
        value = _header_lookup(headers, header_name)
        if isinstance(value, str) and value.strip():
            return f"hdr:{value.strip()}"
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return "conv:empty"
    encoded = json.dumps(
        _conversation_prefix(messages),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return "conv:" + hashlib.sha256(encoded).hexdigest()[:24]


def _has_google_signature(call: Mapping[str, object]) -> bool:
    metadata = call.get("extra_content")
    google = metadata.get("google") if isinstance(metadata, dict) else None
    return isinstance(google, dict) and bool(google.get("thought_signature"))


def _resolve_signature(
    call: Mapping[str, object], cached: Mapping[str, str], position: int
) -> tuple[object, bool]:
    signature = call.get("thought_signature")
    if not signature and cached:
        call_id = call.get("id")
        if isinstance(call_id, str) and call_id in cached:
            return cached[call_id], True
    if not signature and position == 0:
        signature = SKIP_THOUGHT_SIGNATURE_VALIDATOR
    return signature, False


def _with_google_signature(
    call: dict[str, object], signature: object
) -> dict[str, object]:
    updated = dict(call)
    metadata = call.get("extra_content")
    google = metadata.get("google") if isinstance(metadata, dict) else None
    updated_metadata = dict(metadata) if isinstance(metadata, dict) else {}
    updated_google = dict(google) if isinstance(google, dict) else {}
    updated_google["thought_signature"] = signature
    updated_metadata["google"] = updated_google
    updated["extra_content"] = updated_metadata
    return updated


def _fill_message_signatures(
    message: dict[str, object], cached: Mapping[str, str]
) -> tuple[dict[str, object], bool]:
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        return message, False
    calls = list(tool_calls)
    changed = False
    used_cached = False
    for position, call in enumerate(tool_calls):
        if not isinstance(call, dict) or _has_google_signature(call):
            continue
        signature, from_cache = _resolve_signature(call, cached, position)
        if not signature:
            continue
        calls[position] = _with_google_signature(call, signature)
        changed = True
        used_cached = used_cached or from_cache
    if not changed:
        return message, False
    return _updated_message(message, calls), used_cached


def _updated_message(
    message: dict[str, object], calls: list[object]
) -> dict[str, object]:
    updated = dict(message)
    updated["tool_calls"] = calls
    return updated
