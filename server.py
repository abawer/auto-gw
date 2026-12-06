#!/usr/bin/env python3
import hashlib
import http.client
import json
import os
import re
import subprocess
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

MAX_BODY_BYTES = 20 * 1024 * 1024
MAX_SIGNATURE_CAPTURE_BYTES = 4 * 1024 * 1024
BLACKLIST_PATH = "/config/blacklist.json"
RESPONSE_HEADERS = ("Content-Type", "Cache-Control", "Retry-After", "X-Request-Id")
REASONING_EFFORT_RANKS = {
    "none": 0,
    "minimal": 1,
    "low": 2,
    "medium": 3,
    "high": 4,
    "xhigh": 5,
    "max": 6,
}
DEFAULT_MINIMUM_REASONING_EFFORT = "medium"
DEFAULT_HEADLESS_TIMEOUT_SECONDS = 45.0
DEFAULT_HEADLESS_BUDGET_SECONDS = 25.0
DEFAULT_HEADLESS_COOLDOWN_SECONDS = 300.0
OPENCODE_STDERR_ERROR_RE = re.compile(r'error\.error="((?:[^"\\]|\\.)*)"')
FATAL_HEADLESS_ERROR_MARKERS = (
    "ai_retryerror",
    "free usage limit",
    "usage limit",
    "limit reached",
    "quota",
    "rate limit",
    "model is unavailable",
    "not found",
    "unauthorized",
    "forbidden",
    "401",
    "402",
    "403",
    "404",
    "429",
)


class GatewayRequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def configured_models(configured=None):
    configured = os.environ.get("GATEWAY_MODELS", "auto") if configured is None else configured
    values = [value.strip() for value in configured.split(",") if value.strip()]
    valid_model = lambda value: all(
        character.isascii() and (character.isalnum() or character in "._:/-")
        for character in value
    ) and bool(value) and value[0].isascii() and value[0].isalnum()
    if not values or any(not valid_model(value) or len(value) > 128 for value in values) or len(set(values)) != len(values):
        raise ValueError("GATEWAY_MODELS must be a comma-separated list of unique model IDs")
    return values


def configured_open_code_models(configured=None, excluded=()):
    configured = os.environ.get("OPENCODE_MODELS", "") if configured is None else configured
    models = [value.strip() for value in configured.split(",") if value.strip()]
    exclusions = excluded.split(",") if isinstance(excluded, str) else excluded
    exclusions = [value.strip().lower() for value in exclusions if value.strip()]
    valid_model = lambda value: all(
        character.isascii() and (character.isalnum() or character in "._:-")
        for character in value
    ) and bool(value) and value[0].isascii() and value[0].isalnum() and len(value) <= 128
    if (
        any(not valid_model(model) for model in models)
        or len(set(models)) != len(models)
        or any(not valid_model(value) for value in exclusions)
    ):
        raise ValueError("OPENCODE_MODELS and blacklist.json must contain valid model IDs")
    return [
        model for model in models
        if not any(exclusion in model.lower() for exclusion in exclusions)
    ]


def configured_blacklist(value):
    def valid_entry(entry):
        return (
            isinstance(entry, str)
            and bool(entry)
            and len(entry) <= 128
            and entry[0].isascii()
            and entry[0].isalnum()
            and all(
                character.isascii() and (character.isalnum() or character in "._:-")
                for character in entry
            )
        )

    if (
        not isinstance(value, dict)
        or not isinstance(value.get("models"), list)
        or any(not valid_entry(entry) for entry in value["models"])
        or len({entry.lower() for entry in value["models"]}) != len(value["models"])
    ):
        raise ValueError("blacklist.json must contain a unique string array named models")
    return {
        "models": [entry.lower() for entry in value["models"]],
    }


def read_blacklist(path=BLACKLIST_PATH):
    with open(path, encoding="utf-8") as blacklist_file:
        return configured_blacklist(json.load(blacklist_file))


def configured_providers(blacklist=None, environ=None):
    environ = os.environ if environ is None else environ
    blacklist = read_blacklist() if blacklist is None else configured_blacklist(blacklist)
    opencode_api_key = environ.get("OPENCODE_API_KEY")
    gemini_api_key = environ.get("GEMINI_API_KEY")
    freebuff_api_key = environ.get("FREEBUFF_API_KEY")
    if not gemini_api_key:
        raise ValueError("GEMINI_API_KEY is required")
    if not freebuff_api_key:
        raise ValueError("FREEBUFF_API_KEY is required")

    opencode_base_url = environ.get(
        "OPENCODE_BASE_URL",
        "https://opencode.ai/inference/openai/v1",
    )
    opencode_headless = not bool(opencode_api_key)
    opencode_command = environ.get("OPENCODE_COMMAND", "opencode")
    providers = [
        {
            "name": f"opencode-{model}",
            "baseUrl": opencode_base_url,
            "model": model,
            **({"apiKey": opencode_api_key} if opencode_api_key else {}),
            "opencodeHeadless": opencode_headless,
            "opencodeCommand": opencode_command,
            "retryStatuses": [400, 401, 402, 403, 404, 429, 502, 503],
            "retryOnNetworkError": True,
            "forwardOpenCodeSession": True,
        }
        for model in configured_open_code_models(environ.get("OPENCODE_MODELS", ""), blacklist["models"])
    ]

    providers.extend([
        {
            "name": "google-native",
            "baseUrl": "https://generativelanguage.googleapis.com/v1beta/openai",
            "model": "gemini-3.5-flash-lite",
            "apiKey": gemini_api_key,
            "omitBodyFields": ["store"],
            "addMissingGoogleThoughtSignatures": True,
            "retryStatuses": [404, 429, 502, 503],
            "retryOnNetworkError": True,
        },
        {
            "name": "gemini-proxy",
            "baseUrl": "http://127.0.0.1:8085/v1",
            "model": "gemini-auto",
            "retryStatuses": [404, 429, 502, 503],
            "retryOnNetworkError": True,
        },
        {
            "name": "g4f",
            "baseUrl": "http://127.0.0.1:1337/v1",
            "model": "gemini-3.8-flash",
            "extraBody": {"provider": "Gemini"},
            "retryStatuses": [404, 429, 502, 503],
            "retryOnNetworkError": True,
        },
        {
            "name": "freebuff",
            "baseUrl": "http://127.0.0.1:8787/v1",
            "model": "Solar-Mini-4.5",
            "apiKey": freebuff_api_key,
            "retryStatuses": [404, 429, 502, 503],
            "retryOnNetworkError": True,
        },
    ])
    return providers


def read_request_body(handler):
    transfer_encoding = handler.headers.get("Transfer-Encoding", "").lower()
    if "chunked" in transfer_encoding:
        chunks = []
        size_total = 0
        while True:
            line = handler.rfile.readline(8192)
            if not line:
                raise GatewayRequestError(400, "Invalid request body")
            try:
                size = int(line.split(b";", 1)[0].strip(), 16)
            except ValueError as error:
                raise GatewayRequestError(400, "Invalid request body") from error
            if size == 0:
                while handler.rfile.readline(8192) not in (b"\r\n", b"\n", b""):
                    pass
                break
            size_total += size
            if size_total > MAX_BODY_BYTES:
                raise GatewayRequestError(413, "Request too large")
            chunk = handler.rfile.read(size)
            if len(chunk) != size or handler.rfile.read(2) != b"\r\n":
                raise GatewayRequestError(400, "Invalid request body")
            chunks.append(chunk)
        return b"".join(chunks)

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


def relay_headers(headers):
    return {
        name.lower(): headers.get(name)
        for name in RESPONSE_HEADERS
        if headers.get(name) is not None
    }


def ensure_minimum_reasoning_effort(payload, minimum=DEFAULT_MINIMUM_REASONING_EFFORT):
    """Ensure reasoning_effort is present and at least the configured minimum."""
    effort = payload.get("reasoning_effort")
    if not isinstance(effort, str):
        payload["reasoning_effort"] = minimum
        return
    rank = REASONING_EFFORT_RANKS.get(effort.strip().lower())
    if rank is None or rank < REASONING_EFFORT_RANKS[minimum]:
        payload["reasoning_effort"] = minimum


def _extract_google_thought_signature(call):
    if not isinstance(call, dict):
        return None
    metadata = call.get("extra_content")
    google = metadata.get("google") if isinstance(metadata, dict) else None
    signature = (
        google.get("thought_signature")
        if isinstance(google, dict)
        else None
    )
    if isinstance(signature, str) and signature:
        return signature
    direct = call.get("thought_signature")
    return direct if isinstance(direct, str) and direct else None


def _extract_signatures_from_message(message):
    if not isinstance(message, dict):
        return {}
    extracted = {}
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        return extracted
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        call_id = call.get("id")
        signature = _extract_google_thought_signature(call)
        if isinstance(call_id, str) and call_id and signature:
            extracted[call_id] = signature
    return extracted


class ThoughtSignatureCache:
    """Thread-safe, bounded, session-scoped cache of Google thought signatures."""

    def __init__(self, max_sessions=64, max_signatures_per_session=256, ttl_seconds=3600):
        self.max_sessions = max_sessions
        self.max_signatures_per_session = max_signatures_per_session
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._sessions = OrderedDict()

    def _prune_expired(self, now):
        expired = [
            key
            for key, entry in self._sessions.items()
            if now - entry["last_used"] > self.ttl_seconds
        ]
        for key in expired:
            del self._sessions[key]

    def flush_session(self, session_key):
        with self._lock:
            self._sessions.pop(session_key, None)

    def flush_all(self):
        with self._lock:
            self._sessions.clear()

    def get_session_signatures(self, session_key):
        now = time.monotonic()
        with self._lock:
            self._prune_expired(now)
            entry = self._sessions.get(session_key)
            if entry is None:
                return {}
            entry["last_used"] = now
            self._sessions.move_to_end(session_key)
            return dict(entry["signatures"])

    def put(self, session_key, signatures):
        if not session_key or not signatures:
            return
        now = time.monotonic()
        with self._lock:
            self._prune_expired(now)
            entry = self._sessions.get(session_key)
            if entry is None:
                entry = {"last_used": now, "signatures": OrderedDict()}
                self._sessions[session_key] = entry
            else:
                entry["last_used"] = now
                self._sessions.move_to_end(session_key)

            session_sigs = entry["signatures"]
            for call_id, signature in signatures.items():
                if not isinstance(call_id, str) or not call_id or not isinstance(signature, str) or not signature:
                    continue
                session_sigs[call_id] = signature
                session_sigs.move_to_end(call_id)
                while len(session_sigs) > self.max_signatures_per_session:
                    session_sigs.popitem(last=False)

            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

    def clear(self):
        self.flush_all()


_SIGNATURE_CACHE = ThoughtSignatureCache()
_SIGNATURE_CACHE_LOCK = threading.Lock()


def get_signature_cache():
    """Return the process-wide singleton signature cache."""
    return _SIGNATURE_CACHE


def reset_signature_cache_for_tests():
    """Test helper: replace the singleton cache with a fresh instance."""
    global _SIGNATURE_CACHE
    with _SIGNATURE_CACHE_LOCK:
        _SIGNATURE_CACHE = ThoughtSignatureCache()
        return _SIGNATURE_CACHE


class GoogleSignatureCapture:
    """Incrementally extract tool-call thought signatures from JSON or SSE payloads."""

    def __init__(self, headers):
        content_type = (headers.get("Content-Type") or "").lower()
        encoding = (headers.get("Content-Encoding") or "").strip().lower()
        self.is_sse = "text/event-stream" in content_type
        self.disabled = bool(encoding and encoding != "identity")
        self._captured_bytes = 0
        self._line_buffer = bytearray()
        self._body_buffer = bytearray()
        self._pending = {}

    def feed(self, chunk):
        if self.disabled or not chunk:
            return
        self._captured_bytes += len(chunk)
        if self._captured_bytes > MAX_SIGNATURE_CAPTURE_BYTES:
            self.disabled = True
            self._line_buffer.clear()
            self._body_buffer.clear()
            self._pending.clear()
            return
        if not self.is_sse:
            self._body_buffer.extend(chunk)
            return
        self._line_buffer.extend(chunk)
        while True:
            newline = self._line_buffer.find(b"\n")
            if newline < 0:
                break
            raw_line = bytes(self._line_buffer[:newline])
            del self._line_buffer[: newline + 1]
            self._process_sse_line(raw_line)

    def _process_sse_line(self, raw_line):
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
        if not isinstance(event, dict):
            return
        choices = event.get("choices")
        if not isinstance(choices, list):
            return
        for choice_pos, choice in enumerate(choices):
            if not isinstance(choice, dict):
                continue
            choice_idx = choice.get("index", choice_pos)
            container = choice.get("delta")
            if not isinstance(container, dict):
                container = choice.get("message")
            if not isinstance(container, dict):
                continue
            tool_calls = container.get("tool_calls")
            if not isinstance(tool_calls, list):
                continue
            for tc_pos, call in enumerate(tool_calls):
                if not isinstance(call, dict):
                    continue
                tc_idx = call.get("index", tc_pos)
                slot = self._pending.setdefault((choice_idx, tc_idx), {})
                call_id = call.get("id")
                if isinstance(call_id, str) and call_id:
                    slot["id"] = call_id
                signature = _extract_google_thought_signature(call)
                if signature:
                    slot["sig"] = signature

    def finalize(self):
        if self.disabled:
            return {}
        if self.is_sse:
            if self._line_buffer:
                self._process_sse_line(bytes(self._line_buffer))
                self._line_buffer.clear()
            return {
                slot["id"]: slot["sig"]
                for slot in self._pending.values()
                if slot.get("id") and slot.get("sig")
            }
        try:
            parsed = json.loads(bytes(self._body_buffer).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {}
        if not isinstance(parsed, dict):
            return {}
        extracted = {}
        choices = parsed.get("choices")
        if not isinstance(choices, list):
            return extracted
        for choice in choices:
            if isinstance(choice, dict):
                extracted.update(_extract_signatures_from_message(choice.get("message")))
        return extracted


def has_assistant_history(payload):
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return False
    return any(isinstance(msg, dict) and msg.get("role") == "assistant" for msg in messages)


def request_session_key(headers, payload):
    """Derive a stable session key from request headers or conversation prefix."""
    header_items = headers.items() if hasattr(headers, "items") else headers
    # normalize to dict-like lookup
    def get_header(name):
        if hasattr(headers, "get"):
            v = headers.get(name)
            if v is not None:
                return v
        # fall back for list-of-tuples
        lname = name.lower()
        for k, v in header_items:
            if str(k).lower() == lname:
                return v
        return None

    for header_name in ("X-OpenCode-Session", "X-Session-Id"):
        value = get_header(header_name)
        if isinstance(value, str) and value.strip():
            return f"hdr:{value.strip()}"
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return "conv:empty"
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
    encoded = json.dumps(prefix, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return "conv:" + hashlib.sha256(encoded).hexdigest()[:24]



def render_prompt_for_headless(payload):
    """Flatten OpenAI-style messages into a single prompt for `opencode run`."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return ""
    parts = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "user")
        content = message.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            chunks = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                    chunks.append(item["text"])
                elif isinstance(item, str):
                    chunks.append(item)
            text = "\n".join(chunks)
        elif content is None:
            text = ""
        else:
            text = json.dumps(content, ensure_ascii=False)
        if text:
            parts.append(f"{role.upper()}:\n{text}")
    return "\n\n".join(parts).strip()


def parse_opencode_json_output(stdout):
    """Extract final assistant text/error from `opencode run --format json` output."""
    text = None
    error_message = None
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "text":
            part = event.get("part")
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                text = part["text"]
        if event.get("type") == "error":
            err = event.get("error")
            if isinstance(err, dict):
                error_message = err.get("message") or err.get("name") or str(err)
            elif err:
                error_message = str(err)
    return text, error_message


def classify_headless_error(message):
    msg = (message or "").lower()
    if (
        "rate limit" in msg
        or "usage limit" in msg
        or "limit reached" in msg
        or "quota" in msg
        or "429" in msg
    ):
        return 429
    if "unauthorized" in msg or "forbidden" in msg or "401" in msg or "403" in msg:
        return 401
    if "not found" in msg or "unavailable" in msg or ("model" in msg and "unknown" in msg):
        return 404
    return 502


def extract_fatal_opencode_stderr_error(line):
    """Return an error message if an OpenCode stderr log line indicates a terminal stream failure."""
    if not line or "level=ERROR" not in line:
        return None
    if "small=true" in line and "agent=title" in line:
        return None
    match = OPENCODE_STDERR_ERROR_RE.search(line)
    if match:
        message = match.group(1).replace('\\"', '"').replace("\\\\", "\\")
    elif 'message="stream error"' in line:
        message = line.strip()
    else:
        return None
    lowered = message.lower()
    if any(marker in lowered for marker in FATAL_HEADLESS_ERROR_MARKERS):
        return message
    return None

def add_missing_google_thought_signatures(payload, cached_signatures=None):
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return False

    used_cached = False
    copied_messages = list(messages)
    for message_index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            continue

        copied_calls = list(tool_calls)
        message_changed = False
        for call_index, call in enumerate(tool_calls):
            if not isinstance(call, dict):
                continue
            metadata = call.get("extra_content")
            google = metadata.get("google") if isinstance(metadata, dict) else None
            if isinstance(google, dict) and google.get("thought_signature"):
                continue

            signature = call.get("thought_signature")
            if not signature and cached_signatures:
                call_id = call.get("id")
                if isinstance(call_id, str) and call_id in cached_signatures:
                    signature = cached_signatures[call_id]
                    used_cached = True
            if not signature and call_index == 0:
                signature = "skip_thought_signature_validator"
            if not signature:
                continue

            updated_call = dict(call)
            updated_metadata = dict(metadata) if isinstance(metadata, dict) else {}
            updated_google = dict(google) if isinstance(google, dict) else {}
            updated_google["thought_signature"] = signature
            updated_metadata["google"] = updated_google
            updated_call["extra_content"] = updated_metadata
            copied_calls[call_index] = updated_call
            message_changed = True

        if message_changed:
            updated_message = dict(message)
            updated_message["tool_calls"] = copied_calls
            copied_messages[message_index] = updated_message

    payload["messages"] = copied_messages
    return used_cached


class ProviderAdapter:
    """Thin, stateless-per-request adapter around a provider config.

    Configuration is passed at initialization. Session/signature state is delegated
    to the process-wide singleton cache.
    """

    def __init__(self, config, signature_cache=None):
        self.config = dict(config)
        self.name = self.config.get("name", "provider")
        self.base_url = self.config.get("baseUrl", "")
        self.model = self.config.get("model")
        self.api_key = self.config.get("apiKey")
        self.retry_statuses = list(self.config.get("retryStatuses", [429, 404]))
        self.retry_on_network_error = bool(self.config.get("retryOnNetworkError"))
        self.omit_body_fields = list(self.config.get("omitBodyFields", []))
        self.extra_body = dict(self.config.get("extraBody", {}))
        self.forward_session = bool(self.config.get("forwardOpenCodeSession"))
        self.forward_client_authorization = bool(self.config.get("forwardClientAuthorization"))
        self.add_missing_google_thought_signatures = bool(
            self.config.get("addMissingGoogleThoughtSignatures")
        )
        self.opencode_headless = bool(self.config.get("opencodeHeadless"))
        self.opencode_command = self.config.get("opencodeCommand", "opencode")
        self.headless_timeout_seconds = float(
            self.config.get("headlessTimeoutSeconds")
            or os.environ.get("OPENCODE_HEADLESS_TIMEOUT_SECONDS")
            or DEFAULT_HEADLESS_TIMEOUT_SECONDS
        )
        cooldown_cfg = self.config.get("headlessCooldownSeconds")
        if cooldown_cfg is None:
            cooldown_cfg = os.environ.get("OPENCODE_HEADLESS_COOLDOWN_SECONDS")
        self.headless_cooldown_seconds = float(
            DEFAULT_HEADLESS_COOLDOWN_SECONDS if cooldown_cfg is None else cooldown_cfg
        )
        self._cooldown_until = 0.0
        self._cooldown_lock = threading.Lock()
        self.signature_cache = get_signature_cache() if signature_cache is None else signature_cache

    def in_cooldown(self):
        if not self.opencode_headless or self.headless_cooldown_seconds <= 0:
            return False
        with self._cooldown_lock:
            return time.monotonic() < self._cooldown_until

    def mark_cooldown(self):
        if not self.opencode_headless or self.headless_cooldown_seconds <= 0:
            return
        with self._cooldown_lock:
            self._cooldown_until = time.monotonic() + self.headless_cooldown_seconds

    def clear_cooldown(self):
        with self._cooldown_lock:
            self._cooldown_until = 0.0

    def _build_body(self, payload, session_key):
        body = dict(payload)
        body.update(self.extra_body)
        body["model"] = self.model
        ensure_minimum_reasoning_effort(body)
        used_cached_signatures = False
        if self.add_missing_google_thought_signatures:
            cached_signatures = self.signature_cache.get_session_signatures(session_key)
            used_cached_signatures = add_missing_google_thought_signatures(body, cached_signatures)
        for field in self.omit_body_fields:
            body.pop(field, None)
        return body, used_cached_signatures

    def _build_headers(self, incoming_headers, session_id):
        headers = {"Content-Type": "application/json"}
        accept_header = incoming_headers.get("Accept") if hasattr(incoming_headers, "get") else None
        if accept_header:
            headers["Accept"] = accept_header
        if self.forward_session:
            # Prefer client-provided session header when present.
            client_session = incoming_headers.get("X-OpenCode-Session") if hasattr(incoming_headers, "get") else None
            headers["X-OpenCode-Session"] = client_session or session_id
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif self.forward_client_authorization:
            auth = incoming_headers.get("Authorization") if hasattr(incoming_headers, "get") else None
            if auth:
                headers["Authorization"] = auth
        return headers

    def execute(self, payload, headers, deadline, session_id=None, session_key=None):
        """Execute one upstream request.

        Handles session-key extraction, signature injection, and failure cache invalidation.
        Returns a dict with:
          - kind: 'success' | 'retry'
          - status, headers, body/upstream/capture/session_key
          - provider: provider name
        """
        session_id = session_id or str(uuid.uuid4())
        if session_key is None:
            session_key = request_session_key(headers, payload)
        if not has_assistant_history(payload):
            self.signature_cache.flush_session(session_key)

        body, used_cached_signatures = self._build_body(payload, session_key)
        if self.opencode_headless:
            return self._execute_headless(body, session_key, deadline)

        request_headers = self._build_headers(headers, session_id)
        request = Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
            headers=request_headers,
            method="POST",
        )
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Fallback request timed out")
            upstream = urlopen(request, timeout=remaining)
        except HTTPError as error:
            upstream = error
        except (URLError, TimeoutError, OSError):
            if not self.retry_on_network_error:
                raise
            return {
                "kind": "retry",
                "provider": self.name,
                "status": 502,
                "headers": {},
                "body": b'{"error":"Provider unavailable"}',
                "network_error": True,
            }

        status = upstream.status
        print(f"[fallback] {self.name} returned HTTP {status}", flush=True)
        if status in self.retry_statuses:
            body_bytes = upstream.read()
            upstream.close()
            return {
                "kind": "retry",
                "provider": self.name,
                "status": status,
                "headers": relay_headers(upstream.headers),
                "body": body_bytes,
            }

        # Non-retry response (success or terminal error): manage signature cache
        if not self.add_missing_google_thought_signatures:
            # Mid-session fallback/turn to non-google provider invalidates continuity.
            self.signature_cache.flush_session(session_key)
        elif status >= 400 and used_cached_signatures:
            self.signature_cache.flush_session(session_key)

        capture = (
            GoogleSignatureCapture(upstream.headers)
            if (self.add_missing_google_thought_signatures and 200 <= status < 300)
            else None
        )
        return {
            "kind": "success",
            "provider": self.name,
            "status": status,
            "headers": relay_headers(upstream.headers),
            "upstream": upstream,
            "capture": capture,
            "session_key": session_key,
        }

    def _execute_headless(self, body, session_key, deadline):
        """Run OpenCode CLI as a free-tier/headless backend and return OpenAI-shaped JSON."""
        prompt = render_prompt_for_headless(body)
        command = [
            self.opencode_command,
            "run",
            "--format",
            "json",
            "--model",
            f"opencode/{self.model}",
            "--print-logs",
            "--log-level",
            "ERROR",
        ]
        if body.get("agent"):
            command.extend(["--agent", str(body["agent"])])
        command.append(prompt)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if not self.retry_on_network_error:
                raise TimeoutError("Fallback request timed out")
            self.mark_cooldown()
            return {
                "kind": "retry",
                "provider": self.name,
                "status": 502,
                "headers": {},
                "body": b'{"error":"Provider unavailable"}',
                "network_error": True,
            }
        attempt_timeout = min(remaining, self.headless_timeout_seconds)

        try:
            proc = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError:
            if not self.retry_on_network_error:
                raise
            self.mark_cooldown()
            return {
                "kind": "retry",
                "provider": self.name,
                "status": 502,
                "headers": {},
                "body": b'{"error":"Provider unavailable"}',
                "network_error": True,
            }

        stdout_lines = []
        stderr_lines = []
        fatal_error = {"message": None}
        fatal_lock = threading.Lock()

        def read_stdout():
            if proc.stdout is None:
                return
            try:
                for line in proc.stdout:
                    stdout_lines.append(line)
            except (OSError, ValueError):
                pass

        def read_stderr():
            if proc.stderr is None:
                return
            try:
                for line in proc.stderr:
                    stderr_lines.append(line)
                    err = extract_fatal_opencode_stderr_error(line)
                    if err:
                        with fatal_lock:
                            if fatal_error["message"] is None:
                                fatal_error["message"] = err
                        try:
                            proc.kill()
                        except OSError:
                            pass
            except (OSError, ValueError):
                pass

        t_out = threading.Thread(target=read_stdout, daemon=True)
        t_err = threading.Thread(target=read_stderr, daemon=True)
        t_out.start()
        t_err.start()

        timed_out = False
        try:
            proc.wait(timeout=attempt_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                proc.kill()
            except OSError:
                pass
            proc.wait()
        finally:
            t_out.join(timeout=1)
            t_err.join(timeout=1)
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass

        with fatal_lock:
            early_error = fatal_error["message"]

        if timed_out and not early_error:
            if not self.retry_on_network_error:
                raise subprocess.TimeoutExpired(command, attempt_timeout)
            self.mark_cooldown()
            return {
                "kind": "retry",
                "provider": self.name,
                "status": 502,
                "headers": {},
                "body": b'{"error":"Provider unavailable"}',
                "network_error": True,
            }

        stdout_text = "".join(stdout_lines)
        stderr_text = "".join(stderr_lines)
        text, error_message = parse_opencode_json_output(stdout_text)
        if early_error or proc.returncode != 0 or not text:
            combined_error = early_error or error_message or stderr_text or stdout_text
            status = classify_headless_error(combined_error)
            detail = (early_error or error_message or "no output").replace("\n", " ")[:180]
            print(f"[fallback] {self.name} headless failed (status {status}): {detail}", flush=True)
            kind = "retry" if status in self.retry_statuses else "success"
            if kind == "retry":
                self.mark_cooldown()
            return {
                "kind": kind,
                "provider": self.name,
                "status": status,
                "headers": {"Content-Type": "application/json; charset=utf-8"},
                "body": json.dumps({"error": {"message": (early_error or error_message or "OpenCode headless request failed")[:500]}}).encode("utf-8"),
            }

        self.clear_cooldown()

        created = int(time.time())
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        if body.get("stream"):
            chunks = [
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": self.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
                },
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": self.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                },
            ]
            sse = ("".join(f"data: {json.dumps(c, separators=(',', ':'), ensure_ascii=False)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode("utf-8")
            return {
                "kind": "success",
                "provider": self.name,
                "status": 200,
                "headers": {"Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache"},
                "body": sse,
                "session_key": session_key,
            }

        response = {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": self.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        }
        return {
            "kind": "success",
            "provider": self.name,
            "status": 200,
            "headers": {"Content-Type": "application/json; charset=utf-8"},
            "body": json.dumps(response, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
            "session_key": session_key,
        }


def send_json(handler, status, value):
    body = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def write_chunk(handler, data):
    handler.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
    handler.wfile.write(data)
    handler.wfile.write(b"\r\n")
    handler.wfile.flush()


def forward(handler, server, payload):
    """Try providers in server order, promoting the first 2xx responder to index 0."""
    requested_session = handler.headers.get("X-OpenCode-Session")
    open_code_session = requested_session or str(uuid.uuid4())
    session_key = request_session_key(handler.headers, payload)
    signature_cache = server.signature_cache
    deadline = time.monotonic() + 180
    headless_deadline = None
    headless_budget = getattr(server, "headless_budget_seconds", DEFAULT_HEADLESS_BUDGET_SECONDS)
    last_retryable = None
    snapshot = server.provider_snapshot()
    deferred_cooldown = []
    skipped_budget_logged = False

    def run_attempt(index, adapter):
        nonlocal headless_deadline, last_retryable, skipped_budget_logged
        attempt_deadline = deadline
        if adapter.opencode_headless:
            if headless_deadline is None:
                headless_deadline = min(deadline, time.monotonic() + headless_budget)
            has_non_headless_after = any(not p.opencode_headless for p in snapshot[index + 1:])
            if time.monotonic() >= headless_deadline and has_non_headless_after:
                if not skipped_budget_logged:
                    print("[fallback] opencode headless budget exhausted; skipping remaining headless models", flush=True)
                    skipped_budget_logged = True
                return False
            attempt_deadline = min(deadline, headless_deadline) if has_non_headless_after else deadline

        result = adapter.execute(
            payload,
            handler.headers,
            attempt_deadline,
            session_id=open_code_session,
            session_key=session_key,
        )
        if result["kind"] == "retry":
            last_retryable = result
            if result.get("network_error"):
                print(f"[fallback] {result['provider']} failed before response; continuing", flush=True)
            return False

        status = result["status"]
        if "body" in result and "upstream" not in result:
            body = result.get("body") or b""
            handler.send_response(status)
            for header, value in result.get("headers", {}).items():
                handler.send_header(header, value)
            handler.send_header("X-Fallback-Provider", result["provider"])
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)
            if 200 <= status < 300:
                server.promote_provider(index)
            return True

        upstream = result["upstream"]
        capture = result.get("capture")
        try:
            handler.send_response(status)
            for header, value in result["headers"].items():
                handler.send_header(header, value)
            handler.send_header("X-Fallback-Provider", result["provider"])
            handler.send_header("Connection", "close")
            if status not in (204, 304):
                handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
            handler.close_connection = True
            if status not in (204, 304):
                read_chunk = getattr(upstream, "read1", upstream.read)
                while True:
                    chunk = read_chunk(64 * 1024)
                    if not chunk:
                        break
                    if capture is not None:
                        capture.feed(chunk)
                    write_chunk(handler, chunk)
                handler.wfile.write(b"0\r\n\r\n")
                handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, http.client.HTTPException):
            pass
        finally:
            upstream.close()
            if capture is not None:
                captured = capture.finalize()
                if captured:
                    signature_cache.put(session_key, captured)
        if 200 <= status < 300:
            server.promote_provider(index)
        return True

    for index, adapter in enumerate(snapshot):
        if adapter.in_cooldown():
            deferred_cooldown.append((index, adapter))
            continue
        if run_attempt(index, adapter):
            return

    if last_retryable is None and deferred_cooldown:
        for index, adapter in deferred_cooldown:
            if time.monotonic() >= deadline:
                break
            if run_attempt(index, adapter):
                return

    if last_retryable is None:
        raise RuntimeError("No providers configured")
    handler.send_response(last_retryable["status"])
    for header, value in last_retryable["headers"].items():
        handler.send_header(header, value)
    handler.send_header("X-Fallback-Provider", last_retryable["provider"])
    handler.send_header("Content-Length", str(len(last_retryable["body"])))
    handler.end_headers()
    handler.wfile.write(last_retryable["body"])


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/healthz":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
            return
        if path == "/v1/models":
            send_json(self, 200, {
                "object": "list",
                "data": [
                    {"id": model, "object": "model", "created": 0, "owned_by": "local-fallback"}
                    for model in self.server.models
                ],
            })
            return
        send_json(self, 404, {"error": {"message": "Not found"}})

    def do_POST(self):
        path = urlsplit(self.path).path
        if path != "/v1/chat/completions":
            send_json(self, 404, {"error": {"message": "Not found"}})
            return
        try:
            body = read_request_body(self)
            payload = json.loads(body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise GatewayRequestError(400, "Invalid JSON request")
        except GatewayRequestError as error:
            send_json(self, error.status, {"error": {"message": str(error)}})
            return
        except (UnicodeDecodeError, json.JSONDecodeError):
            send_json(self, 400, {"error": {"message": "Invalid JSON"}})
            return
        if payload.get("model") not in self.server.models:
            send_json(self, 400, {"error": {"message": "Model is not enabled on this gateway"}})
            return
        try:
            forward(self, self.server, payload)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as error:
            print(f"[gateway] upstream forwarding failed: {type(error).__name__}", flush=True)
            if not self.wfile.closed:
                send_json(self, 502, {"error": {"message": "Fallback upstream request failed"}})

    def log_message(self, fmt, *args):
        print("[gateway] " + (fmt % args), flush=True)


class FallbackServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address,
        providers,
        models=None,
        signature_cache=None,
        headless_budget_seconds=None,
    ):
        if not isinstance(providers, list) or not providers:
            raise ValueError("Provider list is required")
        models = ["auto"] if models is None else models
        if not isinstance(models, list) or not models or any(not isinstance(model, str) or not model for model in models):
            raise ValueError("At least one valid gateway model is required")
        self.providers_lock = threading.Lock()
        cache = get_signature_cache() if signature_cache is None else signature_cache
        self.signature_cache = cache
        self.headless_budget_seconds = float(
            os.environ.get("OPENCODE_HEADLESS_BUDGET_SECONDS", DEFAULT_HEADLESS_BUDGET_SECONDS)
            if headless_budget_seconds is None
            else headless_budget_seconds
        )
        # Build adapters once; keep provider ordering mutable under lock.
        self.providers = [ProviderAdapter(p, signature_cache=cache) for p in providers]
        self.models = models
        super().__init__(address, GatewayHandler)

    def provider_snapshot(self):
        with self.providers_lock:
            return list(self.providers)

    def promote_provider(self, index):
        """Move a successful provider to index 0 (in-place swap) under lock."""
        if index <= 0:
            return
        with self.providers_lock:
            if index >= len(self.providers):
                return
            provider = self.providers.pop(index)
            self.providers.insert(0, provider)
            names = [p.name for p in self.providers]
        print(f"[fallback] promoted provider to front: {names[0]} (order: {names})", flush=True)


def main():
    host = os.environ.get("GATEWAY_HOST") or os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8790"))
    server = FallbackServer(
        (host, port),
        configured_providers(),
        configured_models(),
    )
    print(f"model fallback gateway listening on {host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
