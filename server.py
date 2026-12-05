#!/usr/bin/env python3
import hashlib
import json
import os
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
    opencode_bridge_api_key = environ.get("OPENCODE_BRIDGE_API_KEY")
    gemini_api_key = environ.get("GEMINI_API_KEY")
    freebuff_api_key = environ.get("FREEBUFF_API_KEY")
    if not opencode_bridge_api_key:
        raise ValueError("OPENCODE_BRIDGE_API_KEY is required")
    if not gemini_api_key:
        raise ValueError("GEMINI_API_KEY is required")
    if not freebuff_api_key:
        raise ValueError("FREEBUFF_API_KEY is required")

    opencode_bridge_url = environ.get(
        "OPENCODE_AUTH_BRIDGE_URL",
        "http://127.0.0.1:8791/opencode/v1",
    )
    providers = [
        {
            "name": f"opencode-{model}",
            "baseUrl": opencode_bridge_url,
            "model": model,
            "apiKey": opencode_bridge_api_key,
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


def request_session_key(handler, payload):
    for header_name in ("X-OpenCode-Session", "X-Session-Id"):
        value = handler.headers.get(header_name)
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


def forward(handler, providers, payload, signature_cache=None):
    requested_session = handler.headers.get("X-OpenCode-Session")
    open_code_session = requested_session or str(uuid.uuid4())
    session_key = request_session_key(handler, payload)
    if signature_cache is not None and not has_assistant_history(payload):
        signature_cache.flush_session(session_key)
    deadline = time.monotonic() + 180
    last_retryable = None

    for index, provider in enumerate(providers, 1):
        body = dict(payload)
        body.update(provider.get("extraBody", {}))
        body["model"] = provider["model"]
        ensure_minimum_reasoning_effort(body)
        uses_google_signatures = bool(provider.get("addMissingGoogleThoughtSignatures"))
        used_cached_signatures = False
        if uses_google_signatures:
            cached_signatures = (
                signature_cache.get_session_signatures(session_key)
                if signature_cache is not None
                else None
            )
            used_cached_signatures = add_missing_google_thought_signatures(body, cached_signatures)
        for field in provider.get("omitBodyFields", []):
            body.pop(field, None)

        headers = {"Content-Type": "application/json"}
        accept = handler.headers.get("Accept")
        if accept:
            headers["Accept"] = accept
        if provider.get("forwardOpenCodeSession"):
            headers["X-OpenCode-Session"] = open_code_session
        if provider.get("apiKey"):
            headers["Authorization"] = f"Bearer {provider['apiKey']}"

        request = Request(
            provider["baseUrl"].rstrip("/") + "/chat/completions",
            data=json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        name = provider.get("name", str(index))
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Fallback request timed out")
            upstream = urlopen(request, timeout=remaining)
        except HTTPError as error:
            upstream = error
        except (URLError, TimeoutError, OSError) as error:
            if not provider.get("retryOnNetworkError"):
                raise
            last_retryable = {
                "provider": name,
                "status": 502,
                "headers": {},
                "body": b'{"error":"Provider unavailable"}',
            }
            print(f"[fallback] {name} failed before response; continuing", flush=True)
            continue

        status = upstream.status
        print(f"[fallback] {name} returned HTTP {status}", flush=True)
        if status in provider.get("retryStatuses", [429, 404]):
            last_retryable = {
                "provider": name,
                "status": status,
                "headers": relay_headers(upstream.headers),
                "body": upstream.read(),
            }
            upstream.close()
            continue

        if signature_cache is not None:
            if not uses_google_signatures:
                # Mid-session fallback or non-Google turn invalidates Google thought continuity.
                signature_cache.flush_session(session_key)
            elif status >= 400 and used_cached_signatures:
                signature_cache.flush_session(session_key)

        capture = (
            GoogleSignatureCapture(upstream.headers)
            if (signature_cache is not None and uses_google_signatures and 200 <= status < 300)
            else None
        )

        handler.send_response(status)
        for header, value in relay_headers(upstream.headers).items():
            handler.send_header(header, value)
        handler.send_header("X-Fallback-Provider", name)
        handler.send_header("Connection", "close")
        if status not in (204, 304):
            handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        handler.close_connection = True
        try:
            if status not in (204, 304):
                while True:
                    chunk = upstream.read(64 * 1024)
                    if not chunk:
                        break
                    if capture is not None:
                        capture.feed(chunk)
                    write_chunk(handler, chunk)
                handler.wfile.write(b"0\r\n\r\n")
                handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            upstream.close()
            if capture is not None:
                captured = capture.finalize()
                if captured:
                    signature_cache.put(session_key, captured)
        return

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
            forward(self, self.server.providers, payload, self.server.signature_cache)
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

    def __init__(self, address, providers, models=None):
        if not isinstance(providers, list) or not providers:
            raise ValueError("Provider list is required")
        models = ["auto"] if models is None else models
        if not isinstance(models, list) or not models or any(not isinstance(model, str) or not model for model in models):
            raise ValueError("At least one valid gateway model is required")
        self.providers = providers
        self.models = models
        self.signature_cache = ThoughtSignatureCache()
        super().__init__(address, GatewayHandler)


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
