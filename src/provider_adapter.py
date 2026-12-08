import json
import os
import subprocess
import threading
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .forwarding import relay_headers
from .headless_runner import (
    DEFAULT_HEADLESS_COOLDOWN_SECONDS,
    DEFAULT_HEADLESS_TIMEOUT_SECONDS,
    classify_headless_error,
    extract_fatal_opencode_stderr_error,
    parse_opencode_json_output,
    render_prompt_for_headless,
)
from .reasoning import ensure_minimum_reasoning_effort
from .signature_capture import GoogleSignatureCapture
from .thought_signatures import (
    add_missing_google_thought_signatures,
    get_signature_cache,
    has_assistant_history,
    request_session_key,
)

STREAM_READ_TIMEOUT_SECONDS = 60


def _header(headers, name):
    return headers.get(name) if hasattr(headers, "get") else None


def _retry_response(provider, status, body=b'{"error":"Provider unavailable"}',
                    headers=None, network_error=False):
    return {
        "kind": "retry",
        "provider": provider,
        "status": status,
        "headers": headers or {},
        "body": body,
        "network_error": network_error,
    }


class ProviderAdapter:
    """Thin, stateless-per-request adapter around a provider config.

    Configuration is passed at initialization. Session/signature state is delegated
    to the process-wide singleton cache.
    """

    def __init__(self, config, signature_cache=None):
        self.config = dict(config)
        self._load_identity()
        self._load_behavior()
        self._load_headless()
        self._cooldown_until = 0.0
        self._cooldown_lock = threading.Lock()
        self.signature_cache = (
            get_signature_cache() if signature_cache is None else signature_cache
        )

    def _load_identity(self):
        self.name = self.config.get("name", "provider")
        self.base_url = self.config.get("baseUrl", "")
        self.model = self.config.get("model")
        self.api_key = self.config.get("apiKey")

    def _load_behavior(self):
        self.retry_statuses = list(self.config.get("retryStatuses", [429, 404]))
        self.retry_on_network_error = bool(self.config.get("retryOnNetworkError"))
        self.omit_body_fields = list(self.config.get("omitBodyFields", []))
        self.extra_body = dict(self.config.get("extraBody", {}))
        self.forward_session = bool(self.config.get("forwardOpenCodeSession"))
        self.forward_client_authorization = bool(
            self.config.get("forwardClientAuthorization")
        )
        self.add_missing_google_thought_signatures = bool(
            self.config.get("addMissingGoogleThoughtSignatures")
        )

    def _load_headless(self):
        self.opencode_headless = bool(self.config.get("opencodeHeadless"))
        self.opencode_command = self.config.get("opencodeCommand", "opencode")
        self.headless_timeout_seconds = self._timeout_setting()
        self.headless_cooldown_seconds = self._cooldown_setting()

    def _timeout_setting(self):
        return float(
            self.config.get("headlessTimeoutSeconds")
            or os.environ.get("OPENCODE_HEADLESS_TIMEOUT_SECONDS")
            or DEFAULT_HEADLESS_TIMEOUT_SECONDS
        )

    def _cooldown_setting(self):
        cooldown = self.config.get("headlessCooldownSeconds")
        if cooldown is None:
            cooldown = os.environ.get("OPENCODE_HEADLESS_COOLDOWN_SECONDS")
        return float(DEFAULT_HEADLESS_COOLDOWN_SECONDS if cooldown is None else cooldown)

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
        used_cached = False
        if self.add_missing_google_thought_signatures:
            cached = self.signature_cache.get_session_signatures(session_key)
            used_cached = add_missing_google_thought_signatures(body, cached)
        for field in self.omit_body_fields:
            body.pop(field, None)
        return body, used_cached

    def _build_headers(self, incoming_headers, session_id):
        headers = {"Content-Type": "application/json"}
        accept_header = _header(incoming_headers, "Accept")
        if accept_header:
            headers["Accept"] = accept_header
        if self.forward_session:
            client_session = _header(incoming_headers, "X-OpenCode-Session")
            headers["X-OpenCode-Session"] = client_session or session_id
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif self.forward_client_authorization:
            authorization = _header(incoming_headers, "Authorization")
            if authorization:
                headers["Authorization"] = authorization
        return headers

    def execute(self, payload, headers, deadline, session_id=None, session_key=None):
        """Execute one upstream request and return a success/retry result dict."""
        session_id = session_id or str(uuid.uuid4())
        if session_key is None:
            session_key = request_session_key(headers, payload)
        if not has_assistant_history(payload):
            self.signature_cache.flush_session(session_key)
        body, used_cached = self._build_body(payload, session_key)
        if self.opencode_headless:
            return self._execute_headless(body, session_key, deadline)
        return self._execute_http(body, headers, deadline, session_id, session_key, used_cached)

    def _execute_http(self, body, headers, deadline, session_id, session_key, used_cached):
        request = self._build_request(body, headers, session_id)
        try:
            upstream = self._open_upstream(request, deadline)
        except HTTPError as error:
            upstream = error
        except (URLError, TimeoutError, OSError):
            if not self.retry_on_network_error:
                raise
            return _retry_response(self.name, 502, network_error=True)
        print(f"[fallback] {self.name} returned HTTP {upstream.status}", flush=True)
        if upstream.status in self.retry_statuses:
            return self._retry_result(upstream)
        return self._success_result(upstream, session_key, used_cached)

    def _build_request(self, body, headers, session_id):
        return Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
            headers=self._build_headers(headers, session_id),
            method="POST",
        )

    def _open_upstream(self, request, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Fallback request timed out")
        return urlopen(request, timeout=min(remaining, STREAM_READ_TIMEOUT_SECONDS))

    def _retry_result(self, upstream):
        body = upstream.read()
        upstream.close()
        return _retry_response(
            self.name,
            upstream.status,
            body,
            relay_headers(upstream.headers),
        )

    def _success_result(self, upstream, session_key, used_cached):
        status = upstream.status
        self._sync_signature_cache(status, session_key, used_cached)
        capture = None
        if self.add_missing_google_thought_signatures and 200 <= status < 300:
            capture = GoogleSignatureCapture(upstream.headers)
        return {
            "kind": "success",
            "provider": self.name,
            "status": status,
            "headers": relay_headers(upstream.headers),
            "upstream": upstream,
            "capture": capture,
            "session_key": session_key,
        }

    def _sync_signature_cache(self, status, session_key, used_cached):
        if not self.add_missing_google_thought_signatures:
            self.signature_cache.flush_session(session_key)
        elif status >= 400 and used_cached:
            self.signature_cache.flush_session(session_key)

    def _execute_headless(self, body, session_key, deadline):
        prompt = render_prompt_for_headless(body)
        command = self._headless_command(body, prompt)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return self._headless_give_up(TimeoutError("Fallback request timed out"))
        attempt_timeout = min(remaining, self.headless_timeout_seconds)
        try:
            process = self._spawn(command)
        except OSError as error:
            return self._headless_give_up(error)
        output = self._run_process(process, attempt_timeout)
        return self._interpret_headless(output, body, session_key)

    def _headless_command(self, body, prompt):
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
        return command

    def _spawn(self, command):
        return subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def _headless_give_up(self, error=None):
        if not self.retry_on_network_error and error is not None:
            raise error
        self.mark_cooldown()
        return _retry_response(self.name, 502, network_error=True)

    def _run_process(self, process, attempt_timeout):
        stdout_lines = []
        stderr_lines = []
        fatal = {"message": None}
        fatal_lock = threading.Lock()
        readers = self._start_readers(process, stdout_lines, stderr_lines, fatal, fatal_lock)
        timed_out = self._wait_process(process, attempt_timeout)
        self._join_readers(process, readers)
        return {
            "stdout": "".join(stdout_lines),
            "stderr": "".join(stderr_lines),
            "timed_out": timed_out,
            "early_error": fatal["message"],
            "returncode": process.returncode,
        }

    def _start_readers(self, process, stdout_lines, stderr_lines, fatal, fatal_lock):
        out_reader = threading.Thread(
            target=self._read_stdout, args=(process, stdout_lines), daemon=True
        )
        err_reader = threading.Thread(
            target=self._read_stderr,
            args=(process, stderr_lines, fatal, fatal_lock),
            daemon=True,
        )
        out_reader.start()
        err_reader.start()
        return out_reader, err_reader

    def _read_stdout(self, process, lines):
        if process.stdout is None:
            return
        try:
            for line in process.stdout:
                lines.append(line)
        except (OSError, ValueError):
            pass

    def _read_stderr(self, process, lines, fatal, fatal_lock):
        if process.stderr is None:
            return
        try:
            for line in process.stderr:
                lines.append(line)
                error = extract_fatal_opencode_stderr_error(line)
                if error:
                    self._record_fatal(process, fatal, fatal_lock, error)
        except (OSError, ValueError):
            pass

    def _record_fatal(self, process, fatal, fatal_lock, error):
        with fatal_lock:
            if fatal["message"] is None:
                fatal["message"] = error
        self._kill(process)

    def _kill(self, process):
        try:
            process.kill()
        except OSError:
            pass

    def _wait_process(self, process, attempt_timeout):
        try:
            process.wait(timeout=attempt_timeout)
            return False
        except subprocess.TimeoutExpired:
            self._kill(process)
            process.wait()
            return True

    def _join_readers(self, process, readers):
        for reader in readers:
            reader.join(timeout=1)
        for pipe in (process.stdout, process.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def _interpret_headless(self, output, body, session_key):
        if output["timed_out"] and not output["early_error"]:
            timeout_error = subprocess.TimeoutExpired(self.opencode_command, 0)
            return self._headless_give_up(timeout_error)
        text, error_message = parse_opencode_json_output(output["stdout"])
        if output["early_error"] or output["returncode"] != 0 or not text:
            return self._headless_failure(output, error_message)
        self.clear_cooldown()
        return self._headless_success(text, body, session_key)

    def _headless_failure(self, output, error_message):
        message = output["early_error"] or error_message
        combined = message or output["stderr"] or output["stdout"]
        status = classify_headless_error(combined)
        detail = (message or "no output").replace("\n", " ")[:180]
        print(
            f"[fallback] {self.name} headless failed (status {status}): {detail}",
            flush=True,
        )
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if status in self.retry_statuses:
            self.mark_cooldown()
            return _retry_response(self.name, status, self._error_body(message), headers)
        return {
            "kind": "success",
            "provider": self.name,
            "status": status,
            "headers": headers,
            "body": self._error_body(message),
        }

    def _error_body(self, message):
        text = str(message or "OpenCode headless request failed")[:500]
        return json.dumps({"error": {"message": text}}).encode("utf-8")

    def _headless_success(self, text, body, session_key):
        created = int(time.time())
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        if body.get("stream"):
            payload = self._sse_body(completion_id, created, text)
            headers = {
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache",
            }
        else:
            payload = self._json_body(completion_id, created, text)
            headers = {"Content-Type": "application/json; charset=utf-8"}
        return {
            "kind": "success",
            "provider": self.name,
            "status": 200,
            "headers": headers,
            "body": payload,
            "session_key": session_key,
        }

    def _chunk(self, completion_id, created, delta, finish_reason=None):
        return {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": self.model,
            "choices": [
                {"index": 0, "delta": delta, "finish_reason": finish_reason}
            ],
        }

    def _sse_body(self, completion_id, created, text):
        chunks = [
            self._chunk(completion_id, created, {"role": "assistant", "content": text}),
            self._chunk(completion_id, created, {}, "stop"),
        ]
        events = "".join(
            f"data: {json.dumps(chunk, separators=(',', ':'), ensure_ascii=False)}\n\n"
            for chunk in chunks
        )
        return (events + "data: [DONE]\n\n").encode("utf-8")

    def _json_body(self, completion_id, created, text):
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
        return json.dumps(response, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
