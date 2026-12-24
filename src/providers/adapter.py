# Server logs intentionally use print(..., flush=True) for container stdout.
# ruff: noqa: T201
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.gateway.forwarding import relay_headers
from src.gateway.provider_names import provider_family
from src.gateway.reasoning import ensure_minimum_reasoning_effort
from src.gateway.signature_capture import GoogleSignatureCapture
from src.gateway.state_store import StateStore
from src.gateway.thought_signatures import (
    ThoughtSignatureCache,
    has_assistant_history,
    request_session_key,
)
from src.gateway.tool_bridge import (
    DEFAULT_MAX_CORRECTIVE_RETRIES,
    ToolBridgeError,
)
from src.headless.codex.runner import build_command as codex_build_command
from src.headless.codex.runner import parse_json_output as codex_parse_json_output
from src.headless.freepi.runner import DEFAULT_EXTENSION
from src.headless.freepi.runner import build_command as freepi_build_command
from src.headless.freepi.runner import parse_json_output as freepi_parse_json_output
from src.headless.opencode.runner import build_command as opencode_build_command
from src.headless.opencode.runner import extract_fatal_stderr_error
from src.headless.opencode.runner import parse_json_output as opencode_parse_json_output
from src.headless.prompt import prompt_stdin
from src.headless.runner import (
    DEFAULT_HEADLESS_COOLDOWN_SECONDS,
    DEFAULT_HEADLESS_TIMEOUT_SECONDS,
    classify_headless_error,
    render_prompt_for_headless,
)
from src.providers.codex import DEFAULT_CODEX_COMMAND

STREAM_READ_TIMEOUT_SECONDS = 60
DEFAULT_PROVIDER_COOLDOWN_SECONDS = 60.0
PROVIDER_COOLDOWN_MARKERS = (
    "rate limit",
    "usage limit",
    "limit reached",
    "quota",
    "too many requests",
)


def cooldown_scope(
    status: int, body: object = b"", headless: bool = False
) -> str | None:
    """Classify a retryable failure as provider-wide, model-only, or none.

    Quota/rate-limit/auth failures are scoped to the whole provider family:
    on free tiers one model hitting 429 means its siblings will too.
    Model-missing/bad-model/conflict/unprocessable and 503 service-unavailable
    failures stay scoped to that single model: on free-pi a 503 is remediated
    by switching to a sibling model, so siblings must stay usable.
    """
    if isinstance(body, (bytes, bytearray)):
        text = body.decode("utf-8", errors="replace").lower()
    else:
        text = str(body or "").lower()
    if status == 429 or any(marker in text for marker in PROVIDER_COOLDOWN_MARKERS):
        return "provider"
    if status in (401, 402, 403):
        return "provider"
    if status in (400, 404, 409, 422, 428, 503):
        return "model"
    if headless and status >= 500:
        return "provider"
    return None


class Provider:
    """Shared state for one provider family (one upstream account/endpoint).

    A provider owns everything that must not be duplicated per model:
    provider-wide and per-model cooldowns, and the Gemini thought-signature
    cache. Model candidates (:class:`ProviderAdapter`) delegate to it.
    """

    def __init__(
        self,
        family: str,
        cooldown_seconds: float,
        signature_cache: ThoughtSignatureCache | None,
    ) -> None:
        self.family = family
        self.cooldown_seconds = float(cooldown_seconds)
        self.signature_cache = signature_cache
        self._lock = threading.Lock()
        self._provider_cooldown_until = 0.0
        self._model_cooldown_until = {}

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> Provider:
        family = config.get("providerFamily") or provider_family(
            config.get("name", "provider")
        )
        return cls(
            family,
            _provider_cooldown_seconds(config, family),
            ThoughtSignatureCache.from_config(config),
        )

    def in_cooldown(self, model: str | None = None) -> bool:
        if self.cooldown_seconds <= 0:
            return False
        now = time.monotonic()
        with self._lock:
            if now < self._provider_cooldown_until:
                return True
            return model is not None and now < self._model_cooldown_until.get(
                model, 0.0
            )

    def mark_cooldown(
        self, scope: str | None = "provider", model: str | None = None
    ) -> None:
        if self.cooldown_seconds <= 0 or scope is None:
            return
        until = time.monotonic() + self.cooldown_seconds
        with self._lock:
            if scope == "provider":
                self._provider_cooldown_until = until
            elif model is not None:
                self._model_cooldown_until[model] = until

    def clear_cooldown(self, model: str | None = None) -> None:
        with self._lock:
            self._provider_cooldown_until = 0.0
            if model is not None:
                self._model_cooldown_until.pop(model, None)


def _provider_cooldown_seconds(config: Mapping[str, object], family: str) -> float:
    configured = config.get("providerCooldownSeconds")
    if configured is None:
        configured = config.get("headlessCooldownSeconds")
    if configured is not None:
        return float(configured)
    env_value = os.environ.get("PROVIDER_COOLDOWN_SECONDS")
    if env_value is not None:
        return float(env_value)
    if (
        config.get("opencodeHeadless")
        or config.get("codexHeadless")
        or family in {"opencode", "codex"}
    ):
        env_name = (
            "CODEX_HEADLESS_COOLDOWN_SECONDS"
            if config.get("codexHeadless") or family == "codex"
            else "OPENCODE_HEADLESS_COOLDOWN_SECONDS"
        )
        headless = os.environ.get(env_name)
        return float(
            DEFAULT_HEADLESS_COOLDOWN_SECONDS if headless is None else headless
        )
    return DEFAULT_PROVIDER_COOLDOWN_SECONDS


def _header(headers: object, name: str) -> object:
    return headers.get(name) if hasattr(headers, "get") else None


def _retry_response(
    provider: str,
    status: int,
    body: bytes = b'{"error":"Provider unavailable"}',
    headers: Mapping[str, object] | None = None,
    network_error: bool = False,
) -> dict[str, object]:
    return {
        "kind": "retry",
        "provider": provider,
        "status": status,
        "headers": headers or {},
        "body": body,
        "network_error": network_error,
    }


class ProviderAdapter:
    """One schedulable model candidate within a provider.

    Transport/auth/execution config lives here per model, but shared
    provider state (cooldowns, Gemini signature cache) is delegated to
    :class:`Provider`, so sibling models under one family share it.
    """

    def __init__(
        self,
        config: Mapping[str, object],
        provider: Provider | None = None,
        *,
        store: StateStore | None = None,
        key: str | None = None,
    ) -> None:
        self.config = dict(config)
        self.provider = (
            provider if provider is not None else Provider.from_config(self.config)
        )
        self.family = self.provider.family
        self.store = store
        self.key = key
        # Set by intentional rotation (POST /cooldown) only, never by a
        # failure cooldown: forwarding skips flagged adapters and never
        # revives them as a last resort until another adapter succeeds.
        self.intentionally_rotated = False
        self._load_identity()
        self._load_behavior()
        self._load_headless()

    @property
    def signature_cache(self) -> ThoughtSignatureCache | None:
        return self.provider.signature_cache

    @signature_cache.setter
    def signature_cache(self, cache: ThoughtSignatureCache | None) -> None:
        self.provider.signature_cache = cache

    def _load_identity(self) -> None:
        self.name = self.config.get("name", "provider")
        self.base_url = self.config.get("baseUrl", "")
        self.model = self.config.get("model")
        self.api_key = self.config.get("apiKey")

    def _load_behavior(self) -> None:
        self.retry_statuses = list(self.config.get("retryStatuses", [429, 404]))
        self.retry_on_network_error = bool(self.config.get("retryOnNetworkError"))
        self.omit_body_fields = list(self.config.get("omitBodyFields", []))
        self.extra_body = dict(self.config.get("extraBody", {}))
        self.forward_session = bool(self.config.get("forwardOpenCodeSession"))
        self.forward_client_authorization = bool(
            self.config.get("forwardClientAuthorization")
        )

    def _load_headless(self) -> None:
        self.opencode_headless = bool(self.config.get("opencodeHeadless"))
        self.opencode_command = self.config.get("opencodeCommand", "opencode")
        self.codex_headless = bool(self.config.get("codexHeadless"))
        self.codex_command = self.config.get("codexCommand", DEFAULT_CODEX_COMMAND)
        self.freepi_headless = bool(self.config.get("freepiHeadless"))
        self.freepi_command = self.config.get("freepiCommand", "pi")
        self.freepi_agent_dir = self.config.get("freepiAgentDir")
        self.freepi_provider = self.config.get("freepiProvider")
        self.bridge_max_retries = self._bridge_retry_setting()
        self.headless_timeout_seconds = self._timeout_setting()
        self.headless_cooldown_seconds = self.provider.cooldown_seconds

    @property
    def headless(self) -> bool:
        """True when this candidate runs through a headless CLI subprocess."""
        return self.opencode_headless or self.codex_headless or self.freepi_headless

    @property
    def _headless_command_name(self) -> str:
        if self.codex_headless:
            return self.codex_command
        if self.freepi_headless:
            return self.freepi_command
        return self.opencode_command

    def _bridge_retry_setting(self) -> int:
        try:
            value = int(
                self.config.get("mcpBridgeMaxRetries", DEFAULT_MAX_CORRECTIVE_RETRIES)
            )
        except (TypeError, ValueError):
            return DEFAULT_MAX_CORRECTIVE_RETRIES
        return max(0, value)

    def _timeout_setting(self) -> float:
        if self.codex_headless:
            env_name = "CODEX_HEADLESS_TIMEOUT_SECONDS"
        elif self.freepi_headless:
            env_name = "FREEPI_HEADLESS_TIMEOUT_SECONDS"
        else:
            env_name = "OPENCODE_HEADLESS_TIMEOUT_SECONDS"
        return float(
            self.config.get("headlessTimeoutSeconds")
            or os.environ.get(env_name)
            or DEFAULT_HEADLESS_TIMEOUT_SECONDS
        )

    def _store_key(self) -> str | None:
        if self.key is not None:
            return self.key
        if self.store is not None:
            self.key = self.store.key_for(self.family, self.model)
        return self.key

    def in_cooldown(self) -> bool:
        key = self._store_key()
        if self.store is not None and key is not None:
            return self.store.in_cooldown(key)
        return self.provider.in_cooldown(self.model)

    def mark_cooldown(self, scope: str = "provider") -> None:
        key = self._store_key()
        if self.store is not None and key is not None:
            self.store.cool_down(key, scope, self.provider.cooldown_seconds)
            return
        self.provider.mark_cooldown(scope, self.model)

    def clear_cooldown(self) -> None:
        key = self._store_key()
        if self.store is not None and key is not None:
            self.store.clear_cooldown(key)
            return
        self.provider.clear_cooldown(self.model)

    def _apply_cooldown(
        self, status: int, body: object = b"", headless: bool = False
    ) -> str | None:
        scope = cooldown_scope(status, body, headless=headless)
        if scope is not None:
            self.mark_cooldown(scope)
        return scope

    def _build_body(
        self, payload: Mapping[str, object], session_key: str
    ) -> tuple[dict[str, object], bool]:
        body = dict(payload)
        body.update(self.extra_body)
        body["model"] = self.model
        ensure_minimum_reasoning_effort(body)
        used_cached = False
        if self.signature_cache is not None:
            used_cached = self.signature_cache.fill_missing(body, session_key)
        for field in self.omit_body_fields:
            body.pop(field, None)
        return body, used_cached

    def _build_headers(
        self, incoming_headers: object, session_id: str
    ) -> dict[str, str]:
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

    def execute(
        self,
        payload: dict[str, object],
        headers: object,
        deadline: float,
        session_id: str | None = None,
        session_key: str | None = None,
    ) -> dict[str, object]:
        """Execute one upstream request and return a success/retry result dict."""
        session_id = session_id or str(uuid.uuid4())
        if session_key is None:
            session_key = request_session_key(headers, payload)
        if self.signature_cache is not None and not has_assistant_history(payload):
            self.signature_cache.flush_session(session_key)
        body, used_cached = self._build_body(payload, session_key)
        if self.headless:
            if body.get("tools"):
                bridged = self._execute_mcp_bridge(body, session_key, deadline)
                if bridged is not None:
                    return bridged
            return self._execute_headless(body, session_key, deadline)
        return self._execute_http(
            body, headers, deadline, session_id, session_key, used_cached
        )

    def _execute_http(
        self,
        body: dict[str, object],
        headers: object,
        deadline: float,
        session_id: str,
        session_key: str,
        used_cached: bool,
    ) -> dict[str, object]:
        request = self._build_request(body, headers, session_id)
        try:
            upstream = self._open_upstream(request, deadline)
        except HTTPError as error:
            upstream = error
        except (URLError, TimeoutError, OSError):
            if not self.retry_on_network_error:
                raise
            return _retry_response(self.name, 502, network_error=True)
        # Transient network/5xx HTTP failures other than 503 intentionally get
        # no cooldown: cooldown_scope() returns None for them outside
        # quota/auth signals.
        print(f"[fallback] {self.name} returned HTTP {upstream.status}", flush=True)
        if upstream.status in self.retry_statuses:
            return self._retry_result(upstream)
        return self._success_result(upstream, session_key, used_cached)

    def _build_request(
        self, body: dict[str, object], headers: object, session_id: str
    ) -> Request:
        return Request(  # noqa: S310 - configured upstream URL
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode(
                "utf-8"
            ),
            headers=self._build_headers(headers, session_id),
            method="POST",
        )

    def _open_upstream(self, request: Request, deadline: float) -> object:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Fallback request timed out")
        return urlopen(request, timeout=min(remaining, STREAM_READ_TIMEOUT_SECONDS))  # noqa: S310 - configured upstream URL

    def _retry_result(self, upstream: object) -> dict[str, object]:
        body = upstream.read()
        upstream.close()
        self._apply_cooldown(upstream.status, body)
        return _retry_response(
            self.name,
            upstream.status,
            body,
            relay_headers(upstream.headers),
        )

    def _success_result(
        self, upstream: object, session_key: str, used_cached: bool
    ) -> dict[str, object]:
        status = upstream.status
        if 200 <= status < 300:
            self.clear_cooldown()
        self._sync_signature_cache(status, session_key, used_cached)
        capture = None
        if self.signature_cache is not None and 200 <= status < 300:
            capture = GoogleSignatureCapture(upstream.headers)
        return {
            "kind": "success",
            "provider": self.name,
            "status": status,
            "headers": relay_headers(upstream.headers),
            "upstream": upstream,
            "capture": capture,
            "session_key": session_key,
            "store_signatures": self.store_captured_signatures,
        }

    def _sync_signature_cache(
        self, status: int, session_key: str, used_cached: bool
    ) -> None:
        if self.signature_cache is None:
            return
        if status >= 400 and used_cached:
            self.signature_cache.flush_session(session_key)

    def store_captured_signatures(
        self, session_key: str, signatures: Mapping[str, object]
    ) -> None:
        if self.signature_cache is None or not signatures:
            return
        self.signature_cache.put(session_key, signatures)

    def _execute_headless(
        self, body: dict[str, object], session_key: str, deadline: float
    ) -> dict[str, object]:
        prompt = render_prompt_for_headless(body)
        command = self._headless_command(body)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return self._headless_give_up(TimeoutError("Fallback request timed out"))
        attempt_timeout = min(remaining, self.headless_timeout_seconds)
        env = None
        if self.freepi_headless and self.freepi_agent_dir:
            # The free-pi extension reads the sign-in from this dir.
            env = {**os.environ, "PI_CODING_AGENT_DIR": self.freepi_agent_dir}
        try:
            process = self._spawn(command, prompt, env=env)
        except OSError as error:
            return self._headless_give_up(error)
        output = self._run_process(process, attempt_timeout)
        return self._interpret_headless(output, body, session_key)

    def _execute_mcp_bridge(
        self, body: dict[str, object], session_key: str, deadline: float
    ) -> dict[str, object] | None:
        registry = getattr(self, "tool_bridge", None)
        if registry is None:
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return self._headless_give_up(TimeoutError("Fallback request timed out"))
        attempt_timeout = min(remaining, self.headless_timeout_seconds)
        cli = (
            "codex"
            if self.codex_headless
            else ("pi" if self.freepi_headless else "opencode")
        )
        try:
            decision = registry.turn(
                cli=cli,
                command=self._headless_command_name,
                model=str(self.model),
                body=body,
                session_key=session_key,
                deadline=time.monotonic() + attempt_timeout,
                max_corrective_retries=self.bridge_max_retries,
                agent_dir=self.freepi_agent_dir,
                provider=self.freepi_provider,
            )
        except ToolBridgeError as error:
            return self._bridge_failure(error)
        self.clear_cooldown()
        return self._completion_result(
            decision.text, list(decision.tool_calls), body, session_key
        )

    def _bridge_failure(self, error: Exception) -> dict[str, object]:
        detail = str(error).replace("\n", " ")[:180]
        print(f"[fallback] {self.name} MCP bridge failed: {detail}", flush=True)
        status = classify_headless_error(str(error))
        if status not in self.retry_statuses:
            status = 502
        self._apply_cooldown(status, str(error), headless=True)
        return _retry_response(
            self.name,
            status,
            self._error_body(str(error)),
            {"Content-Type": "application/json; charset=utf-8"},
        )

    def _headless_command(self, body: Mapping[str, object]) -> list[str]:
        if self.codex_headless:
            return codex_build_command(self.codex_command, str(self.model))
        if self.freepi_headless:
            return freepi_build_command(
                self.freepi_command,
                str(self.model),
                agent_dir=self.freepi_agent_dir,
                provider=self.freepi_provider,
                extension=DEFAULT_EXTENSION,
            )
        return opencode_build_command(
            self.opencode_command, str(self.model), body.get("agent")
        )

    def _spawn(
        self,
        command: list[str],
        prompt: str,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.Popen[str]:
        stdin = prompt_stdin(prompt)
        try:
            return subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                command,
                env=env,
                stdin=stdin,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        finally:
            stdin.close()

    def _headless_give_up(
        self, error: BaseException | None = None
    ) -> dict[str, object]:
        if not self.retry_on_network_error and error is not None:
            raise error
        self.mark_cooldown()
        return _retry_response(self.name, 502, network_error=True)

    def _run_process(
        self, process: subprocess.Popen[str], attempt_timeout: float
    ) -> dict[str, object]:
        stdout_lines = []
        stderr_lines = []
        fatal = {"message": None}
        fatal_lock = threading.Lock()
        readers = self._start_readers(
            process, stdout_lines, stderr_lines, fatal, fatal_lock
        )
        timed_out = self._wait_process(process, attempt_timeout)
        self._join_readers(process, readers)
        return {
            "stdout": "".join(stdout_lines),
            "stderr": "".join(stderr_lines),
            "timed_out": timed_out,
            "early_error": fatal["message"],
            "returncode": process.returncode,
        }

    def _start_readers(
        self,
        process: subprocess.Popen[str],
        stdout_lines: list[str],
        stderr_lines: list[str],
        fatal: dict[str, object],
        fatal_lock: threading.Lock,
    ) -> tuple[threading.Thread, threading.Thread]:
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

    def _read_stdout(self, process: subprocess.Popen[str], lines: list[str]) -> None:
        if process.stdout is None:
            return
        try:
            for line in process.stdout:
                lines.append(line)
        except (OSError, ValueError):
            pass

    def _read_stderr(
        self,
        process: subprocess.Popen[str],
        lines: list[str],
        fatal: dict[str, object],
        fatal_lock: threading.Lock,
    ) -> None:
        if process.stderr is None:
            return
        try:
            for line in process.stderr:
                lines.append(line)
                error = self._fatal_stderr_error(line)
                if error:
                    self._record_fatal(process, fatal, fatal_lock, error)
        except (OSError, ValueError):
            pass

    def _fatal_stderr_error(self, line: str) -> str | None:
        # Only the OpenCode CLI emits structured fatal log lines; Codex/pi
        # progress on stderr is free-form and handled via timeout/returncode.
        if self.codex_headless or self.freepi_headless:
            return None
        return extract_fatal_stderr_error(line)

    def _record_fatal(
        self,
        process: subprocess.Popen[str],
        fatal: dict[str, object],
        fatal_lock: threading.Lock,
        error: str,
    ) -> None:
        with fatal_lock:
            if fatal["message"] is None:
                fatal["message"] = error
        self._kill(process)

    def _kill(self, process: subprocess.Popen[str]) -> None:
        with contextlib.suppress(OSError):
            process.kill()

    def _wait_process(
        self, process: subprocess.Popen[str], attempt_timeout: float
    ) -> bool:
        try:
            process.wait(timeout=attempt_timeout)
            return False
        except subprocess.TimeoutExpired:
            self._kill(process)
            process.wait()
            return True

    def _join_readers(
        self, process: subprocess.Popen[str], readers: Iterable[threading.Thread]
    ) -> None:
        for reader in readers:
            reader.join(timeout=1)
        for pipe in (process.stdout, process.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()

    def _interpret_headless(
        self, output: Mapping[str, object], body: dict[str, object], session_key: str
    ) -> dict[str, object]:
        if output["timed_out"] and not output["early_error"]:
            timeout_error = subprocess.TimeoutExpired(self._headless_command_name, 0)
            return self._headless_give_up(timeout_error)
        if self.codex_headless:
            parser = codex_parse_json_output
        elif self.freepi_headless:
            parser = freepi_parse_json_output
        else:
            parser = opencode_parse_json_output
        text, error_message = parser(output["stdout"])
        if output["early_error"] or output["returncode"] != 0 or not text:
            return self._headless_failure(output, error_message)
        self.clear_cooldown()
        return self._headless_success(text, body, session_key)

    def _headless_failure(
        self, output: Mapping[str, object], error_message: str | None
    ) -> dict[str, object]:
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
            self._apply_cooldown(status, combined, headless=True)
            return _retry_response(
                self.name, status, self._error_body(message), headers
            )
        return {
            "kind": "success",
            "provider": self.name,
            "status": status,
            "headers": headers,
            "body": self._error_body(message),
        }

    def _error_body(self, message: object) -> bytes:
        if self.codex_headless:
            cli_name = "Codex"
        elif self.freepi_headless:
            cli_name = "free-pi"
        else:
            cli_name = "OpenCode"
        text = str(message or f"{cli_name} headless request failed")[:500]
        return json.dumps({"error": {"message": text}}).encode("utf-8")

    def _headless_success(
        self, text: str, body: Mapping[str, object], session_key: str
    ) -> dict[str, object]:
        return self._completion_result(text, [], body, session_key)

    def _completion_result(
        self,
        text: str | None,
        tool_calls: list[dict[str, object]],
        body: Mapping[str, object],
        session_key: str,
    ) -> dict[str, object]:
        created = int(time.time())
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        if body.get("stream"):
            payload = self._sse_body(completion_id, created, text, tool_calls)
            headers = {
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache",
            }
        else:
            payload = self._json_body(completion_id, created, text, tool_calls)
            headers = {"Content-Type": "application/json; charset=utf-8"}
        return {
            "kind": "success",
            "provider": self.name,
            "status": 200,
            "headers": headers,
            "body": payload,
            "session_key": session_key,
        }

    def _chunk(
        self,
        completion_id: str,
        created: int,
        delta: Mapping[str, object],
        finish_reason: str | None = None,
    ) -> dict[str, object]:
        return {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }

    def _sse_body(
        self,
        completion_id: str,
        created: int,
        text: str | None,
        tool_calls: list[dict[str, object]],
    ) -> bytes:
        if tool_calls:
            delta = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "index": index,
                        "id": call["id"],
                        "type": "function",
                        "function": call["function"],
                    }
                    for index, call in enumerate(tool_calls)
                ],
            }
            finish_reason = "tool_calls"
        else:
            delta = {"role": "assistant", "content": text or ""}
            finish_reason = "stop"
        chunks = [
            self._chunk(completion_id, created, delta),
            self._chunk(completion_id, created, {}, finish_reason),
        ]
        events = "".join(
            f"data: {json.dumps(chunk, separators=(',', ':'), ensure_ascii=False)}\n\n"
            for chunk in chunks
        )
        return (events + "data: [DONE]\n\n").encode("utf-8")

    def _json_body(
        self,
        completion_id: str,
        created: int,
        text: str | None,
        tool_calls: list[dict[str, object]],
    ) -> bytes:
        message: dict[str, object] = {"role": "assistant", "content": text}
        finish_reason = "stop"
        if tool_calls:
            message["tool_calls"] = tool_calls
            finish_reason = "tool_calls"
        response = {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": self.model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
        }
        return json.dumps(response, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
