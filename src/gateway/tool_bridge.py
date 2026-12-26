from __future__ import annotations

import contextlib
import hmac
import json
import os
import secrets
import signal
import subprocess
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field

from src.gateway.tool_arguments import repair_arguments, tool_argument_schemas
from src.headless.codex.runner import parse_json_output as codex_parse_json_output
from src.headless.freepi.runner import DEFAULT_EXTENSION
from src.headless.freepi.runner import build_command as freepi_build_command
from src.headless.freepi.runner import parse_json_output as freepi_parse_json_output
from src.headless.freepi.runner import reset_freepi_sessions
from src.headless.mcp_bridge.config import (
    BRIDGE_INSTRUCTIONS,
    BridgeRun,
    cleanup_run,
    codex_argv,
    codex_overrides,
    prepare_freepi_run,
    prepare_run,
    write_opencode_config,
    write_pi_mcp_config,
)
from src.headless.messages import digest, request_key, tool_results
from src.headless.opencode.runner import build_command as opencode_build_command
from src.headless.opencode.runner import extract_fatal_stderr_error
from src.headless.opencode.runner import parse_json_output as opencode_parse_json_output
from src.headless.prompt import prompt_stdin
from src.headless.runner import render_prompt_for_headless

DEFAULT_ENDPOINT = "http://127.0.0.1:8790"
DEFAULT_CALL_TTL_SECONDS = 600.0
DEFAULT_MAX_CORRECTIVE_RETRIES = 3
DEFAULT_IDLE_TTL_SECONDS = 3600.0
DEFAULT_MAX_SESSIONS = 32
PARK_SETTLE_SECONDS = 0.2
POLL_SECONDS = 0.1
BUILTIN_ITEM_TYPES = {
    "command_execution",
    "commandExecution",
    "file_change",
    "fileChange",
}
CORRECTIVE_INSTRUCTIONS = (
    "Your previous turn used built-in tools instead of the client tools. The "
    "files and shell live on the client machine and are only reachable through "
    "the MCP server 'gwbridge'. Use only those gwbridge tools for file and "
    "shell work, then answer."
)


class ToolBridgeError(Exception):
    """A bridge turn failed; callers turn this into a retryable result."""


@dataclass
class BridgeDecision:
    """Outcome of one bridged turn: final text or parked client tool calls."""

    text: str | None
    tool_calls: tuple[dict[str, object], ...] = ()


@dataclass
class ParkedCall:
    """One MCP tools/call waiting for the client's tool result."""

    call_id: str
    name: str
    arguments: dict[str, object]
    event: threading.Event = field(default_factory=threading.Event)
    result: str | None = None
    is_error: bool = False
    handed_off: bool = False
    created_at: float = field(default_factory=time.monotonic)


class _Session:
    """State for one client conversation driving a long-lived CLI process."""

    def __init__(self, key: str, run: BridgeRun, tools_digest: str, cli: str) -> None:
        self.key = key
        self.run = run
        self.tools_digest = tools_digest
        self.cli = cli
        self.command = ""
        self.model = ""
        self.provider: str | None = None
        self.agent_dir: str | None = None
        self.base_messages: list[object] = []
        self.process: subprocess.Popen[str] | None = None
        self.stdout_lines: list[str] = []
        self.stderr_lines: list[str] = []
        self.fatal_error: str | None = None
        self.fatal_lock = threading.Lock()
        self.readers: list[threading.Thread] = []
        self.lock = threading.Lock()
        self.parked: OrderedDict[str, ParkedCall] = OrderedDict()
        self.park_event = threading.Event()
        self.state = "idle"
        self.replay: dict[str, BridgeDecision] = {}
        self.last_used = time.monotonic()
        self.corrective_used = 0
        self.builtin_used = False
        self.closed = False
        self.tool_schemas: dict[str, dict[str, object]] = {}

    def touch(self) -> None:
        self.last_used = time.monotonic()


_SCALAR_CHECKS: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
}
_EMPTY_TYPES = frozenset({"string", "array"})


def _is_empty(value: object) -> bool:
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, list):
        return not value
    return False


def _value_error(
    key: object, value: object, prop: Mapping[str, object], prefix: str
) -> str:
    """Why ``value`` does not fit the declared property, or an empty string."""
    expected = prop.get("type")
    if not isinstance(expected, str):
        return ""
    allowed = _SCALAR_CHECKS.get(expected)
    if allowed is None:
        return ""
    if expected in {"integer", "number"} and isinstance(value, bool):
        return f"{prefix}{key!r} must be a {expected} (got boolean)"
    if not isinstance(value, allowed):
        return f"{prefix}{key!r} must be a {expected} (got {type(value).__name__})"
    if expected in _EMPTY_TYPES and _is_empty(value):
        return f"{prefix}{key!r} must not be empty"
    return ""


def _nested_error(
    key: str, value: object, prop: Mapping[str, object], prefix: str
) -> str:
    kind = prop.get("type")
    if kind == "object" and isinstance(value, dict):
        return _check_argument_types(value, prop, f"{prefix}{key}.")[1]
    items = prop.get("items")
    if kind != "array" or not isinstance(value, list) or not isinstance(items, dict):
        return ""
    for index, item in enumerate(value):
        _, error = _check_argument_types(item, items, f"{prefix}{key}[{index}].")
        if error:
            return error
    return ""


def _missing_error(
    arguments: Mapping[str, object], schema: Mapping[str, object], prefix: str
) -> str:
    required = schema.get("required")
    if not isinstance(required, list):
        return ""
    for key in required:
        if isinstance(key, str) and key not in arguments:
            return f"{prefix}missing required argument {key!r}"
    return ""


def _check_argument_types(
    arguments: object, schema: object, prefix: str = ""
) -> tuple[bool, str]:
    """Check required keys and declared types against a tool input schema.

    Deliberately structural only (no JSON-Schema engine): the bridge rejects a
    call the client would refuse anyway, e.g. a non-boolean flag or a missing
    required key. Dialect spelling is handled by ``repair_arguments`` first, so
    ``oldText``/``oldString`` and ``path``/``file_path`` both pass when the
    schema declares either spelling.
    """
    if not isinstance(arguments, dict):
        return False, f"{prefix}arguments must be an object"
    if not isinstance(schema, dict):
        return True, ""
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return True, ""
    error = _missing_error(arguments, schema, prefix)
    if error:
        return False, error
    for key, value in arguments.items():
        prop = properties.get(key)
        if not isinstance(prop, dict):
            continue
        error = _value_error(key, value, prop, prefix) or _nested_error(
            str(key), value, prop, prefix
        )
        if error:
            return False, error
    return True, ""


class ToolBridgeRegistry:
    """Owns bridged CLI sessions: spawn, park, continue, replay, reap."""

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        call_ttl: float = DEFAULT_CALL_TTL_SECONDS,
        idle_ttl: float = DEFAULT_IDLE_TTL_SECONDS,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.call_ttl = float(call_ttl)
        self.idle_ttl = float(idle_ttl)
        self.max_sessions = max_sessions
        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self._by_run: dict[str, _Session] = {}
        self._closed = False
        self._reaper = threading.Thread(target=self._reap_forever, daemon=True)
        self._reaper.start()

    # -- public API ---------------------------------------------------------

    def turn(
        self,
        cli: str,
        command: str,
        model: str,
        body: Mapping[str, object],
        session_key: str,
        deadline: float,
        max_corrective_retries: int = DEFAULT_MAX_CORRECTIVE_RETRIES,
        agent_dir: str | None = None,
        provider: str | None = None,
    ) -> BridgeDecision:
        """Run or continue one bridged turn; returns text or parked tool calls."""
        if self._closed:
            raise ToolBridgeError("tool bridge is closed")
        messages = body.get("messages")
        tools = body.get("tools")
        turn_digest = request_key(messages, tools)
        with self._lock:
            session = self._sessions.get(session_key)
            if session is not None:
                session.touch()
                replayed = session.replay.get(turn_digest)
                if replayed is not None:
                    return replayed
        decision = self._continue_existing(session, body, deadline)
        if decision is not None:
            self._remember(session, turn_digest, decision)
            return decision
        session = self._new_session(
            session_key,
            body,
            cli,
            command,
            model,
            max_corrective_retries,
            agent_dir=agent_dir,
            provider=provider,
        )
        decision = self._await_decision(session, body, deadline)
        self._remember(session, turn_digest, decision)
        return decision

    def answer(
        self,
        session_id: object,
        token: object,
        name: object,
        arguments: object,
        peer: str = "",
    ) -> dict[str, object]:
        """Block an MCP tools/call until the client's tool result arrives."""
        if not peer.startswith(("127.", "::1")):
            return _error_content("bridge calls are loopback-only")
        if not isinstance(session_id, str) or not isinstance(token, str):
            return _error_content("invalid bridge request")
        with self._lock:
            session = self._by_run.get(session_id)
        if session is None or not hmac.compare_digest(token, session.run.token):
            return _error_content("unknown or expired bridge session")
        original = session.run.tool_names.get(str(name), str(name))
        schema = session.tool_schemas.get(original)
        arguments = arguments if isinstance(arguments, dict) else {}
        if schema is not None:
            # Repair the model's dialect against the client's own schema
            # (oldString vs oldText, file_path vs path, flat edit fields)
            # before checking it, so valid calls are not rejected.
            arguments, _changed = repair_arguments(arguments, schema)
        valid, error = _check_argument_types(arguments, schema)
        if not valid:
            return _error_content(f"invalid tool arguments: {error}")
        call = ParkedCall(
            call_id="call_" + secrets.token_hex(8),
            name=original,
            arguments=arguments,
        )
        if not self._park(session, call):
            return _error_content("bridge session is not active")
        return self._await_answer(session, call)

    def close(self) -> None:
        self._closed = True
        with self._lock:
            sessions = list(self._sessions.values())
        for session in sessions:
            self._kill(session)
        with self._lock:
            self._sessions.clear()
            self._by_run.clear()

    # -- session lifecycle --------------------------------------------------

    def _continue_existing(
        self,
        session: _Session | None,
        body: Mapping[str, object],
        deadline: float,
    ) -> BridgeDecision | None:
        if session is None:
            return None
        if session.closed or session.state in {"dead", "done"}:
            self._drop(session)
            return None
        tools_digest = digest(body.get("tools"))
        if tools_digest != session.tools_digest:
            self._drop(session)
            return None
        messages = body.get("messages")
        message_list = messages if isinstance(messages, list) else []
        if len(message_list) < len(session.base_messages) or (
            message_list[: len(session.base_messages)] != session.base_messages
        ):
            # The client replaced the conversation (or replayed an older
            # prefix): the CLI's own history no longer applies.
            self._drop(session)
            return None
        results = tool_results(message_list)
        if not results:
            # A new user turn: the CLI already ended its previous turn.
            self._drop(session)
            return None
        if not self._deliver(session, results):
            self._drop(session)
            return None
        if session.process is not None and session.process.poll() is not None:
            self._drop(session)
            return None
        session.state = "running"
        return self._await_decision(session, body, deadline)

    def _new_session(
        self,
        session_key: str,
        body: Mapping[str, object],
        cli: str,
        command: str,
        model: str,
        max_corrective_retries: int,
        agent_dir: str | None = None,
        provider: str | None = None,
    ) -> _Session:
        self._evict_for_capacity()
        if cli == "pi":
            run = prepare_freepi_run(body.get("tools"), agent_dir)
            reset_freepi_sessions(agent_dir)
        else:
            run = prepare_run(body.get("tools"))
        session = _Session(session_key, run, digest(body.get("tools")), cli)
        session.tool_schemas = tool_argument_schemas(body.get("tools"))
        messages = body.get("messages")
        session.base_messages = list(messages) if isinstance(messages, list) else []
        session.corrective_used = max(0, max_corrective_retries)
        session.provider = provider
        session.agent_dir = agent_dir
        if cli == "pi":
            write_pi_mcp_config(run, self.endpoint, self.call_ttl)
        elif cli == "opencode":
            write_opencode_config(run, self.endpoint, self.call_ttl)
        with self._lock:
            self._sessions[session_key] = session
            self._by_run[run.session_id] = session
        self._spawn(session, body, cli, command, model)
        return session

    def _spawn(
        self,
        session: _Session,
        body: Mapping[str, object],
        cli: str,
        command: str,
        model: str,
        corrective: bool = False,
    ) -> None:
        prompt = self._prompt(body, cli, session, corrective)
        argv = self._argv(session, cli, command, model)
        env = (
            {**os.environ, "PI_CODING_AGENT_DIR": session.run.directory}
            if cli == "pi"
            else None
        )
        stdin = prompt_stdin(prompt)
        try:
            process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                argv,
                cwd=session.run.directory,
                env=env,
                stdin=stdin,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
        except OSError as error:
            self._drop(session)
            raise ToolBridgeError(f"cannot start {cli} CLI: {error}") from error
        finally:
            stdin.close()
        session.process = process
        session.command = command
        session.model = model
        session.state = "running"
        session.stdout_lines = []
        session.stderr_lines = []
        session.fatal_error = None
        session.park_event.clear()
        session.readers = self._start_readers(session, process)

    def _prompt(
        self,
        body: Mapping[str, object],
        cli: str,
        session: _Session,
        corrective: bool,
    ) -> str:
        prompt = render_prompt_for_headless(body)
        names = ", ".join(dict.fromkeys(session.run.tool_names.values()))
        if cli == "codex" and corrective:
            extra = CORRECTIVE_INSTRUCTIONS
        else:
            extra = BRIDGE_INSTRUCTIONS
        return f"{extra}\n\n{prompt}\n\nClient tools: {names}."

    def _argv(
        self,
        session: _Session,
        cli: str,
        command: str,
        model: str,
    ) -> list[str]:
        if cli == "codex":
            overrides = codex_overrides(session.run, self.endpoint, self.call_ttl)
            return codex_argv(command, model, overrides)
        if cli == "pi":
            return freepi_build_command(
                command,
                model,
                agent_dir=session.run.directory,
                provider=session.provider,
                no_builtin_tools=True,
                extension=DEFAULT_EXTENSION,
            )
        return opencode_build_command(command, model)

    # -- waiting and decisions ---------------------------------------------

    def _await_decision(
        self, session: _Session, body: Mapping[str, object], deadline: float
    ) -> BridgeDecision:
        while True:
            process = session.process
            if process is not None and process.poll() is not None:
                return self._finalize(session, body, deadline)
            fatal = self._fatal_error(session)
            if fatal:
                self._drop(session)
                raise ToolBridgeError(fatal)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._drop(session)
                raise ToolBridgeError("bridged CLI turn timed out")
            if session.park_event.wait(min(remaining, POLL_SECONDS)):
                # Parallel MCP calls arrive one by one; let the burst settle
                # so they are handed to the client as one tool_calls batch.
                time.sleep(min(PARK_SETTLE_SECONDS, max(0.0, remaining)))
            calls = self._take_pending(session)
            if calls:
                session.state = "parked"
                return BridgeDecision(None, tuple(calls))

    def _fatal_error(self, session: _Session) -> str | None:
        if session.cli != "opencode":
            return None
        with session.fatal_lock:
            if session.fatal_error is not None:
                return session.fatal_error
        for line in session.stderr_lines:
            error = extract_fatal_stderr_error(line)
            if error:
                with session.fatal_lock:
                    if session.fatal_error is None:
                        session.fatal_error = error
                return error
        return None

    def _take_pending(self, session: _Session) -> list[dict[str, object]]:
        calls = []
        with session.lock:
            for call in session.parked.values():
                if call.handed_off:
                    continue
                call.handed_off = True
                calls.append(
                    {
                        "id": call.call_id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        },
                    }
                )
        return calls

    def _finalize(
        self, session: _Session, body: Mapping[str, object], deadline: float
    ) -> BridgeDecision:
        self._join_readers(session)
        stdout = "".join(session.stdout_lines)
        stderr = "".join(session.stderr_lines)
        fatal = self._fatal_error(session)
        if fatal:
            self._drop(session)
            raise ToolBridgeError(fatal)
        text, error = self._parse(session, stdout)
        if text is None:
            message = error or stderr.strip() or "bridged CLI exited without text"
            self._drop(session)
            raise ToolBridgeError(message[:500])
        if self._needs_correction(session, stdout):
            return self._corrective_retry(session, body, deadline)
        session.state = "done"
        return BridgeDecision(text, ())

    def _parse(self, session: _Session, stdout: str) -> tuple[str | None, str | None]:
        if session.cli == "codex":
            return codex_parse_json_output(stdout)
        if session.cli == "pi":
            return freepi_parse_json_output(stdout)
        return opencode_parse_json_output(stdout)

    def _needs_correction(self, session: _Session, stdout: str) -> bool:
        if (
            session.cli != "codex"
            or not session.run.tool_names
            or session.corrective_used <= 0
        ):
            return False
        builtin = _builtin_tool_used(stdout)
        session.builtin_used = builtin
        return builtin

    def _corrective_retry(
        self, session: _Session, body: Mapping[str, object], deadline: float
    ) -> BridgeDecision:
        session.corrective_used = max(0, session.corrective_used - 1)
        self._spawn(
            session, body, session.cli, session.command, session.model, corrective=True
        )
        return self._await_decision(session, body, deadline)

    # -- parked calls -------------------------------------------------------

    def _park(self, session: _Session, call: ParkedCall) -> bool:
        with session.lock:
            if session.closed or session.state == "idle":
                return False
            if session.process is None or session.process.poll() is not None:
                return False
            session.parked[call.call_id] = call
        session.park_event.set()
        return True

    def _await_answer(self, _session: _Session, call: ParkedCall) -> dict[str, object]:
        wait = max(0.0, self.call_ttl - (time.monotonic() - call.created_at))
        if not call.event.wait(timeout=wait):
            call.is_error = True
            call.result = "tool call expired before the client answered"
        return {
            "content": [{"type": "text", "text": call.result or ""}],
            "isError": call.is_error,
        }

    def _deliver(self, session: _Session, results: list[tuple[str, str]]) -> bool:
        with session.lock:
            if not session.parked:
                return False
            pending = dict(session.parked.items())
        answered: dict[str, str] = {}
        for call_id, text in results:
            call = pending.get(call_id)
            if call is None or call_id in answered:
                return False
            answered[call_id] = text
        if set(pending) - set(answered):
            # Every parked call must be answered, or the CLI would hang.
            return False
        session.park_event.clear()
        with session.lock:
            for call_id, text in answered.items():
                call = pending[call_id]
                # Each parallel call gets its own result. Sharing one string
                # handed every tool its sibling's output (two parallel reads
                # returned the second file twice).
                call.result = text
                session.parked.pop(call_id, None)
                call.event.set()
        return True

    # -- process helpers ----------------------------------------------------

    def _start_readers(
        self, session: _Session, process: subprocess.Popen[str]
    ) -> list[threading.Thread]:
        readers = [
            threading.Thread(
                target=_pump, args=(process.stdout, session.stdout_lines), daemon=True
            ),
            threading.Thread(
                target=_pump, args=(process.stderr, session.stderr_lines), daemon=True
            ),
        ]
        for reader in readers:
            reader.start()
        return readers

    def _join_readers(self, session: _Session) -> None:
        for reader in session.readers:
            reader.join(timeout=1)

    def _kill(self, session: _Session) -> None:
        process = session.process
        if process is not None and process.poll() is None:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except (OSError, ProcessLookupError):
                with contextlib.suppress(OSError):
                    process.kill()
        session.closed = True
        with session.lock:
            for call in session.parked.values():
                call.is_error = True
                call.result = "bridge session closed before the client answered"
                call.event.set()
            session.parked.clear()

    def _drop(self, session: _Session) -> None:
        self._kill(session)
        with self._lock:
            if self._sessions.get(session.key) is session:
                self._sessions.pop(session.key, None)
            self._by_run.pop(session.run.session_id, None)
        cleanup_run(session.run)

    def _remember(
        self, session: _Session | None, turn_digest: str, decision: BridgeDecision
    ) -> None:
        if session is None:
            return
        with self._lock:
            session.replay[turn_digest] = decision
            while len(session.replay) > 16:
                session.replay.pop(next(iter(session.replay)))

    def _evict_for_capacity(self) -> None:
        victims: list[_Session] = []
        with self._lock:
            while len(self._sessions) >= self.max_sessions:
                idle = [
                    s for s in self._sessions.values() if s.state != "parked"
                ] or list(self._sessions.values())
                victim = idle[0]
                self._sessions.pop(victim.key, None)
                self._by_run.pop(victim.run.session_id, None)
                victims.append(victim)
        for victim in victims:
            self._kill(victim)
            cleanup_run(victim.run)

    def _reap_forever(self) -> None:
        while not self._closed:
            time.sleep(30)
            self._reap()

    def _reap(self) -> None:
        now = time.monotonic()
        with self._lock:
            sessions = list(self._sessions.values())
        for session in sessions:
            self._expire_parked(session, now)
            if now - session.last_used > self.idle_ttl:
                self._drop(session)

    def _expire_parked(self, session: _Session, now: float) -> None:
        with session.lock:
            expired = [
                call
                for call in session.parked.values()
                if now - call.created_at > self.call_ttl
            ]
        for call in expired:
            call.is_error = True
            call.result = "tool call expired"
            call.event.set()


def _pump(pipe: object, lines: list[str]) -> None:
    if pipe is None:
        return
    try:
        for line in pipe:
            lines.append(line)
    except (OSError, ValueError):
        pass


def _error_content(text: str) -> dict[str, object]:
    return {"content": [{"type": "text", "text": text}], "isError": True}


def _builtin_tool_used(stdout: str) -> bool:
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("type") != "item.completed":
            continue
        item = event.get("item")
        if isinstance(item, dict) and item.get("type") in BUILTIN_ITEM_TYPES:
            return True
    return False
