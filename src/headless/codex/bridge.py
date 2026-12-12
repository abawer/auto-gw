from __future__ import annotations

import hashlib
import json
import queue
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.headless.codex.appserver import (
    TOOL_CALL_METHOD,
    TRANSPORT_CLOSED,
    AppServer,
    AppServerError,
)
from src.headless.runner import render_prompt_for_headless

DEFAULT_BRIDGE_CWD = "/tmp"
DEFAULT_TURN_TIMEOUT_SECONDS = 180.0
BATCH_WINDOW_SECONDS = 0.2
POLL_SECONDS = 0.5
PARKED_CALL_TTL_SECONDS = 600.0
IDLE_SESSION_TTL_SECONDS = 3600.0
MAX_SESSIONS = 32
PROMPT_ROLES = {"user", "system", "developer"}
# The thread's sandbox stays read-only on purpose: Codex's built-in tools run
# on the gateway host, not the client's machine. Without this instruction the
# model prefers its built-in apply_patch/shell tools, finds the client's
# files missing or the workspace read-only, and gives up instead of calling
# the client's dynamic tools (which the client executes locally).
CLIENT_TOOLS_INSTRUCTION = (
    "Use only the dynamic tools provided in this thread for file reads, "
    "edits, writes, and shell commands; the client executes them in its own "
    "workspace. Never use your built-in file or shell tools (including "
    "apply_patch): they run on the gateway host, not the client's "
    "workspace, and that workspace appears read-only to them."
)
# Enforcement backstop for the instruction above: the app-server protocol has
# no "disable built-in tools" switch, so the bridge polices completed turns.
# If client dynamic tools exist but the model used built-in tools or ended
# with a read-only refusal and no dynamic call, the bridge starts corrective
# turns naming the client tools instead of relaying the refusal. The number
# of corrective turns per decision is capped by max_corrective_retries
# (configurable via CODEX_BRIDGE_MAX_RETRIES) so a stubborn model cannot loop.
BUILTIN_TOOL_ITEM_TYPES = {"commandExecution", "fileChange"}
DEFAULT_MAX_CORRECTIVE_RETRIES = 3
REFUSAL_MARKERS = (
    "read-only",
    "can't save",
    "cannot save",
    "can't create",
    "cannot create",
    "can't write",
    "cannot write",
    "unable to save",
    "unable to create",
)


class BridgeError(RuntimeError):
    """Raised when a Codex bridge turn cannot be completed."""


@dataclass(frozen=True)
class Decision:
    """One completed bridge step: a tool-call batch or a final answer."""

    kind: str
    text: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    return "" if content is None else json.dumps(content, ensure_ascii=False)


def _instructions(messages: Sequence[Any]) -> str | None:
    parts = []
    for message in messages:
        if isinstance(message, dict) and message.get("role") in {"system", "developer"}:
            text = _content_text(message.get("content")).strip()
            if text:
                parts.append(text)
    return "\n\n".join(parts) if parts else None


def _dynamic_tools(tools: Any) -> list[dict[str, Any]]:
    specs = []
    for tool in tools if isinstance(tools, list) else []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        function = function if isinstance(function, dict) else {}
        name = function.get("name")
        if not isinstance(name, str) or not name:
            continue
        specs.append(
            {
                "type": "function",
                "name": name,
                "description": str(function.get("description") or ""),
                "inputSchema": function.get("parameters")
                or {"type": "object", "properties": {}},
            }
        )
    return specs


def _developer_instructions(
    instructions: str | None, dynamic_tools: Sequence[Any]
) -> str | None:
    parts = [instructions] if instructions else []
    if dynamic_tools:
        parts.append(CLIENT_TOOLS_INSTRUCTION)
    return "\n\n".join(parts) if parts else None


def _turn_items(event: Mapping[str, Any]) -> list[Any]:
    params = event.get("params")
    turn = params.get("turn") if isinstance(params, dict) else None
    items = turn.get("items") if isinstance(turn, dict) else None
    return items if isinstance(items, list) else []


def _used_builtin_tools(event: Mapping[str, Any]) -> bool:
    return any(
        isinstance(item, dict) and item.get("type") in BUILTIN_TOOL_ITEM_TYPES
        for item in _turn_items(event)
    )


def _is_tool_refusal(text: str) -> bool:
    normalized = text.lower().replace("’", "'")
    return any(marker in normalized for marker in REFUSAL_MARKERS)


def _corrective_text(tool_names: Sequence[str]) -> str:
    names = ", ".join(tool_names)
    return (
        "Your previous turn did not use the client tools. The files are on "
        "the client machine and are only reachable through the dynamic "
        "tools provided in this thread; your built-in file and shell tools "
        "run on the gateway host and cannot access them, which is why they "
        "appear read-only or missing. Do not use built-in tools (including "
        f"apply_patch). Retry the task now by calling the appropriate "
        f"dynamic tool(s): {names}."
    )


def _digest(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _request_key(messages: Any, tools: Any) -> str:
    return _digest({"messages": messages, "tools": tools})


def _prompt_messages(messages: Sequence[Any], consumed: int) -> list[Any]:
    return [
        message
        for message in messages[consumed:]
        if isinstance(message, dict) and message.get("role") in PROMPT_ROLES
    ]


def _tool_results(messages: Sequence[Any]) -> list[tuple[str, str]]:
    """Return tool results that answer the latest assistant tool-call message.

    Completed turns keep their old tool messages in the client history; those
    must not re-enter the bridge continuation path on a later user turn.
    """
    last_assistant = -1
    for index, message in enumerate(messages):
        if isinstance(message, dict) and message.get("role") == "assistant":
            last_assistant = index
    if last_assistant < 0:
        return []
    assistant = messages[last_assistant]
    if not isinstance(assistant, dict) or not assistant.get("tool_calls"):
        return []
    results = []
    for message in messages[last_assistant + 1 :]:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        call_id = message.get("tool_call_id")
        if isinstance(call_id, str) and call_id:
            results.append((call_id, _content_text(message.get("content"))))
    return results


def _error_text(event: Mapping[str, Any]) -> str:
    params = event.get("params")
    turn = params.get("turn") if isinstance(params, dict) else None
    error = turn.get("error") if isinstance(turn, dict) else None
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])
    if event.get("error"):
        return str(event["error"])
    return "codex turn failed"


def _final_text(items: Any) -> str:
    messages = [
        item
        for item in (items if isinstance(items, list) else [])
        if isinstance(item, dict)
        and item.get("type") == "agentMessage"
        and isinstance(item.get("text"), str)
    ]
    final = [item["text"] for item in messages if item.get("phase") == "final_answer"]
    if final:
        return "\n".join(final)
    return "\n".join(
        item["text"] for item in messages if item.get("phase") != "commentary"
    )


class CodexBridge:
    """Per-session Codex thread state machine.

    History ownership: once seeded, the Codex thread owns the conversation.
    The bridge keeps a digest of the client prefix it has consumed and resets
    the thread when the client rewinds or edits that prefix.
    """

    def __init__(
        self,
        app_server: AppServer,
        model: str = "",
        cwd: str = DEFAULT_BRIDGE_CWD,
        clock: Callable[[], float] = time.monotonic,
        max_corrective_retries: int = DEFAULT_MAX_CORRECTIVE_RETRIES,
    ) -> None:
        self.app = app_server
        self.model = model
        self.cwd = cwd
        self.clock = clock
        self.max_corrective_retries = max(0, int(max_corrective_retries))
        self.lock = threading.RLock()
        self.thread_id: str | None = None
        self.turn_id: str | None = None
        self.pending: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.deferred: list[dict[str, Any]] = []
        self.tools_signature: str | None = None
        self.dynamic_tool_names: list[str] = []
        self.consumed = 0
        self.consumed_digest = ""
        self.last_request_key: str | None = None
        self.last_decision: Decision | None = None
        self.last_used = clock()
        self.closed = False

    def set_model(self, model: str) -> None:
        with self.lock:
            if model != self.model:
                self.model = model
                self._reset_thread()

    def set_max_corrective_retries(self, value: int) -> None:
        with self.lock:
            self.max_corrective_retries = max(0, int(value))

    def start(
        self,
        messages: Sequence[Any],
        tools: Any,
        instructions: str | None = None,
        deadline: float | None = None,
    ) -> Decision:
        """Start (or continue) a turn from full client history."""
        deadline = deadline or self.clock() + DEFAULT_TURN_TIMEOUT_SECONDS
        with self.lock:
            key = _request_key(messages, tools)
            if key == self.last_request_key and self.last_decision is not None:
                return self.last_decision
            try:
                return self._run_start(messages, tools, instructions, deadline, key)
            except AppServerError as error:
                raise BridgeError(str(error)) from error

    def _run_start(
        self,
        messages: Sequence[Any],
        tools: Any,
        instructions: str | None,
        deadline: float,
        key: str,
    ) -> Decision:
        if self.pending:
            # New user message while calls are parked: never leave the
            # app-server requests unanswered.
            self._reset_thread()
        self._ensure_thread(tools, instructions, deadline)
        if self.consumed and _digest(messages[: self.consumed]) != (
            self.consumed_digest
        ):
            self._reset_thread()
            self._ensure_thread(tools, instructions, deadline)
        text = render_prompt_for_headless(
            {"messages": _prompt_messages(messages, self.consumed)}
        )
        if text:
            self._start_turn(text, deadline)
            self.consumed = len(messages)
            self.consumed_digest = _digest(messages)
        elif self.thread_id is None:
            raise BridgeError("no prompt messages to send to Codex")
        return self._remember(self._await_decision(deadline), key)

    def continue_with(
        self,
        messages: Sequence[Any],
        results: Sequence[tuple[str, str]],
        deadline: float | None = None,
    ) -> Decision:
        """Answer parked tool calls with client results and resume the turn."""
        deadline = deadline or self.clock() + DEFAULT_TURN_TIMEOUT_SECONDS
        with self.lock:
            key = _request_key(messages, None)
            if key == self.last_request_key and self.last_decision is not None:
                return self.last_decision
            try:
                return self._run_continue(messages, results, deadline, key)
            except AppServerError as error:
                raise BridgeError(str(error)) from error

    def _run_continue(
        self,
        messages: Sequence[Any],
        results: Sequence[tuple[str, str]],
        deadline: float,
        key: str,
    ) -> Decision:
        if not self.pending:
            raise BridgeError("no parked Codex tool calls to answer")
        for call_id, text in results:
            parked = self.pending.pop(call_id, None)
            if parked is not None:
                self._answer(parked["request_id"], text)
        self.consumed = max(self.consumed, len(messages))
        self.consumed_digest = _digest(messages)
        if self.pending:
            self._reset_thread()
            raise BridgeError("missing results for parked Codex tool calls")
        return self._remember(self._await_decision(deadline), key)

    def steer(self, text: str, deadline: float | None = None) -> Decision:
        """Send a new instruction, abandoning any parked calls."""
        deadline = deadline or self.clock() + DEFAULT_TURN_TIMEOUT_SECONDS
        with self.lock:
            try:
                if self.pending:
                    self._reset_thread()
                self._ensure_thread([], None, deadline)
                self._start_turn(text, deadline)
                self.consumed = 0
                self.consumed_digest = ""
                return self._remember(self._await_decision(deadline), None)
            except AppServerError as error:
                raise BridgeError(str(error)) from error

    def interrupt(self) -> None:
        with self.lock:
            self._interrupt_turn()

    def close(self) -> None:
        with self.lock:
            self._reset_thread()
            self.closed = True

    def reap(self, now: float | None = None) -> bool:
        """Expire parked calls and idle sessions; True means drop the session."""
        now = self.clock() if now is None else now
        with self.lock:
            if self.pending:
                oldest = min(item["created"] for item in self.pending.values())
                if now - oldest > PARKED_CALL_TTL_SECONDS:
                    print(
                        "[fallback] codex bridge parked call expired; resetting thread",
                        flush=True,
                    )
                    self._reset_thread()
            if not self.pending and now - self.last_used > IDLE_SESSION_TTL_SECONDS:
                self.close()
                return True
            return False

    def _remember(self, decision: Decision, key: str | None) -> Decision:
        self.last_used = self.clock()
        if key is not None:
            self.last_request_key = key
            self.last_decision = decision
        return decision

    def _ensure_thread(
        self,
        tools: Any,
        instructions: str | None,
        deadline: float,
    ) -> None:
        specs = _dynamic_tools(tools)
        signature = _digest(specs)
        if self.thread_id is not None:
            if signature == self.tools_signature:
                return
            self._reset_thread()
        result = self.app.request(
            "thread/start",
            self._thread_params(tools, instructions),
            timeout=self._timeout(deadline),
        )
        self.thread_id = result["thread"]["id"]
        self.tools_signature = signature
        self.dynamic_tool_names = [spec["name"] for spec in specs]

    def _thread_params(self, tools: Any, instructions: str | None) -> dict[str, Any]:
        dynamic_tools = _dynamic_tools(tools)
        params: dict[str, Any] = {
            "cwd": self.cwd,
            "sandbox": "read-only",
            "approvalPolicy": "never",
            "dynamicTools": dynamic_tools,
        }
        if self.model:
            params["model"] = self.model
        developer_instructions = _developer_instructions(instructions, dynamic_tools)
        if developer_instructions:
            params["developerInstructions"] = developer_instructions
        return params

    def _start_turn(self, text: str, deadline: float) -> None:
        self.deferred.clear()
        result = self.app.request(
            "turn/start",
            {
                "threadId": self.thread_id,
                "input": [{"type": "text", "text": text}],
            },
            timeout=self._timeout(deadline),
        )
        turn = result.get("turn") if isinstance(result, dict) else None
        self.turn_id = turn.get("id") if isinstance(turn, dict) else None

    def _await_decision(self, deadline: float) -> Decision:
        event_queue = self.app.events(self.thread_id or "")
        retries = 0
        while True:
            remaining = deadline - self.clock()
            if remaining <= 0:
                self._interrupt_turn()
                raise BridgeError("codex bridge turn timed out")
            event = self._next_event(event_queue, min(remaining, POLL_SECONDS))
            if event is None:
                continue
            method = event.get("method")
            if method == TOOL_CALL_METHOD:
                return self._park_calls(event, event_queue, deadline)
            if method == TRANSPORT_CLOSED:
                raise BridgeError(event.get("error") or "codex app-server stopped")
            if method in {"turn/failed", "error"}:
                raise BridgeError(_error_text(event))
            if method == "turn/completed":
                decision = self._completed(event)
                if retries < self.max_corrective_retries and self._needs_correction(
                    event, decision
                ):
                    retries += 1
                    print(
                        "[fallback] codex bridge corrective retry: model did "
                        "not use the client tools",
                        flush=True,
                    )
                    self._start_turn(
                        _corrective_text(self.dynamic_tool_names), deadline
                    )
                    continue
                return decision

    def _needs_correction(self, event: Mapping[str, Any], decision: Decision) -> bool:
        if decision.kind != "final" or not self.dynamic_tool_names:
            return False
        if _used_builtin_tools(event):
            return True
        return _is_tool_refusal(decision.text or "")

    def _next_event(
        self, event_queue: queue.Queue[dict[str, Any]], timeout: float
    ) -> dict[str, Any] | None:
        if self.deferred:
            return self.deferred.pop(0)
        try:
            return event_queue.get(timeout=max(0.0, timeout))
        except queue.Empty:
            return None

    def _park_calls(
        self,
        first_event: dict[str, Any],
        event_queue: queue.Queue[dict[str, Any]],
        deadline: float,
    ) -> Decision:
        # Parallel calls arrive together; wait a short window so one
        # assistant response carries the whole batch.
        events = [first_event]
        end = self.clock() + BATCH_WINDOW_SECONDS
        while self.clock() < end:
            try:
                event = event_queue.get(timeout=max(0.0, end - self.clock()))
            except queue.Empty:
                break
            if event.get("method") == TOOL_CALL_METHOD:
                events.append(event)
            else:
                self.deferred.append(event)
        if self.clock() >= deadline:
            self._interrupt_turn()
            raise BridgeError("codex bridge turn timed out")
        tool_calls = []
        for event in events:
            tool_call = self._park_call(event)
            if tool_call is not None:
                tool_calls.append(tool_call)
        if not tool_calls:
            raise BridgeError("codex bridge received an invalid tool call")
        return Decision(kind="tool_calls", tool_calls=tuple(tool_calls))

    def _park_call(self, event: Mapping[str, Any]) -> dict[str, Any] | None:
        params = event.get("params")
        if not isinstance(params, dict):
            return None
        codex_call_id = params.get("callId") or event.get("id")
        tool_name = params.get("tool")
        if not isinstance(codex_call_id, str) or not isinstance(tool_name, str):
            return None
        call_id = f"call_{uuid.uuid4().hex[:24]}"
        self.pending[call_id] = {
            "request_id": event.get("id"),
            "codex_call_id": codex_call_id,
            "tool": tool_name,
            "created": self.clock(),
        }
        arguments = params.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(
                arguments if arguments is not None else {},
                separators=(",", ":"),
                ensure_ascii=False,
            )
        return {
            "id": call_id,
            "type": "function",
            "function": {"name": tool_name, "arguments": arguments},
        }

    def _completed(self, event: Mapping[str, Any]) -> Decision:
        params = event.get("params")
        turn = params.get("turn") if isinstance(params, dict) else None
        turn = turn if isinstance(turn, dict) else {}
        if turn.get("status") in {"failed", "interrupted"}:
            raise BridgeError(_error_text(event))
        self.turn_id = None
        return Decision(kind="final", text=_final_text(turn.get("items")))

    def _answer(self, request_id: Any, text: str) -> None:
        self.app.respond(
            request_id,
            {"contentItems": [{"type": "inputText", "text": text}], "success": True},
        )

    def _interrupt_turn(self) -> None:
        if self.thread_id is None or self.turn_id is None:
            self.turn_id = None
            return
        try:
            self.app.request(
                "turn/interrupt",
                {"threadId": self.thread_id, "turnId": self.turn_id},
                timeout=5.0,
            )
        except AppServerError:
            pass
        self.turn_id = None

    def _reset_thread(self) -> None:
        for parked in self.pending.values():
            try:
                self.app.respond_error(
                    parked["request_id"], -32000, "codex bridge session reset"
                )
            except AppServerError:
                pass
        self.pending.clear()
        self.deferred.clear()
        self._interrupt_turn()
        self.thread_id = None
        self.turn_id = None
        self.tools_signature = None
        self.dynamic_tool_names = []
        self.consumed = 0
        self.consumed_digest = ""
        self.last_request_key = None
        self.last_decision = None

    def _timeout(self, deadline: float) -> float:
        return max(0.5, deadline - self.clock())


class BridgeRegistry:
    """Owns app-server children and per-session bridges for one gateway."""

    def __init__(self, max_sessions: int = MAX_SESSIONS) -> None:
        self.max_sessions = max_sessions
        self._lock = threading.Lock()
        self._servers: dict[str, AppServer] = {}
        self._sessions: OrderedDict[tuple[str, str], CodexBridge] = OrderedDict()

    def turn(
        self,
        command: str,
        model: str,
        session_key: str,
        payload: Mapping[str, Any],
        deadline: float,
        max_corrective_retries: int = DEFAULT_MAX_CORRECTIVE_RETRIES,
    ) -> Decision:
        with self._lock:
            self._reap_locked()
            app = self._server_locked(command)
            bridge = self._session_locked(
                command, session_key, model, app, max_corrective_retries
            )
        try:
            return self._run_turn(bridge, payload, deadline)
        except (AppServerError, OSError) as error:
            self.discard(command, session_key)
            raise BridgeError(str(error)) from error
        except BridgeError:
            if not app.alive:
                self.discard(command, session_key)
            raise

    def _run_turn(
        self,
        bridge: CodexBridge,
        payload: Mapping[str, Any],
        deadline: float,
    ) -> Decision:
        messages = payload.get("messages")
        messages = messages if isinstance(messages, list) else []
        results = _tool_results(messages)
        if results:
            # Tool results must pair with parked calls; a mid-loop failover
            # that lost the pairing fails closed instead of fabricating it.
            return bridge.continue_with(messages, results, deadline)
        return bridge.start(
            messages,
            payload.get("tools") or [],
            _instructions(messages),
            deadline,
        )

    def _server_locked(self, command: str) -> AppServer:
        app = self._servers.get(command)
        if app is not None and app.alive:
            return app
        if app is not None:
            app.close()
            self._drop_sessions_locked(command)
        app = AppServer(command)
        app.start()
        self._servers[command] = app
        return app

    def _session_locked(
        self,
        command: str,
        session_key: str,
        model: str,
        app: AppServer,
        max_corrective_retries: int = DEFAULT_MAX_CORRECTIVE_RETRIES,
    ) -> CodexBridge:
        key = (command, session_key)
        bridge = self._sessions.get(key)
        if bridge is not None and (bridge.app is not app or bridge.closed):
            bridge.close()
            bridge = None
        if bridge is None:
            bridge = CodexBridge(
                app, model=model, max_corrective_retries=max_corrective_retries
            )
            self._sessions[key] = bridge
        bridge.set_model(model)
        bridge.set_max_corrective_retries(max_corrective_retries)
        self._sessions.move_to_end(key)
        while len(self._sessions) > self.max_sessions:
            _, stale = self._sessions.popitem(last=False)
            stale.close()
        return bridge

    def _reap_locked(self) -> None:
        now = time.monotonic()
        for key, bridge in list(self._sessions.items()):
            if bridge.reap(now):
                print(
                    f"[fallback] codex bridge reaped idle session {key[1]}",
                    flush=True,
                )
                del self._sessions[key]

    def _drop_sessions_locked(self, command: str) -> None:
        for key in [key for key in self._sessions if key[0] == command]:
            del self._sessions[key]

    def discard(self, command: str, session_key: str) -> None:
        with self._lock:
            bridge = self._sessions.pop((command, session_key), None)
            if bridge is not None:
                bridge.close()
            app = self._servers.get(command)
            if app is not None and not app.alive:
                self._servers.pop(command, None)
                self._drop_sessions_locked(command)

    def close(self) -> None:
        with self._lock:
            for bridge in self._sessions.values():
                bridge.close()
            self._sessions.clear()
            for app in self._servers.values():
                app.close()
            self._servers.clear()


_REGISTRY = BridgeRegistry()


def run_bridge_turn(
    command: str,
    model: str,
    session_key: str,
    payload: Mapping[str, Any],
    deadline: float,
    max_corrective_retries: int = DEFAULT_MAX_CORRECTIVE_RETRIES,
) -> Decision:
    """Run one gateway request through the shared Codex bridge."""
    return _REGISTRY.turn(
        command, model, session_key, payload, deadline, max_corrective_retries
    )


def close_bridge() -> None:
    _REGISTRY.close()
