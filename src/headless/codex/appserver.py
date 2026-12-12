from __future__ import annotations

import json
import queue
import subprocess
import threading
from collections.abc import Mapping
from typing import Any

DEFAULT_APP_SERVER_ARGS = ("app-server", "--listen", "stdio://")
INITIALIZE_TIMEOUT_SECONDS = 30.0
UNSUPPORTED_REQUEST_CODE = -32601
TRANSPORT_CLOSED = "transport/closed"
TOOL_CALL_METHOD = "item/tool/call"
CLIENT_INFO = {
    "name": "model-fallback-gateway",
    "title": "Model Fallback Gateway",
    "version": "1.0",
}


class AppServerError(RuntimeError):
    """Raised when the app-server transport fails or times out."""


class AppServerClosed(AppServerError):
    """Raised when the app-server process exits or closes stdout."""


def app_server_command(command: str) -> list[str]:
    """Return the argv for one stdio app-server child process."""
    return [command, *DEFAULT_APP_SERVER_ARGS]


class AppServer:
    """Own one `codex app-server --listen stdio://` child and its JSON-RPC.

    The reader thread dispatches responses by id, notifications into
    per-thread queues, and `item/tool/call` requests into the owning thread's
    queue so the bridge can park them without blocking the reader. Unknown
    server-to-client requests get an explicit JSON-RPC error response.
    """

    def __init__(
        self,
        command: str,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.command = app_server_command(command)
        self.environ = dict(environ) if environ is not None else None
        self.process: subprocess.Popen[str] | None = None
        self._send_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._pending: dict[int, queue.Queue[Any]] = {}
        self._queues: dict[str, queue.Queue[dict[str, Any]]] = {}
        self._next_id = 0
        self._closed = True
        self._reader: threading.Thread | None = None
        self._stderr_reader: threading.Thread | None = None

    @property
    def alive(self) -> bool:
        with self._state_lock:
            return not self._closed and self.process is not None

    def start(self) -> None:
        """Spawn the child (if needed) and perform the initialize handshake."""
        if self.alive:
            return
        try:
            process = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=self.environ,
            )
        except OSError as error:
            raise AppServerError(
                f"unable to start codex app-server: {error}"
            ) from error
        with self._state_lock:
            self.process = process
            self._closed = False
            self._next_id = 0
            self._pending = {}
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._reader.start()
        self._stderr_reader.start()
        try:
            self._initialize()
        except AppServerError:
            self.close()
            raise

    def _initialize(self) -> None:
        self.request(
            "initialize",
            {
                "clientInfo": CLIENT_INFO,
                "capabilities": {"experimentalApi": True},
            },
            timeout=INITIALIZE_TIMEOUT_SECONDS,
        )
        self.notify("initialized")

    def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        """Send a client request and wait for its response."""
        reply: queue.Queue[Any] = queue.Queue(maxsize=1)
        with self._send_lock:
            request_id = self._next_id + 1
            self._next_id = request_id
            with self._state_lock:
                self._pending[request_id] = reply
            self._write(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": method,
                    "params": params or {},
                }
            )
        try:
            outcome = reply.get(timeout=timeout)
        except queue.Empty as error:
            with self._state_lock:
                self._pending.pop(request_id, None)
            raise AppServerError(f"timed out waiting for {method}") from error
        if isinstance(outcome, BaseException):
            raise outcome
        if "error" in outcome:
            message = outcome["error"].get("message", "unknown error")
            raise AppServerError(f"{method} failed: {message}")
        return outcome.get("result")

    def notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        with self._send_lock:
            self._write(message)

    def respond(self, request_id: Any, result: Any) -> None:
        with self._send_lock:
            self._write({"jsonrpc": "2.0", "id": request_id, "result": result})

    def respond_error(self, request_id: Any, code: int, message: str) -> None:
        with self._send_lock:
            self._write(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": code, "message": message},
                }
            )

    def events(self, thread_id: str) -> queue.Queue[dict[str, Any]]:
        """Return the event queue for one Codex thread."""
        with self._state_lock:
            event_queue = self._queues.get(thread_id)
            if event_queue is None:
                event_queue = queue.Queue()
                self._queues[thread_id] = event_queue
                if self._closed:
                    event_queue.put(
                        {
                            "method": TRANSPORT_CLOSED,
                            "error": "codex app-server is closed",
                        }
                    )
            return event_queue

    def close(self) -> None:
        """Terminate the child process and fail any pending calls."""
        with self._state_lock:
            already_closed = self._closed
            self._closed = True
            process = self.process
            self.process = None
        if not already_closed:
            self._fail(AppServerClosed("codex app-server closed"))
        if process is not None:
            self._terminate(process)
        for reader in (self._reader, self._stderr_reader):
            if reader is not None:
                reader.join(timeout=2)

    def _terminate(self, process: subprocess.Popen[str]) -> None:
        try:
            process.terminate()
            process.wait(timeout=2)
        except (OSError, subprocess.SubprocessError):
            try:
                process.kill()
            except OSError:
                pass
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def _write(self, message: Mapping[str, Any]) -> None:
        process = self.process
        if process is None or process.stdin is None:
            raise AppServerClosed("codex app-server is not running")
        line = json.dumps(message, separators=(",", ":"), ensure_ascii=False)
        try:
            process.stdin.write(line + "\n")
            process.stdin.flush()
        except (OSError, ValueError) as error:
            raise AppServerClosed(f"codex app-server write failed: {error}") from error

    def _read_stdout(self) -> None:
        process = self.process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                print(f"[codex-app-server] {line.rstrip()[:300]}", flush=True)
                continue
            if isinstance(message, dict):
                self._dispatch(message)
        self._fail(AppServerClosed("codex app-server closed its stdout"))

    def _read_stderr(self) -> None:
        process = self.process
        if process is None or process.stderr is None:
            return
        for line in process.stderr:
            text = line.rstrip()
            if text:
                print(f"[codex-app-server] {text[:300]}", flush=True)

    def _dispatch(self, message: dict[str, Any]) -> None:
        if "method" in message and message.get("id") is not None:
            self._handle_server_request(message)
            return
        message_id = message.get("id")
        if message_id is not None:
            self._deliver_response(message_id, message)
            return
        thread_id = _thread_id(message)
        if message.get("method") and thread_id:
            self.events(thread_id).put(message)

    def _deliver_response(self, message_id: int, message: dict[str, Any]) -> None:
        with self._state_lock:
            reply = self._pending.pop(message_id, None)
        if reply is not None:
            reply.put(message)

    def _handle_server_request(self, message: dict[str, Any]) -> None:
        if message.get("method") == TOOL_CALL_METHOD:
            params = message.get("params")
            thread_id = params.get("threadId") if isinstance(params, dict) else None
            if isinstance(thread_id, str) and thread_id:
                self.events(thread_id).put(message)
                return
        self.respond_error(
            message.get("id"),
            UNSUPPORTED_REQUEST_CODE,
            f"unsupported {message.get('method')}",
        )

    def _fail(self, error: AppServerError) -> None:
        with self._state_lock:
            self._closed = True
            pending = list(self._pending.values())
            self._pending.clear()
            queues = list(self._queues.values())
        for reply in pending:
            reply.put(error)
        for event_queue in queues:
            event_queue.put({"method": TRANSPORT_CLOSED, "error": str(error)})


def _thread_id(message: Mapping[str, Any]) -> str | None:
    params = message.get("params")
    if not isinstance(params, dict):
        return None
    thread_id = params.get("threadId")
    return thread_id if isinstance(thread_id, str) and thread_id else None
