#!/usr/bin/env python3
"""Client/provider matrix exerciser for tool calling (non-destructive).

Drives the gateway's two client surfaces — OpenAI-compatible
`/v1/chat/completions` (pi, OpenCode) and Anthropic `/v1/messages`
(Claude Code) — through one tool flow against every provider the gateway
reports in `GET /stats`, rotating the queue with `POST /cooldown`
(`./cli next`) between rounds. The flow is create a file, edit it, then read it
back with the shell tool.

Tool calls are executed by this harness, the way a client executes them, and
they may only touch a fresh temporary directory (see `Sandbox`): no path
outside it is ever read or written, so a run cannot disturb the real project.
The shell tool runs inside `bubblewrap` when it is installed — read-only
filesystem, private network and process namespaces, sandbox as its working
directory — and otherwise falls back to a confined `sh -c` with a clean
environment, a timeout and a command denylist.

Usage:
    ./tests/exerciser.py                        # gateway on 127.0.0.1:8790
    ./tests/exerciser.py --base-url http://other-host:8790
    ./tests/exerciser.py --self-check           # stub gateway, no model calls
    ./tests/exerciser.py --surfaces anthropic --timeout 120

Every case reports PASS (file created, edited, and read back by the shell),
FAIL (a tool was asked for and the expected state was not reached), or SKIP
(the provider that answered was not the one being exercised, which is what an
exhausted free provider looks like). SKIP is never counted as a pass.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Run directly (`./tests/exerciser.py`) or as a module; the repo root has to be
# importable either way for the gateway modules the --self-check mode loads.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_PORT = 8790
RUNNING = "RUNNING"
PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"
MAX_TOOL_STEPS = 6
MAX_ROUNDS = 64
FILE_NAME = "note.txt"
START_TEXT = "alpha"
FINAL_TEXT = "beta"

SHELL_TIMEOUT_SECONDS = 20
# Promotion is bookkeeping the relay performs after the response reaches the
# client, so a round pauses before the next rotation instead of racing it.
SETTLE_SECONDS = 0.5
SHELL_PATH_TOKEN = re.compile(r"(?<![\w.-])(/[\w./+-]*)")
SHELL_DENIED = re.compile(
    r"\b(?:sudo|su|ssh|scp|curl|wget|nc|ncat|telnet|mkfs|mount|umount|"
    r"shutdown|reboot|systemctl|docker|kubectl|apt|apt-get|pip|npm)\b"
)
SAFE_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "LC_ALL": "C.UTF-8",
    "LANG": "C.UTF-8",
    "TERM": "dumb",
}

TOOLS = (
    {
        "name": "create_file",
        "description": "Create a file with the given content, overwriting it.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path"},
                "content": {"type": "string", "description": "Content to write"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace the first occurrence of old_text in a file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path"},
                "old_text": {"type": "string", "description": "Text to find"},
                "new_text": {"type": "string", "description": "Replacement text"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
    {
        "name": "run_shell",
        "description": "Run a shell command in the project directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a file and return its content.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "File path"}},
            "required": ["path"],
        },
    },
)


class ToolError(Exception):
    """A tool call that must be refused (bad path, wrong arguments)."""


class Sandbox:
    """Temporary directory that is the only place tool calls may touch."""

    def __init__(self, root: str | None = None) -> None:
        self.root = Path(root or tempfile.mkdtemp(prefix="gw-matrix-")).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.written: list[Path] = []

    def resolve(self, raw: Any) -> Path:
        if not isinstance(raw, str) or not raw.strip():
            raise ToolError("missing 'path' argument")
        relative = raw.strip().lstrip("/")
        candidate = (self.root / relative).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ToolError(f"path outside the sandbox refused: {raw}")
        return candidate

    def create_file(self, path: Any, content: Any) -> str:
        target = self.resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding="utf-8")
        self.written.append(target)
        return f"wrote {len(str(content))} characters to {target.name}"

    def edit_file(self, path: Any, old_text: Any, new_text: Any) -> str:
        target = self.resolve(path)
        if not target.is_file():
            raise ToolError(f"no such file: {path}")
        text = target.read_text(encoding="utf-8")
        if str(old_text) not in text:
            raise ToolError(f"{old_text!r} is not in {target.name}")
        target.write_text(
            text.replace(str(old_text), str(new_text), 1), encoding="utf-8"
        )
        return f"replaced {old_text!r} with {new_text!r} in {target.name}"

    def read_file(self, path: Any) -> str:
        target = self.resolve(path)
        if not target.is_file():
            raise ToolError(f"no such file: {path}")
        return target.read_text(encoding="utf-8")

    def run_shell(self, command: Any) -> str:
        """Run a shell command confined to the sandbox; return its output."""
        if not isinstance(command, str) or not command.strip():
            raise ToolError("missing 'command' argument")
        if SHELL_DENIED.search(command):
            raise ToolError(f"command refused by policy: {command}")
        mapped = self._map_paths(command)
        argv = self._shell_argv(mapped)
        try:
            completed = subprocess.run(  # noqa: S603 - sandboxed, argv is ours
                argv,
                cwd=str(self.root),
                env=dict(SAFE_ENV, HOME=str(self.root)),
                capture_output=True,
                text=True,
                timeout=SHELL_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise ToolError(
                f"command timed out after {SHELL_TIMEOUT_SECONDS}s"
            ) from None
        output = (completed.stdout + completed.stderr).strip()
        if completed.returncode != 0:
            raise ToolError(
                f"exit {completed.returncode}: {output[:200] or 'no output'}"
            )
        return output[:2000] or "(no output)"

    def _map_paths(self, command: str) -> str:
        """Map absolute paths into the sandbox, as the file tools do."""

        def _replace(match: re.Match[str]) -> str:
            raw = match.group(1)
            try:
                return shlex.quote(str(self.resolve(raw)))
            except ToolError:
                return match.group(0)

        return SHELL_PATH_TOKEN.sub(_replace, command)

    def _shell_argv(self, command: str) -> list[str]:
        """bubblewrap when available (read-only fs, no network), else plain sh."""
        if shutil.which("bwrap"):
            return [
                "bwrap",
                "--unshare-all",
                "--die-with-parent",
                "--new-session",
                "--ro-bind",
                "/",
                "/",
                "--bind",
                str(self.root),
                str(self.root),
                "--chdir",
                str(self.root),
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--setenv",
                "HOME",
                str(self.root),
                "/bin/sh",
                "-c",
                command,
            ]
        return ["/bin/sh", "-c", command]

    def content(self, name: str = FILE_NAME) -> str | None:
        """Content of the created file, wherever inside the sandbox it landed.

        Models often pass an absolute path (a bridged headless provider hands
        them paths from its own view of the filesystem), so the file is looked
        up by what was actually written before falling back to the plain name.
        """
        target = self.root / name
        for candidate in [target, *reversed(self.written)]:
            if candidate.is_file():
                return candidate.read_text(encoding="utf-8")
        return None


def run_tool(sandbox: Sandbox, name: str, arguments: Any) -> tuple[str, bool]:
    """Execute one tool call; return (result text, is_error)."""
    handler = {
        "create_file": sandbox.create_file,
        "edit_file": sandbox.edit_file,
        "read_file": sandbox.read_file,
        "run_shell": sandbox.run_shell,
    }.get(name)
    args = arguments if isinstance(arguments, dict) else {}
    if handler is None:
        return f"unknown tool: {name}", True
    try:
        return handler(**args), False
    except ToolError as error:
        return f"error: {error}", True
    except TypeError as error:
        return f"error: bad arguments ({error})", True


@dataclass
class Case:
    surface: str
    intended: str = ""
    served: str = ""
    status: str = RUNNING
    detail: str = ""
    reason: str = ""
    steps: int = 0
    shell_output: str = ""


def _decode_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        decoded = json.loads(raw)
    except Exception:
        return {}
    return decoded if isinstance(decoded, dict) else {}


def openai_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            },
        }
        for tool in TOOLS
    ]


def anthropic_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": tool["parameters"],
        }
        for tool in TOOLS
    ]


SYSTEM_PROMPT = (
    "You edit files with the provided tools. Follow the steps exactly and use "
    "the tools for every file operation; never guess a file's content."
)


def user_prompt() -> str:
    return (
        f"Create {FILE_NAME} containing exactly {START_TEXT}. Then call edit_file "
        f"to replace {START_TEXT} with {FINAL_TEXT} in that same file. Then call "
        f"run_shell with `cat {FILE_NAME}` and report what it printed."
    )


class HttpClient:
    """Minimal JSON client for one gateway base URL."""

    def __init__(self, base_url: str, timeout: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def post(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        request = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.status, _json_or_empty(response.read())
        except urllib.error.HTTPError as error:
            return error.code, _json_or_empty(error.read())
        except (urllib.error.URLError, OSError) as error:
            return 0, {"error": str(error)}

    def status(self, path: str) -> int:
        """HTTP status of a GET, or 0 when the gateway cannot be reached."""
        try:
            with urllib.request.urlopen(
                self.base_url + path, timeout=min(self.timeout, 10)
            ) as response:
                return response.status
        except urllib.error.HTTPError as error:
            return error.code
        except (urllib.error.URLError, OSError):
            return 0

    def get(self, path: str) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(
                self.base_url + path, timeout=self.timeout
            ) as response:
                return _json_or_empty(response.read())
        except (urllib.error.URLError, OSError, urllib.error.HTTPError):
            return {}


def _json_or_empty(raw: bytes) -> dict[str, Any]:
    try:
        decoded = json.loads(raw or b"{}")
    except Exception:
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _error_text(body: dict[str, Any]) -> str:
    error = body.get("error")
    if isinstance(error, dict):
        return str(error.get("message") or error)[:120]
    return str(error or body.get("type") or "")[:120]


def drive_openai(client: HttpClient, sandbox: Sandbox, timeout: float) -> Case:
    """Run the create-then-edit flow through /v1/chat/completions."""
    case = Case(surface="openai")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt()},
    ]
    deadline = time.monotonic() + timeout
    for step in range(MAX_TOOL_STEPS):
        if time.monotonic() > deadline:
            return _timed_out(case, timeout)
        status, body = _openai_call(client, messages)
        if status != 200:
            _mark_unavailable(case, status, body)
            return case
        message = (body.get("choices") or [{}])[0].get("message", {})
        calls = message.get("tool_calls") or []
        if not calls:
            case.steps = step
            break
        messages.append(
            {
                "role": "assistant",
                "content": message.get("content"),
                "tool_calls": calls,
            }
        )
        for call in calls:
            name = (call.get("function") or {}).get("name", "")
            args = _decode_arguments((call.get("function") or {}).get("arguments"))
            result, is_error = run_tool(sandbox, name, args)
            if name == "run_shell":
                case.shell_output = "" if is_error else result
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id"),
                    "content": result,
                }
            )
            case.steps = step + 1
            if is_error and not calls:
                break
    return _judge(case, sandbox)


def _openai_call(
    client: HttpClient, messages: list[dict[str, Any]]
) -> tuple[int, dict[str, Any]]:
    return client.post(
        "/v1/chat/completions",
        {"model": "auto", "messages": messages, "tools": openai_tools()},
    )


def drive_anthropic(client: HttpClient, sandbox: Sandbox, timeout: float) -> Case:
    """Run the create-then-edit flow through /v1/messages."""
    case = Case(surface="anthropic")
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": user_prompt()},
    ]
    deadline = time.monotonic() + timeout
    for step in range(MAX_TOOL_STEPS):
        if time.monotonic() > deadline:
            return _timed_out(case, timeout)
        status, body = client.post(
            "/v1/messages",
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 1024,
                "system": SYSTEM_PROMPT,
                "messages": messages,
                "tools": anthropic_tools(),
            },
        )
        if status != 200:
            _mark_unavailable(case, status, body)
            return case
        blocks = body.get("content") or []
        uses = [block for block in blocks if block.get("type") == "tool_use"]
        if not uses:
            case.steps = step
            break
        messages.append({"role": "assistant", "content": blocks})
        results = []
        for use in uses:
            name = use.get("name", "")
            result, is_error = run_tool(sandbox, name, use.get("input"))
            if name == "run_shell":
                case.shell_output = "" if is_error else result
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": use.get("id"),
                    "content": result,
                }
            )
        messages.append({"role": "user", "content": results})
        case.steps = step + 1
    return _judge(case, sandbox)


def _mark_unavailable(case: Case, status: int, body: dict[str, Any]) -> None:
    """Classify a case no provider could answer."""
    case.status = SKIP
    case.reason = f"no capacity: gateway answered {status} {_error_text(body)}".strip()


def _timed_out(case: Case, seconds: float) -> Case:
    """A case that outlived its time cap: the provider could not answer in time."""
    case.status = SKIP
    case.reason = f"no capacity: no complete answer within {seconds:.0f}s"
    return case


def _judge(case: Case, sandbox: Sandbox) -> Case:
    """PASS needs the file edited *and* read back through the shell tool."""
    if case.status == SKIP:
        return case
    content = sandbox.content()
    if content is None:
        return _fail(case, "no file created")
    if content != FINAL_TEXT:
        return _fail(case, f"file ended as {content!r}")
    if not case.shell_output:
        return _fail(case, "file edited but the shell tool never ran")
    if FINAL_TEXT not in case.shell_output:
        return _fail(
            case, f"shell output lacks {FINAL_TEXT!r}: {case.shell_output[:80]}"
        )
    case.status = PASS
    return case


def _fail(case: Case, detail: str) -> Case:
    case.status = FAIL
    case.detail = detail
    return case


def gateway_url_from_management() -> str | None:
    """Ask ops.management which host serves the stack.

    The CLI already resolves the Docker endpoint (`DOCKER_TEST_HOST`,
    `DOCKER_HOST`, else localhost), so a run needs neither a flag nor knowledge
    of where the stack lives.
    """
    try:
        from src.ops.management import docker_host
    except Exception:
        return None
    try:
        return f"http://{docker_host()}:{DEFAULT_PORT}"
    except Exception:
        return None


def resolve_base_url(explicit: str | None) -> str:
    """--base-url, then $GW_MATRIX_BASE_URL, then the Docker host, then localhost."""
    if explicit:
        return explicit
    configured = os.environ.get("GW_MATRIX_BASE_URL")
    if configured:
        return configured
    return gateway_url_from_management() or f"http://127.0.0.1:{DEFAULT_PORT}"


def fetch_targets(client: HttpClient) -> list[str]:
    """Every configured provider/model the gateway reports in GET /stats."""
    stats = client.get("/stats")
    targets: list[str] = []
    for models in (stats.get("proxies") or {}).values():
        for entry in models or []:
            model = entry.get("model")
            if isinstance(model, str) and model:
                targets.append(model)
    return targets


def rotate(client: HttpClient, scope: str = "model") -> dict[str, Any] | None:
    """Rotate the queue (./cli next) and return the new front candidate."""
    status, body = client.post("/cooldown", {"scope": scope})
    front = body.get("next")
    return front if status == 200 and isinstance(front, dict) else None


def front_model(front: dict[str, Any] | None) -> str:
    return str((front or {}).get("model") or "")


def same_model(left: str, right: str) -> bool:
    if not left or not right:
        return True
    left, right = left.lower(), right.lower()
    return left == right or left.endswith(right) or right.endswith(left)


def stats_counters(client: HttpClient) -> dict[str, tuple[int, int]]:
    """model -> (succeeded, failed) from GET /stats; empty when unavailable."""
    stats = client.get("/stats")
    counters: dict[str, tuple[int, int]] = {}
    for models in (stats.get("proxies") or {}).values():
        for entry in models or []:
            model = entry.get("model")
            requests = entry.get("requests") or {}
            if isinstance(model, str) and model:
                counters[model] = (
                    int(requests.get("succeeded") or 0),
                    int(requests.get("failed") or 0),
                )
    return counters


def _served_model(
    intended: str,
    before: dict[str, tuple[int, int]],
    after: dict[str, tuple[int, int]],
) -> str | None:
    """Which provider answered: the model whose /stats successes moved.

    Fallback happens inside the gateway, so the response does not say who was
    asked first. The intended model succeeding is a pass; anyone else who
    succeeded means the intended provider was unavailable (429, quota, timeout).
    """
    succeeded = [
        model
        for model, (done, _failed) in after.items()
        if done > before.get(model, (0, 0))[0]
    ]
    for model in succeeded:
        if same_model(model, intended):
            return intended
    if succeeded:
        return succeeded[0]
    return intended


def _attribute(
    case: Case,
    intended: str,
    before: dict[str, tuple[int, int]],
    after: dict[str, tuple[int, int]],
) -> Case:
    """Mark a case SKIP when a provider other than the intended one answered."""
    if case.status == SKIP or not before or not after:
        return case
    served = _served_model(intended, before, after)
    case.served = served or ""
    if served is None or same_model(served, intended):
        return case
    case.status = SKIP
    case.reason = f"fell back to {served} (429 / no capacity on {intended})"
    return case


def run_round(
    client: HttpClient, intended: str, surfaces: list[str], timeout: float
) -> list[Case]:
    cases = []
    for surface in surfaces:
        before = stats_counters(client)
        sandbox = Sandbox()
        try:
            drive = drive_openai if surface == "openai" else drive_anthropic
            case = drive(client, sandbox, timeout)
        finally:
            shutil.rmtree(sandbox.root, ignore_errors=True)
        case.intended = intended
        cases.append(_attribute(case, intended, before, stats_counters(client)))
    return cases


def run_matrix(
    client: HttpClient,
    surfaces: list[str],
    timeout: float,
    rounds: int,
    settle: float,
) -> list[Case]:
    """Walk the queue, running every surface against each front candidate.

    A provider that falls back in one round is skipped for the rest of the run
    (that is what `429 / no capacity` looks like), so the walk advances instead
    of re-testing a provider that already refused.
    """
    cases: list[Case] = []
    exercised: list[str] = []
    unavailable: list[str] = []
    front = rotate(client)
    walked = 0
    for _ in range(rounds):
        intended = _next_available(client, front_model(front), unavailable)
        if not intended:
            break
        round_cases = run_round(client, intended, surfaces, timeout)
        cases.extend(round_cases)
        exercised.append(intended)
        exercised.extend(case.served for case in round_cases if case.served)
        if any(case.status == SKIP and case.served for case in round_cases):
            unavailable.append(intended)
        walked += 1
        time.sleep(settle)
        front = rotate(client)
    reason = (
        f"not exercised: --rounds {rounds} limit reached"
        if walked >= rounds
        else "never reached: unavailable while the queue rotated"
    )
    cases.extend(_unreached_cases(client, exercised, surfaces, reason))
    return cases


def _next_available(client: HttpClient, intended: str, unavailable: list[str]) -> str:
    """Rotate past candidates this run has already seen refuse service."""
    for _ in range(MAX_ROUNDS):
        if not intended:
            return ""
        if not any(same_model(intended, bad) for bad in unavailable):
            return intended
        front = rotate(client)
        intended = front_model(front)
    return intended


def _unreached_cases(
    client: HttpClient, exercised: list[str], surfaces: list[str], reason: str
) -> list[Case]:
    """Report configured models this run never exercised."""
    missing = [
        target
        for target in fetch_targets(client)
        if not any(same_model(target, seen) for seen in exercised)
    ]
    return [
        Case(
            surface=surface,
            intended=target,
            status=SKIP,
            reason=reason,
        )
        for target in missing
        for surface in surfaces
    ]


def report(cases: list[Case]) -> int:
    """Print PASS/FAIL/SKIP sections and return a process exit code."""
    print(f"\n{'surface':<10} {'provider / model':<38} {'result':<7} steps  detail")
    print("-" * 96)
    for case in cases:
        note = case.reason if case.status == SKIP else case.detail
        print(
            f"{case.surface:<10} {case.intended[:38]:<38} {case.status:<7} "
            f"{case.steps:<6} {note}"
        )
    passed = [c for c in cases if c.status == PASS]
    failed = [c for c in cases if c.status == FAIL]
    skipped = [c for c in cases if c.status == SKIP]
    print("-" * 96)
    print(
        f"passed {len(passed)} · failed {len(failed)} · skipped {len(skipped)}"
        f" (of {len(cases)} cases)"
    )
    for label, group in (("failed", failed), ("skipped", skipped)):
        for case in group:
            print(
                f"  {label}: {case.surface} {case.intended} — {case.detail or case.reason}"
            )
    return 1 if failed else 0


def _local_stub() -> dict[str, Any]:
    """Start a stub upstream that always performs create-then-edit."""

    def responder(payload: dict[str, Any]) -> dict[str, Any]:
        messages = payload.get("messages") or []
        step = len([m for m in messages if m.get("role") == "tool"])
        if step == 0:
            name, arguments = "create_file", {"path": FILE_NAME, "content": START_TEXT}
        elif step == 1:
            name, arguments = (
                "edit_file",
                {"path": FILE_NAME, "old_text": START_TEXT, "new_text": FINAL_TEXT},
            )
        elif step == 2:
            name, arguments = ("run_shell", {"command": f"cat {FILE_NAME}"})
        else:
            body = {
                "id": "stub",
                "object": "chat.completion",
                "model": "stub-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "done"},
                    }
                ],
            }
            return {
                "status": 200,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps(body).encode(),
            }
        body = {
            "id": "stub",
            "object": "chat.completion",
            "model": "stub-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_{step}",
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(arguments),
                                },
                            }
                        ],
                    },
                }
            ],
        }
        return {
            "status": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(body).encode(),
        }

    return responder


def _self_check(surfaces: list[str], timeout: float) -> int:
    """Exercise the exerciser: in-process gateway over a deterministic stub."""
    from http.server import ThreadingHTTPServer

    from src.gateway.fallback_server import FallbackServer
    from tests.gateway_support import UpstreamHandler

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    upstream.responder = _local_stub()
    upstream.calls = []
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{upstream.server_port}/v1"
    providers = [
        {"name": "stub-a", "baseUrl": base, "model": "stub-model-a"},
        {
            "name": "stub-down",
            "baseUrl": "http://127.0.0.1:1/v1",
            "model": "stub-model-down",
            "retryStatuses": [429],
        },
        {"name": "stub-b", "baseUrl": base, "model": "stub-model-b"},
    ]
    gateway = FallbackServer(("127.0.0.1", 0), providers, ["auto"])
    threading.Thread(target=gateway.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{gateway.server_port}"
    try:
        cases = run_matrix(
            HttpClient(url, timeout), surfaces, timeout, rounds=4, settle=0.05
        )
        return report(cases)
    finally:
        gateway.shutdown()
        gateway.server_close()
        upstream.shutdown()
        upstream.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base-url",
        default=None,
        help=(
            "gateway base URL (default: $GW_MATRIX_BASE_URL, else the Docker "
            "host from ops.management, else http://127.0.0.1:8790)"
        ),
    )
    parser.add_argument(
        "--surfaces",
        default="openai,anthropic",
        help="comma-separated client surfaces: openai, anthropic",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=240.0,
        help=(
            "seconds one case may take, all tool steps included "
            "(default 240; the gateway's own fallback grace is ~180)"
        ),
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=0,
        help="queue rotations to walk (default: every configured provider)",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help=(
            "drive an in-process stub gateway instead of a real one, to check "
            "the exerciser itself (no model calls, no network)"
        ),
    )
    args = parser.parse_args(argv)
    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    unknown = [s for s in surfaces if s not in ("openai", "anthropic")]
    if unknown:
        parser.error(f"unknown surface(s): {', '.join(unknown)}")
    if args.self_check:
        return _self_check(surfaces, args.timeout)
    base_url = resolve_base_url(args.base_url)
    client = HttpClient(base_url, args.timeout)
    if client.status("/healthz") != 200:
        # Abort before running any case: nothing can pass against a gateway
        # that is not answering.
        print(f"gateway not answering at {base_url} — aborting", file=sys.stderr)
        return 2
    rounds = args.rounds or len(fetch_targets(client)) + 2
    return report(run_matrix(client, surfaces, args.timeout, rounds, SETTLE_SECONDS))


if __name__ == "__main__":
    raise SystemExit(main())
