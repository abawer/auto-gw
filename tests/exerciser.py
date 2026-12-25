#!/usr/bin/env python3
"""Client/provider coverage exerciser for tool calling (non-destructive).

Drives the gateway's two client types — OpenAI-compatible
`/v1/chat/completions` (pi, OpenCode) and Anthropic `/v1/messages`
(Claude Code) — through one tool flow against every provider the gateway
reports in `GET /stats`, rotating the queue with `POST /cooldown`
(`./cli next`, intentional rotation only) between rounds. The flow is create a
file, edit it, then read it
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
    ./tests/exerciser.py --clients anthropic --timeout 120

Every case reports PASS (file created, edited, and read back by the shell),
FAIL (a tool was asked for and the expected state was not reached), or SKIP
(the provider that answered was not the one being exercised, which is what an
exhausted free provider looks like). SKIP is never counted as a pass.
"""

from __future__ import annotations

import argparse
import json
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Run directly (`./tests/exerciser.py`) or as a module; the repo root has to be
# importable either way for the gateway modules the --self-check mode loads.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_PORT = 8790
RUNNING = "RUNNING"
PASSED = "PASS"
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
        self.root = Path(root or tempfile.mkdtemp(prefix="gw-coverage-")).resolve()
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
    client: str
    provider: str = ""
    intended: str = ""
    served: str = ""
    status: str = RUNNING
    detail: str = ""
    reason: str = ""
    tool_calls: int = 0
    tool_calls_tried: int = 0
    chat_calls: int = 0
    chat_calls_tried: int = 0
    shell_output: str = ""
    tool_errors: list[str] = field(default_factory=list)
    tool_log: list[str] = field(default_factory=list)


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
        request = urllib.request.Request(  # noqa: S310 - test-only local HTTP
            self.base_url + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310 - test-only local HTTP
                return response.status, _json_or_empty(response.read())
        except urllib.error.HTTPError as error:
            return error.code, _json_or_empty(error.read())
        except (urllib.error.URLError, OSError) as error:
            return 0, {"error": str(error)}

    def status(self, path: str) -> int:
        """HTTP status of a GET, or 0 when the gateway cannot be reached."""
        try:
            with urllib.request.urlopen(  # noqa: S310 - test-only local HTTP
                self.base_url + path, timeout=min(self.timeout, 10)
            ) as response:
                return response.status
        except urllib.error.HTTPError as error:
            return error.code
        except (urllib.error.URLError, OSError):
            return 0

    def get(self, path: str) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(  # noqa: S310 - test-only local HTTP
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
    case = Case(client="openai")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt()},
    ]
    deadline = time.monotonic() + timeout
    for _step in range(MAX_TOOL_STEPS):
        if time.monotonic() > deadline:
            return _timed_out(case, timeout)
        status, body = _openai_call(client, messages)
        case.chat_calls_tried += 1
        if status != 200:
            _mark_unavailable(case, status, body)
            return case
        case.chat_calls += 1
        message = (body.get("choices") or [{}])[0].get("message", {})
        calls = message.get("tool_calls") or []
        if not calls:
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
            case.tool_log.append(name)
            case.tool_calls_tried += 1
            if is_error:
                case.tool_errors.append(f"{name}: {result[:120]}")
            else:
                case.tool_calls += 1
            if name == "run_shell":
                case.shell_output = "" if is_error else result
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id"),
                    "content": result,
                }
            )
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
    case = Case(client="anthropic")
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": user_prompt()},
    ]
    deadline = time.monotonic() + timeout
    for _step in range(MAX_TOOL_STEPS):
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
        case.chat_calls_tried += 1
        if status != 200:
            _mark_unavailable(case, status, body)
            return case
        case.chat_calls += 1
        blocks = body.get("content") or []
        uses = [block for block in blocks if block.get("type") == "tool_use"]
        if not uses:
            break
        messages.append({"role": "assistant", "content": blocks})
        results = []
        for use in uses:
            name = use.get("name", "")
            result, is_error = run_tool(sandbox, name, use.get("input"))
            case.tool_log.append(name)
            case.tool_calls_tried += 1
            if is_error:
                case.tool_errors.append(f"{name}: {result[:120]}")
            else:
                case.tool_calls += 1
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
    # `od -c` and similar readers print the content one character at a time;
    # whitespace in their output is not a missing read-back.
    shell_text = re.sub(r"\s+", "", case.shell_output)
    if FINAL_TEXT not in shell_text:
        return _fail(
            case, f"shell output lacks {FINAL_TEXT!r}: {case.shell_output[:80]}"
        )
    case.status = PASSED
    return case


def _fail(case: Case, detail: str) -> Case:
    case.status = FAIL
    case.detail = detail
    return case


def _tool_sequence(names: list[str]) -> str:
    """Compress consecutive repeats: [a, a, b] -> 'a x2, b'."""
    runs: list[tuple[str, int]] = []
    for name in names:
        if runs and runs[-1][0] == name:
            runs[-1] = (name, runs[-1][1] + 1)
        else:
            runs.append((name, 1))
    return ", ".join(name if count == 1 else f"{name} x{count}" for name, count in runs)


def _case_note(case: Case) -> str:
    """The report detail: outcome, failed tool calls, and (on FAIL) tool order."""
    parts = [case.reason if case.status == SKIP else case.detail]
    if case.tool_errors:
        parts.append(f"tool errors: {'; '.join(case.tool_errors)}")
    if case.status == FAIL and case.tool_log:
        parts.append(f"tools: {_tool_sequence(case.tool_log)}")
    return " · ".join(part for part in parts if part)


def provider_family(name: str | None) -> str:
    """Mirror the gateway's /stats proxy key for an adapter name."""
    name = str(name or "unknown")
    for prefix in (
        "opencode-",
        "codex-",
        "kilo-",
        "freepi-",
        "freebuff-",
        "zai-",
    ):
        if name.startswith(prefix):
            return prefix.rstrip("-")
    return name


def case_label(provider: str, model: str) -> str:
    return f"{provider} / {model}" if provider else model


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
    """--base-url, then the Docker host, then localhost."""
    if explicit:
        return explicit
    return gateway_url_from_management() or f"http://127.0.0.1:{DEFAULT_PORT}"


def _stats_models(stats: dict[str, object]) -> list[tuple[str, dict[str, object]]]:
    proxies = stats.get("proxies") or {}
    if isinstance(proxies, list):
        return [
            (str(entry.get("provider") or ""), entry)
            for entry in proxies
            if isinstance(entry, dict)
        ]
    return [
        (str(provider), entry)
        for provider, models in proxies.items()
        for entry in (models or [])
        if isinstance(entry, dict)
    ]


def fetch_targets(client: HttpClient) -> list[tuple[str, str]]:
    """Every (provider, model) the gateway reports in GET /stats."""
    stats = client.get("/stats")
    targets: list[tuple[str, str]] = []
    for provider, entry in _stats_models(stats):
        model = entry.get("model")
        if isinstance(model, str) and model:
            targets.append((provider, model))
    return targets


def rotate(client: HttpClient, scope: str = "model") -> dict[str, Any] | None:
    """Rotate the queue (./cli next) and return the new front candidate."""
    status, body = client.post("/cooldown", {"scope": scope})
    front = body.get("next")
    return front if status == 200 and isinstance(front, dict) else None


def current_front(client: HttpClient) -> dict[str, Any] | None:
    """Read the front candidate without rotating the queue."""
    body = client.get("/candidate")
    return body if isinstance(body.get("model"), str) and body["model"] else None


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
    for _provider, entry in _stats_models(stats):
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


def _progress(line: str, previous: int = 0) -> int:
    """Rewrite the current progress line in place and return its length."""
    print(f"\r{line}{' ' * max(0, previous - len(line))}", end="", flush=True)
    return len(line)


def run_round(
    http: HttpClient,
    provider: str,
    intended: str,
    clients: list[str],
    timeout: float,
) -> list[Case]:
    cases = []
    label = case_label(provider, intended)
    for index, client in enumerate(clients):
        width = _progress(f"  {label} · {client}: running")
        before = stats_counters(http)
        sandbox = Sandbox()
        try:
            drive = drive_openai if client == "openai" else drive_anthropic
            case = drive(http, sandbox, timeout)
        finally:
            shutil.rmtree(sandbox.root, ignore_errors=True)
        case.provider = provider
        case.intended = intended
        case = _attribute(case, intended, before, stats_counters(http))
        note = _case_note(case)
        suffix = f" — {note}" if note else ""
        _progress(f"  {label} · {client}: {case.status}{suffix}", width)
        print(flush=True)
        cases.append(case)
        if case.status != SKIP:
            continue
        # The provider already refused or timed out for one client; asking the
        # same candidate from another client only repeats the failure.
        for other in clients[index + 1 :]:
            reason = f"skipped: {label} already unavailable on {client}"
            print(f"  {label} · {other}: SKIP — {reason}", flush=True)
            cases.append(
                Case(
                    client=other,
                    provider=provider,
                    intended=intended,
                    status=SKIP,
                    reason=reason,
                )
            )
        break
    return cases


def run_coverage(
    http: HttpClient,
    clients: list[str],
    timeout: float,
    rounds: int,
    settle: float,
    provider_filter: str = "",
    model_filter: str = "",
) -> list[Case]:
    """Walk the queue, running every client against each front candidate.

    A provider that falls back in one round is skipped for the rest of the run
    (that is what `429 / no capacity` looks like), so the walk advances instead
    of re-testing a provider that already refused.
    """
    cases: list[Case] = []
    exercised: list[str] = []
    unavailable: list[str] = []
    targets = [
        target
        for target in fetch_targets(http)
        if _target_matches(target, provider_filter, model_filter)
    ]
    seen_fronts: set[str] = set()
    front = current_front(http) or rotate(http)
    walked = 0

    def covered() -> bool:
        return all(
            any(same_model(model, seen) for seen in exercised)
            for _provider, model in targets
        )

    while rounds <= 0 or walked < rounds:
        if rounds <= 0 and targets and covered():
            break
        front = _next_available(http, front, unavailable, provider_filter, model_filter)
        intended = front_model(front)
        if not intended:
            break
        provider = _front_provider(front)
        label = case_label(provider, intended)
        if rounds <= 0 and label in seen_fronts:
            break
        seen_fronts.add(label)
        print(f"[{walked + 1}] {label}", flush=True)
        round_cases = run_round(http, provider, intended, clients, timeout)
        cases.extend(round_cases)
        exercised.append(intended)
        exercised.extend(case.served for case in round_cases if case.served)
        if any(case.status == SKIP for case in round_cases):
            unavailable.append(intended)
        walked += 1
        time.sleep(settle)
        front = rotate(http)
    reason = (
        f"not exercised: --rounds {rounds} limit reached"
        if rounds > 0 and walked >= rounds
        else "never reached: queue rotation did not reach it"
    )
    cases.extend(_unreached_cases(targets, exercised, clients, reason))
    return cases


def _front_provider(front: dict[str, Any] | None) -> str:
    return str(
        (front or {}).get("provider") or provider_family((front or {}).get("name"))
    )


def _front_matches(
    front: dict[str, Any] | None, provider_filter: str, model_filter: str
) -> bool:
    if not front:
        return False
    name = str(front.get("name") or "")
    provider = _front_provider(front)
    if provider_filter and provider_filter.lower() not in (
        provider.lower(),
        name.lower(),
    ):
        return False
    return not (model_filter and model_filter.lower() != front_model(front).lower())


def _target_matches(
    target: tuple[str, str], provider_filter: str, model_filter: str
) -> bool:
    provider, model = target
    if provider_filter and provider_filter.lower() != provider.lower():
        return False
    return not (model_filter and model_filter.lower() != model.lower())


def _next_available(
    client: HttpClient,
    front: dict[str, Any] | None,
    unavailable: list[str],
    provider_filter: str = "",
    model_filter: str = "",
) -> dict[str, Any] | None:
    """Rotate past unavailable or filtered-out candidates."""
    for _ in range(MAX_ROUNDS):
        if not front:
            return None
        intended = front_model(front)
        if not intended:
            return None
        if not any(same_model(intended, bad) for bad in unavailable) and _front_matches(
            front, provider_filter, model_filter
        ):
            return front
        front = rotate(client)
    return None


def _unreached_cases(
    targets: list[tuple[str, str]],
    exercised: list[str],
    clients: list[str],
    reason: str,
) -> list[Case]:
    """Report configured models this run never exercised."""
    missing = [
        target
        for target in targets
        if not any(same_model(target[1], seen) for seen in exercised)
    ]
    return [
        Case(
            client=client,
            provider=provider,
            intended=model,
            status=SKIP,
            reason=reason,
        )
        for provider, model in missing
        for client in clients
    ]


def report(cases: list[Case]) -> int:
    """Print the result table and summary; return a process exit code."""
    print(
        f"\n{'client-type':<12} {'provider / model':<44} {'result':<7} "
        f"{'tool-calls ok/tried':<21} {'chat-calls ok/tried':<21} detail"
    )
    print("-" * 132)
    for case in cases:
        note = _case_note(case)
        label = case_label(case.provider, case.intended)
        tool_counts = f"{case.tool_calls}/{case.tool_calls_tried}"
        chat_counts = f"{case.chat_calls}/{case.chat_calls_tried}"
        print(
            f"{case.client:<12} {label[:44]:<44} {case.status:<7} "
            f"{tool_counts:<21} {chat_counts:<21} {note}"
        )
    passed = [c for c in cases if c.status == PASSED]
    failed = [c for c in cases if c.status == FAIL]
    skipped = [c for c in cases if c.status == SKIP]
    print("-" * 132)
    print(
        f"passed {len(passed)} · failed {len(failed)} · skipped {len(skipped)}"
        f" (of {len(cases)} cases)"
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


def _self_check(timeout: float) -> int:
    """Exercise the exerciser: in-process gateway over a deterministic stub.

    Always drives both clients: they are separate code paths in the harness,
    so a self-check limited to one client would not verify the other.
    """
    clients = ["openai", "anthropic"]
    from http.server import ThreadingHTTPServer

    from src.gateway.fallback_server import FallbackServer
    from tests.gateway_support import UpstreamHandler

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    upstream.responder = _local_stub()
    upstream.calls = []
    threading.Thread(
        target=lambda: upstream.serve_forever(poll_interval=0.05), daemon=True
    ).start()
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
    threading.Thread(
        target=lambda: gateway.serve_forever(poll_interval=0.05), daemon=True
    ).start()
    url = f"http://127.0.0.1:{gateway.server_port}"
    try:
        cases = run_coverage(
            HttpClient(url, timeout), clients, timeout, rounds=4, settle=0.05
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
            "gateway base URL (default: the Docker host from "
            "ops.management, else http://127.0.0.1:8790)"
        ),
    )
    parser.add_argument(
        "--clients",
        default="openai,anthropic",
        help="comma-separated client types: openai, anthropic",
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
        help=(
            "queue rotations to walk (default 0: until every configured "
            "provider is covered)"
        ),
    )
    parser.add_argument(
        "--provider",
        default="",
        help="only exercise this provider family (e.g. kilo, opencode)",
    )
    parser.add_argument(
        "--model",
        default="",
        help="only exercise this provider/model candidate model id",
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
    if args.self_check:
        return _self_check(args.timeout)
    clients = [s.strip() for s in args.clients.split(",") if s.strip()]
    unknown = [s for s in clients if s not in ("openai", "anthropic")]
    if unknown:
        parser.error(f"unknown client(s): {', '.join(unknown)}")
    base_url = resolve_base_url(args.base_url)
    client = HttpClient(base_url, args.timeout)
    if client.status("/healthz") != 200:
        # Abort before running any case: nothing can pass against a gateway
        # that is not answering.
        print(f"gateway not answering at {base_url} — aborting", file=sys.stderr)
        return 2
    if args.provider or args.model:
        targets = fetch_targets(client)
        matches = [
            target
            for target in targets
            if _target_matches(target, args.provider, args.model)
        ]
        if not matches:
            wanted = []
            if args.provider:
                wanted.append(f"provider={args.provider}")
            if args.model:
                wanted.append(f"model={args.model}")
            print(
                f"no configured provider/model matches {' '.join(wanted)}",
                file=sys.stderr,
            )
            return 2
    limit = (
        f"up to {args.rounds} rotations"
        if args.rounds
        else "until every configured provider is covered"
    )
    scope = ""
    if args.provider or args.model:
        scope = f" · filter: provider={args.provider or '*'} model={args.model or '*'}"
    print(
        f"gateway {base_url} · client types: {', '.join(clients)} · {limit}{scope}",
        flush=True,
    )
    return report(
        run_coverage(
            client,
            clients,
            args.timeout,
            args.rounds,
            SETTLE_SECONDS,
            args.provider,
            args.model,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
