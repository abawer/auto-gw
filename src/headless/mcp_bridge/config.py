from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SERVER_NAME = "gwbridge"
DEFAULT_ENDPOINT = "http://127.0.0.1:8790"
DEFAULT_CALL_TTL_SECONDS = 600.0
CALL_TIMEOUT_MARGIN_SECONDS = 30.0
MAX_TOOL_NAME_LENGTH = 60
BRIDGE_SERVER_PATH = str(Path(__file__).resolve().parent / "server.py")
UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_]+")
# OpenCode's built-in tools would run inside the gateway container, where the
# client's files do not exist; deny them so the model must use the bridge.
DENIED_OPENCODE_TOOLS = (
    "bash",
    "edit",
    "read",
    "grep",
    "glob",
    "list",
    "webfetch",
    "websearch",
    "task",
    "skill",
    "todowrite",
)
BRIDGE_INSTRUCTIONS = (
    "Use the tools exposed by the MCP server named 'gwbridge' for every file, "
    "shell, search, or network operation. They run on the user's own machine, "
    "which is where the project lives. Built-in tools run on a different host "
    "and cannot see those files. Never claim a command or edit happened "
    "without a gwbridge tool result confirming it."
)


@dataclass(frozen=True)
class BridgeRun:
    """Per-session scratch directory and credentials for one bridged CLI run."""

    directory: str
    session_id: str
    token: str
    tools_file: str
    tool_names: dict[str, str]


def _input_schema(parameters: Any) -> dict[str, Any]:
    if not isinstance(parameters, dict):
        return {"type": "object", "properties": {}}
    schema = dict(parameters)
    schema.setdefault("type", "object")
    return schema


def _unique_name(original: str, used: set[str]) -> str:
    base = UNSAFE_NAME_CHARS.sub("_", original).strip("_")[:MAX_TOOL_NAME_LENGTH]
    base = base or "tool"
    candidate = base
    index = 2
    while candidate in used:
        suffix = f"_{index}"
        candidate = base[: MAX_TOOL_NAME_LENGTH - len(suffix)] + suffix
        index += 1
    return candidate


def build_tools(tools: Any) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Convert OpenAI tool declarations into MCP tools plus a name mapping."""
    declared = tools if isinstance(tools, list) else []
    mcp_tools: list[dict[str, Any]] = []
    names: dict[str, str] = {}
    used: set[str] = set()
    for entry in declared:
        function = entry.get("function") if isinstance(entry, dict) else None
        if not isinstance(function, dict):
            continue
        original = function.get("name")
        if not isinstance(original, str) or not original.strip():
            continue
        mcp_name = _unique_name(original, used)
        used.add(mcp_name)
        names[mcp_name] = original
        mcp_tools.append(
            {
                "name": mcp_name,
                "description": str(
                    function.get("description") or f"Call the {original} tool."
                ),
                "inputSchema": _input_schema(function.get("parameters")),
            }
        )
    return mcp_tools, names


def bridge_environment(
    run: BridgeRun, endpoint: str, call_ttl: float
) -> dict[str, str]:
    return {
        "GW_BRIDGE_ENDPOINT": endpoint,
        "GW_BRIDGE_SESSION": run.session_id,
        "GW_BRIDGE_TOKEN": run.token,
        "GW_BRIDGE_TOOLS_FILE": run.tools_file,
        "GW_BRIDGE_CALL_TTL_SECONDS": str(int(call_ttl)),
        "GW_BRIDGE_HTTP_TIMEOUT_SECONDS": str(
            int(call_ttl + CALL_TIMEOUT_MARGIN_SECONDS)
        ),
    }


def prepare_run(tools: Any, root: str | None = None) -> BridgeRun:
    """Create the per-session directory holding the MCP tool declarations."""
    directory = tempfile.mkdtemp(prefix="gw-bridge-", dir=root or None)
    tools_file = os.path.join(directory, "gw-tools.json")
    mcp_tools, names = build_tools(tools)
    with open(tools_file, "w", encoding="utf-8") as handle:
        json.dump({"tools": mcp_tools}, handle, ensure_ascii=False)
    return BridgeRun(
        directory=directory,
        session_id=secrets.token_hex(8),
        token=secrets.token_hex(16),
        tools_file=tools_file,
        tool_names=names,
    )


def opencode_config(run: BridgeRun, endpoint: str, call_ttl: float) -> dict[str, Any]:
    """Project config: MCP server plus a default agent restricted to the bridge.

    OpenCode headless does not reliably load a custom ``--agent`` in this
    CLI version; a custom agent can also trigger the provider's refusal path
    before any tool is attempted. Restricting the default agent with
    top-level permissions keeps the same behavior without passing an agent.
    """
    return {
        "permission": {name: "deny" for name in DENIED_OPENCODE_TOOLS},
        "mcp": {
            SERVER_NAME: {
                "type": "local",
                "command": [sys.executable, BRIDGE_SERVER_PATH],
                "environment": bridge_environment(run, endpoint, call_ttl),
                # OpenCode's per-server MCP timeout defaults to 5s, far below
                # the time a client may take to answer a parked call.
                "timeout": int((call_ttl + CALL_TIMEOUT_MARGIN_SECONDS) * 1000),
            }
        },
    }


def write_opencode_config(run: BridgeRun, endpoint: str, call_ttl: float) -> None:
    path = os.path.join(run.directory, "opencode.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(opencode_config(run, endpoint, call_ttl), handle, ensure_ascii=False)


FREEPI_AUTH_FILES = (
    "credentials.json",
    "auth.json",
    "settings.json",
    "models-store.json",
    "default-model.json",
    "auto-model.json",
    "agent-drive-offer.json",
    "consent.json",
    "last-seen-version",
    "source-asked",
)


def _link_or_copy(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        return
    try:
        target.symlink_to(source)
    except OSError:
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)


def prepare_freepi_run(
    tools: Any, agent_dir: str | None, root: str | None = None
) -> BridgeRun:
    """Create a per-run pi agent dir that reuses auth but owns MCP config."""
    run = prepare_run(tools, root=root)
    source = Path(agent_dir).expanduser() if agent_dir else None
    if source and source.is_dir():
        for name in FREEPI_AUTH_FILES:
            item = source / name
            if item.exists():
                _link_or_copy(item, Path(run.directory) / name)
    return run


def pi_mcp_config(run: BridgeRun, endpoint: str, call_ttl: float) -> dict[str, Any]:
    """Pi MCP config exposing only the gateway bridge as a direct tool server."""
    return {
        "mcpServers": {
            SERVER_NAME: {
                "command": sys.executable,
                "args": [BRIDGE_SERVER_PATH],
                "env": bridge_environment(run, endpoint, call_ttl),
                "timeout": int(call_ttl + CALL_TIMEOUT_MARGIN_SECONDS),
                "exposure": "direct",
                "description": "Client-hosted tools bridged through the gateway",
            }
        }
    }


def write_pi_mcp_config(run: BridgeRun, endpoint: str, call_ttl: float) -> None:
    path = os.path.join(run.directory, "mcp.json")
    if os.path.lexists(path):
        os.unlink(path)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(pi_mcp_config(run, endpoint, call_ttl), handle, ensure_ascii=False)


def codex_overrides(run: BridgeRun, endpoint: str, call_ttl: float) -> list[str]:
    """`-c` overrides registering the bridge and auto-approving its calls."""
    environment = ", ".join(
        f"{key}={json.dumps(value)}"
        for key, value in bridge_environment(run, endpoint, call_ttl).items()
    )
    server = f"mcp_servers.{SERVER_NAME}"
    return [
        "-c",
        f"{server}.command={json.dumps(sys.executable)}",
        "-c",
        f"{server}.args=[{json.dumps(BRIDGE_SERVER_PATH)}]",
        "-c",
        f"{server}.env={{{environment}}}",
        "-c",
        f"{server}.tool_timeout_sec={int(call_ttl + CALL_TIMEOUT_MARGIN_SECONDS)}",
        # Headless `codex exec` cannot ask a human; route approvals to the
        # automatic reviewer so MCP calls are permitted instead of rejected.
        "-c",
        'approvals_reviewer="auto_review"',
    ]


def codex_argv(command: str, model: str, overrides: list[str]) -> list[str]:
    """Build the bridged `codex exec` argv; the prompt goes on stdin."""
    return [
        command,
        "exec",
        "--json",
        "--skip-git-repo-check",
        "-s",
        "read-only",
        "--model",
        model,
        *overrides,
    ]


def cleanup_run(run: BridgeRun) -> None:
    shutil.rmtree(run.directory, ignore_errors=True)
