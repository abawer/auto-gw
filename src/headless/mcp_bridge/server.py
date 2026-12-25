#!/usr/bin/env python3
"""Stdio MCP server that routes tool calls back through the gateway.

Spawned by the headless CLI for one gateway session. It must stay free of
package imports (the CLI runs it with its own working directory) and must keep
stdout reserved for JSON-RPC: diagnostics go to stderr.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

PROTOCOL_VERSION = "2025-06-18"
DEFAULT_ENDPOINT = "http://127.0.0.1:8790"
DEFAULT_HTTP_TIMEOUT_SECONDS = 630
WRITE_LOCK = threading.Lock()


def _log(text: str) -> None:
    sys.stderr.write(f"[gwbridge] {text}\n")
    sys.stderr.flush()


def _send(message: dict[str, object]) -> None:
    with WRITE_LOCK:
        sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def _settings() -> dict[str, object]:
    return {
        "endpoint": (os.environ.get("GW_BRIDGE_ENDPOINT") or DEFAULT_ENDPOINT).rstrip(
            "/"
        ),
        "session": os.environ.get("GW_BRIDGE_SESSION", ""),
        "token": os.environ.get("GW_BRIDGE_TOKEN", ""),
        "tools_file": os.environ.get("GW_BRIDGE_TOOLS_FILE", ""),
        "timeout": (
            os.environ.get("GW_BRIDGE_HTTP_TIMEOUT_SECONDS")
            or DEFAULT_HTTP_TIMEOUT_SECONDS
        ),
    }


def _load_tools(path: str) -> list[dict[str, object]]:
    try:
        with Path(path).open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError) as error:
        _log(f"cannot read tools file {path}: {error}")
        return []
    tools = payload.get("tools") if isinstance(payload, dict) else None
    return tools if isinstance(tools, list) else []


def _error_result(text: str) -> dict[str, object]:
    return {"content": [{"type": "text", "text": text}], "isError": True}


def _call_gateway(
    settings: dict[str, object], name: str, arguments: object
) -> dict[str, object]:
    body = json.dumps(
        {
            "session": settings["session"],
            "token": settings["token"],
            "name": name,
            "arguments": arguments if isinstance(arguments, dict) else {},
        }
    ).encode("utf-8")
    request = urllib.request.Request(  # noqa: S310 - configured upstream URL
        settings["endpoint"] + "/internal/bridge/call",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(  # noqa: S310 - configured upstream URL
            request, timeout=float(settings["timeout"])
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as error:
        _log(f"gateway call failed: {error}")
        return _error_result(f"gateway bridge error: {error}")
    if not isinstance(payload, dict) or not isinstance(payload.get("content"), list):
        _log("gateway returned an invalid bridge response")
        return _error_result("gateway bridge error: invalid response")
    return {
        "content": payload["content"],
        "isError": bool(payload.get("isError")),
    }


def _initialize(params: object) -> dict[str, object]:
    requested = params.get("protocolVersion") if isinstance(params, dict) else None
    return {
        "protocolVersion": (
            requested if isinstance(requested, str) else PROTOCOL_VERSION
        ),
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": {"name": "gwbridge", "version": "1.0.0"},
    }


def _handle(message: dict[str, object], settings: dict[str, object]) -> None:
    method = message.get("method")
    msg_id = message.get("id")
    params = message.get("params")
    if method == "initialize":
        result: dict[str, object] = _initialize(params)
    elif method == "tools/list":
        result = {"tools": _load_tools(settings["tools_file"])}
    elif method == "tools/call":
        call = params if isinstance(params, dict) else {}
        name = call.get("name")
        result = _call_gateway(
            settings,
            name if isinstance(name, str) else "",
            call.get("arguments"),
        )
    elif msg_id is None:
        return
    else:
        result = {}
    _send({"jsonrpc": "2.0", "id": msg_id, "result": result})


def main() -> None:
    settings = _settings()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            _log("discarding non-JSON input line")
            continue
        if not isinstance(message, dict):
            continue
        threading.Thread(target=_handle, args=(message, settings), daemon=True).start()


if __name__ == "__main__":
    main()
