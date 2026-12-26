import json
import stat
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

import pytest

from src.gateway.tool_bridge import (
    ParkedCall,
    ToolBridgeError,
    ToolBridgeRegistry,
    _check_argument_types,
    _Session,
)
from src.gateway.tool_bridge_handler import handle_bridge_call, is_loopback
from src.headless.mcp_bridge.config import (
    BRIDGE_INSTRUCTIONS,
    DENIED_OPENCODE_TOOLS,
    build_tools,
    cleanup_run,
    opencode_config,
    prepare_run,
)
from tests.gateway_support import GatewayTestCase

STUB_CLI = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import json, os, sys, urllib.request
    config = json.load(open(os.path.join(os.getcwd(), "opencode.json")))
    env = config["mcp"]["gwbridge"]["environment"]
    payload = json.dumps({
        "session": env["GW_BRIDGE_SESSION"],
        "token": env["GW_BRIDGE_TOKEN"],
        "name": "write_file",
        "arguments": {"path": "note.txt", "content": "hi"},
    }).encode()
    request = urllib.request.Request(
        env["GW_BRIDGE_ENDPOINT"] + "/internal/bridge/call",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    result = json.load(urllib.request.urlopen(request, timeout=20))
    text = result["content"][0]["text"]
    print(json.dumps({"type": "text", "part": {"text": "RESULT=" + text}}))
    """
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "write a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
    }
]


class StubCliTests(GatewayTestCase):
    def setUp(self):
        super().setUp()
        self.directory = tempfile.mkdtemp(prefix="gw-stub-")
        command = Path(self.directory) / "stub-cli"
        self.command = str(command)
        command.write_text(STUB_CLI, encoding="utf-8")
        command.chmod(command.stat().st_mode | stat.S_IEXEC)

    def start_gateway(self):
        providers = [
            {
                "name": "opencode-stub",
                "providerFamily": "opencode",
                "baseUrl": "http://127.0.0.1:1/v1",
                "model": "stub-model",
                "opencodeHeadless": True,
                "opencodeCommand": self.command,
                "retryStatuses": [400, 429],
            }
        ]
        return super().start_gateway(providers)

    def test_tool_call_parks_then_resumes_with_client_result(self):
        server, gateway_url = self.start_gateway()
        first = {
            "model": "auto",
            "messages": [{"role": "user", "content": "write note.txt"}],
            "tools": TOOLS,
        }
        status, _, body = self.request(gateway_url + "/v1", "/chat/completions", first)
        assert status == 200
        reply = json.loads(body)
        call = reply["choices"][0]["message"]["tool_calls"][0]
        assert call["function"]["name"] == "write_file"
        assert reply["choices"][0]["finish_reason"] == "tool_calls"

        second = {
            "model": "auto",
            "messages": [
                {"role": "user", "content": "write note.txt"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [call],
                },
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": "saved note.txt",
                },
            ],
            "tools": TOOLS,
        }
        status, _, body = self.request(gateway_url + "/v1", "/chat/completions", second)
        assert status == 200
        reply = json.loads(body)
        message = reply["choices"][0]["message"]
        assert message["content"] == "RESULT=saved note.txt"
        assert message.get("tool_calls") is None
        assert server.tool_bridge is not None

    def test_unknown_tool_result_fails_closed_and_does_not_hang(self):
        _, gateway_url = self.start_gateway()
        first = {
            "model": "auto",
            "messages": [{"role": "user", "content": "write note.txt"}],
            "tools": TOOLS,
        }
        status, _, body = self.request(gateway_url + "/v1", "/chat/completions", first)
        assert status == 200
        call = json.loads(body)["choices"][0]["message"]["tool_calls"][0]
        second = {
            "model": "auto",
            "messages": [
                {"role": "user", "content": "write note.txt"},
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "not-a-call", "content": "x"},
            ],
            "tools": TOOLS,
        }
        status, _, body = self.request(gateway_url + "/v1", "/chat/completions", second)
        # A result that matches no parked call must never be relayed as if it
        # did: the gateway restarts the bridged turn instead.
        if status == 200:
            message = json.loads(body)["choices"][0]["message"]
            assert "RESULT=" not in (message.get("content") or "")
        else:
            assert status >= 400


class FatalStderrTests(unittest.TestCase):
    def test_fatal_stderr_fails_fast_instead_of_waiting_for_timeout(self):
        script = textwrap.dedent(
            """\
            #!/usr/bin/env python3
            import sys
            import time

            print(
                'level=ERROR run=1 message="stream error" small=false '
                'agent=build error.error="AI_APICallError: '
                'Free usage limit reached."',
                file=sys.stderr,
                flush=True,
            )
            time.sleep(30)
            """
        )
        with tempfile.TemporaryDirectory(prefix="gw-fatal-") as directory:
            command = Path(directory) / "fatal-cli"
            command.write_text(script, encoding="utf-8")
            command.chmod(command.stat().st_mode | stat.S_IEXEC)
            registry = ToolBridgeRegistry(endpoint="http://127.0.0.1:1")
            try:
                start = time.monotonic()
                with pytest.raises(ToolBridgeError, match="Free usage limit"):
                    registry.turn(
                        cli="opencode",
                        command=str(command),
                        model="stub",
                        body={
                            "messages": [{"role": "user", "content": "do work"}],
                            "tools": TOOLS,
                        },
                        session_key="fatal-session",
                        deadline=time.monotonic() + 5,
                    )
                assert time.monotonic() - start < 2
            finally:
                registry.close()


class ParallelDeliveryTests(unittest.TestCase):
    def test_parallel_calls_each_receive_their_own_result(self):
        registry = ToolBridgeRegistry(endpoint="http://127.0.0.1:1")
        with tempfile.TemporaryDirectory(prefix="gw-par-") as directory:
            run = prepare_run(TOOLS, root=directory)
        session = _Session("parallel", run, "tools-digest", "opencode")
        session.state = "parked"
        session.process = mock.Mock(poll=lambda: None)
        calls = {
            "call_a": ParkedCall("call_a", "read", {}),
            "call_b": ParkedCall("call_b", "shell", {}),
        }
        session.parked.update(calls)
        try:
            delivered = registry._deliver(
                session, [("call_a", "content-a"), ("call_b", "content-b")]
            )
        finally:
            registry.close()
            cleanup_run(run)
        assert delivered is True
        assert session.parked == {}
        # Reading one file must not hand the other tool its sibling's output:
        # both calls used to receive the last result in the batch.
        assert calls["call_a"].result == "content-a"
        assert calls["call_b"].result == "content-b"

    def test_partial_answer_keeps_the_batch_parked(self):
        registry = ToolBridgeRegistry(endpoint="http://127.0.0.1:1")
        try:
            with tempfile.TemporaryDirectory(prefix="gw-par-part-") as directory:
                run = prepare_run(TOOLS, root=directory)
            session = _Session("parallel-part", run, "tools-digest", "opencode")
            session.state = "parked"
            session.process = mock.Mock(poll=lambda: None)
            session.parked["call_a"] = ParkedCall("call_a", "read", {})
            session.parked["call_b"] = ParkedCall("call_b", "shell", {})
            try:
                assert registry._deliver(session, [("call_a", "only-a")]) is False
            finally:
                cleanup_run(run)
        finally:
            registry.close()
        assert set(session.parked) == {"call_a", "call_b"}
        assert session.parked["call_a"].result is None


class OpenCodeInvocationTests(unittest.TestCase):
    def test_opencode_bridge_argv_does_not_use_custom_agent(self):
        with tempfile.TemporaryDirectory(prefix="gw-oc-inv-") as directory:
            registry = ToolBridgeRegistry(endpoint="http://127.0.0.1:1")
            run = prepare_run(TOOLS, root=directory)
            session = _Session("argv-test", run, "tools-digest", "opencode")
            try:
                body = {
                    "messages": [{"role": "user", "content": "do work"}],
                    "tools": TOOLS,
                }
                prompt = registry._prompt(body, "opencode", session, False)
                argv = registry._argv(session, "opencode", "opencode", "stub-model")
            finally:
                registry.close()
                cleanup_run(run)
            assert "--agent" not in argv
            # The prompt travels on stdin, not as an argv element.
            assert prompt not in argv
            assert BRIDGE_INSTRUCTIONS in prompt
            assert "write_file" in prompt

    def test_codex_bridge_argv_keeps_the_sandbox_and_drops_no_prompt(self):
        with tempfile.TemporaryDirectory(prefix="gw-cx-inv-") as directory:
            registry = ToolBridgeRegistry(endpoint="http://127.0.0.1:1")
            run = prepare_run(TOOLS, root=directory)
            session = _Session("argv-cx", run, "tools-digest", "codex")
            try:
                argv = registry._argv(session, "codex", "codex", "stub-model")
            finally:
                registry.close()
                cleanup_run(run)
            assert "read-only" in argv
            # The update check is disabled in the deploy-managed config.toml.
            assert "check_for_update_on_startup=false" not in argv

    def test_opencode_config_restricts_default_agent_to_bridge(self):
        with tempfile.TemporaryDirectory(prefix="gw-oc-config-") as directory:
            run = prepare_run(TOOLS, root=directory)
            try:
                config = opencode_config(run, "http://127.0.0.1:8790", 600)
            finally:
                cleanup_run(run)
            assert "agent" not in config
            assert config["permission"] == dict.fromkeys(DENIED_OPENCODE_TOOLS, "deny")
            assert "gwbridge" in config["mcp"]


class BridgeRequestGuardTests(unittest.TestCase):
    def test_loopback_detection(self):
        assert is_loopback("127.0.0.1")
        assert is_loopback("::1")
        assert not is_loopback("10.0.0.5")

    def test_non_loopback_peer_is_refused(self):
        class Registry:
            def answer(self, *args, **kwargs):
                raise AssertionError("must not be reached")

        server = type("Server", (), {"tool_bridge": Registry()})()
        status, result = handle_bridge_call(server, {"session": "x"}, ("10.0.0.5", 1))
        assert status == 403
        assert result["isError"]

    def test_missing_registry_is_refused(self):
        server = type("Server", (), {"tool_bridge": None})()
        status, _ = handle_bridge_call(server, {}, ("127.0.0.1", 1))
        assert status == 403


EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "oldText": {"type": "string"},
                    "newText": {"type": "string"},
                },
                "required": ["oldText", "newText"],
            },
        },
    },
    "required": ["path", "edits"],
}


class ToolArgumentCheckTests(unittest.TestCase):
    def test_pi_edit_arguments_pass(self) -> None:
        valid, error = _check_argument_types(
            {"path": "/a", "edits": [{"oldText": "x", "newText": "y"}]}, EDIT_SCHEMA
        )
        assert valid, error

    def test_missing_required_array_is_rejected(self) -> None:
        valid, error = _check_argument_types({"path": "/a"}, EDIT_SCHEMA)
        assert not valid
        assert "edits" in error

    def test_empty_array_is_rejected(self) -> None:
        valid, error = _check_argument_types({"path": "/a", "edits": []}, EDIT_SCHEMA)
        assert not valid
        assert "must not be empty" in error

    def test_empty_required_string_is_rejected(self) -> None:
        valid, error = _check_argument_types(
            {"path": "  ", "edits": [{"oldText": "x", "newText": "y"}]}, EDIT_SCHEMA
        )
        assert not valid
        assert "path" in error

    def test_non_boolean_flag_is_rejected(self) -> None:
        schema = {
            "type": "object",
            "properties": {"allowMultiple": {"type": "boolean"}},
        }
        valid, error = _check_argument_types({"allowMultiple": "yes"}, schema)
        assert not valid
        assert "must be a boolean" in error

    def test_wrong_item_type_names_its_index(self) -> None:
        valid, error = _check_argument_types(
            {"path": "/a", "edits": [{"oldText": 1, "newText": "y"}]}, EDIT_SCHEMA
        )
        assert not valid
        assert "edits[0]" in error
        assert "oldText" in error

    def test_schema_without_properties_is_permissive(self) -> None:
        valid, _ = _check_argument_types({"anything": 1}, {"type": "object"})
        assert valid


class ToolNameTests(unittest.TestCase):
    def test_sanitises_names_and_resolves_collisions(self):
        tools = [
            {"function": {"name": "write file"}},
            {"function": {"name": "write-file"}},
            {"function": {"name": "read.file"}},
        ]
        mcp_tools, names = build_tools(tools)
        assert [tool["name"] for tool in mcp_tools] == [
            "write_file",
            "write_file_2",
            "read_file",
        ]
        assert names == {
            "write_file": "write file",
            "write_file_2": "write-file",
            "read_file": "read.file",
        }
        assert mcp_tools[0]["inputSchema"] == {"type": "object", "properties": {}}


if __name__ == "__main__":
    sys.exit(unittest.main())
