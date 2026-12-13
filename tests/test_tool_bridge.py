import json
import os
import stat
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from src.gateway.tool_bridge_handler import handle_bridge_call, is_loopback
from src.headless.mcp_bridge.config import build_tools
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
        self.command = os.path.join(self.directory, "stub-cli")
        Path(self.command).write_text(STUB_CLI, encoding="utf-8")
        os.chmod(self.command, os.stat(self.command).st_mode | stat.S_IEXEC)

    def start_gateway(self):
        providers = [
            {
                "name": "opencode-stub",
                "providerFamily": "opencode",
                "providerCooldownSeconds": 0,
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
        self.assertEqual(status, 200)
        reply = json.loads(body)
        call = reply["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "write_file")
        self.assertEqual(reply["choices"][0]["finish_reason"], "tool_calls")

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
        self.assertEqual(status, 200)
        reply = json.loads(body)
        message = reply["choices"][0]["message"]
        self.assertEqual(message["content"], "RESULT=saved note.txt")
        self.assertIsNone(message.get("tool_calls"))
        self.assertIsNotNone(server.tool_bridge)

    def test_unknown_tool_result_fails_closed_and_does_not_hang(self):
        _, gateway_url = self.start_gateway()
        first = {
            "model": "auto",
            "messages": [{"role": "user", "content": "write note.txt"}],
            "tools": TOOLS,
        }
        status, _, body = self.request(gateway_url + "/v1", "/chat/completions", first)
        self.assertEqual(status, 200)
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
            self.assertNotIn("RESULT=", message.get("content") or "")
        else:
            self.assertGreaterEqual(status, 400)


class BridgeRequestGuardTests(unittest.TestCase):
    def test_loopback_detection(self):
        self.assertTrue(is_loopback("127.0.0.1"))
        self.assertTrue(is_loopback("::1"))
        self.assertFalse(is_loopback("10.0.0.5"))

    def test_non_loopback_peer_is_refused(self):
        class Registry:
            def answer(self, *args, **kwargs):
                raise AssertionError("must not be reached")

        server = type("Server", (), {"tool_bridge": Registry()})()
        status, result = handle_bridge_call(server, {"session": "x"}, ("10.0.0.5", 1))
        self.assertEqual(status, 403)
        self.assertTrue(result["isError"])

    def test_missing_registry_is_refused(self):
        server = type("Server", (), {"tool_bridge": None})()
        status, _ = handle_bridge_call(server, {}, ("127.0.0.1", 1))
        self.assertEqual(status, 403)


class ToolNameTests(unittest.TestCase):
    def test_sanitises_names_and_resolves_collisions(self):
        tools = [
            {"function": {"name": "write file"}},
            {"function": {"name": "write-file"}},
            {"function": {"name": "read.file"}},
        ]
        mcp_tools, names = build_tools(tools)
        self.assertEqual(
            [tool["name"] for tool in mcp_tools],
            ["write_file", "write_file_2", "read_file"],
        )
        self.assertEqual(
            names,
            {
                "write_file": "write file",
                "write_file_2": "write-file",
                "read_file": "read.file",
            },
        )
        self.assertEqual(
            mcp_tools[0]["inputSchema"], {"type": "object", "properties": {}}
        )


if __name__ == "__main__":
    sys.exit(unittest.main())
