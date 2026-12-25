import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SERVER = str(
    Path(__file__).resolve().parent.parent
    / "src"
    / "headless"
    / "mcp_bridge"
    / "server.py"
)

TOOLS = {
    "tools": [
        {
            "name": "Bash",
            "description": "run a command",
            "inputSchema": {"type": "object", "properties": {}},
        }
    ]
}


class GatewayStub(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.server.calls.append(json.loads(self.rfile.read(length)))
        body = json.dumps(
            {"content": [{"type": "text", "text": "pwd=/work"}], "isError": False}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


class McpServerTests(unittest.TestCase):
    def setUp(self):
        self.gateway = ThreadingHTTPServer(("127.0.0.1", 0), GatewayStub)
        self.gateway.calls = []
        thread = threading.Thread(
            target=lambda: self.gateway.serve_forever(poll_interval=0.05),
            daemon=True,
        )
        thread.start()
        self.addCleanup(self.gateway.server_close)
        self.addCleanup(self.gateway.shutdown)
        directory = tempfile.mkdtemp(prefix="gw-tools-")
        self.tools_file = str(Path(directory) / "tools.json")
        with Path(self.tools_file).open("w", encoding="utf-8") as handle:
            json.dump(TOOLS, handle)
        env = {
            **os.environ,
            "GW_BRIDGE_ENDPOINT": f"http://127.0.0.1:{self.gateway.server_port}",
            "GW_BRIDGE_SESSION": "s1",
            "GW_BRIDGE_TOKEN": "t1",
            "GW_BRIDGE_TOOLS_FILE": self.tools_file,
            "GW_BRIDGE_HTTP_TIMEOUT_SECONDS": "5",
        }
        self.process = subprocess.Popen(  # noqa: S603 - fixed argv, test child
            [sys.executable, SERVER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self.addCleanup(self._stop)

    def _stop(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.communicate(timeout=5)

    def send(self, message):
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()
        return json.loads(self.process.stdout.readline())

    def test_initialize_list_and_blocking_call(self):
        init = self.send(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        )
        assert init["result"]["serverInfo"]["name"] == "gwbridge"
        self.process.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        self.process.stdin.flush()
        listed = self.send(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        )
        assert [tool["name"] for tool in listed["result"]["tools"]] == ["Bash"]
        call = self.send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "Bash", "arguments": {"command": "pwd"}},
            }
        )
        assert call["result"]["content"][0]["text"] == "pwd=/work"
        assert not call["result"]["isError"]
        assert self.gateway.calls[0]["session"] == "s1"
        assert self.gateway.calls[0]["token"] == "t1"  # noqa: S105 - test fixture
        assert self.gateway.calls[0]["name"] == "Bash"

    def test_unknown_method_gets_an_empty_result(self):
        reply = self.send(
            {"jsonrpc": "2.0", "id": 9, "method": "resources/list", "params": {}}
        )
        assert reply == {"jsonrpc": "2.0", "id": 9, "result": {}}


if __name__ == "__main__":
    unittest.main()
