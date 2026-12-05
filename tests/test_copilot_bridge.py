import json
import sqlite3
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from copilot_bridge import BridgeServer, Handler, load_excluded_models


class CopilotStub(BaseHTTPRequestHandler):
    response_status = 200
    opencode_status = 200
    auto_calls = []
    response_calls = []
    opencode_calls = []

    def do_POST(self):
        length = int(self.headers.get("content-length", "0"))
        body = json.loads(self.rfile.read(length))
        if self.path == "/auto":
            self.auto_calls.append((dict(self.headers), body))
            data = json.dumps(
                {
                    "session_token": "session-test-token",
                    "expires_at": 2000000000,
                    "selected_model": {"id": "copilot-chat-model"},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if self.path == "/chat/completions":
            self.opencode_calls.append((dict(self.headers), body))
            status = self.opencode_status
            data = (
                json.dumps({
                    "id": "chatcmpl-opencode",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                }).encode()
                if status == 200 else b'{"error":"limited"}'
            )
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.response_calls.append((dict(self.headers), body))
        status = self.response_status
        if status != 200:
            data = b'{"error":"limited"}'
        elif body.get("stream"):
            events = [
                ("response.created", {"response": {"id": "resp-test", "created_at": 123, "model": body["model"]}}),
                ("response.output_text.delta", {"delta": "OK"}),
                ("response.output_item.added", {
                    "output_index": 0,
                    "item": {"type": "function_call", "call_id": "call-1", "name": "lookup"},
                }),
                ("response.function_call_arguments.delta", {"output_index": 0, "delta": "{\"q\":"}),
                ("response.function_call_arguments.delta", {"output_index": 0, "delta": "\"x\"}"}),
                ("response.completed", {
                    "response": {
                        "id": "resp-test",
                        "created_at": 123,
                        "model": body["model"],
                        "usage": {"input_tokens": 2, "output_tokens": 3},
                    },
                }),
            ]
            data = "".join(
                f"event: {event}\ndata: {json.dumps(value)}\n\n"
                for event, value in events
            ).encode()
        else:
            data = json.dumps({
                "id": "resp-test",
                "object": "response",
                "created_at": 123,
                "model": body["model"],
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "OK"}]},
                ],
                "usage": {"input_tokens": 2, "output_tokens": 3},
            }).encode()
        self.send_response(status)
        self.send_header(
            "Content-Type",
            ("text/event-stream" if body.get("stream") else "application/json")
            if status == 200 else "application/json",
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        CopilotStub.auto_calls = []
        CopilotStub.response_calls = []
        CopilotStub.opencode_calls = []
        cls.stub = ThreadingHTTPServer(("127.0.0.1", 0), CopilotStub)
        cls.stub_thread = threading.Thread(target=cls.stub.serve_forever, daemon=True)
        cls.stub_thread.start()
        cls.stub_url = f"http://127.0.0.1:{cls.stub.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.stub.shutdown()
        cls.stub.server_close()
        cls.stub_thread.join(timeout=2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.temp.name) / "opencode.db")
        with sqlite3.connect(self.db_path) as db:
            db.execute(
                "CREATE TABLE credential (integration_id TEXT, active INTEGER, time_updated INTEGER, value TEXT)"
            )
            db.execute(
                "INSERT INTO credential VALUES (?, ?, ?, ?)",
                (
                    "github-copilot",
                    1,
                    1,
                    json.dumps(
                        {
                            "type": "oauth",
                            "access": "copilot-access-test",
                            "refresh": "copilot-refresh-test",
                            "metadata": {"apiEndpoint": self.stub_url},
                        }
                    ),
                ),
            )
        self.server = BridgeServer(
            ("127.0.0.1", 0),
            Handler,
            api_key="bridge-client-test",
            database_path=self.db_path,
            opencode_base_url=self.stub_url,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def post(self, payload, key="bridge-client-test"):
        return self.post_to("/v1/chat/completions", payload, key)

    def post_to(self, path, payload, key="bridge-client-test", extra_headers=None):
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        headers.update(extra_headers or {})
        request = Request(
            self.url + path,
            data=json.dumps(payload).encode(),
            headers=headers,
            method="POST",
        )
        return urlopen(request, timeout=5)

    def test_reads_model_blacklist_from_config_file(self):
        blacklist_path = Path(self.temp.name) / "blacklist.json"
        blacklist_path.write_text(json.dumps({"providers": ["github-copilot"], "models": ["Nemotron"]}))
        self.assertEqual(load_excluded_models(blacklist_path), ["nemotron"])

    def test_routes_opencode_model_using_saved_key_and_session(self):
        with sqlite3.connect(self.db_path) as db:
            db.execute(
                "INSERT INTO credential VALUES (?, ?, ?, ?)",
                ("opencode", 1, 2, json.dumps({"type": "api", "key": "opencode-api-test"})),
            )
        response = self.post_to(
            "/opencode/v1/chat/completions",
            {
                "model": "big-pickle",
                "messages": [{"role": "user", "content": "Reply OK"}],
            },
            extra_headers={"x-opencode-session": "session-test"},
        )
        result = json.loads(response.read())
        self.assertEqual(result["choices"][0]["message"]["content"], "OK")
        headers, body = CopilotStub.opencode_calls[-1]
        normalized_headers = {key.lower(): value for key, value in headers.items()}
        self.assertEqual(body["model"], "big-pickle")
        self.assertEqual(normalized_headers["authorization"], "Bearer opencode-api-test")
        self.assertEqual(normalized_headers["x-opencode-session"], "session-test")
        self.assertEqual(normalized_headers["user-agent"], "model-fallback-gateway/1.0")

    def test_routes_opencode_go_using_saved_key(self):
        with sqlite3.connect(self.db_path) as db:
            db.execute(
                "INSERT INTO credential VALUES (?, ?, ?, ?)",
                ("opencode-go", 1, 2, json.dumps({"type": "key", "key": "opencode-go-key-test"})),
            )
        response = self.post_to(
            "/opencode/v1/chat/completions",
            {
                "model": "big-pickle",
                "messages": [{"role": "user", "content": "Reply OK"}],
            },
        )
        result = json.loads(response.read())
        self.assertEqual(result["choices"][0]["message"]["content"], "OK")
        headers, _ = CopilotStub.opencode_calls[-1]
        normalized_headers = {key.lower(): value for key, value in headers.items()}
        self.assertEqual(normalized_headers["authorization"], "Bearer opencode-go-key-test")

    def test_rejects_excluded_opencode_model(self):
        self.server.excluded_models = ["nemotron"]
        with self.assertRaises(HTTPError) as error:
            self.post_to(
                "/opencode/v1/chat/completions",
                {"model": "nemotron-3.5-lightning-free", "messages": []},
            )
        self.assertEqual(error.exception.code, 404)

    def test_routes_responses_and_converts_stream_text_tools_and_usage(self):
        CopilotStub.response_status = 200
        response = self.post(
            {
                "model": "auto",
                "stream": True,
                "store": True,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "Reply OK"}]},
                    {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "call-prev",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{\"q\":\"old\"}"},
                        }],
                    },
                    {"role": "tool", "tool_call_id": "call-prev", "content": "done"},
                ],
                "tools": [{
                    "type": "function",
                    "function": {"name": "lookup", "parameters": {"type": "object"}},
                }],
            }
        )
        self.assertEqual(response.status, 200)
        self.assertTrue(response.headers.get("Content-Type").startswith("text/event-stream"))
        chunks = response.read().decode()
        self.assertIn('"content":"OK"', chunks)
        self.assertIn('"name":"lookup"', chunks)
        self.assertIn('"arguments":"{\\"q\\":"', chunks)
        self.assertIn('"finish_reason":"tool_calls"', chunks)
        self.assertIn('"total_tokens":5', chunks)
        self.assertTrue(chunks.endswith("data: [DONE]\n\n"))
        auto_headers, auto_body = CopilotStub.auto_calls[-1]
        self.assertEqual(auto_body, {"prompt": "Reply OK"})
        self.assertEqual(auto_headers["Authorization"], "Bearer copilot-refresh-test")
        response_headers, response_body = CopilotStub.response_calls[-1]
        self.assertEqual(response_body["model"], "copilot-chat-model")
        self.assertFalse(response_body["store"])
        self.assertEqual(response_body["input"][-2]["type"], "function_call")
        self.assertEqual(response_body["tools"][0]["name"], "lookup")
        self.assertEqual(response_headers["Authorization"], "Bearer copilot-refresh-test")
        self.assertEqual(response_headers["Copilot-Session-Token"], "session-test-token")
        self.assertEqual(
            {key.lower(): value for key, value in response_headers.items()}["x-github-api-version"],
            "2026-08-01",
        )

    def test_converts_non_streaming_response(self):
        CopilotStub.response_status = 200
        response = self.post({
            "model": "auto",
            "messages": [{"role": "user", "content": "Reply OK"}],
        })
        result = json.loads(response.read())
        self.assertEqual(result["choices"][0]["message"]["content"], "OK")
        self.assertEqual(result["usage"]["total_tokens"], 5)

    def test_propagates_rate_limit_for_gateway_fallback(self):
        CopilotStub.response_status = 429
        with self.assertRaises(HTTPError) as error:
            self.post({"model": "auto", "messages": [{"role": "user", "content": "Reply OK"}]})
        self.assertEqual(error.exception.code, 429)

    def test_excluded_auto_route_returns_not_found_for_gateway_fallback(self):
        self.server.excluded_models = ["copilot-chat"]
        with self.assertRaises(HTTPError) as error:
            self.post({"model": "auto", "messages": [{"role": "user", "content": "Reply OK"}]})
        self.assertEqual(error.exception.code, 404)
        self.server.excluded_models = []

    def test_rejects_bad_bridge_key(self):
        with self.assertRaises(HTTPError) as error:
            self.post({"model": "auto", "messages": []}, key="wrong")
        self.assertEqual(error.exception.code, 401)


if __name__ == "__main__":
    unittest.main()
