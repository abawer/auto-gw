import json
import sqlite3
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from opencode_bridge import BridgeServer, Handler, load_excluded_models


class OpenCodeStub(BaseHTTPRequestHandler):
    status = 200
    calls = []

    def do_POST(self):
        length = int(self.headers.get("content-length", "0"))
        body = json.loads(self.rfile.read(length))
        self.calls.append((dict(self.headers), body))
        if body.get("stream"):
            data = b"data: first\n\ndata: second\n\n"
            content_type = "text/event-stream"
        else:
            data = json.dumps(
                {
                    "id": "chatcmpl-opencode",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "OK"},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode()
            content_type = "application/json"
        self.send_response(self.status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


class OpenCodeBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OpenCodeStub.calls = []
        cls.stub = ThreadingHTTPServer(("127.0.0.1", 0), OpenCodeStub)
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
                ("opencode", 1, 1, json.dumps({"type": "api", "key": "opencode-api-test"})),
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

    def post(self, payload, key="bridge-client-test", path="/opencode/v1/chat/completions"):
        request = Request(
            self.url + path,
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        return urlopen(request, timeout=5)

    def test_reads_model_blacklist_from_config_file(self):
        blacklist_path = Path(self.temp.name) / "blacklist.json"
        blacklist_path.write_text(json.dumps({"models": ["Nemotron"]}))
        self.assertEqual(load_excluded_models(blacklist_path), ["nemotron"])

    def test_routes_opencode_model_using_saved_key_and_session(self):
        response = self.post(
            {
                "model": "big-pickle",
                "messages": [{"role": "user", "content": "Reply OK"}],
                "store": True,
            }
        )
        result = json.loads(response.read())
        self.assertEqual(result["choices"][0]["message"]["content"], "OK")
        headers, body = OpenCodeStub.calls[-1]
        normalized_headers = {key.lower(): value for key, value in headers.items()}
        self.assertEqual(body["model"], "big-pickle")
        self.assertNotIn("store", body)
        self.assertEqual(normalized_headers["authorization"], "Bearer opencode-api-test")
        self.assertTrue(normalized_headers["x-opencode-session"])

    def test_prefers_opencode_go_credential(self):
        with sqlite3.connect(self.db_path) as db:
            db.execute(
                "INSERT INTO credential VALUES (?, ?, ?, ?)",
                ("opencode-go", 1, 2, json.dumps({"type": "key", "key": "opencode-go-key-test"})),
            )
        response = self.post(
            {"model": "big-pickle", "messages": [{"role": "user", "content": "Reply OK"}]}
        )
        self.assertEqual(json.loads(response.read())["choices"][0]["message"]["content"], "OK")
        headers, _ = OpenCodeStub.calls[-1]
        normalized_headers = {key.lower(): value for key, value in headers.items()}
        self.assertEqual(normalized_headers["authorization"], "Bearer opencode-go-key-test")

    def test_rejects_excluded_opencode_model(self):
        self.server.excluded_models = ["nemotron"]
        with self.assertRaises(HTTPError) as error:
            self.post({"model": "nemotron-model", "messages": []})
        self.assertEqual(error.exception.code, 404)

    def test_rejects_unauthorized_requests_and_old_route(self):
        with self.assertRaises(HTTPError) as error:
            self.post({"model": "big-pickle", "messages": []}, key="wrong-key")
        self.assertEqual(error.exception.code, 401)

        with self.assertRaises(HTTPError) as error:
            self.post({"model": "auto", "messages": []}, path="/v1/chat/completions")
        self.assertEqual(error.exception.code, 404)

    def test_relays_sse_response_unchanged(self):
        response = self.post(
            {
                "model": "big-pickle",
                "messages": [{"role": "user", "content": "Reply OK"}],
                "stream": True,
            }
        )
        self.assertEqual(response.headers["Content-Type"], "text/event-stream")
        self.assertEqual(response.read(), b"data: first\n\ndata: second\n\n")

    def test_health_requires_an_active_opencode_credential(self):
        with urlopen(self.url + "/healthz", timeout=5) as response:
            self.assertEqual(response.status, 200)
        with sqlite3.connect(self.db_path) as db:
            db.execute("UPDATE credential SET active = 0")
        with self.assertRaises(HTTPError) as error:
            urlopen(self.url + "/healthz", timeout=5)
        self.assertEqual(error.exception.code, 503)


if __name__ == "__main__":
    unittest.main()
