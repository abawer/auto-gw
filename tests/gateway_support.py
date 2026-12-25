import io
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.gateway.fallback_server import FallbackServer
from src.gateway.state_store import StateStore, set_store


class UpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        body = json.loads(raw) if raw else {}
        self.server.calls.append((self.path, body, dict(self.headers)))
        result = self.server.responder(body)
        self.send_response(result["status"])
        for name, value in result.get("headers", {}).items():
            self.send_header(name, value)
        chunks = result.get("chunks")
        if chunks is None:
            data = result.get("body", b"")
            if isinstance(data, str):
                data = data.encode()
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(f"{len(chunk):X}\r\n".encode())
            self.wfile.write(chunk)
            self.wfile.write(b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")

    def log_message(self, fmt, *args):
        pass


class GatewayTestCase(unittest.TestCase):
    def setUp(self):
        self.servers = []
        self.threads = []
        # Each test gets a fresh lazily-created in-memory store so state does
        # not leak between FallbackServer instances built in the same process.
        set_store(None)

    def tearDown(self):
        for server in self.servers:
            server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join(timeout=2)

    def start_server(self, server):
        thread = threading.Thread(
            target=lambda: server.serve_forever(poll_interval=0.05), daemon=True
        )
        thread.start()
        self.servers.append(server)
        self.threads.append(thread)
        return f"http://127.0.0.1:{server.server_port}"

    def start_upstream(self, responder):
        server = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
        server.responder = responder
        server.calls = []
        return self.start_server(server), server

    def start_gateway(self, providers, models=None):
        store = StateStore(":memory:")
        server = FallbackServer(("127.0.0.1", 0), providers, models, store=store)
        base_url = self.start_server(server)
        return server, base_url

    def request(self, base_url, path, payload=None, extra_headers=None):
        headers = dict(extra_headers or {})
        data = None
        if payload is not None:
            data = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
        request = Request(base_url + path, data=data, headers=headers)  # noqa: S310 - test-only local HTTP
        try:
            response = urlopen(request, timeout=10)  # noqa: S310 - test-only local HTTP
        except HTTPError as error:
            response = error
        return response.status, response.headers, response.read()


def wait_until(predicate, timeout=2.0, interval=0.02):
    """Poll predicate until it holds or timeout expires; return the result.

    Provider promotion and rotation-flag clearing happen after the response has
    been relayed, so a client can observe the settled queue slightly after it
    has the body. Tests that assert on that bookkeeping wait for it instead of
    reading the queue mid-transition.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def capture_prompt_stdin(prompts):
    """Return a `prompt_stdin` stand-in recording the prompt it was handed."""

    def _prompt_stdin(prompt):
        prompts.append(prompt)
        return io.StringIO(prompt)

    return _prompt_stdin


def fake_popen(stdout="", stderr="", returncode=0):
    process = mock.Mock()
    process.stdout = io.StringIO(stdout)
    process.stderr = io.StringIO(stderr)
    process.returncode = returncode
    process.wait.return_value = returncode
    process.kill.return_value = None
    return process
