import io
import json
import os
import stat
import subprocess
import sys
import time
from http.client import HTTPConnection
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from server import (
    FallbackServer,
    ProviderAdapter,
    ThoughtSignatureCache,
    configured_models,
    configured_open_code_models,
    configured_providers,
    get_signature_cache,
    read_blacklist,
    reset_signature_cache_for_tests,
)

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


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.servers = []
        self.threads = []

    def tearDown(self):
        for server in self.servers:
            server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join(timeout=2)

    def start_server(self, server):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.servers.append(server)
        self.threads.append(thread)
        return "http://127.0.0.1:{}".format(server.server_port)

    def start_upstream(self, responder):
        server = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
        server.responder = responder
        server.calls = []
        return self.start_server(server), server

    def start_gateway(self, providers, models=None):
        server = FallbackServer(("127.0.0.1", 0), providers, models)
        base_url = self.start_server(server)
        return server, base_url

    def request(self, base_url, path, payload=None, extra_headers=None):
        headers = dict(extra_headers or {})
        data = None
        if payload is not None:
            data = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
        request = Request(base_url + path, data=data, headers=headers)
        try:
            response = urlopen(request, timeout=10)
        except HTTPError as error:
            response = error
        return response.status, response.headers, response.read()

    def test_reads_blacklist_and_filters_open_code_model_families(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "blacklist.json"
            path.write_text(json.dumps({"models": ["Nemotron"]}))
            self.assertEqual(
                read_blacklist(path),
                {"models": ["nemotron"]},
            )
        self.assertEqual(
            configured_open_code_models(
                "deepseek-v4.1-flash-free,nemotron-3.5-lightning-free,Big-Pickle",
                "nemotron",
            ),
            ["deepseek-v4.1-flash-free", "Big-Pickle"],
        )
        with self.assertRaisesRegex(ValueError, "valid model IDs"):
            configured_open_code_models("big-pickle,big-pickle", ["nemotron"])

    def test_orders_open_code_candidates_before_native_and_proxy_providers(self):
        environ = {
            "OPENCODE_API_KEY": "test-opencode-key",
            "GEMINI_API_KEY": "test-gemini-key",
            "FREEBUFF_API_KEY": "test-freebuff-key",
            "OPENCODE_MODELS": "big-pickle,nemotron-test",
        }
        providers = configured_providers(
            {"models": ["nemotron"]},
            environ,
        )
        self.assertEqual(
            [provider["name"] for provider in providers],
            [
                "opencode-big-pickle",
                "google-native",
                "gemini-proxy",
                "g4f",
                "freebuff",
            ],
        )
        self.assertEqual(providers[0]["baseUrl"], "https://opencode.ai/inference/openai/v1")
        self.assertEqual(providers[0]["apiKey"], "test-opencode-key")
        self.assertTrue(providers[0]["forwardOpenCodeSession"])
        self.assertFalse(providers[0]["opencodeHeadless"])
        self.assertTrue(providers[1]["addMissingGoogleThoughtSignatures"])
        self.assertIn(400, providers[0]["retryStatuses"])
        self.assertIn(402, providers[0]["retryStatuses"])
        provider_urls = {
            provider["name"]: provider["baseUrl"]
            for provider in providers
            if provider["name"] in {"gemini-proxy", "g4f", "freebuff"}
        }
        self.assertEqual(
            provider_urls,
            {
                "gemini-proxy": "http://127.0.0.1:8085/v1",
                "g4f": "http://127.0.0.1:1337/v1",
                "freebuff": "http://127.0.0.1:8787/v1",
            },
        )
        for provider in providers:
            self.assertTrue(provider.get("retryOnNetworkError"))
            self.assertIn(502, provider.get("retryStatuses", []))
            self.assertIn(503, provider.get("retryStatuses", []))
        self.assertEqual(configured_models("auto"), ["auto"])

    def test_uses_headless_opencode_mode_when_api_key_is_missing(self):
        environ = {
            "GEMINI_API_KEY": "test-gemini-key",
            "FREEBUFF_API_KEY": "test-freebuff-key",
            "OPENCODE_MODELS": "big-pickle",
        }
        providers = configured_providers({"models": []}, environ)
        self.assertTrue(providers[0]["opencodeHeadless"])
        self.assertNotIn("apiKey", providers[0])

    def _fake_popen(self, stdout="", stderr="", returncode=0):
        proc = mock.Mock()
        proc.stdout = io.StringIO(stdout)
        proc.stderr = io.StringIO(stderr)
        proc.returncode = returncode
        proc.wait.return_value = returncode
        proc.kill.return_value = None
        return proc

    def test_headless_opencode_adapter_uses_cli_and_returns_openai_response(self):
        payload = {"model": "auto", "messages": [{"role": "user", "content": "Reply with exactly: pong"}]}
        adapter = ProviderAdapter({
            "name": "opencode-big-pickle",
            "model": "big-pickle",
            "opencodeHeadless": True,
            "opencodeCommand": "opencode",
            "retryStatuses": [429, 502, 503],
            "retryOnNetworkError": True,
        })

        fake = self._fake_popen(stdout='{"type":"text","part":{"type":"text","text":"pong"}}\n')
        with mock.patch("server.subprocess.Popen", return_value=fake) as popen:
            result = adapter.execute(payload, {"Accept": "application/json"}, time.monotonic() + 10, session_id="s1", session_key="hdr:s1")

        self.assertEqual(result["kind"], "success")
        self.assertEqual(result["status"], 200)
        body = json.loads(result["body"])
        self.assertEqual(body["choices"][0]["message"]["content"], "pong")
        self.assertEqual(body["model"], "big-pickle")
        cmd = popen.call_args.args[0]
        self.assertEqual(cmd[:5], ["opencode", "run", "--format", "json", "--model"])
        self.assertEqual(cmd[5], "opencode/big-pickle")
        self.assertIn("--print-logs", cmd)
        self.assertIn("USER:", cmd[-1])
        self.assertIn("pong", cmd[-1])

    def test_headless_opencode_adapter_streams_sse_when_requested(self):
        payload = {"model": "auto", "stream": True, "messages": [{"role": "user", "content": "Reply with exactly: pong"}]}
        adapter = ProviderAdapter({
            "name": "opencode-big-pickle",
            "model": "big-pickle",
            "opencodeHeadless": True,
            "opencodeCommand": "opencode",
        })
        fake = self._fake_popen(stdout='{"type":"text","part":{"type":"text","text":"pong"}}\n')
        with mock.patch("server.subprocess.Popen", return_value=fake):
            result = adapter.execute(payload, {}, time.monotonic() + 10, session_id="s1", session_key="hdr:s1")
        self.assertEqual(result["status"], 200)
        self.assertIn("text/event-stream", result["headers"]["Content-Type"])
        body = result["body"].decode()
        self.assertIn('"delta":{"role":"assistant","content":"pong"}', body)
        self.assertIn('"finish_reason":"stop"', body)
        self.assertTrue(body.rstrip().endswith("data: [DONE]"))

    def test_headless_opencode_adapter_retries_on_cli_failure(self):
        payload = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
        adapter = ProviderAdapter({
            "name": "opencode-big-pickle",
            "model": "big-pickle",
            "opencodeHeadless": True,
            "opencodeCommand": "opencode",
            "retryStatuses": [429, 502, 503],
            "retryOnNetworkError": True,
        })
        fake = self._fake_popen(returncode=1, stdout='{"type":"error","error":{"message":"rate limit"}}\n')
        with mock.patch("server.subprocess.Popen", return_value=fake):
            result = adapter.execute(payload, {}, time.monotonic() + 10, session_id="s1", session_key="hdr:s1")
        self.assertEqual(result["kind"], "retry")
        self.assertEqual(result["status"], 429)

    def test_headless_opencode_kills_hanging_cli_on_stderr_quota_error_and_falls_back(self):
        with TemporaryDirectory() as directory:
            fake_cli = Path(directory) / "opencode"
            fake_cli.write_text(
                f"#!{sys.executable}\n"
                "import sys, time\n"
                "sys.stderr.write('timestamp=2026-12-06T14:36:28Z level=ERROR run=1 message=\"stream error\" small=false agent=build error.error=\"AI_APICallError: Free usage limit reached.\"\\n')\n"
                "sys.stderr.flush()\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            os.chmod(fake_cli, os.stat(fake_cli).st_mode | stat.S_IEXEC)

            backup_url, backup = self.start_upstream(
                lambda payload: {"status": 200, "body": b'{"choices":[{"message":{"role":"assistant","content":"from-backup"}}]}'}
            )
            server, gateway_url = self.start_gateway([
                {
                    "name": "opencode-big-pickle",
                    "model": "big-pickle",
                    "opencodeHeadless": True,
                    "opencodeCommand": str(fake_cli),
                    "headlessTimeoutSeconds": 30,
                    "headlessCooldownSeconds": 60,
                    "retryStatuses": [429, 502, 503],
                    "retryOnNetworkError": True,
                },
                {
                    "name": "opencode-second",
                    "model": "second-free",
                    "opencodeHeadless": True,
                    "opencodeCommand": str(fake_cli),
                    "headlessTimeoutSeconds": 30,
                    "headlessCooldownSeconds": 60,
                    "retryStatuses": [429, 502, 503],
                    "retryOnNetworkError": True,
                },
                {
                    "name": "google-native",
                    "baseUrl": backup_url + "/v1",
                    "model": "gemini-3.5-flash-lite",
                },
            ])
            started = time.monotonic()
            status, headers, body = self.request(
                gateway_url + "/v1",
                "/chat/completions",
                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            elapsed = time.monotonic() - started
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("X-Fallback-Provider"), "google-native")
            self.assertIn(b"from-backup", body)
            self.assertLess(elapsed, 5.0)
            self.assertEqual(len(backup.calls), 1)
            self.assertTrue(server.provider_snapshot()[1].in_cooldown())
            self.assertTrue(server.provider_snapshot()[2].in_cooldown())

    def test_headless_budget_skips_remaining_headless_models_for_fallback(self):
        with TemporaryDirectory() as directory:
            fake_cli = Path(directory) / "opencode"
            fake_cli.write_text(
                f"#!{sys.executable}\n"
                "import time\n"
                "time.sleep(5)\n",
                encoding="utf-8",
            )
            os.chmod(fake_cli, os.stat(fake_cli).st_mode | stat.S_IEXEC)

            backup_url, backup = self.start_upstream(
                lambda payload: {"status": 200, "body": b'{"ok":"backup"}'}
            )
            server = FallbackServer(
                ("127.0.0.1", 0),
                [
                    {
                        "name": "opencode-1",
                        "model": "m1",
                        "opencodeHeadless": True,
                        "opencodeCommand": str(fake_cli),
                        "headlessTimeoutSeconds": 0.25,
                        "retryStatuses": [429, 502, 503],
                        "retryOnNetworkError": True,
                    },
                    {
                        "name": "opencode-2",
                        "model": "m2",
                        "opencodeHeadless": True,
                        "opencodeCommand": str(fake_cli),
                        "headlessTimeoutSeconds": 0.25,
                        "retryStatuses": [429, 502, 503],
                        "retryOnNetworkError": True,
                    },
                    {
                        "name": "google-native",
                        "baseUrl": backup_url + "/v1",
                        "model": "gemini-3.5-flash-lite",
                    },
                ],
                headless_budget_seconds=0.2,
            )
            gateway_url = self.start_server(server)
            started = time.monotonic()
            status, headers, body = self.request(
                gateway_url + "/v1",
                "/chat/completions",
                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            elapsed = time.monotonic() - started
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("X-Fallback-Provider"), "google-native")
            self.assertEqual(body, b'{"ok":"backup"}')
            self.assertLess(elapsed, 2.0)
            self.assertEqual(len(backup.calls), 1)

    def test_streams_sse_chunks_incrementally_without_waiting_for_eof(self):
        first_chunk_sent = threading.Event()
        release_stream = threading.Event()

        class SlowSSEHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                chunk1 = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                self.wfile.write(f"{len(chunk1):X}\r\n".encode() + chunk1 + b"\r\n")
                self.wfile.flush()
                first_chunk_sent.set()
                release_stream.wait(timeout=5)
                chunk2 = b"data: [DONE]\n\n"
                self.wfile.write(f"{len(chunk2):X}\r\n".encode() + chunk2 + b"\r\n0\r\n\r\n")
                self.wfile.flush()

            def log_message(self, fmt, *args):
                pass

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), SlowSSEHandler)
        upstream_url = self.start_server(upstream)
        _, gateway_url = self.start_gateway([
            {"name": "sse", "baseUrl": upstream_url + "/v1", "model": "m1"},
        ])
        req = Request(
            gateway_url + "/v1/chat/completions",
            data=json.dumps({"model": "auto", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        resp = urlopen(req, timeout=5)
        try:
            self.assertTrue(first_chunk_sent.wait(timeout=2))
            first_bytes = resp.read1(4096)
            self.assertIn(b'"content":"hi"', first_bytes)
        finally:
            release_stream.set()
            resp.read()
            resp.close()


    def test_falls_through_provider_order_and_streams_sse(self):
        calls = []

        def responder(name, status, body=b"", headers=None, chunks=None):
            def respond(payload):
                calls.append(name)
                result = {"status": status, "body": body, "headers": headers or {}}
                if chunks is not None:
                    result["chunks"] = chunks
                return result
            return respond

        opencode_url, opencode = self.start_upstream(
            responder("opencode", 429, b'{"error":"limited"}')
        )
        native_url, native = self.start_upstream(
            responder("google-native", 429, b'{"error":"limited"}')
        )
        gemini_url, _ = self.start_upstream(
            responder("gemini-proxy", 404, b'{"error":"model retired"}')
        )
        g4f_url, _ = self.start_upstream(
            responder("g4f", 429, b'{"error":"limited"}')
        )
        freebuff_url, _ = self.start_upstream(
            responder(
                "freebuff",
                200,
                headers={"Content-Type": "text/event-stream"},
                chunks=[b"data: {\"choices\":[]}\n", b"\n"],
            )
        )
        providers = [
            {
                "name": "opencode-model",
                "baseUrl": opencode_url + "/v1",
                "model": "big-pickle",
                "retryStatuses": [400, 401, 402, 403, 404, 429],
                "retryOnNetworkError": True,
                "forwardOpenCodeSession": True,
                "forwardClientAuthorization": True,
            },
            {
                "name": "google-native",
                "baseUrl": native_url + "/v1",
                "model": "gemini-3.5-flash-lite",
                "apiKey": "native-test-key",
                "omitBodyFields": ["store"],
                "retryStatuses": [404, 429],
            },
            {"name": "gemini-proxy", "baseUrl": gemini_url + "/v1", "model": "gemini-auto"},
            {
                "name": "g4f",
                "baseUrl": g4f_url + "/v1",
                "model": "gemini-3.8-flash",
                "extraBody": {"provider": "Gemini"},
            },
            {
                "name": "freebuff",
                "baseUrl": freebuff_url + "/v1",
                "model": "Solar-Mini-4.5",
                "apiKey": "freebuff-test-key",
            },
        ]
        _, gateway_url = self.start_gateway(providers)
        status, headers, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "stream": True,
                "store": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
            extra_headers={
                "Authorization": "Bearer client-oc-token",
                "X-OpenCode-Session": "client-session-123",
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"), "text/event-stream")
        self.assertEqual(body, b"data: {\"choices\":[]}\n\n")
        self.assertEqual(calls, ["opencode", "google-native", "gemini-proxy", "g4f", "freebuff"])
        self.assertEqual(opencode.calls[0][1]["model"], "big-pickle")
        self.assertEqual(opencode.calls[0][2]["Authorization"], "Bearer client-oc-token")
        open_code_headers = {key.lower(): value for key, value in opencode.calls[0][2].items()}
        self.assertEqual(open_code_headers.get("x-opencode-session"), "client-session-123")
        self.assertEqual(native.calls[0][1]["model"], "gemini-3.5-flash-lite")
        self.assertNotIn("store", native.calls[0][1])
        self.assertEqual(native.calls[0][2]["Authorization"], "Bearer native-test-key")

    def test_forwards_client_authorization_only_to_opencode_providers(self):
        seen = {}

        def opencode(payload):
            return {"status": 429, "body": b'{"error":"limited"}'}

        def native(payload):
            return {"status": 200, "body": b"ok"}

        opencode_url, opencode_up = self.start_upstream(opencode)
        native_url, native_up = self.start_upstream(native)
        # capture headers
        orig = opencode_up.calls
        _, gateway_url = self.start_gateway([
            {
                "name": "opencode-model",
                "baseUrl": opencode_url + "/v1",
                "model": "big-pickle",
                "retryStatuses": [429],
                "forwardOpenCodeSession": True,
                "forwardClientAuthorization": True,
            },
            {
                "name": "google-native",
                "baseUrl": native_url + "/v1",
                "model": "gemini-3.5-flash-lite",
                "apiKey": "server-gemini-key",
                "retryStatuses": [429],
            },
        ])

        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            extra_headers={"Authorization": "Bearer client-secret", "X-OpenCode-Session": "ses-1"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body, b"ok")
        oc_headers = {k.lower(): v for k, v in opencode_up.calls[0][2].items()}
        native_headers = {k.lower(): v for k, v in native_up.calls[0][2].items()}
        self.assertEqual(oc_headers.get("authorization"), "Bearer client-secret")
        self.assertEqual(oc_headers.get("x-opencode-session"), "ses-1")
        self.assertEqual(native_headers.get("authorization"), "Bearer server-gemini-key")
        self.assertNotEqual(native_headers.get("authorization"), "Bearer client-secret")


    def test_falls_through_when_provider_is_unreachable(self):
        unavailable = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
        unavailable_url = "http://127.0.0.1:{}".format(unavailable.server_port)
        unavailable.server_close()
        backup_url, backup = self.start_upstream(
            lambda payload: {"status": 200, "body": b"ok"}
        )
        _, gateway_url = self.start_gateway([
            {
                "name": "unavailable",
                "baseUrl": unavailable_url + "/v1",
                "model": "auto",
                "retryOnNetworkError": True,
            },
            {"name": "backup", "baseUrl": backup_url + "/v1", "model": "backup"},
        ])
        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": []},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body, b"ok")
        self.assertEqual(len(backup.calls), 1)

    def test_adds_google_validator_signature_for_tool_call_history(self):
        first_url, first = self.start_upstream(
            lambda payload: {"status": 429, "body": b"limited"}
        )
        native_url, native = self.start_upstream(
            lambda payload: {"status": 200, "body": b"native"}
        )
        _, gateway_url = self.start_gateway([
            {
                "name": "first",
                "baseUrl": first_url + "/v1",
                "model": "first-model",
                "retryStatuses": [429],
            },
            {
                "name": "google-native",
                "baseUrl": native_url + "/v1",
                "model": "gemini",
                "addMissingGoogleThoughtSignatures": True,
            },
        ])

        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "bash", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "done"},
                ],
            },
        )

        self.assertEqual(status, 200)
        self.assertEqual(body, b"native")
        first_tool_call = first.calls[0][1]["messages"][0]["tool_calls"][0]
        self.assertNotIn("extra_content", first_tool_call)
        google_tool_call = native.calls[0][1]["messages"][0]["tool_calls"][0]
        self.assertEqual(
            google_tool_call["extra_content"]["google"]["thought_signature"],
            "skip_thought_signature_validator",
        )

    def test_preserves_existing_google_thought_signature(self):
        native_url, native = self.start_upstream(
            lambda payload: {"status": 200, "body": b"native"}
        )
        _, gateway_url = self.start_gateway([
            {
                "name": "google-native",
                "baseUrl": native_url + "/v1",
                "model": "gemini",
                "addMissingGoogleThoughtSignatures": True,
            },
        ])

        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "bash", "arguments": "{}"},
                                "extra_content": {
                                    "google": {"thought_signature": "signature"}
                                },
                            }
                        ],
                    }
                ],
            },
        )

        self.assertEqual(status, 200)
        self.assertEqual(body, b"native")
        self.assertEqual(len(native.calls), 1)
        self.assertEqual(
            native.calls[0][1]["messages"][0]["tool_calls"][0]["extra_content"][
                "google"
            ]["thought_signature"],
            "signature",
        )

    def test_does_not_retry_non_retryable_status(self):
        first_url, _ = self.start_upstream(
            lambda payload: {"status": 503, "body": b'{"error":"unavailable"}'}
        )
        backup_url, backup = self.start_upstream(
            lambda payload: {"status": 200, "body": b"unexpected"}
        )
        _, gateway_url = self.start_gateway([
            {"baseUrl": first_url + "/v1", "model": "primary"},
            {"baseUrl": backup_url + "/v1", "model": "backup"},
        ])
        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": []},
        )
        self.assertEqual(status, 503)
        self.assertEqual(body, b'{"error":"unavailable"}')
        self.assertEqual(backup.calls, [])

    def test_serves_without_client_auth_and_only_enabled_models(self):
        _, gateway_url = self.start_gateway(
            [{"baseUrl": "http://127.0.0.1:1/v1", "model": "unused"}],
            ["auto", "google/gemini-3.5-flash-lite"],
        )
        status, _, body = self.request(gateway_url + "/v1", "/models")
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertEqual([model["id"] for model in result["data"]], ["auto", "google/gemini-3.5-flash-lite"])
        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "opencode/nemotron-free", "messages": []},
        )
        self.assertEqual(status, 400)
        self.assertIn(b"not enabled", body)

    def test_rejects_malformed_and_oversized_requests(self):
        _, gateway_url = self.start_gateway(
            [{"baseUrl": "http://127.0.0.1:1/v1", "model": "unused"}]
        )
        request = Request(
            gateway_url + "/v1/chat/completions",
            data=b"not-json",
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(HTTPError) as malformed:
            urlopen(request, timeout=5)
        self.assertEqual(malformed.exception.code, 400)
        host, port = urlsplit(gateway_url).hostname, urlsplit(gateway_url).port
        connection = HTTPConnection(host, port, timeout=5)
        connection.putrequest("POST", "/v1/chat/completions")
        connection.putheader("Content-Type", "application/json")
        connection.putheader("Content-Length", str(20 * 1024 * 1024 + 1))
        connection.endheaders()
        too_large = connection.getresponse()
        self.assertEqual(too_large.status, 413)
        connection.close()

    def test_enforces_minimum_medium_reasoning_effort_for_all_providers(self):
        first_url, first = self.start_upstream(
            lambda payload: {"status": 429, "body": b"limited"}
        )
        second_url, second = self.start_upstream(
            lambda payload: {"status": 200, "body": b"ok"}
        )
        server, gateway_url = self.start_gateway([
            {"name": "first", "baseUrl": first_url + "/v1", "model": "m1", "retryStatuses": [429]},
            {"name": "second", "baseUrl": second_url + "/v1", "model": "m2"},
        ])
        # Keep deterministic order; this test validates payload shaping, not promotion.
        server.promote_provider = lambda index: None

        for requested, expected in [
            (None, "medium"),
            ("none", "medium"),
            ("minimal", "medium"),
            ("LOW", "medium"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
        ]:
            payload = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
            if requested is not None:
                payload["reasoning_effort"] = requested
            status, _, _ = self.request(gateway_url + "/v1", "/chat/completions", payload)
            self.assertEqual(status, 200)
            self.assertEqual(first.calls[-1][1]["reasoning_effort"], expected)
            self.assertEqual(second.calls[-1][1]["reasoning_effort"], expected)

    def test_caches_and_restores_google_thought_signatures_for_json_and_sse(self):
        sse_payloads = [
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_sse_1","type":"function","function":{"name":"bash"}}]}}]}\n\n',
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"extra_content":{"google":{"thought_signature":"sig_sse_real"}}}]}}]}\n\ndata: [DONE]\n\n',
        ]
        # Split chunks mid-line to verify incremental SSE parsing across TCP boundaries.
        split_point = len(sse_payloads[0]) // 2
        sse_chunks = [sse_payloads[0][:split_point], sse_payloads[0][split_point:], sse_payloads[1]]

        call_index = {"value": 0}

        def respond(payload):
            call_index["value"] += 1
            if call_index["value"] == 1:
                return {
                    "status": 200,
                    "headers": {"Content-Type": "application/json"},
                    "body": json.dumps({
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "tool_calls": [{
                                    "id": "call_json_1",
                                    "type": "function",
                                    "function": {"name": "bash", "arguments": "{}"},
                                    "extra_content": {"google": {"thought_signature": "sig_json_real"}},
                                }],
                            },
                        }],
                    }),
                }
            if call_index["value"] == 2:
                return {
                    "status": 200,
                    "headers": {"Content-Type": "text/event-stream"},
                    "chunks": sse_chunks,
                }
            return {"status": 200, "headers": {"Content-Type": "application/json"}, "body": b'{"ok":true}'}

        native_url, native = self.start_upstream(respond)
        _, gateway_url = self.start_gateway([
            {
                "name": "google-native",
                "baseUrl": native_url + "/v1",
                "model": "gemini-3.5-flash-lite",
                "addMissingGoogleThoughtSignatures": True,
            },
        ])

        # Turn 1 (non-streaming JSON) without explicit session header
        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "list files"}]},
        )
        self.assertEqual(status, 200)

        # Turn 2 (streaming SSE): client omitted extra_content -> gateway restores sig_json_real
        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "stream": True,
                "messages": [
                    {"role": "user", "content": "list files"},
                    {
                        "role": "assistant",
                        "tool_calls": [{"id": "call_json_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
                    },
                    {"role": "tool", "tool_call_id": "call_json_1", "content": "a.py"},
                ],
            },
        )
        self.assertEqual(status, 200)
        restored_json_sig = native.calls[1][1]["messages"][1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"]
        self.assertEqual(restored_json_sig, "sig_json_real")

        # Turn 3: client omitted extra_content for call_sse_1 -> gateway restores sig_sse_real
        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "messages": [
                    {"role": "user", "content": "list files"},
                    {
                        "role": "assistant",
                        "tool_calls": [{"id": "call_sse_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
                    },
                    {"role": "tool", "tool_call_id": "call_sse_1", "content": "done"},
                ],
            },
        )
        self.assertEqual(status, 200)
        restored_sse_sig = native.calls[2][1]["messages"][1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"]
        self.assertEqual(restored_sse_sig, "sig_sse_real")

    def test_flushes_thought_signature_cache_on_new_session_and_mid_session_fallback(self):
        native_mode = {"status": 200}

        def native_respond(payload):
            if native_mode["status"] != 200:
                return {"status": native_mode["status"], "body": b'{"error":"limited"}'}
            return {
                "status": 200,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps({
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "bash", "arguments": "{}"},
                                "extra_content": {"google": {"thought_signature": "sig_turn_1"}},
                            }],
                        },
                    }],
                }),
            }

        native_url, native = self.start_upstream(native_respond)
        backup_url, backup = self.start_upstream(
            lambda payload: {"status": 200, "body": b'{"choices":[{"message":{"role":"assistant","content":"backup"}}]}'}
        )
        gateway_server, gateway_url = self.start_gateway([
            {
                "name": "google-native",
                "baseUrl": native_url + "/v1",
                "model": "gemini-3.5-flash-lite",
                "addMissingGoogleThoughtSignatures": True,
                "retryStatuses": [429],
            },
            {
                "name": "freebuff",
                "baseUrl": backup_url + "/v1",
                "model": "Solar-Mini-4.5",
            },
        ])

        session_headers = {"X-OpenCode-Session": "session-alpha"}
        other_session_headers = {"X-OpenCode-Session": "session-beta"}

        # 1. Start session-alpha -> caches call_1 -> sig_turn_1
        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "start"}]},
            extra_headers=session_headers,
        )
        self.assertEqual(status, 200)

        # Isolated session-beta must not see session-alpha's cached signature
        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "messages": [
                    {"role": "user", "content": "start"},
                    {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                ],
            },
            extra_headers=other_session_headers,
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            native.calls[-1][1]["messages"][1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
            "skip_thought_signature_validator",
        )

        # 2. Mid-session fallback on session-alpha (google-native returns 429 -> freebuff serves 200)
        native_mode["status"] = 429
        status, headers, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "messages": [
                    {"role": "user", "content": "start"},
                    {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                ],
            },
            extra_headers=session_headers,
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("X-Fallback-Provider"), "freebuff")
        self.assertEqual(len(backup.calls), 1)
        # Note: google-native still received the cached sig_turn_1 before failing with 429,
        # and then freebuff succeeding flushed session-alpha's cache.
        self.assertEqual(
            native.calls[-1][1]["messages"][1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
            "sig_turn_1",
        )

        # 3. Subsequent turn on session-alpha back to google-native finds flushed cache -> validator marker.
        # After step 2, the successful freebuff response was promoted to index 0 by adaptive ordering.
        # Restore original order so this turn reaches google-native and validates cache invalidation.
        with gateway_server.providers_lock:
            gateway_server.providers[:] = [gateway_server.providers[1], gateway_server.providers[0]]
        native_mode["status"] = 200
        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "messages": [
                    {"role": "user", "content": "start"},
                    {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                ],
            },
            extra_headers=session_headers,
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            native.calls[-1][1]["messages"][1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
            "skip_thought_signature_validator",
        )

        # 4. Starting a new session on session-alpha (no assistant history) flushes sig_turn_1 cached in step 3
        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "brand new task"}]},
            extra_headers=session_headers,
        )
        self.assertEqual(status, 200)
        # Verify by querying another call_id or flushing directly: step 4 overwrote/flushed old session before call
        # Ensure an older call_2 cached before step 4 is gone:
        gateway_server = self.servers[-1]
        gateway_server.signature_cache.put("hdr:session-alpha", {"call_old": "sig_old"})
        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "fresh session"}]},
            extra_headers=session_headers,
        )
        self.assertEqual(status, 200)
        self.assertNotIn("call_old", gateway_server.signature_cache.get_session_signatures("hdr:session-alpha"))

    def test_thought_signature_cache_enforces_bounds_and_ttl(self):
        clock = {"now": 100.0}
        with mock.patch("server.time.monotonic", side_effect=lambda: clock["now"]):
            cache = ThoughtSignatureCache(max_sessions=2, max_signatures_per_session=2, ttl_seconds=10)
            cache.put("s1", {"c1": "sig1", "c2": "sig2", "c3": "sig3"})
            self.assertEqual(cache.get_session_signatures("s1"), {"c2": "sig2", "c3": "sig3"})

            cache.put("s2", {"c4": "sig4"})
            cache.put("s3", {"c5": "sig5"})
            self.assertEqual(cache.get_session_signatures("s1"), {})
            self.assertEqual(cache.get_session_signatures("s2"), {"c4": "sig4"})
            self.assertEqual(cache.get_session_signatures("s3"), {"c5": "sig5"})

            clock["now"] += 11.0
            self.assertEqual(cache.get_session_signatures("s2"), {})
            self.assertEqual(cache.get_session_signatures("s3"), {})

    def test_promotes_successful_provider_to_front_for_subsequent_requests(self):
        calls = []

        def limited(payload):
            calls.append("limited")
            return {"status": 429, "body": b'{"error":"limited"}'}

        def healthy(payload):
            calls.append("healthy")
            return {"status": 200, "body": b'{"ok":true}'}

        limited_url, _ = self.start_upstream(limited)
        healthy_url, _ = self.start_upstream(healthy)
        server, gateway_url = self.start_gateway([
            {"name": "limited", "baseUrl": limited_url + "/v1", "model": "m1", "retryStatuses": [429]},
            {"name": "healthy", "baseUrl": healthy_url + "/v1", "model": "m2"},
        ])

        for _ in range(2):
            status, headers, body = self.request(
                gateway_url + "/v1",
                "/chat/completions",
                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("X-Fallback-Provider"), "healthy")
            self.assertEqual(body, b'{"ok":true}')

        # First request tries limited then healthy; second should hit healthy first after promotion.
        self.assertEqual(calls, ["limited", "healthy", "healthy"])
        self.assertEqual([provider.name for provider in server.provider_snapshot()], ["healthy", "limited"])

    def test_provider_promotion_is_thread_safe_under_concurrency(self):
        # Two providers that both succeed. Concurrent requests may promote either;
        # the invariant is no corruption/races and both remain present, with some front provider.
        def a(payload):
            return {"status": 200, "body": b'{"ok":"a"}'}

        def b(payload):
            return {"status": 200, "body": b'{"ok":"b"}'}

        a_url, _ = self.start_upstream(a)
        b_url, _ = self.start_upstream(b)
        server, gateway_url = self.start_gateway([
            {"name": "a", "baseUrl": a_url + "/v1", "model": "m1"},
            {"name": "b", "baseUrl": b_url + "/v1", "model": "m2"},
        ])

        results = []
        lock = threading.Lock()

        def worker():
            status, headers, _ = self.request(
                gateway_url + "/v1",
                "/chat/completions",
                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            with lock:
                results.append((status, headers.get("X-Fallback-Provider")))

        threads = [threading.Thread(target=worker) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(len(results), 12)
        self.assertTrue(all(status == 200 for status, _ in results))
        self.assertTrue(all(name in {"a", "b"} for _, name in results))
        snapshot = server.provider_snapshot()
        self.assertEqual(len(snapshot), 2)
        self.assertCountEqual([p.name for p in snapshot], ["a", "b"])
        self.assertIn(snapshot[0].name, {"a", "b"})

    def test_adapter_invalidates_cached_signature_on_4xx_and_is_session_isolated(self):
        reset_signature_cache_for_tests()
        cache = get_signature_cache()
        session_a = "hdr:session-a"
        session_b = "hdr:session-b"
        cache.put(session_a, {"call_1": "sig_a"})
        cache.put(session_b, {"call_1": "sig_b"})

        # Adapter configured as google-native-like; 400 with used cached sig should flush only session_a.
        native_calls = []

        def responder(payload):
            native_calls.append(payload)
            return {"status": 400, "body": b'{"error":"bad request"}'}

        native_url, _ = self.start_upstream(responder)
        adapter = ProviderAdapter({
            "name": "google-native",
            "baseUrl": native_url + "/v1",
            "model": "gemini-3.5-flash-lite",
            "addMissingGoogleThoughtSignatures": True,
            "retryStatuses": [429],
        }, signature_cache=cache)

        payload = {
            "model": "auto",
            "messages": [
                {"role": "user", "content": "do thing"},
                {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
            ],
        }
        result = adapter.execute(
            payload,
            {"Accept": "application/json"},
            time.monotonic() + 10,
            session_id="session-a",
            session_key=session_a,
        )
        self.assertEqual(result["kind"], "success")
        self.assertEqual(result["status"], 400)
        # session_a flushed on 4xx after using cached signature; session_b untouched.
        self.assertEqual(cache.get_session_signatures(session_a), {})
        self.assertEqual(cache.get_session_signatures(session_b), {"call_1": "sig_b"})
        # Confirm the request actually used the cached signature.
        sent_call = native_calls[0]["messages"][1]["tool_calls"][0]
        self.assertEqual(sent_call["extra_content"]["google"]["thought_signature"], "sig_a")

    def test_server_holds_adapter_instances_not_raw_dicts(self):
        providers = [
            {"name": "p1", "baseUrl": "http://127.0.0.1:1/v1", "model": "m1"},
            {"name": "p2", "baseUrl": "http://127.0.0.1:2/v1", "model": "m2"},
        ]
        server = FallbackServer(("127.0.0.1", 0), providers, ["auto"])
        try:
            snapshot = server.provider_snapshot()
            self.assertEqual(len(snapshot), 2)
            self.assertTrue(all(isinstance(p, ProviderAdapter) for p in snapshot))
            self.assertEqual([p.name for p in snapshot], ["p1", "p2"])
            # server is agnostic to provider internals beyond adapter interface
            self.assertTrue(all(hasattr(p, "execute") for p in snapshot))
        finally:
            server.server_close()



if __name__ == "__main__":
    unittest.main()
