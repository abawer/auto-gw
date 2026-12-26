import contextlib
import io
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest import mock
from urllib.request import Request, urlopen

from src.gateway.forwarding import _ForwardContext
from tests.gateway_support import GatewayTestCase, UpstreamHandler


class ForwardingTests(GatewayTestCase):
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
                self.wfile.write(
                    f"{len(chunk2):X}\r\n".encode() + chunk2 + b"\r\n0\r\n\r\n"
                )
                self.wfile.flush()

            def log_message(self, fmt, *args):
                pass

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), SlowSSEHandler)
        upstream_url = self.start_server(upstream)
        _, gateway_url = self.start_gateway(
            [
                {"name": "sse", "baseUrl": upstream_url + "/v1", "model": "m1"},
            ]
        )
        request = Request(  # noqa: S310 - test-only local HTTP
            gateway_url + "/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "auto",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        response = urlopen(request, timeout=5)  # noqa: S310 - test-only local HTTP
        try:
            assert first_chunk_sent.wait(timeout=2)
            first_bytes = response.read1(4096)
            assert b'"content":"hi"' in first_bytes
        finally:
            release_stream.set()
            response.read()
            response.close()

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
        middle_url, _ = self.start_upstream(
            responder("middle-proxy", 404, b'{"error":"model retired"}')
        )
        freebuff_url, _ = self.start_upstream(
            responder(
                "freebuff",
                200,
                headers={"Content-Type": "text/event-stream"},
                chunks=[b'data: {"choices":[]}\n', b"\n"],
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
            {
                "name": "middle-proxy",
                "baseUrl": middle_url + "/v1",
                "model": "middle-model",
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
        assert status == 200
        assert headers.get("Content-Type") == "text/event-stream"
        assert body == b'data: {"choices":[]}\n\n'
        assert calls == ["opencode", "google-native", "middle-proxy", "freebuff"]
        assert opencode.calls[0][1]["model"] == "big-pickle"
        assert opencode.calls[0][2]["Authorization"] == "Bearer client-oc-token"
        open_code_headers = {
            key.lower(): value for key, value in opencode.calls[0][2].items()
        }
        assert open_code_headers.get("x-opencode-session") == "client-session-123"
        assert native.calls[0][1]["model"] == "gemini-3.5-flash-lite"
        assert "store" not in native.calls[0][1]
        assert native.calls[0][2]["Authorization"] == "Bearer native-test-key"

    def test_forwards_client_authorization_only_to_opencode_providers(self):
        def opencode(payload):
            return {"status": 429, "body": b'{"error":"limited"}'}

        def native(payload):
            return {"status": 200, "body": b"ok"}

        opencode_url, opencode_up = self.start_upstream(opencode)
        native_url, native_up = self.start_upstream(native)
        _, gateway_url = self.start_gateway(
            [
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
            ]
        )

        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            extra_headers={
                "Authorization": "Bearer client-secret",
                "X-OpenCode-Session": "ses-1",
            },
        )
        assert status == 200
        assert body == b"ok"
        oc_headers = {k.lower(): v for k, v in opencode_up.calls[0][2].items()}
        native_headers = {k.lower(): v for k, v in native_up.calls[0][2].items()}
        assert oc_headers.get("authorization") == "Bearer client-secret"
        assert oc_headers.get("x-opencode-session") == "ses-1"
        assert native_headers.get("authorization") == "Bearer server-gemini-key"
        assert native_headers.get("authorization") != "Bearer client-secret"

    def test_falls_through_when_provider_is_unreachable(self):
        unavailable = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
        unavailable_url = f"http://127.0.0.1:{unavailable.server_port}"
        unavailable.server_close()
        backup_url, backup = self.start_upstream(
            lambda payload: {"status": 200, "body": b"ok"}
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "unavailable",
                    "baseUrl": unavailable_url + "/v1",
                    "model": "auto",
                    "retryOnNetworkError": True,
                },
                {"name": "backup", "baseUrl": backup_url + "/v1", "model": "backup"},
            ]
        )
        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": []},
        )
        assert status == 200
        assert body == b"ok"
        assert len(backup.calls) == 1

    def test_unexpected_exception_is_logged_and_rotates_to_next_provider(self):
        backup_url, backup = self.start_upstream(
            lambda payload: {"status": 200, "body": b"ok"}
        )
        server, gateway_url = self.start_gateway(
            [
                {"name": "bad", "baseUrl": "", "model": "bad-model"},
                {"name": "backup", "baseUrl": backup_url + "/v1", "model": "backup"},
            ]
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status, _, body = self.request(
                gateway_url + "/v1",
                "/chat/completions",
                {"model": "auto", "messages": []},
            )
        assert status == 200
        assert body == b"ok"
        assert len(backup.calls) == 1
        assert "bad (bad-model) failed with ValueError" in output.getvalue()
        assert "Traceback" in output.getvalue()
        snapshot = [provider.name for provider in server.provider_snapshot()]
        assert snapshot == ["backup", "bad"]

    def test_unexpected_exception_returns_502_when_no_provider_succeeds(self):
        _, gateway_url = self.start_gateway(
            [{"name": "bad", "baseUrl": "", "model": "bad-model"}]
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status, _, body = self.request(
                gateway_url + "/v1",
                "/chat/completions",
                {"model": "auto", "messages": []},
            )
        assert status == 502
        assert json.loads(body) == {
            "error": {"message": "Fallback upstream request failed"}
        }
        assert "bad (bad-model) failed with ValueError" in output.getvalue()

    def test_adds_google_validator_signature_for_tool_call_history(self):
        first_url, first = self.start_upstream(
            lambda payload: {"status": 429, "body": b"limited"}
        )
        native_url, native = self.start_upstream(
            lambda payload: {"status": 200, "body": b"native"}
        )
        _, gateway_url = self.start_gateway(
            [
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
            ]
        )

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

        assert status == 200
        assert body == b"native"
        first_tool_call = first.calls[0][1]["messages"][0]["tool_calls"][0]
        assert "extra_content" not in first_tool_call
        google_tool_call = native.calls[0][1]["messages"][0]["tool_calls"][0]
        assert (
            google_tool_call["extra_content"]["google"]["thought_signature"]
            == "skip_thought_signature_validator"
        )

    def test_preserves_existing_google_thought_signature(self):
        native_url, native = self.start_upstream(
            lambda payload: {"status": 200, "body": b"native"}
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "google-native",
                    "baseUrl": native_url + "/v1",
                    "model": "gemini",
                    "addMissingGoogleThoughtSignatures": True,
                },
            ]
        )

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

        assert status == 200
        assert body == b"native"
        assert len(native.calls) == 1
        assert (
            native.calls[0][1]["messages"][0]["tool_calls"][0]["extra_content"][
                "google"
            ]["thought_signature"]
            == "signature"
        )

    def test_does_not_retry_non_retryable_status(self):
        first_url, _ = self.start_upstream(
            lambda payload: {"status": 503, "body": b'{"error":"unavailable"}'}
        )
        backup_url, backup = self.start_upstream(
            lambda payload: {"status": 200, "body": b"unexpected"}
        )
        _, gateway_url = self.start_gateway(
            [
                {"baseUrl": first_url + "/v1", "model": "primary"},
                {"baseUrl": backup_url + "/v1", "model": "backup"},
            ]
        )
        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": []},
        )
        assert status == 503
        assert body == b'{"error":"unavailable"}'
        assert backup.calls == []

    def test_falls_through_when_provider_returns_retryable_422(self):
        first_url, first = self.start_upstream(
            lambda payload: {"status": 422, "body": b'{"error":"unprocessable"}'}
        )
        backup_url, backup = self.start_upstream(
            lambda payload: {"status": 200, "body": b"ok"}
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "first",
                    "baseUrl": first_url + "/v1",
                    "model": "primary",
                    "retryStatuses": [422, 429],
                },
                {
                    "name": "backup",
                    "baseUrl": backup_url + "/v1",
                    "model": "backup",
                },
            ]
        )
        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": []},
        )
        assert status == 200
        assert body == b"ok"
        assert len(first.calls) == 1
        assert len(backup.calls) == 1

    def test_exhausted_rotation_causing_errors_do_not_leak_upstream_body(self):
        # Every candidate is rate-limited; the gateway has rotated past them all.
        # The client must get a recognizable 429 but NOT the upstream body.
        seen = []

        def rate_limited(payload):
            seen.append(payload.get("model"))
            return {"status": 429, "body": b'{"error":"secret-upstream-detail"}'}

        limited_url, _ = self.start_upstream(rate_limited)
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "limited-a",
                    "baseUrl": limited_url + "/v1",
                    "model": "a",
                    "retryStatuses": [429],
                },
                {
                    "name": "limited-b",
                    "baseUrl": limited_url + "/v1",
                    "model": "b",
                    "retryStatuses": [429],
                },
            ]
        )
        status, headers, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": []},
        )
        assert status == 429
        assert seen == ["a", "b"]
        # Gateway-generated message, not the provider's secret body.
        payload = json.loads(body)
        assert (
            payload["error"]["message"] == "All providers are temporarily unavailable"
        )
        assert b"secret-upstream-detail" not in body
        assert headers.get("X-Fallback-Provider") == "limited-b"

    def test_exhausted_non_rotation_error_is_relayed_verbatim(self):
        # A 400 that a provider returns about the request itself is not
        # rotation-causing, so the gateway surfaces it as-is.
        first_url, _ = self.start_upstream(
            lambda payload: {"status": 400, "body": b'{"error":"bad request detail"}'}
        )
        backup_url, _ = self.start_upstream(
            lambda payload: {"status": 400, "body": b'{"error":"bad request detail"}'}
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "bad-a",
                    "baseUrl": first_url + "/v1",
                    "model": "a",
                    "retryStatuses": [400],
                },
                {
                    "name": "bad-b",
                    "baseUrl": backup_url + "/v1",
                    "model": "b",
                    "retryStatuses": [400],
                },
            ]
        )
        status, headers, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": []},
        )
        assert status == 400
        # 400 is not in the rotation-causing set, so the upstream body is kept.
        assert json.loads(body) == {"error": "bad request detail"}
        assert headers.get("X-Fallback-Provider") == "bad-b"

    def test_non_stream_request_with_sse_upstream_returns_json_completion(self):
        sse = (
            b'data: {"id":"g1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}\n\n'
            b'data: {"id":"g1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":null}]}\n\n'
            b'data: {"id":"g1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
            b"data: [DONE]\n\n"
        )
        upstream_url, upstream = self.start_upstream(
            lambda payload: {
                "status": 200,
                "headers": {"Content-Type": "text/event-stream"},
                "chunks": [sse],
            }
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "freebuff",
                    "baseUrl": upstream_url + "/v1",
                    "model": "Solar-Mini-4.5",
                }
            ]
        )
        # Non-stream client request: some proxies answer with SSE anyway.
        status, headers, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 200
        assert "application/json" in headers.get("Content-Type", "")
        payload = json.loads(body)
        assert payload["object"] == "chat.completion"
        assert payload["choices"][0]["message"]["content"] == "Hello world"
        assert payload["choices"][0]["finish_reason"] == "stop"
        assert len(upstream.calls) == 1

    def test_non_stream_request_with_buffered_json_upstream_returns_full_body(self):
        # Regression: reading the upstream body to test for SSE must not leave
        # the client with an empty response when the body is plain JSON.
        upstream_url, _ = self.start_upstream(
            lambda payload: {
                "status": 200,
                "body": b'{"id":"x","object":"chat.completion","choices":[]}',
            }
        )
        _, gateway_url = self.start_gateway(
            [{"name": "p", "baseUrl": upstream_url + "/v1", "model": "m1"}]
        )
        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 200
        assert json.loads(body) == {
            "id": "x",
            "object": "chat.completion",
            "choices": [],
        }

    def test_keyless_kilo_provider_does_not_forward_client_authorization(self):
        upstream_url, upstream = self.start_upstream(
            lambda payload: {"status": 200, "body": b"ok"}
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "kilo-particle",
                    "baseUrl": upstream_url + "/v1",
                    "model": "particle-ai/particle-1:free",
                },
            ]
        )

        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            extra_headers={"Authorization": "Bearer unused"},
        )

        assert status == 200
        assert body == b"ok"
        assert upstream.calls[0][1]["model"] == "particle-ai/particle-1:free"
        headers = {key.lower(): value for key, value in upstream.calls[0][2].items()}
        assert "authorization" not in headers

    def test_kilo_provider_with_api_key_uses_the_server_key(self):
        upstream_url, upstream = self.start_upstream(
            lambda payload: {"status": 200, "body": b"ok"}
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "kilo-particle",
                    "baseUrl": upstream_url + "/v1",
                    "model": "particle-ai/particle-1:free",
                    "apiKey": "kilo-server-key",
                },
            ]
        )

        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            extra_headers={"Authorization": "Bearer unused"},
        )

        assert status == 200
        assert body == b"ok"
        headers = {key.lower(): value for key, value in upstream.calls[0][2].items()}
        assert headers.get("authorization") == "Bearer kilo-server-key"

    def test_logs_the_provider_and_model_that_served_the_request(self):
        upstream_url, _ = self.start_upstream(
            lambda payload: {"status": 200, "body": b"ok"}
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "kilo-test-model",
                    "baseUrl": upstream_url + "/v1",
                    "model": "vendor/test-model:free",
                },
            ]
        )

        printed = []
        with mock.patch(
            "builtins.print",
            side_effect=lambda *args, **_kwargs: printed.append(
                " ".join(map(str, args))
            ),
        ):
            status, _, body = self.request(
                gateway_url + "/v1",
                "/chat/completions",
                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )

        assert status == 200
        assert body == b"ok"
        assert any(
            "served by kilo-test-model (vendor/test-model:free) "
            "status=200 mode=buffered" in line
            for line in printed
        ), printed

    def test_falls_back_when_upstream_times_out_before_response(self):
        calls = []

        def slow_then_unused(payload):
            calls.append("slow")
            import time as _time

            _time.sleep(2)
            return {"status": 200, "body": b"slow"}

        def fast(payload):
            calls.append("fast")
            return {"status": 200, "body": b"fast"}

        slow_url, _ = self.start_upstream(slow_then_unused)
        fast_url, fast = self.start_upstream(fast)
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "slow",
                    "baseUrl": slow_url + "/v1",
                    "model": "slow-model",
                    "retryStatuses": [429, 502, 503],
                    "retryOnNetworkError": True,
                },
                {
                    "name": "fast",
                    "baseUrl": fast_url + "/v1",
                    "model": "fast-model",
                },
            ]
        )

        with mock.patch("src.providers.adapter.STREAM_READ_TIMEOUT_SECONDS", 0.1):
            status, headers, body = self.request(
                gateway_url + "/v1",
                "/chat/completions",
                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )

        assert status == 200
        assert body == b"fast"
        assert headers.get("X-Fallback-Provider") == "fast"
        assert calls == ["slow", "fast"]
        assert len(fast.calls) == 1

    def test_midstream_timeout_fails_request_without_fallback_after_commit(self):
        release = threading.Event()

        class StallSSEHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                chunk = b"data: hello\n\n"
                self.wfile.write(f"{len(chunk):X}\r\n".encode())
                self.wfile.write(chunk)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
                release.wait(timeout=5)

            def log_message(self, fmt, *args):
                pass

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), StallSSEHandler)
        upstream_url = self.start_server(upstream)
        backup_url, backup = self.start_upstream(
            lambda payload: {"status": 200, "body": b"backup"}
        )
        server, gateway_url = self.start_gateway(
            [
                {
                    "name": "slow-stream",
                    "baseUrl": upstream_url + "/v1",
                    "model": "slow-model",
                    "retryStatuses": [429, 502, 503],
                    "retryOnNetworkError": True,
                },
                {
                    "name": "backup",
                    "baseUrl": backup_url + "/v1",
                    "model": "backup-model",
                },
            ]
        )

        try:
            # Timeout covers the stalled read after response was already committed.
            with mock.patch("src.providers.adapter.STREAM_READ_TIMEOUT_SECONDS", 0.5):
                request = Request(  # noqa: S310 - test-only local HTTP
                    gateway_url + "/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": "auto",
                            "stream": True,
                            "messages": [{"role": "user", "content": "hi"}],
                        }
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                )
                response = urlopen(request, timeout=5)  # noqa: S310 - test-only local HTTP
                saw_error = False
                body = b""
                try:
                    body = response.read()
                except Exception as err:
                    saw_error = True
                    body = getattr(err, "partial", b"") or body
                finally:
                    with contextlib.suppress(Exception):
                        response.close()
        finally:
            release.set()

        # Case #2: response already committed to client -> no fallback to backup.
        assert b"backup" not in body
        assert backup.calls == []
        # Client sees a broken/incomplete response (connection aborted/EOF) and never
        # a clean replay from backup.
        assert saw_error or b"data: hello" in body
        # The stalled provider must not be promoted as a successful front provider.
        assert server.provider_snapshot()[0].name == "slow-stream"

    def test_repairs_textual_tool_call_stream_into_openai_tool_calls(self):
        upstream_url, _ = self.start_upstream(
            lambda payload: {
                "status": 200,
                "headers": {"Content-Type": "text/event-stream"},
                "body": (
                    b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"```tool_call\\n{\\"name\\":\\"write\\",\\"arguments\\":{\\"path\\":\\"/fixture/a.txt\\",\\"content\\":\\"hi\\"}}\\n```"},"finish_reason":null}]}\n\n'
                    b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                ),
            }
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "middle-proxy",
                    "baseUrl": upstream_url + "/v1",
                    "model": "middle-model",
                },
            ]
        )

        status, _headers, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "stream": True,
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "write", "parameters": {"type": "object"}},
                    }
                ],
                "messages": [{"role": "user", "content": "write file"}],
            },
        )

        assert status == 200
        text = body.decode()
        assert '"tool_calls"' in text
        assert '"name":"write"' in text
        assert '"finish_reason":"tool_calls"' in text
        assert "```tool_call" not in text

    def _tool_request(self, stream):
        return {
            "model": "auto",
            "stream": stream,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                }
            ],
            "messages": [{"role": "user", "content": "read the file"}],
        }

    def test_repairs_claude_code_style_argument_keys_in_buffered_completion(self):
        upstream_url, _ = self.start_upstream(
            lambda payload: {
                "status": 200,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps(
                    {
                        "id": "c1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "m",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "read",
                                                "arguments": '{"file_path":"/fixture/a.html"}',
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                    }
                ).encode(),
            }
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "middle-proxy",
                    "baseUrl": upstream_url + "/v1",
                    "model": "middle-model",
                },
            ]
        )

        status, _, body = self.request(
            gateway_url + "/v1", "/chat/completions", self._tool_request(False)
        )

        assert status == 200
        arguments = json.loads(
            json.loads(body)["choices"][0]["message"]["tool_calls"][0]["function"][
                "arguments"
            ]
        )
        assert arguments == {"path": "/fixture/a.html"}

    def test_repairs_claude_code_style_argument_keys_in_streamed_tool_calls(self):
        upstream_url, _ = self.start_upstream(
            lambda payload: {
                "status": 200,
                "headers": {"Content-Type": "text/event-stream"},
                "body": (
                    b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":""}}]},"finish_reason":null}]}\n\n'
                    b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"file_"}}]},"finish_reason":null}]}\n\n'
                    b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"path\\":\\"/fixture/a.txt\\"}"}}]},"finish_reason":null}]}\n\n'
                    b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
                    b"data: [DONE]\n\n"
                ),
            }
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "middle-proxy",
                    "baseUrl": upstream_url + "/v1",
                    "model": "middle-model",
                },
            ]
        )

        status, _, body = self.request(
            gateway_url + "/v1", "/chat/completions", self._tool_request(True)
        )

        assert status == 200
        fragments = []
        for block in body.decode().replace("\r\n", "\n").split("\n\n"):
            data = "".join(
                line[5:].lstrip()
                for line in block.split("\n")
                if line.startswith("data:")
            )
            if not data or data.strip() == "[DONE]":
                continue
            for choice in json.loads(data).get("choices") or []:
                for call in choice.get("delta", {}).get("tool_calls") or []:
                    fragments.append(call.get("function", {}).get("arguments") or "")
        assert json.loads("".join(fragments)) == {"path": "/fixture/a.txt"}

    def _forward_context(self, record):
        handler = mock.Mock()
        handler.headers = {}
        server = mock.Mock()
        server.provider_snapshot.return_value = []
        server.record_outcome = record
        return _ForwardContext(handler, server, {}), server

    def test_relay_attempt_timeout_is_retryable_and_records_failure(self):
        context, server = self._forward_context(record=mock.Mock())
        adapter = SimpleNamespace(name="p1", model="m1")
        result = {"provider": "p1", "status": 200, "headers": {}, "body": b""}

        with mock.patch.object(
            _ForwardContext, "relay", side_effect=TimeoutError("slow")
        ):
            completed = context._relay_attempt(0, adapter, result)

        assert completed is None
        server.record_outcome.assert_called_once_with(
            adapter, "failure", is_non_transient=False, error="relay timeout"
        )
        assert context.last_retryable["status"] == 502
        assert context.last_retryable["network_error"]

    def test_record_without_store_is_noop(self):
        context, _server = self._forward_context(record=None)
        adapter = SimpleNamespace(name="p1", model="m1")
        context._record(adapter, "failure")  # must not raise


if __name__ == "__main__":
    unittest.main()
