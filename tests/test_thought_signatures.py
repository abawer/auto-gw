import json
import time
import unittest
from unittest import mock

from src.gateway.thought_signatures import (
    ThoughtSignatureCache,
    request_session_key,
)
from src.providers.adapter import ProviderAdapter
from tests.gateway_support import GatewayTestCase


class ThoughtSignatureCacheTests(unittest.TestCase):
    def test_cache_enforces_bounds_and_ttl(self):
        clock = {"now": 100.0}
        with mock.patch(
            "src.gateway.thought_signatures.time.monotonic",
            side_effect=lambda: clock["now"],
        ):
            cache = ThoughtSignatureCache(
                max_sessions=2,
                max_signatures_per_session=2,
                ttl_seconds=10,
            )
            cache.put("s1", {"c1": "sig1", "c2": "sig2", "c3": "sig3"})
            assert cache.get_session_signatures("s1") == {"c2": "sig2", "c3": "sig3"}

            cache.put("s2", {"c4": "sig4"})
            cache.put("s3", {"c5": "sig5"})
            assert cache.get_session_signatures("s1") == {}
            assert cache.get_session_signatures("s2") == {"c4": "sig4"}
            assert cache.get_session_signatures("s3") == {"c5": "sig5"}

            clock["now"] += 11.0
            assert cache.get_session_signatures("s2") == {}
            assert cache.get_session_signatures("s3") == {}

    def test_flush_scopes_are_isolated(self):
        cache = ThoughtSignatureCache()
        cache.put("s1", {"c1": "sig1"})
        cache.put("s2", {"c2": "sig2"})

        cache.flush_session("s1")
        assert cache.get_session_signatures("s1") == {}
        assert cache.get_session_signatures("s2") == {"c2": "sig2"}

        cache.flush_all()
        assert cache.get_session_signatures("s2") == {}

    def test_adds_validator_and_restores_cached_signatures(self):
        payload = {
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "call_1", "type": "function"},
                        {"id": "call_2", "type": "function"},
                    ],
                }
            ]
        }
        cache = ThoughtSignatureCache()
        cache.put("session-1", {"call_2": "cached_signature"})
        used_cached = cache.fill_missing(payload, "session-1")

        calls = payload["messages"][0]["tool_calls"]
        assert used_cached
        assert (
            calls[0]["extra_content"]["google"]["thought_signature"]
            == "skip_thought_signature_validator"
        )
        assert (
            calls[1]["extra_content"]["google"]["thought_signature"]
            == "cached_signature"
        )

    def test_session_key_prefers_headers_and_falls_back_to_conversation(self):
        assert (
            request_session_key({"X-OpenCode-Session": " abc "}, {"messages": []})
            == "hdr:abc"
        )
        first = request_session_key(
            {}, {"messages": [{"role": "user", "content": "hi"}]}
        )
        second = request_session_key(
            {},
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ]
            },
        )
        assert first == second
        assert request_session_key({}, {}) == "conv:empty"


class ThoughtSignatureGatewayTests(GatewayTestCase):
    def _front_provider(self, gateway_server, adapter, attempts=100):
        """Make `adapter` the candidate the next request tries.

        Serving order is the blended score, so promoting a lower-ranked model
        would be re-ranked straight back. Rotating (`/cooldown` model scope)
        flags the current front as skipped, which is how a client steers the
        gateway to a specific provider.
        """
        for _ in range(attempts):
            if gateway_server.provider_snapshot()[0] is adapter:
                return True
            _, successor = gateway_server.rotate_front("model")
            if successor is None:
                return False
            time.sleep(0.02)
        return False

    def test_caches_and_restores_google_thought_signatures_for_json_and_sse(self):
        sse_payloads = [
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_sse_1","type":"function","function":{"name":"bash"}}]}}]}\n\n',
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"extra_content":{"google":{"thought_signature":"sig_sse_real"}}}]}}]}\n\ndata: [DONE]\n\n',
        ]
        split_point = len(sse_payloads[0]) // 2
        sse_chunks = [
            sse_payloads[0][:split_point],
            sse_payloads[0][split_point:],
            sse_payloads[1],
        ]
        call_index = {"value": 0}

        def respond(payload):
            call_index["value"] += 1
            if call_index["value"] == 1:
                return {
                    "status": 200,
                    "headers": {"Content-Type": "application/json"},
                    "body": json.dumps(
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "tool_calls": [
                                            {
                                                "id": "call_json_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "bash",
                                                    "arguments": "{}",
                                                },
                                                "extra_content": {
                                                    "google": {
                                                        "thought_signature": "sig_json_real"
                                                    }
                                                },
                                            }
                                        ],
                                    },
                                }
                            ],
                        }
                    ),
                }
            if call_index["value"] == 2:
                return {
                    "status": 200,
                    "headers": {"Content-Type": "text/event-stream"},
                    "chunks": sse_chunks,
                }
            return {
                "status": 200,
                "headers": {"Content-Type": "application/json"},
                "body": b'{"ok":true}',
            }

        native_url, native = self.start_upstream(respond)
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "google-native",
                    "baseUrl": native_url + "/v1",
                    "model": "gemini-3.5-flash-lite",
                    "addMissingGoogleThoughtSignatures": True,
                },
            ]
        )

        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "list files"}]},
        )
        assert status == 200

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
                        "tool_calls": [
                            {
                                "id": "call_json_1",
                                "type": "function",
                                "function": {"name": "bash", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_json_1", "content": "a.py"},
                ],
            },
        )
        assert status == 200
        restored_json_sig = native.calls[1][1]["messages"][1]["tool_calls"][0][
            "extra_content"
        ]["google"]["thought_signature"]
        assert restored_json_sig == "sig_json_real"

        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "messages": [
                    {"role": "user", "content": "list files"},
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_sse_1",
                                "type": "function",
                                "function": {"name": "bash", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_sse_1", "content": "done"},
                ],
            },
        )
        assert status == 200
        restored_sse_sig = native.calls[2][1]["messages"][1]["tool_calls"][0][
            "extra_content"
        ]["google"]["thought_signature"]
        assert restored_sse_sig == "sig_sse_real"

    def test_flushes_thought_signature_cache_on_new_session_and_mid_session_fallback(
        self,
    ):
        native_mode = {"status": 200}

        def native_respond(payload):
            if native_mode["status"] != 200:
                return {
                    "status": native_mode["status"],
                    "body": b'{"error":"limited"}',
                }
            return {
                "status": 200,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps(
                    {
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "bash",
                                                "arguments": "{}",
                                            },
                                            "extra_content": {
                                                "google": {
                                                    "thought_signature": "sig_turn_1"
                                                }
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                    }
                ),
            }

        native_url, native = self.start_upstream(native_respond)
        backup_url, backup = self.start_upstream(
            lambda payload: {
                "status": 200,
                "body": b'{"choices":[{"message":{"role":"assistant","content":"backup"}}]}',
            }
        )
        gateway_server, gateway_url = self.start_gateway(
            [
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
            ]
        )

        session_headers = {"X-OpenCode-Session": "session-alpha"}
        other_session_headers = {"X-OpenCode-Session": "session-beta"}

        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "start"}]},
            extra_headers=session_headers,
        )
        assert status == 200

        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "messages": [
                    {"role": "user", "content": "start"},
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
                    {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                ],
            },
            extra_headers=other_session_headers,
        )
        assert status == 200
        assert (
            native.calls[-1][1]["messages"][1]["tool_calls"][0]["extra_content"][
                "google"
            ]["thought_signature"]
            == "skip_thought_signature_validator"
        )

        native_mode["status"] = 429
        status, headers, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "messages": [
                    {"role": "user", "content": "start"},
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
                    {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                ],
            },
            extra_headers=session_headers,
        )
        assert status == 200
        assert headers.get("X-Fallback-Provider") == "freebuff"
        assert len(backup.calls) == 1
        assert (
            native.calls[-1][1]["messages"][1]["tool_calls"][0]["extra_content"][
                "google"
            ]["thought_signature"]
            == "sig_turn_1"
        )

        native_adapter = next(
            a for a in gateway_server.provider_snapshot() if a.name == "google-native"
        )
        assert self._front_provider(gateway_server, native_adapter), (
            "the native provider never became the front candidate"
        )
        native_mode["status"] = 200
        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "messages": [
                    {"role": "user", "content": "start"},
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
                    {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                ],
            },
            extra_headers=session_headers,
        )
        assert status == 200
        assert (
            native.calls[-1][1]["messages"][1]["tool_calls"][0]["extra_content"][
                "google"
            ]["thought_signature"]
            == "sig_turn_1"
        )

        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "messages": [{"role": "user", "content": "brand new task"}],
            },
            extra_headers=session_headers,
        )
        assert status == 200
        native_cache = next(
            a for a in gateway_server.provider_snapshot() if a.name == "google-native"
        ).signature_cache
        native_cache.put("hdr:session-alpha", {"call_old": "sig_old"})
        # A newer success on the backup can outrank the native model again;
        # steer the next request back to native before checking its cache.
        assert self._front_provider(gateway_server, native_adapter)
        status, headers, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "messages": [{"role": "user", "content": "fresh session"}],
            },
            extra_headers=session_headers,
        )
        assert status == 200
        assert headers.get("X-Fallback-Provider") == "google-native"
        assert "call_old" not in native_cache.get_session_signatures(
            "hdr:session-alpha"
        )

    def test_adapter_invalidates_cached_signature_on_4xx_and_is_session_isolated(self):
        session_a = "hdr:session-a"
        session_b = "hdr:session-b"
        native_calls = []

        def responder(payload):
            native_calls.append(payload)
            return {"status": 400, "body": b'{"error":"bad request"}'}

        native_url, _ = self.start_upstream(responder)
        adapter = ProviderAdapter(
            {
                "name": "google-native",
                "baseUrl": native_url + "/v1",
                "model": "gemini-3.5-flash-lite",
                "addMissingGoogleThoughtSignatures": True,
                "retryStatuses": [429],
            }
        )
        cache = adapter.signature_cache
        assert cache is not None
        cache.put(session_a, {"call_1": "sig_a"})
        cache.put(session_b, {"call_1": "sig_b"})

        payload = {
            "model": "auto",
            "messages": [
                {"role": "user", "content": "do thing"},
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
        assert result["kind"] == "success"
        assert result["status"] == 400
        assert cache.get_session_signatures(session_a) == {}
        assert cache.get_session_signatures(session_b) == {"call_1": "sig_b"}
        sent_call = native_calls[0]["messages"][1]["tool_calls"][0]
        assert sent_call["extra_content"]["google"]["thought_signature"] == "sig_a"


if __name__ == "__main__":
    unittest.main()
