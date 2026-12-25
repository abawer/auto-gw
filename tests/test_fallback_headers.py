import json

from tests.gateway_support import GatewayTestCase


def completion_body():
    payload = {
        "model": "upstream-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
            }
        ],
    }
    return json.dumps(payload).encode()


def sse_chunks(payloads):
    chunks = []
    for payload in payloads:
        data = payload if isinstance(payload, str) else json.dumps(payload)
        chunks.append(f"data: {data}\n\n".encode())
    chunks.append(b"data: [DONE]\n\n")
    return chunks


ANTHROPIC_REQUEST = {
    "model": "claude-sonnet-4-5",
    "max_tokens": 64,
    "messages": [{"role": "user", "content": "hi"}],
}


class FallbackHeaderTests(GatewayTestCase):
    def test_openai_buffered_response_reports_provider_and_model(self):
        url, _ = self.start_upstream(
            lambda _body: {"status": 200, "body": completion_body()}
        )
        _, gateway_url = self.start_gateway(
            [{"name": "opencode-a", "baseUrl": url + "/v1", "model": "model-a"}]
        )
        status, headers, _ = self.request(
            gateway_url,
            "/v1/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 200
        assert headers.get("X-Fallback-Provider") == "opencode-a"
        assert headers.get("X-Fallback-Model") == "model-a"

    def test_openai_stream_response_reports_provider_and_model(self):
        url, _ = self.start_upstream(
            lambda _body: {
                "status": 200,
                "headers": {"Content-Type": "text/event-stream"},
                "chunks": sse_chunks(
                    [
                        {"choices": [{"index": 0, "delta": {"content": "hi"}}]},
                        {
                            "choices": [
                                {"index": 0, "delta": {}, "finish_reason": "stop"}
                            ]
                        },
                    ]
                ),
            }
        )
        _, gateway_url = self.start_gateway(
            [{"name": "opencode-a", "baseUrl": url + "/v1", "model": "model-a"}]
        )
        status, headers, _ = self.request(
            gateway_url,
            "/v1/chat/completions",
            {
                "model": "auto",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
        assert status == 200
        assert headers.get("X-Fallback-Provider") == "opencode-a"
        assert headers.get("X-Fallback-Model") == "model-a"

    def test_openai_fallback_model_header_names_the_served_candidate(self):
        first_url, _ = self.start_upstream(
            lambda _body: {"status": 422, "body": b'{"error":"bad"}'}
        )
        second_url, _ = self.start_upstream(
            lambda _body: {"status": 200, "body": completion_body()}
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "opencode-first",
                    "baseUrl": first_url + "/v1",
                    "model": "first-model",
                    "retryStatuses": [422],
                },
                {
                    "name": "opencode-second",
                    "baseUrl": second_url + "/v1",
                    "model": "second-model",
                },
            ]
        )
        status, headers, _ = self.request(
            gateway_url,
            "/v1/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 200
        assert headers.get("X-Fallback-Provider") == "opencode-second"
        assert headers.get("X-Fallback-Model") == "second-model"

    def test_openai_non_stream_request_reassembling_upstream_sse_reports_model_header(
        self,
    ):
        url, _ = self.start_upstream(
            lambda _body: {
                "status": 200,
                "headers": {"Content-Type": "text/event-stream"},
                "chunks": sse_chunks(
                    [
                        {
                            "model": "upstream-model",
                            "choices": [{"index": 0, "delta": {"content": "hi"}}],
                        },
                        {
                            "model": "upstream-model",
                            "choices": [
                                {"index": 0, "delta": {}, "finish_reason": "stop"}
                            ],
                        },
                    ]
                ),
            }
        )
        _, gateway_url = self.start_gateway(
            [{"name": "opencode-a", "baseUrl": url + "/v1", "model": "model-a"}]
        )
        status, headers, _ = self.request(
            gateway_url,
            "/v1/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 200
        assert headers.get("X-Fallback-Provider") == "opencode-a"
        assert headers.get("X-Fallback-Model") == "model-a"

    def test_anthropic_buffered_response_relays_model_header(self):
        url, _ = self.start_upstream(
            lambda _body: {"status": 200, "body": completion_body()}
        )
        _, gateway_url = self.start_gateway(
            [{"name": "opencode-a", "baseUrl": url + "/v1", "model": "model-a"}]
        )
        status, headers, _ = self.request(
            gateway_url,
            "/v1/messages",
            ANTHROPIC_REQUEST,
        )
        assert status == 200
        assert headers.get("X-Fallback-Provider") == "opencode-a"
        assert headers.get("X-Fallback-Model") == "model-a"

    def test_anthropic_stream_response_relays_model_header(self):
        url, _ = self.start_upstream(
            lambda _body: {
                "status": 200,
                "headers": {"Content-Type": "text/event-stream"},
                "chunks": sse_chunks(
                    [
                        {"choices": [{"index": 0, "delta": {"content": "hi"}}]},
                        {
                            "choices": [
                                {"index": 0, "delta": {}, "finish_reason": "stop"}
                            ]
                        },
                    ]
                ),
            }
        )
        _, gateway_url = self.start_gateway(
            [{"name": "opencode-a", "baseUrl": url + "/v1", "model": "model-a"}]
        )
        status, headers, _ = self.request(
            gateway_url,
            "/v1/messages",
            {**ANTHROPIC_REQUEST, "stream": True},
        )
        assert status == 200
        assert headers.get("X-Fallback-Provider") == "opencode-a"
        assert headers.get("X-Fallback-Model") == "model-a"

    def test_openai_exhausted_chain_still_reports_model_header(self):
        url, _ = self.start_upstream(
            lambda _body: {"status": 429, "body": b'{"error":"rate"}'}
        )
        _, gateway_url = self.start_gateway(
            [{"name": "opencode-a", "baseUrl": url + "/v1", "model": "model-a"}]
        )
        status, headers, _ = self.request(
            gateway_url,
            "/v1/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 429
        assert headers.get("X-Fallback-Provider") == "opencode-a"
        assert headers.get("X-Fallback-Model") == "model-a"

    def test_anthropic_exhausted_chain_still_relays_model_headers(self):
        url, _ = self.start_upstream(
            lambda _body: {"status": 429, "body": b'{"error":"rate"}'}
        )
        _, gateway_url = self.start_gateway(
            [{"name": "opencode-a", "baseUrl": url + "/v1", "model": "model-a"}]
        )
        status, headers, _ = self.request(
            gateway_url,
            "/v1/messages",
            ANTHROPIC_REQUEST,
        )
        assert status == 429
        assert headers.get("X-Fallback-Provider") == "opencode-a"
        assert headers.get("X-Fallback-Model") == "model-a"
