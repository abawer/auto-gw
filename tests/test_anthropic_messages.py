import json
import unittest

from src.gateway.anthropic_messages import decode_chunked
from src.gateway.anthropic_request import estimate_input_tokens, to_openai_payload
from src.gateway.anthropic_response import (
    events_from_stream,
    message_from_response,
    upstream_error_message,
)
from tests.gateway_support import GatewayTestCase


def sse_chunks(payloads):
    chunks = []
    for payload in payloads:
        data = payload if isinstance(payload, str) else json.dumps(payload)
        chunks.append(f"data: {data}\n\n".encode())
    chunks.append(b"data: [DONE]\n\n")
    return chunks


def parse_sse(body):
    events = []
    for block in body.decode().split("\n\n"):
        name = None
        data = None
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data = json.loads(line[len("data:") :].strip())
        if name is not None:
            events.append((name, data))
    return events


def completion(content=None, tool_calls=None, finish="stop", usage=None):
    message = {"role": "assistant"}
    if content is not None:
        message["content"] = content
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-1",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": usage or {"prompt_tokens": 11, "completion_tokens": 7},
    }


def tool_call(identifier="call_1", name="Bash", arguments='{"command":"ls"}'):
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


ANTHROPIC_REQUEST = {
    "model": "claude-sonnet-4-5",
    "max_tokens": 1024,
    "system": [{"type": "text", "text": "You are Claude."}],
    "messages": [{"role": "user", "content": "list the files"}],
    "tools": [
        {
            "name": "Bash",
            "description": "Run a shell command",
            "input_schema": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
            },
        }
    ],
    "tool_choice": {"type": "auto"},
}


class AnthropicRequestTests(unittest.TestCase):
    def test_translates_system_messages_and_tools(self):
        body = to_openai_payload(ANTHROPIC_REQUEST)
        self.assertEqual(body["model"], "claude-sonnet-4-5")
        self.assertEqual(body["max_tokens"], 1024)
        self.assertEqual(
            body["messages"][0], {"role": "system", "content": "You are Claude."}
        )
        self.assertEqual(
            body["messages"][1], {"role": "user", "content": "list the files"}
        )
        self.assertEqual(
            body["tools"],
            [
                {
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "description": "Run a shell command",
                        "parameters": {
                            "type": "object",
                            "properties": {"command": {"type": "string"}},
                        },
                    },
                }
            ],
        )
        self.assertEqual(body["tool_choice"], "auto")

    def test_translates_tool_round_trip(self):
        body = to_openai_payload(
            {
                "model": "auto",
                "max_tokens": 64,
                "messages": [
                    {"role": "user", "content": "go"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "Running it."},
                            {
                                "type": "tool_use",
                                "id": "call_1",
                                "name": "Bash",
                                "input": {"command": "ls"},
                            },
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "call_1",
                                "content": [{"type": "text", "text": "a.txt"}],
                            }
                        ],
                    },
                ],
            }
        )
        assistant = body["messages"][1]
        self.assertEqual(assistant["content"], "Running it.")
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_1")
        self.assertEqual(
            json.loads(assistant["tool_calls"][0]["function"]["arguments"]),
            {"command": "ls"},
        )
        self.assertEqual(
            body["messages"][2],
            {"role": "tool", "tool_call_id": "call_1", "content": "a.txt"},
        )

    def test_preserves_assistant_thinking_as_reasoning_content(self):
        body = to_openai_payload(
            {
                "model": "auto",
                "max_tokens": 64,
                "messages": [
                    {"role": "user", "content": "quiz me"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": "Correct: D. Hidden hint.",
                                "signature": "auto-gateway",
                            },
                            {"type": "text", "text": "Q1. Pick one?"},
                        ],
                    },
                    {"role": "user", "content": "D"},
                ],
            }
        )
        assistant = body["messages"][1]
        self.assertEqual(assistant["content"], "Q1. Pick one?")
        self.assertEqual(assistant["reasoning_content"], "Correct: D. Hidden hint.")

    def test_translates_images_and_thinking(self):
        body = to_openai_payload(
            {
                "model": "auto",
                "max_tokens": 8,
                "thinking": {"type": "enabled", "budget_tokens": 32000},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "what is this"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "AAAA",
                                },
                            },
                        ],
                    }
                ],
            }
        )
        self.assertEqual(body["reasoning_effort"], "high")
        parts = body["messages"][0]["content"]
        self.assertEqual(parts[0], {"type": "text", "text": "what is this"})
        self.assertEqual(
            parts[1],
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        )

    def test_tool_choice_variants(self):
        for choice, expected in (
            ({"type": "any"}, "required"),
            ({"type": "none"}, "none"),
            (
                {"type": "tool", "name": "Bash"},
                {"type": "function", "function": {"name": "Bash"}},
            ),
        ):
            body = to_openai_payload({**ANTHROPIC_REQUEST, "tool_choice": choice})
            self.assertEqual(body["tool_choice"], expected)

    def test_estimates_tokens_from_prompt_text(self):
        self.assertGreater(estimate_input_tokens(ANTHROPIC_REQUEST), 10)


class AnthropicResponseTests(unittest.TestCase):
    def test_buffered_completion_becomes_message(self):
        message = message_from_response(
            completion("Hello", usage={"prompt_tokens": 3, "completion_tokens": 2}),
            "claude-sonnet-4-5",
        )
        self.assertEqual(message["type"], "message")
        self.assertEqual(message["role"], "assistant")
        self.assertEqual(message["model"], "claude-sonnet-4-5")
        self.assertEqual(message["content"], [{"type": "text", "text": "Hello"}])
        self.assertEqual(message["stop_reason"], "end_turn")
        self.assertEqual(message["usage"], {"input_tokens": 3, "output_tokens": 2})

    def test_stream_becomes_text_and_tool_events(self):
        body = b"".join(
            sse_chunks(
                [
                    {"choices": [{"index": 0, "delta": {"content": "Run"}}]},
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_1",
                                            "function": {
                                                "name": "Bash",
                                                "arguments": "",
                                            },
                                        }
                                    ]
                                },
                            }
                        ]
                    },
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {
                                                "arguments": '{"command":"ls"}'
                                            },
                                        }
                                    ]
                                },
                            }
                        ]
                    },
                    {
                        "choices": [
                            {"index": 0, "delta": {}, "finish_reason": "tool_calls"}
                        ]
                    },
                    {
                        "choices": [],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 4},
                    },
                ]
            )
        )
        events = events_from_stream(body, "claude-sonnet-4-5")
        names = [name for name, _ in events]
        self.assertEqual(names[0], "message_start")
        self.assertEqual(names[-2:], ["message_delta", "message_stop"])
        self.assertIn("content_block_start", names)
        starts = [
            data["content_block"]
            for name, data in events
            if name == "content_block_start"
        ]
        self.assertEqual(starts[0], {"type": "text", "text": ""})
        self.assertEqual(starts[1]["type"], "tool_use")
        self.assertEqual(starts[1]["id"], "call_1")
        self.assertEqual(starts[1]["name"], "Bash")
        deltas = [
            data["delta"] for name, data in events if name == "content_block_delta"
        ]
        self.assertEqual(deltas[0], {"type": "text_delta", "text": "Run"})
        self.assertEqual(
            deltas[1], {"type": "input_json_delta", "partial_json": '{"command":"ls"}'}
        )
        final = [data for name, data in events if name == "message_delta"][0]
        self.assertEqual(final["delta"]["stop_reason"], "tool_use")
        self.assertEqual(final["usage"], {"output_tokens": 4})

    def test_unknown_stop_reason_with_tools_reports_tool_use(self):
        message = message_from_response(
            completion(None, tool_calls=[tool_call()], finish=None), "auto"
        )
        self.assertEqual(message["content"][0]["type"], "tool_use")
        self.assertEqual(message["content"][0]["input"], {"command": "ls"})
        self.assertEqual(message["stop_reason"], "tool_use")

    def test_reasoning_becomes_thinking_block_without_encrypted_leak(self):
        response = completion("Hello")
        message = response["choices"][0]["message"]
        message["reasoning"] = "drafting the greeting"
        message["reasoning_details"] = [
            {"type": "reasoning.summary", "summary": "drafting the greeting"},
            {"type": "reasoning.encrypted", "data": "secret-signed-blob"},
        ]
        anthropic = message_from_response(response, "auto")
        self.assertEqual(anthropic["content"][0]["type"], "thinking")
        self.assertEqual(anthropic["content"][0]["thinking"], "drafting the greeting")
        self.assertTrue(anthropic["content"][0]["signature"])
        self.assertEqual(anthropic["content"][1], {"type": "text", "text": "Hello"})
        self.assertNotIn("secret-signed-blob", json.dumps(anthropic))

    def test_details_answer_becomes_thinking_block(self):
        text = (
            "Q1. Pick renew vs replace?\n\n"
            "<details><summary>Answer</summary>\n\n"
            "Correct: D\n\nBecause the description says when to call.</details>\n\n"
            "Reply answers, or next."
        )
        anthropic = message_from_response(completion(text), "auto")
        kinds = [block["type"] for block in anthropic["content"]]
        self.assertEqual(kinds, ["text", "thinking", "text"])
        thinking = anthropic["content"][1]["thinking"]
        self.assertIn("Correct: D", thinking)
        self.assertNotIn("<details", thinking)
        self.assertNotIn("<summary", thinking)
        self.assertIn("Q1.", anthropic["content"][0]["text"])
        self.assertIn("Reply answers", anthropic["content"][2]["text"])
        self.assertNotIn("<details", json.dumps(anthropic["content"][0]))

    def test_streamed_details_split_across_chunks_becomes_thinking(self):
        body = b"".join(
            sse_chunks(
                [
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "reasoning_content": "checking the answer",
                                    "content": "Q? <det",
                                },
                            }
                        ]
                    },
                    {
                        "choices": [
                            {"index": 0, "delta": {"content": "ails>Correct: B</det"}}
                        ]
                    },
                    {"choices": [{"index": 0, "delta": {"content": "ails> done"}}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                ]
            )
        )
        events = events_from_stream(body, "auto")
        starts = [
            data["content_block"]
            for name, data in events
            if name == "content_block_start"
        ]
        self.assertEqual(
            [block["type"] for block in starts],
            ["thinking", "text", "thinking", "text"],
        )
        deltas = [
            data["delta"] for name, data in events if name == "content_block_delta"
        ]
        thinking_text = "".join(
            delta["thinking"] for delta in deltas if delta["type"] == "thinking_delta"
        )
        self.assertIn("checking the answer", thinking_text)
        self.assertIn("Correct: B", thinking_text)
        text_deltas = [
            delta["text"] for delta in deltas if delta["type"] == "text_delta"
        ]
        self.assertEqual(text_deltas, ["Q? ", " done"])
        self.assertTrue(any(delta["type"] == "signature_delta" for delta in deltas))

    def test_upstream_error_message_variants(self):
        self.assertEqual(
            upstream_error_message(b'{"error":{"message":"quota"}}'), "quota"
        )
        self.assertEqual(upstream_error_message(b'{"error":"boom"}'), "boom")
        self.assertEqual(upstream_error_message(b"not-json"), "Upstream request failed")


class DecodeChunkedTests(unittest.TestCase):
    def test_decodes_chunked_body(self):
        raw = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"
        self.assertEqual(decode_chunked(raw), b"hello world")

    def test_ignores_truncated_trailer(self):
        self.assertEqual(decode_chunked(b"5\r\nhello"), b"hello")


class AnthropicMessagesEndpointTests(GatewayTestCase):
    def test_streamed_tool_call_round_trips_through_gateway(self):
        payloads = [
            {"choices": [{"index": 0, "delta": {"content": "Running"}}]},
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {
                                        "name": "Bash",
                                        "arguments": '{"command":"ls"}',
                                    },
                                }
                            ]
                        },
                    }
                ]
            },
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 5}},
        ]

        def responder(_body):
            return {
                "status": 200,
                "headers": {"Content-Type": "text/event-stream"},
                "chunks": sse_chunks(payloads),
            }

        upstream_url, upstream = self.start_upstream(responder)
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "opencode-a",
                    "baseUrl": upstream_url + "/v1",
                    "model": "model-a",
                }
            ]
        )

        status, _, body = self.request(
            gateway_url, "/v1/messages", {**ANTHROPIC_REQUEST, "stream": True}
        )
        self.assertEqual(status, 200)
        events = parse_sse(body)
        names = [name for name, _ in events]
        self.assertEqual(names[0], "message_start")
        self.assertEqual(names[-1], "message_stop")
        starts = [
            data["content_block"]
            for name, data in events
            if name == "content_block_start"
        ]
        self.assertEqual(starts[1]["type"], "tool_use")
        self.assertEqual(starts[1]["id"], "call_1")
        final = [data for name, data in events if name == "message_delta"][0]
        self.assertEqual(final["delta"]["stop_reason"], "tool_use")

        sent = upstream.calls[0][1]
        self.assertEqual(sent["model"], "model-a")
        self.assertEqual(sent["messages"][0]["role"], "system")
        self.assertEqual(sent["tools"][0]["function"]["name"], "Bash")

    def test_repairs_argument_keys_for_anthropic_tool_schema(self):
        request = {
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "read the file"}],
            "tools": [
                {
                    "name": "Read",
                    "description": "Read a file",
                    "input_schema": {
                        "type": "object",
                        "properties": {"file_path": {"type": "string"}},
                        "required": ["file_path"],
                    },
                }
            ],
        }
        body = completion(
            tool_calls=[tool_call(name="Read", arguments='{"path":"/tmp/a.html"}')],
            finish="tool_calls",
        )
        body["id"] = "chatcmpl-1"
        upstream_url, _ = self.start_upstream(
            lambda _payload: {
                "status": 200,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps(body).encode(),
            }
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "opencode-a",
                    "baseUrl": upstream_url + "/v1",
                    "model": "model-a",
                }
            ]
        )

        status, _, raw = self.request(gateway_url, "/v1/messages", request)

        self.assertEqual(status, 200)
        blocks = json.loads(raw)["content"]
        tool_use = [block for block in blocks if block["type"] == "tool_use"][0]
        self.assertEqual(tool_use["input"], {"file_path": "/tmp/a.html"})

    def test_stream_hides_details_and_reasoning_in_thinking_blocks(self):
        payloads = [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning": "drafting a quiz",
                            "reasoning_details": [
                                {
                                    "type": "reasoning.summary",
                                    "summary": "drafting a quiz",
                                },
                                {
                                    "type": "reasoning.encrypted",
                                    "data": "secret-signed-blob",
                                },
                            ],
                            "content": "Q1?",
                        },
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": (
                                "<details><summary>Answer</summary>"
                                "Correct: B</details>Reply."
                            )
                        },
                    }
                ]
            },
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]

        def responder(_body):
            return {
                "status": 200,
                "headers": {"Content-Type": "text/event-stream"},
                "chunks": sse_chunks(payloads),
            }

        upstream_url, _ = self.start_upstream(responder)
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "opencode-a",
                    "baseUrl": upstream_url + "/v1",
                    "model": "model-a",
                }
            ]
        )
        status, _, body = self.request(
            gateway_url, "/v1/messages", {**ANTHROPIC_REQUEST, "stream": True}
        )
        self.assertEqual(status, 200)
        self.assertNotIn(b"<details", body)
        self.assertNotIn(b"<summary", body)
        self.assertNotIn(b"secret-signed-blob", body)
        starts = [
            data["content_block"]
            for name, data in parse_sse(body)
            if name == "content_block_start"
        ]
        self.assertEqual(starts[0]["type"], "thinking")
        deltas = [
            data["delta"]
            for name, data in parse_sse(body)
            if name == "content_block_delta"
        ]
        thinking = "".join(
            delta["thinking"] for delta in deltas if delta["type"] == "thinking_delta"
        )
        self.assertIn("drafting a quiz", thinking)
        self.assertIn("Correct: B", thinking)
        self.assertEqual(thinking.count("drafting a quiz"), 1)

    def test_tool_result_turn_returns_role_tool_message(self):
        def responder(_body):
            return {
                "status": 200,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps(completion("done")).encode(),
            }

        upstream_url, upstream = self.start_upstream(responder)
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "opencode-a",
                    "baseUrl": upstream_url + "/v1",
                    "model": "model-a",
                }
            ]
        )

        status, _, body = self.request(
            gateway_url,
            "/v1/messages",
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 128,
                "messages": [
                    {"role": "user", "content": "list"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "call_1",
                                "name": "Bash",
                                "input": {"command": "ls"},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "call_1",
                                "content": "a.txt",
                            }
                        ],
                    },
                ],
            },
        )
        self.assertEqual(status, 200)
        message = json.loads(body)
        self.assertEqual(message["content"], [{"type": "text", "text": "done"}])
        sent = upstream.calls[0][1]
        self.assertEqual(sent["messages"][-1]["role"], "tool")
        self.assertEqual(sent["messages"][-1]["tool_call_id"], "call_1")

    def test_falls_back_to_second_provider(self):
        def limited(_body):
            return {"status": 429, "body": b'{"error":{"message":"quota"}}'}

        def served(_body):
            return {
                "status": 200,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps(completion("second")).encode(),
            }

        first_url, _ = self.start_upstream(limited)
        second_url, _ = self.start_upstream(served)
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "opencode-a",
                    "providerFamily": "opencode",
                    "baseUrl": first_url + "/v1",
                    "model": "model-a",
                    "retryStatuses": [429],
                },
                {
                    "name": "opencode-b",
                    "providerFamily": "opencode-b",
                    "baseUrl": second_url + "/v1",
                    "model": "model-b",
                },
            ]
        )
        status, _, body = self.request(
            gateway_url, "/v1/messages", {**ANTHROPIC_REQUEST, "stream": False}
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(body)["content"], [{"type": "text", "text": "second"}]
        )

    def test_all_providers_failing_returns_anthropic_error(self):
        url, _ = self.start_upstream(
            lambda _body: {"status": 429, "body": b'{"error":{"message":"quota"}}'}
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "opencode-a",
                    "baseUrl": url + "/v1",
                    "model": "model-a",
                    "retryStatuses": [429],
                }
            ]
        )
        status, _, body = self.request(
            gateway_url, "/v1/messages", {**ANTHROPIC_REQUEST, "stream": False}
        )
        self.assertEqual(status, 429)
        error = json.loads(body)
        self.assertEqual(error["type"], "error")
        self.assertEqual(error["error"]["type"], "rate_limit_error")
        self.assertEqual(error["error"]["message"], "quota")

    def test_rejects_unknown_model_when_gateway_serves_many(self):
        _, gateway_url = self.start_gateway(
            [{"baseUrl": "http://127.0.0.1:1/v1", "model": "unused"}],
            ["auto", "other"],
        )
        status, _, body = self.request(gateway_url, "/v1/messages", ANTHROPIC_REQUEST)
        self.assertEqual(status, 400)
        error = json.loads(body)
        self.assertEqual(error["error"]["type"], "invalid_request_error")

    def test_count_tokens_returns_estimate(self):
        _, gateway_url = self.start_gateway(
            [{"baseUrl": "http://127.0.0.1:1/v1", "model": "unused"}]
        )
        status, _, body = self.request(
            gateway_url, "/v1/messages/count_tokens", ANTHROPIC_REQUEST
        )
        self.assertEqual(status, 200)
        self.assertGreater(json.loads(body)["input_tokens"], 0)

    def test_malformed_body_returns_anthropic_error(self):
        _, gateway_url = self.start_gateway(
            [{"baseUrl": "http://127.0.0.1:1/v1", "model": "unused"}]
        )
        from urllib.error import HTTPError
        from urllib.request import Request, urlopen

        request = Request(
            gateway_url + "/v1/messages",
            data=b"not-json",
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(HTTPError) as raised:
            urlopen(request, timeout=5)
        self.assertEqual(raised.exception.code, 400)
        self.assertEqual(json.loads(raised.exception.read())["type"], "error")


if __name__ == "__main__":
    unittest.main()
