import json
import unittest

from src.gateway.tool_call_repair import (
    parse_text_tool_calls,
    repair_openai_message,
    repair_openai_response_body,
    repair_sse_body,
)


def chunk(delta, finish_reason=None):
    return {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def sse_body(content, newline="\n"):
    events = [
        chunk({"role": "assistant", "content": content}),
        chunk({}, "stop"),
    ]
    return (
        "".join(
            f"data: {json.dumps(event)}{newline}{newline}" for event in events
        ).encode()
        + f"data: [DONE]{newline}{newline}".encode()
    )


def write_call(content):
    return (
        "```tool_call\n"
        '{"name": "write", "arguments": {"path": "/tmp/a.md", "content": '
        + json.dumps(content)
        + "}}\n```"
    )


class ToolCallRepairTests(unittest.TestCase):
    def test_parses_fenced_tool_call(self):
        text = (
            "```tool_call\n"
            '{"name": "write", "arguments": {"path": "/tmp/a.txt", "content": "hi"}}'
            "\n```"
        )
        calls = parse_text_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "write")
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"])["path"], "/tmp/a.txt"
        )

    def test_parses_tool_call_with_markdown_fences_in_arguments(self):
        # Gemini emits file content that contains its own ``` fences.
        text = write_call("```text\n 1 | 2 | 3\n```\nDone")
        calls = parse_text_tool_calls(text)
        self.assertEqual(len(calls), 1)
        args = json.loads(calls[0]["function"]["arguments"])
        self.assertEqual(args["content"], "```text\n 1 | 2 | 3\n```\nDone")

    def test_parses_tool_call_without_closing_fence(self):
        text = '```tool_call\n{"name": "write", "arguments": {"path": "/tmp/a.txt"}}'
        calls = parse_text_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "write")

    def test_parses_nested_function_shape_with_arguments(self):
        text = (
            "```tool_call\n"
            '{"function": {"name": "write", "arguments": {"path": "/tmp/a.txt"}}}\n'
            "```"
        )
        calls = parse_text_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"])["path"], "/tmp/a.txt"
        )

    def test_parses_multiple_tool_call_fences(self):
        text = (
            '```tool_call\n{"name": "read", "arguments": {"path": "a"}}\n```\n'
            "between\n"
            '```tool_call\n{"name": "write", "arguments": {"path": "b"}}\n```'
        )
        calls = parse_text_tool_calls(text)
        self.assertEqual(
            [call["function"]["name"] for call in calls], ["read", "write"]
        )

    def test_leaves_existing_tool_calls_untouched(self):
        message = {
            "role": "assistant",
            "content": write_call("hi"),
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                }
            ],
        }
        repaired, changed = repair_openai_message(message)
        self.assertFalse(changed)
        self.assertIs(repaired, message)

    def test_repairs_non_stream_body(self):
        body = json.dumps(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": write_call("```sh\necho hi\n```"),
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
        ).encode()
        repaired, changed = repair_openai_response_body(body)
        self.assertTrue(changed)
        choice = json.loads(repaired)["choices"][0]
        self.assertIsNone(choice["message"]["content"])
        args = json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["content"], "```sh\necho hi\n```")
        self.assertEqual(choice["finish_reason"], "tool_calls")

    def test_repairs_sse_stream(self):
        repaired, changed = repair_sse_body(
            sse_body(write_call("```text\n 1 | 2 | 3\n```"))
        )
        self.assertTrue(changed)
        text = repaired.decode()
        self.assertIn('"tool_calls"', text)
        self.assertIn('"name":"write"', text)
        self.assertIn('"finish_reason":"tool_calls"', text)
        self.assertNotIn("tool_call\\n{", text)
        self.assertIn("data: [DONE]", text)

    def test_leaves_native_tool_call_stream_untouched(self):
        events = [
            chunk({"role": "assistant", "content": None}),
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "write", "arguments": "{}"},
                        }
                    ]
                }
            ),
            chunk({}, "tool_calls"),
        ]
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        body = (body + "data: [DONE]\n\n").encode()
        repaired, changed = repair_sse_body(body)
        self.assertFalse(changed)
        self.assertEqual(repaired, body)

    def test_repairs_sse_stream_with_crlf_line_endings(self):
        repaired, changed = repair_sse_body(sse_body(write_call("hi"), newline="\r\n"))
        self.assertTrue(changed)
        self.assertIn('"name":"write"', repaired.decode())

    def test_leaves_sse_body_without_tool_call_untouched(self):
        body = b"data: hello\n\n"
        repaired, changed = repair_sse_body(body)
        self.assertFalse(changed)
        self.assertEqual(repaired, body)

    def test_leaves_non_utf8_sse_body_untouched(self):
        body = b"\xff\xfe tool_call"
        repaired, changed = repair_sse_body(body)
        self.assertFalse(changed)
        self.assertEqual(repaired, body)

    def test_leaves_sse_stream_with_malformed_json_untouched(self):
        body = b"data: {not-json tool_call}\n\n"
        repaired, changed = repair_sse_body(body)
        self.assertFalse(changed)
        self.assertEqual(repaired, body)

    def test_skips_non_object_sse_payloads_when_repairing(self):
        body = b"data: 123\n\n" + sse_body(write_call("hi"))
        repaired, changed = repair_sse_body(body)
        self.assertTrue(changed)
        self.assertIn('"name":"write"', repaired.decode())

    def test_repaired_sse_stream_defaults_missing_template_fields(self):
        event = {"choices": [{"delta": {"content": write_call("hi")}}]}
        body = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()
        repaired, changed = repair_sse_body(body)
        self.assertTrue(changed)
        first = json.loads(repaired.decode().splitlines()[0][len("data: ") :])
        self.assertTrue(first["id"].startswith("chatcmpl-"))
        self.assertIsNone(first["model"])
        self.assertEqual(first["created"], 0)


if __name__ == "__main__":
    unittest.main()
