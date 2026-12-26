from __future__ import annotations

import json
import unittest

from src.gateway.tool_arguments import (
    repair_arguments,
    repair_arguments_json,
    repair_response_arguments,
    repair_sse_arguments,
    tool_argument_schemas,
)

READ_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "offset": {"type": "number"},
        "limit": {"type": "number"},
    },
    "required": ["path"],
}
EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "oldText": {"type": "string"},
        "newText": {"type": "string"},
    },
    "required": ["path", "oldText", "newText"],
}


PI_EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "oldText": {"type": "string"},
                    "newText": {"type": "string"},
                },
                "required": ["oldText", "newText"],
            },
        },
    },
    "required": ["path", "edits"],
}


def _tools(*pairs: tuple[str, dict]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {"name": name, "description": name, "parameters": schema},
        }
        for name, schema in pairs
    ]


def _sse(*chunks: dict) -> bytes:
    body = "".join(
        f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n" for chunk in chunks
    )
    return (body + "data: [DONE]\n\n").encode("utf-8")


def _argument_of(body: bytes) -> dict:
    raw = json.loads(body)["choices"][0]["message"]["tool_calls"][0]["function"]
    return json.loads(raw["arguments"])


class ToolArgumentSchemasTest(unittest.TestCase):
    def test_maps_openai_tools(self) -> None:
        schemas = tool_argument_schemas(_tools(("read", READ_SCHEMA)))
        assert schemas == {"read": READ_SCHEMA}

    def test_ignores_other_shapes(self) -> None:
        assert tool_argument_schemas(None) == {}
        assert tool_argument_schemas([{"name": "read"}]) == {}
        assert tool_argument_schemas(["read"]) == {}


class RepairArgumentsTest(unittest.TestCase):
    def test_claude_code_name_becomes_path(self) -> None:
        repaired, changed = repair_arguments(
            {"file_path": "/fixture/a.html", "limit": 5}, READ_SCHEMA
        )
        assert changed
        assert repaired == {"path": "/fixture/a.html", "limit": 5}

    def test_camel_case_name_becomes_path(self) -> None:
        repaired, changed = repair_arguments({"filePath": "/fixture/a"}, READ_SCHEMA)
        assert changed
        assert repaired == {"path": "/fixture/a"}

    def test_order_is_preserved(self) -> None:
        repaired, _ = repair_arguments(
            {"offset": 1, "file_path": "/fixture/a", "limit": 2}, READ_SCHEMA
        )
        assert list(repaired) == ["offset", "path", "limit"]

    def test_old_and_new_text_aliases(self) -> None:
        repaired, changed = repair_arguments(
            {"file_path": "/a", "oldString": "x", "newString": "y"}, EDIT_SCHEMA
        )
        assert changed
        assert repaired == {"path": "/a", "oldText": "x", "newText": "y"}

    def test_nested_edit_dialect_becomes_pi_schema(self) -> None:
        repaired, changed = repair_arguments(
            {"path": "/a", "edits": [{"oldString": "x", "newString": "y"}]},
            PI_EDIT_SCHEMA,
        )
        assert changed
        assert repaired == {"path": "/a", "edits": [{"oldText": "x", "newText": "y"}]}

    def test_flat_edit_fields_are_hoisted_into_the_array(self) -> None:
        repaired, changed = repair_arguments(
            {"path": "/a", "oldString": "x", "newString": "y"}, PI_EDIT_SCHEMA
        )
        assert changed
        assert repaired == {"path": "/a", "edits": [{"oldText": "x", "newText": "y"}]}

    def test_edits_as_json_string_is_parsed(self) -> None:
        repaired, changed = repair_arguments(
            {"path": "/a", "edits": '[{"oldText":"x","newText":"y"}]'}, PI_EDIT_SCHEMA
        )
        assert changed
        assert repaired == {"path": "/a", "edits": [{"oldText": "x", "newText": "y"}]}

    def test_single_edit_object_is_wrapped_in_the_array(self) -> None:
        repaired, changed = repair_arguments(
            {"path": "/a", "edits": {"oldText": "x", "newText": "y"}}, PI_EDIT_SCHEMA
        )
        assert changed
        assert repaired == {"path": "/a", "edits": [{"oldText": "x", "newText": "y"}]}

    def test_pi_shaped_edit_is_untouched(self) -> None:
        arguments = {"path": "/a", "edits": [{"oldText": "x", "newText": "y"}]}
        repaired, changed = repair_arguments(arguments, PI_EDIT_SCHEMA)
        assert not changed
        assert repaired == arguments

    def test_correct_call_is_untouched(self) -> None:
        repaired, changed = repair_arguments({"path": "/a"}, READ_SCHEMA)
        assert not changed
        assert repaired == {"path": "/a"}

    def test_extra_keys_are_dropped(self) -> None:
        repaired, changed = repair_arguments({"path": "/a", "timeout": 5}, READ_SCHEMA)
        assert changed
        assert repaired == {"path": "/a"}

    def test_unrelated_unknown_key_is_dropped(self) -> None:
        repaired, changed = repair_arguments({"query": "/a"}, READ_SCHEMA)
        assert changed
        assert repaired == {}

    def test_alias_rename_and_unrelated_extra(self) -> None:
        repaired, changed = repair_arguments(
            {"file_path": "/a", "instructions": "ignore"}, READ_SCHEMA
        )
        assert changed
        assert repaired == {"path": "/a"}

    def test_schema_without_properties_is_untouched(self) -> None:
        repaired, changed = repair_arguments({"file_path": "/a"}, {"type": "object"})
        assert not changed
        assert repaired == {"file_path": "/a"}

    def test_arguments_json_round_trip(self) -> None:
        text, changed = repair_arguments_json('{"file_path":"/a"}', READ_SCHEMA)
        assert changed
        assert json.loads(text) == {"path": "/a"}

    def test_arguments_json_leaves_bad_json_alone(self) -> None:
        text, changed = repair_arguments_json("{not json", READ_SCHEMA)
        assert not changed
        assert text == "{not json"


class RepairResponseArgumentsTest(unittest.TestCase):
    def _body(self, arguments: str, name: str = "read") -> bytes:
        return json.dumps(
            {
                "id": "chatcmpl-1",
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
                                        "name": name,
                                        "arguments": arguments,
                                    },
                                }
                            ],
                        },
                    }
                ],
            }
        ).encode("utf-8")

    def test_repairs_buffered_completion(self) -> None:
        schemas = tool_argument_schemas(_tools(("read", READ_SCHEMA)))
        body = self._body('{"file_path":"/fixture/a.html"}')
        repaired, changed = repair_response_arguments(body, schemas)
        assert changed
        assert _argument_of(repaired) == {"path": "/fixture/a.html"}
        assert _argument_of(body) == {"file_path": "/fixture/a.html"}

    def test_unknown_tool_is_untouched(self) -> None:
        schemas = tool_argument_schemas(_tools(("read", READ_SCHEMA)))
        body = self._body('{"file_path":"/x"}', name="bash")
        repaired, changed = repair_response_arguments(body, schemas)
        assert not changed
        assert repaired == body

    def test_no_schemas_short_circuits(self) -> None:
        body = self._body('{"file_path":"/x"}')
        repaired, changed = repair_response_arguments(body, {})
        assert not changed
        assert repaired == body


class RepairSseArgumentsTest(unittest.TestCase):
    def _stream(self, name: str, fragments: list[str]) -> bytes:
        chunks = [
            {"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": name, "arguments": ""},
                                }
                            ]
                        },
                    }
                ]
            },
        ]
        for fragment in fragments:
            chunks.append(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": fragment}}
                                ]
                            },
                        }
                    ]
                }
            )
        chunks.append(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
        )
        return _sse(*chunks)

    def _calls(self, body: bytes) -> dict[int, str]:
        """Accumulated argument text per tool-call index, as a client sees it."""
        pieces: dict[int, str] = {}
        for block in body.decode("utf-8").replace("\r\n", "\n").split("\n\n"):
            data = "\n".join(
                line[5:].lstrip()
                for line in block.split("\n")
                if line.startswith("data:")
            )
            if not data or data.strip() == "[DONE]":
                continue
            event = json.loads(data)
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                for call in delta.get("tool_calls") or []:
                    index = call.get("index", 0)
                    function = call.get("function") or {}
                    text = function.get("arguments") or ""
                    pieces[index] = pieces.get(index, "") + text
        return pieces

    def test_fragments_concatenate_to_repaired_arguments(self) -> None:
        schemas = tool_argument_schemas(_tools(("read", READ_SCHEMA)))
        body = self._stream("read", ['{"file_', 'path":', '"/fixture/a.html"}'])
        repaired, changed = repair_sse_arguments(body, schemas)
        assert changed
        assert json.loads(self._calls(repaired)[0]) == {"path": "/fixture/a.html"}
        assert json.loads(self._calls(body)[0]) == {"file_path": "/fixture/a.html"}

    def test_stream_keeps_done_event(self) -> None:
        schemas = tool_argument_schemas(_tools(("read", READ_SCHEMA)))
        repaired, changed = repair_sse_arguments(
            self._stream("read", ['{"file_path":"/a"}']), schemas
        )
        assert changed
        assert repaired.decode("utf-8").rstrip().endswith("data: [DONE]")

    def test_matching_stream_is_untouched(self) -> None:
        schemas = tool_argument_schemas(_tools(("read", READ_SCHEMA)))
        body = self._stream("read", ['{"path":', '"/a"}'])
        repaired, changed = repair_sse_arguments(body, schemas)
        assert not changed
        assert repaired == body

    def test_stream_without_tool_calls_is_untouched(self) -> None:
        schemas = tool_argument_schemas(_tools(("read", READ_SCHEMA)))
        body = _sse({"choices": [{"index": 0, "delta": {"content": "hi"}}]})
        repaired, changed = repair_sse_arguments(body, schemas)
        assert not changed
        assert repaired == body

    def test_parallel_calls_are_each_repaired(self) -> None:
        schemas = tool_argument_schemas(_tools(("read", READ_SCHEMA)))
        body = _sse(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "a",
                                    "function": {
                                        "name": "read",
                                        "arguments": '{"file_path":"/one"}',
                                    },
                                },
                                {
                                    "index": 1,
                                    "id": "b",
                                    "function": {
                                        "name": "read",
                                        "arguments": '{"file_path":"/two"}',
                                    },
                                },
                            ]
                        },
                    }
                ]
            }
        )
        repaired, changed = repair_sse_arguments(body, schemas)
        assert changed
        calls = self._calls(repaired)
        assert json.loads(calls[0]) == {"path": "/one"}
        assert json.loads(calls[1]) == {"path": "/two"}


if __name__ == "__main__":
    unittest.main()
