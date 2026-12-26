"""Schema-driven repair of model-chosen tool argument names.

Models memorise one harness's tool dialect at a time: Claude Code names the
file argument ``file_path``, pi and OpenCode call it ``path``. A gateway that
serves all of those clients through one model therefore sees calls with a key
the client's own schema does not declare, and clients reject the whole call
instead of asking again (OpenCode v2: ``Invalid arguments for tool "read":
- path: Missing key``).

Repair is driven by the request's tool schemas, never by a guess at the
model's intent: an unrecognised key is renamed only when the schema declares a
property it is missing, and only when the two names are the same word modulo
case/separators or belong to one known alias group. Extra keys with no declared
counterpart are dropped, because clients validate arguments against that same
schema and reject the whole call otherwise. A schema with no declared
properties is left untouched.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence

# Spelling variants seen for the same argument across harnesses. Names are
# compared after lower-casing and dropping separators, so "file_path",
# "filePath" and "file-path" all land in one group.
_ALIAS_GROUPS: tuple[frozenset[str], ...] = (
    frozenset(
        {"path", "filepath", "file", "filename", "dir", "directory", "targetfile"}
    ),
    frozenset({"oldtext", "oldstring", "oldstr", "oldvalue"}),
    frozenset({"newtext", "newstring", "newstr", "newvalue"}),
)

_SEPARATORS = re.compile(r"[^a-z0-9]+")


def tool_argument_schemas(tools: object) -> dict[str, dict[str, object]]:
    """Map tool name -> JSON schema of its arguments for OpenAI-style tools."""
    schemas: dict[str, dict[str, object]] = {}
    for entry in tools if isinstance(tools, list) else []:
        if not isinstance(entry, dict):
            continue
        function = entry.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        parameters = function.get("parameters")
        if isinstance(name, str) and name and isinstance(parameters, dict):
            schemas[name] = parameters
    return schemas


def _normalize_name(name: object) -> str:
    if not isinstance(name, str):
        return ""
    return _SEPARATORS.sub("", name.lower())


def _alias_group(name: object) -> frozenset[str] | None:
    key = _normalize_name(name)
    for group in _ALIAS_GROUPS:
        if key in group:
            return group
    return None


def _properties(schema: Mapping[str, object]) -> dict[str, object]:
    properties = schema.get("properties")
    return properties if isinstance(properties, dict) else {}


def _wanted_keys(
    schema: Mapping[str, object], declared: Mapping[str, object]
) -> list[str]:
    """Declared properties the call is expected to carry."""
    required = schema.get("required")
    if isinstance(required, list):
        return [key for key in required if isinstance(key, str) and key in declared]
    # Schemas without `required` still declare what a call may carry; treat
    # every property as a usable rename target.
    return list(declared)


def _name_matches(incoming: object, wanted: str) -> bool:
    if _normalize_name(incoming) == _normalize_name(wanted):
        return True
    group = _alias_group(wanted)
    return group is not None and _normalize_name(incoming) in group


def _plan_renames(
    args: Mapping[str, object], schema: Mapping[str, object]
) -> dict[str, str]:
    """Map incoming argument keys to the schema keys that should hold them."""
    declared = _properties(schema)
    if not declared:
        return {}
    unknown = [key for key in args if key not in declared]
    if not unknown:
        return {}
    renames: dict[str, str] = {}
    used: set[str] = set()
    for wanted in _wanted_keys(schema, declared):
        if wanted in args:
            continue
        for incoming in unknown:
            if incoming in used or not _name_matches(incoming, wanted):
                continue
            renames[incoming] = wanted
            used.add(incoming)
            break
    return renames


def _parse_array_value(value: object) -> tuple[object, bool]:
    """Coerce a JSON-encoded array or a bare item into the declared array form."""
    parsed = value
    changed = False
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except ValueError:
            return value, False
        changed = True
    if isinstance(parsed, Mapping):
        return [parsed], True
    if isinstance(parsed, list):
        return parsed, changed
    return value, False


def _hoist_flat_item(
    arguments: Mapping[str, object],
    declared: Mapping[str, object],
    items: Mapping[str, object],
    array_name: str,
) -> tuple[dict[str, object], bool]:
    """Move item fields sent flat into a one-element array entry."""
    hoisted = dict(arguments)
    flat: dict[str, object] = {}
    for wanted in _properties(items):
        for incoming in hoisted:
            if incoming in declared or not _name_matches(incoming, wanted):
                continue
            flat[wanted] = hoisted.pop(incoming)
            break
    if not flat:
        return hoisted, False
    existing = hoisted.get(array_name)
    entries = list(existing) if isinstance(existing, list) else []
    entries.append(flat)
    hoisted[array_name] = entries
    return hoisted, True


def _normalize_arrays(
    arguments: Mapping[str, object], schema: Mapping[str, object]
) -> tuple[dict[str, object], bool]:
    """Accept the array dialects clients themselves accept.

    Harnesses tolerate an array argument encoded as a JSON string, sent as a
    single item object, or replaced by the item's own fields at the top level
    (pi's ``edit`` takes a flat ``oldText``/``newText``). Normalising here keeps
    the check schema-driven instead of hard-coding one harness's spelling.
    """
    declared = _properties(schema)
    normalized = dict(arguments)
    changed = False
    for name, prop in declared.items():
        items = prop.get("items") if isinstance(prop, Mapping) else None
        if not isinstance(items, Mapping):
            continue
        if name in normalized:
            normalized[name], coerced = _parse_array_value(normalized[name])
            changed = changed or coerced
        normalized, hoisted = _hoist_flat_item(normalized, declared, items, name)
        changed = changed or hoisted
    return normalized, changed


def _repair_nested(value: object, prop: Mapping[str, object]) -> tuple[object, bool]:
    """Repair objects nested in declared properties (array items, sub-objects)."""
    kind = prop.get("type")
    if kind == "object" and isinstance(value, Mapping):
        return repair_arguments(value, prop)
    items = prop.get("items")
    if kind != "array" or not isinstance(value, list) or not isinstance(items, Mapping):
        return value, False
    repaired: list[object] = []
    changed = False
    for item in value:
        if isinstance(item, Mapping):
            item, item_changed = repair_arguments(item, items)
            changed = changed or item_changed
        repaired.append(item)
    return repaired, changed


def repair_arguments(
    arguments: Mapping[str, object], schema: Mapping[str, object]
) -> tuple[dict[str, object], bool]:
    """Rename or drop undeclared argument keys, preserving their order."""
    if not isinstance(arguments, Mapping) or not isinstance(schema, Mapping):
        return dict(arguments) if isinstance(arguments, Mapping) else {}, False
    declared = _properties(schema)
    if not declared:
        return dict(arguments), False
    arguments, changed = _normalize_arrays(arguments, schema)
    renames = _plan_renames(arguments, schema)
    repaired: dict[str, object] = {}
    changed = changed or bool(renames)
    for key, value in arguments.items():
        target = renames.get(key, key)
        prop = declared.get(target)
        if not isinstance(prop, Mapping):
            changed = True
            continue
        value, nested_changed = _repair_nested(value, prop)
        repaired[target] = value
        changed = changed or nested_changed
    return repaired, changed


def repair_arguments_json(text: object, schema: object) -> tuple[object, bool]:
    """Repair the JSON-encoded arguments string of a single tool call."""
    if not isinstance(text, str) or not text.strip() or not isinstance(schema, dict):
        return text, False
    try:
        arguments = json.loads(text)
    except Exception:
        return text, False
    if not isinstance(arguments, dict):
        return text, False
    repaired, changed = repair_arguments(arguments, schema)
    if not changed:
        return text, False
    encoded = json.dumps(repaired, ensure_ascii=False, separators=(",", ":"))
    return encoded, True


def _repair_call(call: object, schemas: Mapping[str, Mapping[str, object]]) -> bool:
    if not isinstance(call, dict):
        return False
    function = call.get("function")
    if not isinstance(function, dict):
        return False
    name = function.get("name")
    schema = schemas.get(name) if isinstance(name, str) else None
    if not isinstance(schema, Mapping):
        return False
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        repaired, changed = repair_arguments_json(arguments, schema)
        if changed:
            function["arguments"] = repaired
        return changed
    if isinstance(arguments, dict):
        repaired, changed = repair_arguments(arguments, schema)
        if changed:
            function["arguments"] = repaired
        return changed
    return False


def repair_response_arguments(
    body: bytes, schemas: Mapping[str, Mapping[str, object]]
) -> tuple[bytes, bool]:
    """Repair tool-call arguments of a non-stream chat completion body."""
    if not schemas:
        return body, False
    try:
        payload = json.loads(body)
    except Exception:
        return body, False
    if not isinstance(payload, dict):
        return body, False
    changed = False
    for choice in payload.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            changed = _repair_call(call, schemas) or changed
    if not changed:
        return body, False
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return encoded.encode("utf-8"), True


def _sse_events(text: str) -> list[dict[str, object] | str] | None:
    """Parsed SSE payloads, with "[DONE]" kept verbatim; None if unparseable."""
    events: list[dict[str, object] | str] = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        data = "\n".join(
            line[5:].lstrip() for line in block.split("\n") if line.startswith("data:")
        )
        if not data:
            continue
        if data.strip() == "[DONE]":
            events.append("[DONE]")
            continue
        try:
            event = json.loads(data)
        except Exception:
            return None
        if not isinstance(event, dict):
            return None
        events.append(event)
    return events


def _accumulate_calls(
    events: Sequence[Mapping[str, object]],
) -> dict[tuple[object, object], dict[str, object]]:
    """Group streamed tool-call fragments per (choice index, call index)."""
    calls: dict[tuple[object, object], dict[str, object]] = {}
    for event in events:
        for choice in event.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            for call in delta.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                key = (choice.get("index", 0), call.get("index", 0))
                record = calls.setdefault(
                    key, {"name": [], "arguments": [], "slots": []}
                )
                function = call.get("function")
                if not isinstance(function, dict):
                    continue
                if isinstance(function.get("name"), str):
                    record["name"].append(function["name"])
                if isinstance(function.get("arguments"), str):
                    record["arguments"].append(function["arguments"])
                    record["slots"].append(function)
    return calls


def _apply_record(record: Mapping[str, object], schemas: Mapping[str, object]) -> bool:
    name = "".join(record["name"]).strip()
    schema = schemas.get(name)
    slots = record["slots"]
    if not isinstance(schema, Mapping) or not slots:
        return False
    repaired, changed = repair_arguments_json("".join(record["arguments"]), schema)
    if not changed:
        return False
    # Clients concatenate argument fragments, so a single full payload in the
    # last fragment rebuilds exactly the repaired arguments.
    for slot in slots[:-1]:
        slot["arguments"] = ""
    slots[-1]["arguments"] = repaired
    return True


def _render_sse(events: Iterable[dict[str, object] | str]) -> bytes:
    chunks = []
    for event in events:
        if isinstance(event, str):
            chunks.append(f"data: {event}\n\n")
            continue
        encoded = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        chunks.append(f"data: {encoded}\n\n")
    return "".join(chunks).encode("utf-8")


def repair_sse_arguments(
    body: bytes, schemas: Mapping[str, Mapping[str, object]]
) -> tuple[bytes, bool]:
    """Repair streamed tool-call argument fragments in a buffered SSE body."""
    if not schemas:
        return body, False
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        return body, False
    if "tool_calls" not in text:
        return body, False
    events = _sse_events(text)
    if events is None:
        return body, False
    parsed = [event for event in events if not isinstance(event, str)]
    changed = False
    for record in _accumulate_calls(parsed).values():
        changed = _apply_record(record, schemas) or changed
    if not changed:
        return body, False
    return _render_sse(events), True
