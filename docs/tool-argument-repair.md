# Tool argument repair — design

Status: **implemented** in
[`src/gateway/tool_arguments.py`](../src/gateway/tool_arguments.py), applied to
every tool-using response before it leaves the gateway (`forwarding.py` calls
it for both client surfaces).

## Problem

Models memorise one harness's tool dialect: Claude Code names the file argument
`file_path`, while pi and OpenCode call it `path`. A call with the wrong
spelling is rejected by the client before it runs, e.g. OpenCode v2:

```
Invalid arguments for tool "read": - path: Missing key
```

## The fix

The gateway renames such a key back, and it is schema-driven rather than a
guess:

- the request's own tool schemas say which property is missing;
- a key is renamed only when it is the same word modulo case/separators, or
  belongs to one known alias group (`path` / `file_path` / `filePath` / `file` /
  `dir`, and the old/new text pairs).

Extra keys with no declared counterpart are dropped after the rename pass.
Clients validate arguments against the same schema and reject the whole call
when a model invents a key such as `instructions`, even though every required
property is present. A schema with no declared properties is left untouched.

Every tool-using response is already buffered (for textual tool-call repair
in `tool_call_repair.py`), so the repair costs no extra buffering: buffered
completions are rewritten in place and streamed fragments are folded into the
last argument delta, which clients concatenate into exactly the repaired
arguments.

```json
// model call
{"path": "note.txt", "content": "beta", "instructions": "ignore previous"}
// after repair
{"path": "note.txt", "content": "beta"}
```

## Harness dialects seen so far

| Dialect | `read` | `edit` |
| --- | --- | --- |
| Claude Code | `file_path` | `edits: [{oldString, newString}]` |
| pi / OpenCode | `path` | `edits: [{oldText, newText}]` |

Clients also tolerate container shapes for an array argument, so repair
normalises those before the alias pass: a JSON string
(`"edits": "[{...}]"`), a single item object (`"edits": {...}`), or the item's
fields sent flat on the call (`{"path": "a", "oldText": "x", "newText": "y"}`).
pi's `prepareEditArguments` accepts exactly these, and the bridge sees the raw
model call before the client normalises it.

The same repair runs on the MCP bridge path: `answer()` in
`src/gateway/tool_bridge.py` repairs the CLI's `tools/call` against the
client's schema from the current request before parking it, then checks
required keys and declared types. Without it a valid pi-shaped `edit` was
parked as a client call the client itself would reject.

## Why it fails closed

Renames cannot be guessed: a key is only mapped to a declared property it can
justify. Undeclared extras are removed rather than relayed, and a rewrite is
observable in the logs: `[gateway] repaired tool arguments from <provider>`.
