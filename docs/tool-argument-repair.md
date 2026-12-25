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

## Why it fails closed

Renames cannot be guessed: a key is only mapped to a declared property it can
justify. Undeclared extras are removed rather than relayed, and a rewrite is
observable in the logs: `[gateway] repaired tool arguments from <provider>`.
