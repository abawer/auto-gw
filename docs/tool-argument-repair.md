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

Every tool-using response is already buffered (for textual tool-call repair
in `tool_call_repair.py`), so the repair costs no extra buffering: buffered
completions are rewritten in place and streamed fragments are folded into the
last argument delta, which clients concatenate into exactly the repaired
arguments.

## Why it fails closed

Anything the schema cannot justify is left untouched, so the client still
reports its own accurate error instead of the gateway guessing. A rewrite is
observable in the logs: `[gateway] repaired tool arguments from <provider>`.
