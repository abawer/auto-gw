# MCP tool bridge — design (implemented)

Status: **implemented**. The registry (`src/gateway/tool_bridge.py`), the MCP
child (`src/headless/mcp_bridge/`), and the loopback endpoint
(`src/gateway/tool_bridge_handler.py`) are wired for every headless provider:
OpenCode CLI (`opencode run`), Codex CLI (`codex exec --json`), and free-pi
(`pi --print --mode json --no-session`). Both client surfaces use it — OpenAI
`tool_calls` / `tool` and Anthropic `tool_use` / `tool_result`. Tool-bearing
requests on HTTP-API providers (OpenCode API mode, Kilo, Gemini, Freebuff) use
their native upstream tool calling instead. This is the only tool path on
headless providers: the legacy Codex app-server bridge (`appserver.py`,
`bridge.py`) and its tests were deleted.

## Problem

Client `tools` are dropped on every headless provider path:

- `src/headless/runner.py:render_prompt_for_headless` flattens messages to
  text, so the model never learns a tool exists.
- `opencode run` has no dynamic-tool API, and `codex exec` / headless `pi`
  cannot emit `tool_calls` to the client — the CLI wants to *execute* tools,
  not return them.

So a tool-bearing request only works after `./cli next` rotates to an
HTTP-API provider. That made the fallback chain unusable for agentic
clients.

## The idea

Expose the client's tools to the headless CLI as a **stdio MCP server** whose
`tools/call` blocks until the *client* answers. The gateway mediates:

```
agent ──POST /v1/chat/completions or /v1/messages (tools)──▶ gateway
                   │ spawn headless CLI (OpenCode / Codex / pi), cwd = per-run tmpdir
                   │        └─ stdio MCP "gwbridge" (tools = this request's tools)
                   │                 │ tools/call ──▶ POST /internal/bridge/call (blocks)
                   ▼◀─────────────────────────────────
       responds tool_calls / tool_use to the agent, CLI process stays parked
agent executes the call locally (its own machine, its own permissions)
agent ──POST (with tool results)──▶ gateway unblocks the parked call
                   │                                     │
                   │        MCP returns the result ──────┘
                   ▼
       CLI continues; gateway waits for the next park or the final text
```

```mermaid
sequenceDiagram
    participant Client
    participant GW as Gateway
    participant CLI as Headless CLI (OpenCode / Codex / pi)
    participant MCP as stdio MCP child (gwbridge)

    Client->>GW: POST /v1/chat/completions or /v1/messages (tools)
    GW->>CLI: spawn with per-run MCP config (process stays alive)
    CLI->>MCP: tools/list
    MCP-->>CLI: request tools as MCP tools
    CLI->>MCP: tools/call
    MCP->>GW: POST /internal/bridge/call (blocks)
    GW-->>Client: tool_calls / tool_use, CLI parked
    Client->>GW: next request carries tool results
    GW->>MCP: unblock matching parked call
    MCP-->>CLI: tool result
    CLI->>GW: continue turn and finish
    GW-->>Client: final text (or next tool_call batch)
```

The bridge preserves each client's API contract: OpenAI-compatible clients use
`tool_calls` / `tool` messages, while Anthropic-compatible clients use
`tool_use` / `tool_result`. Both surfaces share the same parked-call bridge.

## Why not a third container

The MCP server must be a **stdio child of the CLI**, and the CLI runs *inside
the gateway container* (the gateway spawns `opencode run`, `codex exec --json`,
or headless `pi`). A separate compose service would force HTTP MCP plus a hop
back to the gateway, and the parking state still has to live in the gateway,
because the agent's next HTTP request lands there. A third service adds a
network dependency and duplicates state without removing a single gateway
change. `compose.yaml` stays at two services.

## Why not OpenCode-only

Verified live in the container (2026-12-13), `codex exec` executes MCP tools
once approvals are routed away from the interactive prompt:

| flag | MCP `tools/call` reached the server |
| --- | --- |
| (default) | ❌ `interactive approval is unavailable in exec mode` |
| `-c approval_policy="never"` | ❌ `requires approval, but approval policy is never` |
| `-c approvals_reviewer="auto_review"` | ✅ |
| `--approve-for-me` | ✅ (implies `workspace-write`) |
| `--dangerously-bypass-approvals-and-sandbox` | ✅ |

So one bridge can serve all headless CLIs, with identical semantics. The
registry has replaced the app-server path; `appserver.py` + `bridge.py` were
deleted. Auto-review approves built-in shell/patch calls too, so sandbox
safety moves entirely to each client's own permission model — which is where
it already belongs for client-executed tools.

The free-pi path uses the same bridge with `pi --print --mode json
--no-session`: a per-run agent dir links or copies the source agent dir's auth
files, a generated `mcp.json` registers only `gwbridge`, and
`--no-builtin-tools` prevents container-side built-ins from shadowing the
client's tools. The gateway passes the bridge instructions and client tool
names in the prompt, like OpenCode.

## Modules

| Module | Role |
| --- | --- |
| `src/headless/mcp_bridge/server.py` | stdio MCP server process: JSON-RPC framing, thread-per-request, `initialize`, `tools/list`, blocking `tools/call` |
| `src/headless/mcp_bridge/config.py` | per-run `opencode.json`, `mcp.json` for `pi`, Codex `-c` overrides + tool-name sanitisation map |
| `src/gateway/tool_bridge.py` | `ToolBridgeRegistry`: session state machine, parked calls, replay, TTLs, reaping, CLI process ownership (OpenCode / Codex / pi) |
| `src/gateway/tool_bridge_handler.py` | `POST /internal/bridge/call` (loopback + per-run token in the JSON body) |

Reuse: `_completion_result` / `_sse_body` / `_json_body` in
`src/providers/adapter.py` render `tool_calls` for both buffered and streaming
clients, and `tool_results()` in `src/headless/messages.py` matches the tool
results to parked calls. `request_session_key` is the session identity.

## Internal endpoint

`POST /internal/bridge/call` — the only new route.

Request (from the MCP child):

```json
{"session": "<session_key>", "token": "<per-run token>",
 "name": "Bash", "arguments": {"command": "pwd"}}
```

Response, when the agent's next chat request carries the matching `tool`
message:

```json
{"content": [{"type": "text", "text": "..."}], "isError": false}
```

On TTL expiry or a dead session: `isError: true` with a short
text so the CLI ends its turn instead of hanging forever. Guards: reject
non-loopback peers, constant-time token compare, cap body size. The route is
*not* part of the OpenAI surface and must never be reachable through a
reverse proxy.

## Argument repair and validation

A `tools/call` from the CLI is repaired and then checked against the *client's*
schema for that tool (the one in the current chat request) before it is
parked:

1. `repair_arguments` renames dialect spellings (`oldString` → `oldText`,
   `file_path` → `path`), hoists flat item fields into the declared array,
   parses a JSON-string array and wraps a single item object.
2. `_check_argument_types` rejects only what the client would reject anyway:
   a missing required key, an empty required string/array, or a wrong declared
   type, naming the offending path (`edits[0].oldText`).

```jsonc
// pi sends a flat edit; the client's schema declares an edits array
{"path": "a.py", "oldText": "x", "newText": "y"}
// parked as
{"path": "a.py", "edits": [{"oldText": "x", "newText": "y"}]}
// rejected instead (missing required key)
{"isError": true, "content": [{"text": "invalid tool arguments: missing required argument 'path'"}]}
```

A tool with no declared properties is passed through untouched — see
[`tool-argument-repair.md`](tool-argument-repair.md).

## State machine (one instance per session)

States: `idle` → `running` → `parked` → `running` … → `done`, plus `dead`.

- `start` — render the full prompt as today, write it to a temp file and
  spawn the CLI with that file as stdin (never as an argv element: Linux caps
  one argument at `MAX_ARG_STRLEN`, 128 KiB, and tool results exceed it), plus
  the per-run MCP config; wait for the first of: a park event, process exit,
  deadline.
- `park` — record `{call_id → {name, arguments, Event}}`, enqueue a wake-up
  for the waiting `turn()` call, hand `_completion_result(tool_calls=[...])`
  back to the client, and keep the process. **No model stream is open while
  parked** (the tool call ends the step), so parking does not race provider
  timeouts.
- `continue` — the next request's `tool` messages are matched to parked
  calls by id; conflicting/unknown ids fail closed (retryable, no
  fabrication). Deliver each result to **its own** call's `Event`; the MCP
  child returns it to the CLI, which resumes on its own. **No prompt is
  re-sent** — the CLI owns history, which is the main simplification over the
  Codex app-server bridge.

  Results are keyed per call id, never shared across the batch:

  ```
  client: tool call_a -> "alpha", tool call_b -> "beta"
  call_a.event.set() with "alpha"      # not "beta"
  call_b.event.set() with "beta"
  ```

  A batch where every parked call is not answered stays parked (the CLI
  would otherwise hang on the unanswered one).
- Exit with final text → `done`, return the text.
- Client history prefix no longer matches what the session consumed → reset
  (kill process group, clear parked calls) and start fresh.
- Identical retried POST (same body digest) → replay the stored decision
  verbatim, so ids stay stable.
- Reaper: parked TTL 600 s, idle session TTL 3600 s, `MAX_SESSIONS` 32.

## Per-run CLI config

**OpenCode** — spawn with `cwd` inside a per-run `gw-bridge-*` temp dir
holding `opencode.json` and `gw-tools.json` (project config discovery walks
cwd → root; the container's global config is empty, so this file is
authoritative):

```json
{"permission": {"bash": "deny", "edit": "deny", "read": "deny",
                "grep": "deny", "glob": "deny", "list": "deny",
                "webfetch": "deny", "websearch": "deny",
                "task": "deny", "skill": "deny", "todowrite": "deny"},
 "mcp": {"gwbridge": {"type": "local",
                      "command": ["<python>", "<abs path>/src/headless/mcp_bridge/server.py"],
                      "environment": {"GW_BRIDGE_SESSION": "...", "GW_BRIDGE_TOKEN": "...",
                                      "GW_BRIDGE_ENDPOINT": "http://127.0.0.1:8790",
                                      "GW_BRIDGE_TOOLS_FILE": ".../gw-tools.json",
                                      "GW_BRIDGE_CALL_TTL_SECONDS": "600",
                                      "GW_BRIDGE_HTTP_TIMEOUT_SECONDS": "630"},
                      "timeout": 630000}}}
```

`timeout` must be set explicitly — OpenCode's per-server MCP timeout defaults
to **5000 ms**. The current CLI version does not reliably load a custom
`--agent`, so the bridge restricts the default agent with top-level
`permission` denies instead; the prompt adds the bridge instructions and the
client tool names, and built-ins are denied so the model must use the bridge.
Model-visible names arrive as `gwbridge_<tool>`. The child is launched by
absolute path and must stay **import-free of `src.`** (it runs with cwd set to
the session tmpdir): stdlib `json`/`sys`/`urllib` only, so no `PYTHONPATH`
juggling is needed.

**Codex** — `codex exec --json --skip-git-repo-check -s read-only`, plus
`-c mcp_servers.gwbridge.{command,args,env,tool_timeout_sec=630}` and
`-c approvals_reviewer="auto_review"`. Names arrive as `mcp__gwbridge__<tool>`.
Built-ins cannot be disabled, so the bridge keeps the corrective-retry
backstop (detect `item.completed` with `command_execution` / `file_change` and
retry with a corrective instruction, capped by `MCP_BRIDGE_MAX_RETRIES`).

**Pi (free-pi headless)** — `pi --print --mode json --no-session` with
`--agent-dir <per-run dir>`, `--provider <free-pi|free-pi-defense>`,
`--model <model>`, `--no-builtin-tools`, and the free-pi provider extension.
The per-run dir holds symlinks/copies of the source agent dir's auth files
(`credentials.json`, `auth.json`, `settings.json`, ...) plus a generated
`mcp.json`:

```json
{"mcpServers": {"gwbridge": {
  "command": "<python>", "args": ["<abs path>/src/headless/mcp_bridge/server.py"],
  "env": {"GW_BRIDGE_SESSION": "...", "GW_BRIDGE_TOKEN": "...",
          "GW_BRIDGE_ENDPOINT": "http://127.0.0.1:8790",
          "GW_BRIDGE_TOOLS_FILE": ".../gw-tools.json",
          "GW_BRIDGE_CALL_TTL_SECONDS": "600",
          "GW_BRIDGE_HTTP_TIMEOUT_SECONDS": "630"},
  "timeout": 630, "exposure": "direct",
  "description": "Client-hosted tools bridged through the gateway"}}}
```

`PI_CODING_AGENT_DIR` points the child process at the per-run dir, and
`--no-builtin-tools` keeps container-side built-ins out of the model's tool
list. The gateway includes the bridge instructions and client tool names in
the prompt, same as OpenCode.

Tool names: sanitise the client's `function.name` to `[A-Za-z0-9_]`, resolve
collisions with an index suffix, and keep the `mcp_name → client_name` map in
the gateway (it generated the config) so the agent receives the **original**
name. `function.parameters` is already JSON Schema, so it maps 1:1 onto MCP
`inputSchema`.

## Timeouts and budget

- `DEFAULT_HEADLESS_BUDGET_SECONDS` (25 s) still bounds the *attempt*: the
  request only waits for the park, not the whole turn. Unchanged.
- Parked-call TTL 600 s (`DEFAULT_CALL_TTL_SECONDS`), aligned with the MCP
  child's own timeout (`GW_BRIDGE_CALL_TTL_SECONDS` + 30 s margin = 630 s /
  `tool_timeout_sec=630`).
- Per-turn deadline = `headless_timeout_seconds` (default 45 s; per-CLI
  `OPENCODE_/CODEX_/FREEPI_HEADLESS_TIMEOUT_SECONDS` override); expiry
  interrupts the run like today.

## Failure modes

| Event | Behaviour |
| --- | --- |
| CLI dies while parked | session `dead`; pending MCP call returns `isError`, next request from the client gets the usual retryable 502 and continues down the chain |
| MCP child dies | the CLI sees a failed tool call and ends the turn; registry drops the session |
| Agent never returns the tool result | TTL expiry → `isError` → CLI ends turn; session reaped |
| Duplicate POST (client retry) | decision replayed from the stored digest, ids unchanged |
| Gateway restart mid-loop | session unknown → failing closed on `tool` messages, retryable 502 |
| `tools` list changes mid-session | reset session (tools signature mismatch), like other bridge sessions |
| Parallel calls answered | each call id takes its own result text; a result never fills a sibling call |
| Only part of a batch answered | batch stays parked and the turn is retried (the CLI would hang on the unanswered calls) |

## Test plan

- `tests/test_mcp_bridge_server.py` — stdio framing, `initialize`,
  `tools/list` names, blocking `tools/call` via a gateway stub, unknown-method
  empty result, **stdout carries JSON-RPC only** (logs go to stderr).
- `tests/test_tool_bridge.py` — stub-CLI park/continue loop end to end,
  parallel calls receiving their own result, partially answered batches
  staying parked, unknown tool-result fail-closed, fatal stderr failure,
  OpenCode invocation and permission config, loopback/bridge guards, name
  sanitisation/collisions.
- `tests/test_freepi_runner.py`, `tests/test_provider_adapter.py` — free-pi
  command building/event parsing and bridged adapter responses.
- Live validation used Pi, OpenCode, and Claude Code clients against the
  deployed gateway; the OpenCode CLI and `codex exec` legs were served through
  the MCP child. The free-pi `pi` path is wired through the same registry and
  per-run config.

## Rollout

1. Registry + MCP child + endpoint, wired to OpenCode and Codex.
2. Validated live through the gateway with Pi, OpenCode, and Claude Code:
   each client received a `tool_calls` / `tool_use` reply, executed the tool
   locally, and the continuation returned the final text. Both the OpenCode
   CLI and `codex exec` legs were served through the MCP child.
3. Free-pi headless support added: `pi` runs with a per-run agent dir,
   generated `mcp.json`, and `--no-builtin-tools`; the same bridge handles its
   tool calls.
4. The legacy app-server bridge was deleted; there is no toggle or fallback.

## Evidence already collected

- OpenCode `run` with a stdio MCP server does `initialize` →
  `notifications/initialized` → `tools/list` → `tools/call`, and resumes the
  turn after the result (verified with a 25 s block; a single-threaded server
  deadlocks, so the real child is thread-per-request).
- Tool names seen by the model: `gwbridge_Bash`; the MCP server itself
  receives the bare name `Bash`.
- Per-run project config in cwd is honoured by `opencode run`; top-level
  `permission` denies block container-side built-ins.
- `codex exec` executes MCP tools under `approvals_reviewer="auto_review"`
  (table above).
