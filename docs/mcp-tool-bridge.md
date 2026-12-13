# MCP tool bridge — design (implemented)

Status: **implemented**. The registry (`src/gateway/tool_bridge.py`), the MCP
child (`src/headless/mcp_bridge/`), and the loopback endpoint
(`src/gateway/tool_bridge_handler.py`) are wired for OpenCode and Codex. This
is the only tool path: the legacy Codex app-server bridge (`appserver.py`,
`bridge.py`) and its tests were deleted.

## Problem

Client `tools` are dropped on every headless provider path:

- `src/headless/runner.py:render_prompt_for_headless` flattens messages to
  text, so the model never learns a tool exists.
- `opencode run` has no dynamic-tool API, and `codex exec` cannot emit
  `tool_calls` — the CLI wants to *execute* tools, not return them.

So a tool-bearing request only works after `./cli next` rotates to an
HTTP-API provider. That made the fallback chain unusable for agentic
clients.

## The idea

Expose the client's tools to the headless CLI as a **stdio MCP server** whose
`tools/call` blocks until the *client* answers. The gateway mediates:

```
agent ──POST /v1/chat/completions (tools)──▶ gateway
                   │ spawn CLI (cwd = per-session tmpdir)
                   │        └─ stdio MCP "gwbridge" (tools = this request's tools)
                   │                 │ tools/call ──▶ POST /internal/bridge/call (blocks)
                   ▼◀─────────────────────────────────
       responds {"tool_calls":[...]} to the agent, CLI process stays parked
agent executes the call locally (its own machine, its own permissions)
agent ──POST (with "tool" results)──▶ gateway unblocks the parked call
                   │                                     │
                   │        MCP returns the result ──────┘
                   ▼
       CLI continues; gateway waits for the next park or the final text
```

The bridge preserves each client's API contract: OpenAI-compatible clients use
`tool_calls` / `tool` messages, while Anthropic-compatible clients use
`tool_use` / `tool_result`. Both surfaces share the same parked-call bridge.

## Why not a third container

The MCP server must be a **stdio child of the CLI**, and the CLI runs *inside
the gateway container* (the gateway spawns `opencode run` / `codex exec`).
A separate compose service would force HTTP MCP plus a hop back to the
gateway, and the parking state still has to live in the gateway, because the
agent's next HTTP request lands there. A third service adds a network
dependency and duplicates state without removing a single gateway change.
`compose.yaml` stays at two services.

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

So one bridge can serve both CLIs, with identical semantics. The registry has
replaced the app-server path; `appserver.py` + `bridge.py` were deleted.
Auto-review approves built-in shell/patch calls too, so sandbox safety moves
entirely to each client's own permission model — which is where it already
belongs for client-executed tools.

## Modules

| Module | Role |
| --- | --- |
| `src/headless/mcp_bridge/server.py` | stdio MCP server process: JSON-RPC framing, thread-per-request, `tools/list`, blocking `tools/call`, `notifications/cancelled` |
| `src/headless/mcp_bridge/config.py` | per-run `opencode.json` / `codex` `-c` overrides + tool-name sanitisation map |
| `src/gateway/tool_bridge.py` | `ToolBridgeRegistry`: session state machine, parked calls, replay, TTLs, reaping, CLI process ownership |
| `src/gateway/tool_bridge_handler.py` | `POST /internal/bridge/call` (loopback + bearer token) |

Reuse: `_completion_result` / `_sse_body` / `_json_body` in
`src/providers/adapter.py` render `tool_calls` for both buffered and streaming
clients, and `tool_results()` in `src/headless/messages.py` matches the tool
results to parked calls. `request_session_key` is the session identity.

## Internal endpoint

`POST /internal/bridge/call` — the only new route.

Request (from the MCP child):

```json
{"session": "<session_key>", "token": "<per-run token>",
 "call_id": "mcp-2", "name": "Bash", "arguments": {"command": "pwd"}}
```

Response, when the agent's next chat request carries the matching `tool`
message:

```json
{"content": [{"type": "text", "text": "..."}], "isError": false}
```

On TTL expiry, cancellation, or a dead session: `isError: true` with a short
text so the CLI ends its turn instead of hanging forever. Guards: reject
non-loopback peers, constant-time token compare, cap body size. The route is
*not* part of the OpenAI surface and must never be reachable through a
reverse proxy.

## State machine (one instance per session)

States: `idle` → `running` → `parked` → `running` … → `done`, plus `dead`.

- `start` — render the full prompt as today, spawn the CLI with the per-run
  MCP config, wait for the first of: a park event, process exit, deadline.
- `park` — record `{call_id → {name, arguments, Event}}`, enqueue a wake-up
  for the waiting `turn()` call, hand `_completion_result(tool_calls=[...])`
  back to the client, and keep the process. **No model stream is open while
  parked** (the tool call ends the step), so parking does not race provider
  timeouts.
- `continue` — the next request's `tool` messages are matched to parked
  calls by id; conflicting/unknown ids fail closed (retryable, no
  fabrication). Deliver each result to its `Event`; the MCP child returns it
  to the CLI, which resumes on its own. **No prompt is re-sent** — the CLI
  owns history, which is the main simplification over the Codex app-server
  bridge.
- Exit with final text → `done`, return the text.
- Client history prefix no longer matches what the session consumed → reset
  (kill process group, clear parked calls) and start fresh.
- Identical retried POST (same body digest) → replay the stored decision
  verbatim, so ids stay stable.
- Reaper: parked TTL 600 s, idle session TTL 3600 s, `MAX_SESSIONS` 32.

## Per-run CLI config

**OpenCode** — spawn with `cwd` inside `/tmp/oc-bridge/<session>/` holding
`opencode.json` (project config discovery walks cwd → root; the container's
global config is empty, so this file is authoritative):

```json
{"mcp": {"gwbridge": {"type": "local",
                      "command": ["python3", "/app/src/headless/mcp_bridge/server.py"],
                      "environment": {"GW_BRIDGE_SESSION": "...", "GW_BRIDGE_TOKEN": "...",
                                      "GW_BRIDGE_ENDPOINT": "http://127.0.0.1:8790"},
                      "timeout": 605000}},
 "agent": {"gwbridge": {"mode": "primary", "prompt": "...",
                        "permission": {"bash": "deny", "edit": "deny", "read": "deny",
                                       "grep": "deny", "glob": "deny", "list": "deny",
                                       "webfetch": "deny", "websearch": "deny",
                                       "task": "deny", "skill": "deny", "todowrite": "deny"}}}}
```

`timeout` must be set explicitly — OpenCode's per-server MCP timeout defaults
to **5000 ms**. Run with `--agent gwbridge` so built-ins are denied and the
model must use the bridge. Model-visible names arrive as `gwbridge_<tool>`.
The child is launched by absolute path and must stay **import-free of `src.`**
(it runs with cwd set to the session tmpdir): stdlib `json`/`sys`/`urllib`
only, so no `PYTHONPATH` juggling is needed.

**Codex** — `codex exec --json --skip-git-repo-check -s read-only`, plus
`-c mcp_servers.gwbridge.{command,args,env,tool_timeout_sec=605}` and
`-c approvals_reviewer="auto_review"`. Names arrive as `mcp__gwbridge__<tool>`.
Built-ins cannot be disabled, so the bridge keeps the corrective-retry
backstop (detect `item.completed` with `command_execution` / `file_change` and
retry with a corrective instruction, capped by `MCP_BRIDGE_MAX_RETRIES`).

Tool names: sanitise the client's `function.name` to `[A-Za-z0-9_]`, resolve
collisions with an index suffix, and keep the `mcp_name → client_name` map in
the gateway (it generated the config) so the agent receives the **original**
name. `function.parameters` is already JSON Schema, so it maps 1:1 onto MCP
`inputSchema`.

## Timeouts and budget

- `DEFAULT_HEADLESS_BUDGET_SECONDS` (25 s) still bounds the *attempt*: the
  request only waits for the park, not the whole turn. Unchanged.
- Parked-call TTL 600 s (`MCP_BRIDGE_CALL_TTL_SECONDS`), aligned with the MCP
  child's own timeout (605 s / `tool_timeout_sec` 605).
- Per-turn deadline = `headless_timeout_seconds` unchanged; expiry interrupts
  the run like today.

## Failure modes

| Event | Behaviour |
| --- | --- |
| CLI dies while parked | session `dead`; pending MCP call returns `isError`, next request from the client gets the usual retryable 502 and continues down the chain |
| MCP child dies | the CLI sees a failed tool call and ends the turn; registry drops the session |
| Agent never returns the tool result | TTL expiry → `isError` → CLI ends turn; session reaped |
| Duplicate POST (client retry) | decision replayed from the stored digest, ids unchanged |
| Gateway restart mid-loop | session unknown → failing closed on `tool` messages, retryable 502 |
| `tools` list changes mid-session | reset session (tools signature mismatch), like the Codex bridge |

## Test plan

- `tests/test_mcp_bridge_server.py` — framing, `tools/list` names, blocking
  call resolves/serves `isError` on timeout, cancellation notification,
  concurrent requests, **stdout carries JSON-RPC only** (logs to stderr/file).
- `tests/test_tool_bridge.py` — park/continue/reset transitions, id matching,
  replay digest, TTL expiry, process death, name sanitisation/collisions,
  history-prefix reset.
- `tests/test_gateway_handler.py` — `/internal/bridge/call` refuses
  non-loopback and bad tokens.
- One stub-CLI test that drives a full two-request loop end to end
  (`tests/test_tool_bridge.py`), plus `tests/test_mcp_bridge_server.py` for
  the stdio child. Live validation used Pi, OpenCode, and Claude Code against
  the deployed gateway.

## Rollout

1. Registry + MCP child + endpoint, wired to OpenCode and Codex.
2. Validated live through the gateway with Pi, OpenCode, and Claude Code:
   each client received a `tool_calls` / `tool_use` reply, executed the tool
   locally, and the continuation returned the final text. Both the OpenCode
   CLI and `codex exec` legs were served through the MCP child.
3. The legacy app-server bridge was deleted; there is no toggle or fallback.

## Evidence already collected

- OpenCode `run --agent` with a stdio MCP server does `initialize` →
  `notifications/initialized` → `tools/list` → `tools/call`, and resumes the
  turn after the result (verified with a 25 s block; a single-threaded server
  deadlocks, so the real child is thread-per-request).
- Tool names seen by the model: `gwbridge_Bash`; the MCP server itself
  receives the bare name `Bash`.
- Per-run project config in cwd is honoured by `opencode run`.
- `codex exec` executes MCP tools under `approvals_reviewer="auto_review"`
  (table above).
