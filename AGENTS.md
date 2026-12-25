# AGENTS.md

Guidance for coding agents working in this repo. For user-facing docs
(deployment, client setup), see [`README.md`](README.md) — keep it in sync
when behavior changes. Design detail lives in `docs/`: `system-diagram.md`,
`request-flow.md`, `deployment-layout.md`, `mcp-tool-bridge.md`,
`tool-argument-repair.md`, `tool-call-coverage.md`. Update the matching doc
when architecture changes and keep the README a short pointer to it.

## Project

`auto-gw` is a fallback gateway (Python 3.12, **stdlib only** — no runtime
dependencies) with OpenAI-compatible Chat Completions and Anthropic Messages
API surfaces. Clients such as Pi, OpenCode, and Claude Code send requests to
one model, `auto`; the server owns provider routing and credentials.

## Architecture

| Module | Role |
| --- | --- |
| `src/gateway/serve.py`, `src/gateway/fallback_server.py` | Server bootstrap (`ThreadingHTTPServer`) |
| `src/gateway/gateway_handler.py` | Endpoints: `GET /v1/models`, `POST /v1/chat/completions`, `POST /cooldown` (intentional rotation; `scope` `model` default or `provider`), `GET /candidate` (read-only front provider/model), `GET /healthz`, `GET /stats`, `POST /internal/bridge/call` (loopback only) |
| `src/gateway/anthropic_messages.py` | Anthropic surface: `POST /v1/messages`, `/v1/messages/count_tokens`; captures the fallback response and relays the translated body |
| `src/gateway/anthropic_request.py` | Anthropic Messages request → gateway chat payload (system, tool_use/tool_result, tools, images, thinking) |
| `src/gateway/anthropic_response.py` | OpenAI response → Anthropic message / SSE events, plus Anthropic-shaped errors |
| `src/gateway/forwarding.py` | Fallback chain; streamed/chunked response relay |
| `src/providers/adapter.py` | Upstream provider calls and retry/cooldown policy |
| `src/ops/config.py` | Env + blacklist validation; provider/model selection (OpenCode, Codex, FreePi, Kilo, Gemini, Freebuff) |
| `src/providers/opencode.py` | OpenCode free chat/tool-capable model discovery (fetched once at startup) |
| `src/providers/freebuff.py` | Freebuff proxy free-model discovery (fetched once at startup) |
| `src/providers/kilo.py` | Kilo free-model discovery (fetched once at startup) |
| `src/providers/codex.py` | Codex sign-in probe + model-cache discovery (once at startup) |
| `src/headless/opencode/runner.py` | Headless `opencode run` backend, used when `OPENCODE_API_KEY` is empty |
| `src/headless/codex/runner.py` | Headless `codex exec --json` backend (user-signed CLI) |
| `src/headless/freepi/runner.py`, `register-provider.js` | Headless `pi --print --mode json --no-session` backend + free-pi provider registration extension |
| `src/gateway/tool_bridge.py` | MCP bridge registry: CLI session state machine (OpenCode/Codex/Pi), parked calls, replay, TTLs, reaping |
| `src/gateway/tool_bridge_handler.py` | `POST /internal/bridge/call` (loopback + per-run token) |
| `src/headless/mcp_bridge/server.py` | stdio MCP server child: JSON-RPC framing, `tools/list`, blocking `tools/call` |
| `src/headless/mcp_bridge/config.py` | Per-run OpenCode/Codex/Pi MCP config and tool-name sanitisation |
| `src/headless/messages.py` | Request/tool-result digests and matching tool results to parked calls |
| `src/headless/runner.py` | Shared headless prompt rendering / error classification |
| `src/headless/prompt.py` | Prompt file handed to every headless CLI as stdin (keeps it out of argv) |
| `src/gateway/thought_signatures.py`, `src/gateway/signature_capture.py` | Google `thought_signature` cache per session |
| `src/gateway/tool_call_repair.py`, `src/gateway/tool_arguments.py` | Textual tool-call fence repair; schema-driven tool argument-key repair |
| `tests/exerciser.py` | Client-surface × provider tool-call coverage (create + edit + shell run; live or `--self-check`) |
| `src/gateway/reasoning.py` | `reasoning_effort` floor |
| `src/gateway/state_store.py` | SQLite provider/model state on the `gateway-db` volume (membership on `models.provider_key`): counters, response-time stats, cooldowns, rotation, blended `score`; selection and stats queries |
| `src/gateway/discovery.py` | Startup + interval discovery (`DISCOVERY_INTERVAL_MINUTES`, default 30) and the `Event.wait` scheduler |
| `src/gateway/gateway_errors.py` | `GatewayRequestError` |
| `src/ops/management.py`, `src/ops/deploy.py` | `./cli deploy\|check\|logs\|stats\|next\|purge`; provisioning and secrets bootstrap |

## Request flow — invariants not to break

Fallback order (port `8790`):

1. OpenCode free models discovered from `OPENCODE_BASE_URL/models`, after
   blacklist filtering (API-key mode when `OPENCODE_API_KEY` is set, otherwise
   headless OpenCode CLI)
2. Codex CLI models (headless; auto-discovered from the signed-in host CLI's
   model cache), after blacklist filtering
3. FreePi free models (headless; discovered from the signed-in free-pi agent
   dir `/client-version` catalog), after blacklist filtering
4. Kilo free models (skip opaque routers `kilo-auto/*`, `openrouter/*` and
   tools-only models), after blacklist filtering
5. Google Gemini native API (when `GEMINI_API_KEY` is configured)
6. Freebuff free models discovered from the local proxy's `/v1/models` catalog,
   after blacklist filtering (`:8787`; `./cli deploy` always starts the proxy,
   provisions/reuses a gateway API key when none is configured, and triggers
   the proxy's admin catalog refresh first because the proxy does not
   auto-probe on startup)

- Provider model lists are discovery-only; there are no `*_MODELS` pin env vars.
- Blacklist (`/config/blacklist.json`, mounted read-only): `models` entries
  are case-insensitive substrings matched against every provider's model ID
  (OpenCode, Codex, FreePi, Kilo, Freebuff, Gemini). A blacklisted model is
  deleted from the state DB on the next discovery pass, not left as an
  `unassigned` row in `/stats`.
- Retryable upstream errors (quota, payment, unavailable model) continue to
  the next candidate/provider. Freebuff's 403/409 (its upstream channel is
  blocked or busy) are retryable for that reason: relaying them would end the
  chain and hand the client a raw 403/409 instead of the next provider. On
  error the gateway itself rotates: the failing candidate is demoted to the
  back of the queue and the first 2xx responder is promoted to front (by
  identity, not snapshot index).
- Failure cooldown scope: quota/rate-limit/auth failures cool the whole
  provider family; 400/404/409/422 and 503 cool only the failing model, so a
  sibling model can remediate them (free-pi CLI 503s are model-scoped too).
  Other headless 5xx cool the provider family; HTTP 5xx without quota signals
  get no cooldown.
- Serving order is the blended `score`, not the stored queue head
  (`StateStore.queue_rows`: `intentionally_rotated` first, then
  `COALESCE(score,-1) DESC`, smoothed success ratio, latency, position).
  Capability is 70% of the score, so an untested high-capability model is
  actually tried before a proven low-capability one; `position` only breaks
  score ties and backs `/cooldown`, which flags the demoted candidate so it is
  served last. Both success and failure outcomes refresh the stored score
  (`_refresh_model_score`), otherwise a failing untested model would keep its
  optimistic score and be retried forever.
- State persists on the `gateway-db` Docker volume at `/data/gateway-state.db`
  (`SCHEMA_VERSION` marker in `schema_version`); discovery refreshes it at
  startup and every interval. A file whose version or columns this build does
  not understand is wiped automatically (logged with a warning) — there are no
  migrations — and `./cli purge` removes the volume. `GATEWAY_STATE_DB=:memory:`
  is the explicit opt-out for ephemeral deployments.
- `./cli next` (`POST /cooldown`, default scope `model`) rotates away from the
  candidate a request would try now (the highest-ranked eligible model):
  the successor is ranked first on the next request and the candidate demoted
  by that call is flagged `intentionally_rotated` — served last until the next
  rotation or another candidate succeeds. The demoted candidate is moved to
  the back of the queue, so repeated `next` calls walk forward instead of
  bouncing back once a request clears the flag: sibling models of the same
  provider first, then the next provider's models. `provider` scope demotes
  the whole family. An earlier rotation is released when `next` rotates
  again, so fallback can still reach it. Skipped candidates stay behind the
  active ones. Transient failure cooldowns do not block `next`: it walks the
  queue order. Repeated `next` walks the list; no successor means no-op.
  A restart rebuilds the queue from discovery and clears the rotation.
- Headless prompts travel on the CLI's **stdin**, never in argv
  (`src/headless/prompt.py`). Linux caps a single argv element at
  `MAX_ARG_STRLEN` (128 KiB), and a tool-using history passes that as soon as
  a few tool results are in it — the spawn then fails with `E2BIG` ("Argument
  list too long") on every headless provider. `opencode run`, `codex exec`,
  and `pi --print` all read their prompt from stdin when no prompt argument is
  given.
- `opencode run --log-level` takes a **lower-case** level (`error`); an
  upper-case `ERROR` is rejected and the CLI prints its help instead of
  running the request. The emitted log lines still say `level=ERROR`, which is
  what `extract_fatal_stderr_error` matches.
- Tool arguments are repaired against the request's tool schemas before a
  response leaves the gateway (`src/gateway/tool_arguments.py`): a model
  spelling the file argument the Claude Code way (`file_path`) on the OpenCode
  or pi surface (`path`) gets renamed back, so the client does not reject the
  call (`Invalid arguments for tool "read": - path: Missing key`). Renames are
  limited to a missing declared property and a name that matches modulo
  case/separators or in a known alias group; everything else is left alone.
- `reasoning_effort` is floored at `medium`; higher client values are kept.
- MCP bridge invariants (headless providers — OpenCode CLI, Codex CLI, Pi):
  the CLI owns history after seeding, so a changed client history prefix or
  tools list resets the session; parked calls return `tool_calls` /
  `tool_use` immediately and are answered by the next request's tool results;
  parallel calls are batched; identical retried POSTs replay the stored
  decision; parked calls expire and idle sessions are reaped; a transport
  crash/dead session fails in-flight work and the next request starts fresh;
  unknown/missing tool result ids fail closed; unknown MCP methods return an
  empty result instead of parking. Codex keeps the corrective retry when the
  model ignores MCP tools (capped by `MCP_BRIDGE_MAX_RETRIES`).
- Client `tools` on headless providers go through the MCP bridge: the CLI
  runs with a stdio MCP child whose `tools/call` blocks on
  `POST /internal/bridge/call`; the gateway returns `tool_calls` and keeps the
  process parked until the client's next request delivers the `tool` results.
  The CLI owns history (no prompt re-send). Match parked calls by id and fail
  closed on unknown ids; the route is loopback-only with a per-run token and
  must never be proxied. HTTP-API providers (OpenCode API mode, Kilo, Gemini,
  Freebuff) use native upstream tool calling instead.
- Thought signatures flush on new session or mid-session provider fallback,
  with Google's `skip_thought_signature_validator` marker as last resort.
- The resolved provider and model are observable: `X-Fallback-Provider` and
  `X-Fallback-Model` response headers, upstream `model` in the response
  body, `[gateway] served by …` log line, and `GET /stats`.
- The Anthropic surface (`/v1/messages`) is a translation layer over the same
  chain, not a second path. It must keep going through `forward()` so routing,
  rotation, cooldowns, stats, and the signature cache stay shared. Invariants:
  tool-call IDs are passed through unchanged (the MCP bridge matches parked
  calls by ID), responses are buffered before translation (tool-call repair
  already buffers every tool-using stream), a single-model gateway routes any
  requested Anthropic model name to it while a multi-model gateway rejects
  unknown names, and errors use the Anthropic `{"type":"error",…}` envelope.

OpenCode backend has two modes: with `OPENCODE_API_KEY` the gateway calls the
inference API directly; without it, it runs the OpenCode CLI headless.
Tool-bearing headless OpenCode requests use the MCP bridge with a per-run
config that denies built-in tools via top-level permissions.

Codex is headless-only and sign-in based: at startup the gateway probes
`codex login status`; when signed in, the visible models from the CLI's model
cache (`$CODEX_HOME/models_cache.json`, default `~/.codex`) join the fallback
chain behind the OpenCode models and are served via `codex exec --json`
(sandbox/approval policy left to the CLI's own config, plus
`--skip-git-repo-check` because the container cwd is not a git repo).
`CODEX_ENABLED=false` opts out. Requests that carry client `tools` normally
go through the MCP bridge (see below): `codex exec --json` runs with a stdio
MCP child exposing the client's tools, so the client executes them locally.
Codex runs with `sandbox: "read-only"` and `approvals_reviewer: "auto_review"`
so built-ins cannot touch the container. If the model ignores the MCP tools,
the gateway restarts the turn with a corrective instruction (capped by
`MCP_BRIDGE_MAX_RETRIES`, default 3). Requests without tools keep the plain
`codex exec` path. In compose, the deploy-managed
`~/.config/model-fallback-gateway/codex-home` is bind-mounted into the
container at `/root/codex-home` (not `/root/.codex`, which holds the CLI
install) with `CODEX_HOME=/root/codex-home`; `./cli deploy` seeds it from
the workstation's sign-in (copy-if-missing), strips `[mcp_servers]` entries
and pins `check_for_update_on_startup = false` in the deployed
`config.toml`. Caveat: embedded auth is a
cloned ChatGPT refresh-token chain — concurrent refresh by workstation and
gateway can invalidate the other; re-login + redeploy re-seeds.

FreePi is headless-only and sign-in based: at startup `src/ops/config.py`
reads the free-pi `credentials.json` token from `FREEPI_AGENT_DIR` (default
`PI_CODING_AGENT_DIR` or `~/.free-pi/agent`), discovers free models from the
free-pi `/client-version` catalog, and serves them via `pi --print --mode json
--no-session` with `src/headless/freepi/register-provider.js`. `FREEPI_ENABLED=false`
opts out. `./cli deploy` seeds `~/.config/model-fallback-gateway/freepi-agent`
from the workstation sign-in (copy-if-missing), and compose bind-mounts it at
`/root/freepi-agent` (`PI_CODING_AGENT_DIR=/root/freepi-agent`). Requests with
client `tools` use the MCP bridge: a per-run agent dir links/copies auth files
and holds a generated `mcp.json`, and `pi` runs with `--no-builtin-tools` plus
the provider extension. Requests without tools use the plain headless path.

## MCP tool bridge (implemented)

Client `tools` on headless providers (OpenCode CLI, Codex CLI, free-pi `pi`) go
through a stdio MCP server spawned per CLI run (see
[`docs/mcp-tool-bridge.md`](docs/mcp-tool-bridge.md)). Its `tools/call` blocks
on the loopback-only `POST /internal/bridge/call`; the gateway answers the
client with `tool_calls` / `tool_use` and keeps the CLI process parked. The
next request's tool results unblock the call and the CLI resumes. The CLI owns
history, so no prompt is re-sent. The MCP child is a stdio child of the CLI
inside the gateway container; no third service or port. OpenCode built-ins are
denied via per-run permissions, Pi runs with `--no-builtin-tools`, and
`codex exec` runs with `-c approvals_reviewer="auto_review"` plus the
corrective-retry backstop when the model ignores the MCP tools. This is the
only tool path on headless providers; HTTP-API providers use native upstream
tool calling. The old app-server bridge and its tests were deleted.

## Commands

```sh
python3 -m pytest                        # full test suite
python3 -m pytest tests/test_config.py   # single file
python3 -m coverage run --source=src -m pytest -q && python3 -m coverage report -m

pip install -r requirements-dev.txt      # ruff, pytest, pre-commit (pinned)
ruff format src tests cli                # format (config in pyproject.toml)
ruff check src tests cli                 # lint + import sorting
pre-commit run --all-files               # same checks as the commit hook

./cli deploy   # deploy/replace the Docker stack (interactive prompts)
./cli check    # compose state/health + gateway reachability (exit 1 if not OK)
./cli logs     # gateway logs (-f follow, -a all services)
./cli stats    # per-proxy/model usage from GET /stats
./cli next     # rotate away from the current model to the next candidate
./cli purge    # remove stack + install-folder configs (interactive)

./tests/exerciser.py                                  # live tool coverage
./tests/exerciser.py --self-check                     # stub-gateway self-check
```

A pre-commit hook (`.pre-commit-config.yaml`) runs Ruff at commit time and
aborts the commit if anything needs fixing — re-`git add` the formatted
files and commit again. The full test suite (`pytest`) runs at push time
instead (~30s; requires `pip install -r requirements-dev.txt`);
docs-only changes (Markdown files and `docs/`) skip the test hook. Install
both hooks once per clone with `pre-commit install` and
`pre-commit install --hook-type pre-push`. Run format + lint + tests before
finishing any code change.

Running bare (`python3 -m src.gateway.serve`) needs the env config and
`/config/blacklist.json`; the container/CLI path is the realistic way to run.

## Config and secrets

- Real secrets live only in `~/.config/model-fallback-gateway/`
  (`gateway.env`, `freebuff.env`, `blacklist.json`, plus the deploy-managed
  `codex-home/` and `freepi-agent/` sign-in directories). Templates are in
  [`config/`](config/) (`*.env.example`, `blacklist.json.example`,
  `opencode.json.example`, `claude-settings.json.example`, `pi-*.json.example`).
- Never commit or print real API keys, passwords, or cookies.
- OpenCode: `OPENCODE_BASE_URL`, `OPENCODE_COMMAND`, `OPENCODE_API_KEY`.
  Free models are discovered from `OPENCODE_BASE_URL/models`.
- Freebuff: `FREEBUFF_API_KEY` (provisioned by `./cli deploy`, never
  prompted for), `FREEBUFF_BASE_URL` (default
  `http://127.0.0.1:8787/v1`). Free models are discovered from `/v1/models`.
- Kilo: `KILO_ENABLED`, `KILO_API_KEY` (optional; raises the anonymous rate
  limit). Free models are discovered from the catalog.
- Codex: `CODEX_ENABLED` (default on; auto-detected when the CLI is signed
  in), `CODEX_COMMAND`, `CODEX_HOME` (default `~/.codex`),
  `MCP_BRIDGE_MAX_RETRIES` (default `3`, range 0-10; cap on Codex MCP-bridge
  corrective retries when the model ignores client tools).
- FreePi: `FREEPI_ENABLED` (default on; requires an agent dir/sign-in),
  `FREEPI_COMMAND` (default `pi`), `FREEPI_AGENT_DIR` (default
  `PI_CODING_AGENT_DIR` or `~/.free-pi/agent`), `FREEPI_BASE_URL`
  (catalog/API base override). Free models are discovered from
  `/client-version`.
- `GATEWAY_MODELS` (default `auto`) sets the client-facing model names only;
  provider candidate lists come solely from discovery + `blacklist.json`.
- MCP bridge: `MCP_BRIDGE_ENDPOINT` (default `http://127.0.0.1:<PORT>`).
  Parked calls expire after 600 s, idle sessions after 1 h, `MAX_SESSIONS`
  is 32. The stdio child is spawned per CLI run with a per-run token and
  tools file; the internal route is loopback-only.
- The gateway does **not** authenticate LAN clients. Port 8790 must stay
  restricted to trusted devices by host firewall.
- Free providers may log prompts — never send confidential data through them.

## Docker

- `compose.yaml` runs gateway + Freebuff. (The Gemini web proxy and g4f were
  sunset: both relied on prompt-injected tool calling on a weak/guest model
  and were unreliable for agentic use; the other Gemini providers already
  cover Gemini.)
  Its on-host config/data dirs are left untouched by deploy.
  Freebuff is built from the pinned upstream in `freebuff/` with
  `sse-empty-lines.patch` applied — don't edit that patch casually.
- Every CLI is **pinned**, and every self-update path is disabled with each
  tool's own documented switch: `Dockerfile` installs opencode via
  `install --version` and Codex via `CODEX_RELEASE` and sets
  `OPENCODE_DISABLE_AUTOUPDATE=1` / `FREEPI_NO_AUTO_UPDATE=1`, while
  `ensure_codex_credentials` writes the top-level
  `check_for_update_on_startup = false` into the deploy-managed
  `codex-home/config.toml` (Codex only honours it at the top level, so it is
  written first and any top-level duplicate replaced). `pi` only updates on an
  explicit `pi update`. Don't disable updates with `codex exec -c …`: that flag
  is deprecated in 0.179. Bump a pin deliberately and re-run the tool-call
  coverage — both CLIs change flag parsing and stdin/prompt handling between
  releases.
- The gateway image installs the OpenCode, Codex, free-pi, and Pi CLIs and
  bind-mounts `blacklist.json` (read-only), `codex-home`, and `freepi-agent`;
  `CODEX_HOME=/root/codex-home` and `PI_CODING_AGENT_DIR=/root/freepi-agent`.
- Both data volumes are declared `external: true` on purpose so
  `docker compose down -v` cannot destroy data. Don't remove that.
  `gateway-db` holds the gateway SQLite file (`/data/gateway-state.db`); `./cli
  purge` removes it deliberately (`docker volume rm gateway-db`).
- The gateway image (`Dockerfile`) copies only `src/`; dev dependencies
  (`requirements-dev.txt`) never enter the image.
- Bind-mount paths (`${HOME}/.config/...`) resolve on the Docker daemon
  host, not necessarily where you run the CLI.

## Development conventions

- No new runtime dependencies. Dev-only tools go in `requirements-dev.txt`
  (pinned), never in the image.
- Ruff config lives in `pyproject.toml` (Python 3.12, line length 88, rules
  `E`/`W`/`F`/`I`/`UP`/`B`/`SIM`/`C4`/`N`/`RUF`/`S`/`PTH`/`PT`/`RET`/`ARG`/
  `ERA`/`T20`/`ANN`/`PLR0915`, max 30 statements per function). Only
  `E501` (long string literals the formatter can't split) and `S101`
  (`assert`) are globally ignored; tests get a narrow per-file ignore list.
  Keep the config in sync with the pre-commit hook (ruff v0.17.7).
- Annotate every function in `src/` (parameters and return types) — Ruff's
  `ANN` rules enforce this via `ruff check`/pre-commit, but the formatter
  (`ruff format`) cannot add or infer types. `Any` is disallowed (`ANN401`):
  use `object` for untyped JSON payloads and duck-typed objects. Tests are
  exempt (`tests/**` per-file ignore). Use `from __future__ import annotations`
  where annotations reference types not yet defined or avoid import cycles.
- Intentional `print()` calls are scoped with `# ruff: noqa: T201` (CLI output
  in `src/ops/`, server logs in gateway/provider modules). Trusted configured
  URLs and fixed subprocess argv carry per-line `S310`/`S603`/`S607` noqa
  comments with a reason; don't add blanket suppressions for new code.
- Tests use pytest-style `assert`/`pytest.raises` (`PT009`/`PT027`), `pathlib`
  (`PTH`), and neutral fixture paths instead of `/tmp/...` (`S108`).
- Format only `src/`, `tests/`, and `cli` — not `freebuff/` or log files.
- Small single-purpose modules; private helpers prefixed `_`. Pass explicit
  values production callers actually supply (an `environ` mapping, a config
  path, provider dicts) rather than reading globals/env deep in logic.
- Keep functions short — `PLR0915` caps `src/` at 30 statements. Extract a
  helper for each distinct step, and a shared utility when logic repeats,
  instead of letting a function grow or copy-pasting blocks. When touching
  a longer function, split it rather than adding to it.
- Don't add test-only hooks, flags, or branches to production code to make
  testing easier. Keep production code clean and patch/mock from the tests
  instead (`unittest.mock.patch` on module attributes, `SimpleNamespace`
  fakes — see `tests/`).
- Tests mirror modules: `tests/test_<module>.py` (unittest style, helpers in
  `tests/gateway_support.py`). Add or update unit tests with any behavior
  change; verify with the focused test module and full `python3 -m pytest` suite.
- End-to-end validation must cover the client/provider coverage through the
  modified gateway: Pi and OpenCode CLI agents using the OpenAI-compatible
  surface, and Claude Code CLI using Anthropic Messages; exercise each enabled
  provider with requests both without tools and with a complete tool-call /
  tool-result continuation. Include OpenCode API and headless modes separately
  when enabled, plus Codex, FreePi, Kilo, Gemini, and Freebuff when configured.
  Confirm
  which provider served each case from gateway observability; record unavailable
  or unconfigured combinations as skipped rather than passed. Keep this coverage
  current when clients, API surfaces, provider paths, or tool handling change.
- Keep `README.md` operational: quickstart, `./cli` commands, client
  configuration, env vars, and troubleshooting. Do not use it for architecture
  prose or flow/schema detail — link to `docs/` for those.
- Documentation guidelines (applies to `docs/` and any README section that
  explains behavior):
  - Describe flows and schemas with diagrams and concrete exemplars, not
    prose. Use a small ASCII/Mermaid diagram for a flow, and a real
    request/response, SQL DDL, or CLI transcript for a schema/contract.
  - Text should be concise: one idea per paragraph, no restated context or
    filler. Prefer a table/list when the content is enumerable.
  - Every behavioral doc should include a copy-pasteable exemplar for the
    happy path and the main failure/edge case (fallback, cooldown,
    tool-result continuation, ranking/selection).
  - Keep exemplars in sync with code: when endpoints, schemas, env vars,
    fallback order, or CLI commands change, update the matching doc's
    diagram/exemplar and the README operational sections in the same change.

## Repo hygiene

- Leave untracked local artifacts alone.
- `.gitignore` already covers `*.env` (except `*.env.example`), `*.db`, and
  `__pycache__/` — don't add real config files to the repo to work around it.
