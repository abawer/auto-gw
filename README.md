# auto-gw

A multi-provider fallback gateway for coding agents, including Pi and OpenCode
(OpenAI-compatible Chat Completions) and Claude Code (Anthropic Messages).
Clients use one model, `auto`; the server owns provider routing, credentials,
and the free-model catalogs for the supported providers. The gateway is
implemented in Python (stdlib only).

## Quickstart

1. **Deploy:** `./cli deploy` — starts gateway + Freebuff, copies your sign-ins,
   creates secrets, prompts for API keys if needed.
2. **Configure clients:** Point Pi/OpenCode/Claude Code at `http://<server-host>:8790/v1`.
3. **Use:** Send requests to `auto`; the gateway rotates on failures and reports
   which provider and model answered in `X-Fallback-Provider` /
   `X-Fallback-Model` and `./cli stats`.

## How it works

Clients use one model, `auto`; the gateway tries provider families in order
and rotates on failures. Headless tool requests go through a stdio MCP bridge
so the client executes the calls itself. Flows, schemas, and diagrams live in
`docs/`; this page stays operational.

- System components and diagram: [`docs/system-diagram.md`](docs/system-diagram.md)
- Provider chain, scoring/selection, retries, rotation, `/stats`:
  [`docs/request-flow.md`](docs/request-flow.md)
- Deployment layout, sign-in seeding, pinning, `./cli next`:
  [`docs/deployment-layout.md`](docs/deployment-layout.md)
- API endpoints and database schema: [`docs/api-and-schema.md`](docs/api-and-schema.md)
- MCP tool bridge: [`docs/mcp-tool-bridge.md`](docs/mcp-tool-bridge.md)
- Tool argument repair:
  [`docs/tool-argument-repair.md`](docs/tool-argument-repair.md)
- Tool-call coverage with `tests/exerciser.py`:
  [`docs/tool-call-coverage.md`](docs/tool-call-coverage.md)

## Monitoring

`./cli stats` prints the current front candidate and a table of each model
with its rank-based `score` (prefixed with `~` when it is an estimated
spec/fuzzy score rather than a benchmark match), request/rotation counters,
last use, last non-transient error, and a truncated last error reason. `/stats`
returns the same data as a flat `proxies` list (with a `provider` field) sorted
by `score` descending, plus a `current` summary.

```sh
./cli stats
# ...
# current: freebuff/Solar-Pro-4
# totals: requests=70 rotated=0
#
# MODEL                        PROVIDER  SCORE  REQUESTS  ROTATED  LAST USED             LAST ERROR AT           ERROR REASON
# ---------------------------  --------  -----  --------  -------  --------------------  ----------------------  ------------
# **Solar-Pro-4**              freebuff ~74.00        70        0  2026-12-26T13:43:14Z  2026-12-26T13:41:02Z    No Freebuff account can afford model Solar Pro 4 (session units exhausted). 1 account(s) tried...
# upstage/solar-mini-4-5-free  kilo      66.00         0        0  -                     -                     -
```

Use `GET /candidate` for the current front provider/model, and
`X-Fallback-Provider` / `X-Fallback-Model` on a response to see which
provider and model served it.

## Client configuration

Deploy the server first (see [Server configuration](#server-configuration)).
Then configure clients to point at the gateway.

Use the server's reachable hostname or IP in place of `<server-host>` in the
examples. Merge these settings into the existing files if they already exist:

- **OpenCode:** `~/.config/opencode/opencode.json`. Merge
  [`opencode.json.example`](config/opencode.json.example), keep its
  placeholder `Authorization` header, and set its `baseURL` to
  `http://<server-host>:8790/v1`. OpenCode selects `fallback/auto`; the
  gateway model ID is `auto`.
- **Pi:** merge [`pi-models.json.example`](config/pi-models.json.example) into
  `~/.pi/agent/models.json`; Pi requires an `apiKey` value, but it is ignored by
  the gateway. Merge
  [`pi-settings.json.example`](config/pi-settings.json.example) into
  `~/.pi/agent/settings.json` to select `fallback/auto` by default. Set
  `baseUrl` to `http://<server-host>:8790/v1`.

The gateway does not authenticate LAN clients. Restrict access to port 8790
to trusted devices using the host firewall; any reachable client can use the
configured providers and consume their quotas.

### Claude Code

Claude Code speaks the Anthropic Messages API, so it uses the gateway's
`/v1/messages` surface instead of the OpenAI one — no second proxy is needed.
Merge [`claude-settings.json.example`](config/claude-settings.json.example) into
`~/.claude/settings.json`:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://<server-host>:8790",
    "ANTHROPIC_AUTH_TOKEN": "unused",
    "ANTHROPIC_MODEL": "auto",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "auto",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "auto",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "auto"
  }
}
```

`ANTHROPIC_BASE_URL` takes no `/v1` suffix; the client appends `/v1/messages`.
The token is a placeholder — Claude Code refuses to start without one, and the
gateway ignores it. Prefer the dummy value over a real Anthropic token so the
client never tries to refresh Anthropic credentials while pointed at the
gateway.

The gateway translates Messages requests into the same chat payloads Pi and
OpenCode send, so routing, rotation, `GET /stats`, and the cache all behave
identically. Notes:

- A gateway serving a single model (`GATEWAY_MODELS=auto`) routes every
  requested Anthropic model name to it, which keeps Claude Code's hardcoded
  subagent and background model names working. With several gateway models the
  requested name must match one of them.
- Responses are buffered before translation, the same as any tool-using client
  on `/v1/chat/completions` (tool-call repair needs the whole stream). Live
  token-by-token output is not preserved.
- Tool-call IDs are passed through unchanged, so the MCP bridge matches parked
  calls across turns.
- Claude Code warns that `auto` is an unrecognized model and assumes a 1M-token
  window. The warning is cosmetic; set `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to size
  compaction for your providers.

## Server configuration

Keep actual secrets in protected files under
`~/.config/model-fallback-gateway/`; do not commit them. Example templates are
in [`config/`](config/). The blacklist is a separate JSON file at
`~/.config/model-fallback-gateway/blacklist.json`, mounted read-only in both
containers:

```json
{
  "models": ["nemotron", "lfm-3-1.7b", "flint"]
}
```

Each entry in `models` is a case-insensitive substring filter applied to every
provider's model ID, so `nemotron` removes every NVIDIA Nemotron variant.
Blacklisted models are deleted from the state database on the next discovery
pass, so they disappear from `/stats` too instead of lingering as `unassigned`
(e.g. `flint` removes `flint-v1.1-free` completely). Provider models are always
discovered from their catalogs; there are no `*_MODELS` pin lists to maintain
(`GATEWAY_MODELS` only sets the client-facing model name, usually `auto`).
Discovery runs at startup and then every `DISCOVERY_INTERVAL_MINUTES` (default
30); see
[`docs/request-flow.md`](docs/request-flow.md) for the chain, retry, rotation
and score-based failure handling.

### Provider variables

Codex is auto-detected: when the host is signed in to the Codex CLI, its visible
models (from the CLI's model cache) join the chain right behind the OpenCode
models:

- `CODEX_ENABLED` (default `true`) enables the auto-detected Codex family; set
  it to `false` to skip it.
- `CODEX_COMMAND` overrides the codex binary (default `codex`; the image sets
  `/usr/local/bin/codex`).
- `CODEX_HOME` overrides the Codex home directory (default `~/.codex`), used for
  both the sign-in probe and the model cache.
- `MCP_BRIDGE_MAX_RETRIES` (default `3`, `0` disables) caps the corrective
  retries when Codex ignores the MCP tools.
- `MCP_BRIDGE_ENDPOINT` overrides the loopback URL the MCP child calls (default
  `http://127.0.0.1:<PORT>`).

FreePi is configured in the same file:

- `FREEPI_ENABLED` (default `true`) enables free-pi free models.
- `FREEPI_COMMAND` overrides the pi binary (default `pi`; the image sets
  `/usr/local/bin/pi`).
- `FREEPI_AGENT_DIR` overrides the free-pi agent dir (default
  `PI_CODING_AGENT_DIR` or `~/.free-pi/agent`).
- `FREEPI_BASE_URL` overrides the free-pi API base used for the catalog fetch
  and provider registration.

Kilo is configured in the same file:

- `KILO_ENABLED` (default `true`) enables keyless Kilo free models.
- `KILO_BASE_URL` overrides the default `https://ai-gateway.kilo.ai/api/v1`.
- `KILO_API_KEY` is optional and only raises anonymous rate limits.

Z.AI is configured the same way:

- `ZAI_API_KEY` is required for the free models; without it the family is
  omitted entirely (deploy accepts it optionally and omits the provider on a
  blank answer).
- `ZAI_ENABLED` (default `true`) toggles the Z.AI free models.
- `ZAI_BASE_URL` overrides `https://api.z.ai/api/paas/v4`.

OpenCode and Freebuff use the same discovery-only rules:

- `OPENCODE_BASE_URL` overrides the OpenCode inference API base used for the
  catalog fetch and requests (default
  `https://opencode.ai/inference/openai/v1`).
- `OPENCODE_API_KEY`, `OPENCODE_COMMAND` select API mode or the headless CLI.
- `FREEBUFF_BASE_URL` overrides the local Freebuff proxy base URL (default
  `http://127.0.0.1:8787/v1`).
- `GATEWAY_MODELS` sets the client-facing model names only (default `auto`).

### CLI

Use the executable `./cli` (or `python3 -m src.ops.management`) for
deploy/management:

```sh
./cli deploy   # deploy or replace the stack (asks Y/N if a living setup exists)
./cli check    # check compose service state/health and gateway reachability
./cli logs     # docker logs for the gateway container
./cli logs -f  # follow gateway logs
./cli logs -a  # logs for all compose services
./cli logs -af # follow all compose service logs (-a -f / -fa also work)
./cli stats    # show per-proxy/model usage stats from GET /stats
./cli next     # rotate away from the current model to the next candidate
./cli purge    # stop/remove services and delete install-folder configs (asks Y/N)
```

`deploy` checks for an existing compose setup (`docker compose ps -aq`). If one
exists, or if the check cannot determine state, it warns and asks for
confirmation before replacing it; answer `N` to abort. The CLI calls
`src.deploy.main()` for the actual deploy flow.

`deploy` creates missing config files, prompts for API keys, manages Freebuff,
and sets up sign-ins. See [`docs/deployment-layout.md`](docs/deployment-layout.md) for details:
engine host, bind mounts, token refresh, `./cli next` rotation, and purge.

## MCP tool bridge

The design and failure modes are in
[`docs/mcp-tool-bridge.md`](docs/mcp-tool-bridge.md). In short: for a
tool-bearing request on a headless provider, the gateway spawns
`opencode run`, `codex exec --json`, or `pi --print --mode json --no-session`
with a per-run stdio MCP server (`gwbridge`) that exposes the request's tools.
A `tools/call` blocks on the loopback-only `POST /internal/bridge/call`; the
gateway answers the client with `tool_calls` / `tool_use` and keeps the CLI
process parked. The client's next request carries the tool results, which
unblock the MCP call and let the CLI finish its turn. No prompt is re-sent:
the CLI owns its history. See [`docs/mcp-tool-bridge.md`](docs/mcp-tool-bridge.md) for design details,
failure modes, and configuration (MCP_BRIDGE_MAX_RETRIES, timeouts, session limits).

## Development

```sh
python3 -m pytest
pip install -r requirements-dev.txt
pre-commit install                       # once per clone; runs Ruff at commit time
pre-commit install --hook-type pre-push # once per clone; runs pytest at push time
ruff format src tests cli
ruff check src tests cli
```

See [`docs/development.md`](docs/development.md) for tooling details, testing, and code style.
End-to-end tool coverage: `tests/exerciser.py` — see [`docs/tool-call-coverage.md`](docs/tool-call-coverage.md).

## License

This project's original code is provided under the
[PolyForm Noncommercial License 1.0.0](LICENSE). Third-party projects retain
their respective licenses.

## Third-party projects

This stack uses or builds from these upstream projects:

- [Freebuff Proxy](https://github.com/HengXin666/freebuff-proxy) — built locally
  from a pinned upstream revision with the documented SSE workaround applied.
- [Kilo AI Gateway](https://kilo.ai/docs/gateway) — keyless free-model API used
  as an external fallback provider.
- [free-pi-cli](https://github.com/dennisonbertram/free-pi-cli) — free-pi CLI
  and Pi coding-agent CLI used **internally** as a headless provider backend.
  The gateway spawns `pi --print --mode json --no-session` with a custom provider
  registration extension to serve free-pi models.
- [OpenCode CLI](https://github.com/opencode-ai/opencode) — official OpenCode CLI
  used **internally** for headless free-tier use (pinned; self-update disabled).
- [Codex CLI](https://github.com/codex-team/codex-cli) — official Codex CLI used
  **internally** for headless use (pinned; `check_for_update_on_startup = false` to prevent drift).
