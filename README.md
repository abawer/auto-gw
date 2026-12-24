# auto-gw

A multi-provider fallback gateway for coding agents, including Pi and OpenCode
(OpenAI-compatible Chat Completions) and Claude Code (Anthropic Messages). Clients
use one model, `auto`; the server owns provider routing, credentials, and the
free-model catalogs for the supported providers. The gateway is implemented in Python.

## System diagram

```mermaid
flowchart LR
  subgraph Clients["Clients"]
    PI["Pi agents<br/>OpenAI-compatible"]
    OC["OpenCode<br/>OpenAI-compatible"]
    CC["Claude Code<br/>Anthropic Messages"]
  end

  subgraph Server["Gateway container :8790"]
    GW["Fallback gateway<br/>/v1/chat/completions + /v1/messages<br/>routing, rotation, cooldowns, stats"]
    BL["blacklist.json<br/>read-only model filter"]
    BRIDGE["MCP tool bridge<br/>POST /internal/bridge/call<br/>loopback only"]
  end

  subgraph Providers["Provider chain (fallback order)"]
    OCAPI["OpenCode inference API<br/>API-key mode"]
    OCCLI["OpenCode CLI<br/>headless"]
    CODEX["Codex CLI<br/>headless, user-signed"]
    FREEPI["free-pi CLI<br/>headless, user-signed"]
    KILO["Kilo free models<br/>keyless catalog"]
    ZAI["Z.AI free models<br/>static list"]
    GEM["Gemini native API"]
    FREE["Freebuff :8787"]
  end

  subgraph Tooling["Tool execution on headless providers"]
    MCP["stdio MCP child 'gwbridge'<br/>tools = this request's tools"]
    CLIENTTOOLS["Client executes tools<br/>on its own machine"]
  end

  PI -->|"auto"| GW
  OC -->|"fallback/auto"| GW
  CC -->|"auto"| GW
  BL -.->|"model filters"| GW
  GW --> OCAPI
  GW --> OCCLI
  GW --> CODEX
  GW --> FREEPI
  GW --> KILO
  GW --> ZAI
  GW --> GEM
  GW --> FREE
  OCCLI -.->|"tools present"| MCP
  CODEX -.->|"tools present"| MCP
  FREEPI -.->|"tools present"| MCP
  MCP -->|"tools/call blocks"| BRIDGE
  GW -.->|"returns tool_calls / tool_use"| CLIENTTOOLS
  CLIENTTOOLS -.->|"next request carries tool results"| GW
```

## Request flow

The gateway exposes `GET /v1/models`, `POST /v1/chat/completions`, and an
Anthropic-compatible `POST /v1/messages` (plus `/v1/messages/count_tokens`) on
`<server-host>:8790`. It advertises only `auto`, then tries providers in order:

1. OpenCode free chat/tool-capable models discovered from the OpenCode inference
   catalog (`OPENCODE_BASE_URL/models`), after blacklist filtering.
2. Codex CLI models, auto-discovered when the host is signed in to the Codex
   CLI (`codex login status`), from the CLI's model cache (`~/.codex`), after
   blacklist filtering. Codex is headless-only: the gateway runs `codex exec`
   as a subprocess under the user's sign-in and uses `--json` events.
3. free-pi CLI free models discovered from the signed-in free-pi agent dir
   (`credentials.json` token + free-pi `/client-version` catalog), after
   blacklist filtering. Enabled by default; set `FREEPI_ENABLED=false`
   to opt out. free-pi is headless-only: the gateway runs
   `pi --print --mode json --no-session` with an extension that registers the
   free-pi provider and reuses the agent dir for auth. `./cli deploy` copies the
   workstation sign-in into `~/.config/model-fallback-gateway/freepi-agent`
   (copy-if-missing).
4. Kilo free models discovered from Kilo's public `/models` catalog, after
   blacklist filtering. Opaque auto-routers (`kilo-auto/*`, `openrouter/*`) and
   tools-only models are skipped so a filtered weak model cannot be served.
5. Z.AI free models (`glm-4.7-flash`, `glm-4.5-flash`, `glm-4.6v-flash`) from
   a static list on `api.z.ai/api/paas/v4` (the Z.AI `/models` catalog omits
   the free Flash IDs), after blacklist filtering. They are free on the
   standard API but still need a Z.AI API key, and the catalog endpoint is
   paid-only, so the list is static. Requires `ZAI_API_KEY`; set
   `ZAI_ENABLED=false` to omit the family. HTTP-API provider.
6. Google Gemini native API (when `GEMINI_API_KEY` is configured).
7. Freebuff free models discovered from the local proxy's `/v1/models` catalog
   (`FREEBUFF_BASE_URL`, default `http://127.0.0.1:8787/v1`), after blacklist
   filtering. `./cli deploy` automatically starts the Freebuff proxy service,
   provisions or verifies its gateway API key, and triggers its admin catalog
   refresh so the catalog is ready when the gateway starts.

Requests that carry client `tools` work on the headless providers (OpenCode
CLI, Codex CLI, and free-pi `pi`) through a stdio MCP bridge. The gateway
starts the CLI with an MCP server that advertises the client's tools, returns
their calls to the client as OpenAI `tool_calls` (or Anthropic `tool_use`),
and unblocks the parked CLI call when the client sends the `tool` results in
its next request. The CLI process stays alive between the two requests, so its
history is not re-sent. Pi, OpenCode, Claude Code, and other OpenAI/Anthropic
clients use the same contract. HTTP-API providers (OpenCode API mode, Kilo,
Gemini, Freebuff) use their native tool-calling path instead. This is the only
tool path on headless providers: there is no separate app-server bridge.
`MCP_BRIDGE_ENDPOINT` overrides the loopback URL the MCP child uses (default
`http://127.0.0.1:<PORT>`). The `POST /internal/bridge/call` route is
loopback-only and token-guarded; never expose it through a reverse proxy.

The server blacklist excludes model IDs containing `nemotron`; entries are
case-insensitive substrings applied to every discovered provider's model ID
(OpenCode, Codex, free-pi, Kilo, Z.AI, Freebuff, and Gemini), so entries like
`nvidia/nemotron` or `lfm-3-1.7b` also work. OpenCode quota,
unavailable-model, payment, and unprocessable-entity (422) errors are
retryable, so the gateway continues to the next candidate/provider. On a retryable error the gateway itself
rotates: the failing candidate is demoted to the back of the queue and the
request walks on to the next candidate, whose success promotes it to front.
The gateway sets `reasoning_effort` to at least
`medium` on forwarded requests (preserving higher client values such as `high`).
For Google-native requests, the gateway caches returned tool-call
`thought_signature` values per session (flushing on new sessions or mid-session
provider fallbacks) and restores them when Pi/OpenCode omit signatures on
follow-up turns, falling back to Google's documented
`skip_thought_signature_validator` marker when no cached signature exists.
Existing signatures are preserved.

Kilo access is keyless by default and is shared by all clients behind the
gateway, subject to Kilo's anonymous limit of 200 requests per hour per IP. Set
`KILO_API_KEY` to a free Kilo account key to raise that limit; free models stay
free. The catalog is fetched once at startup, so restart or redeploy to pick up
model changes. Use `KILO_ENABLED=false` to disable Kilo entirely. Free models may log prompts; do not send confidential
data.

### Which model served a request?

OpenAI-compatible clients show the requested `fallback/auto` (or `auto`). The gateway reports
the resolved provider and upstream model in a few places:

- The response header `X-Fallback-Provider` (for example
  `kilo-stealth-tinsel-alpha`) and the upstream `model` field in the response
  body.
- One log line per served request:

```sh
./cli logs -f | grep 'served by'
# [gateway] served by kilo-stealth-tinsel-alpha (stealth/tinsel-alpha) status=200 mode=stream
```

`mode=stream` marks streamed responses; `mode=buffered` marks buffered ones.

- `GET /stats` (and `./cli stats`) returns counters (`total`, `succeeded`,
  `failed`) plus `last_used_at` / `last_success_at` / `last_failure_at`,
  `latency_ema_ms` and `latency_samples` (response time is recorded for
  successful requests only), `rotated` counters, and the current queue
  ordering. Stats live in an in-memory SQLite database (see
  [Gateway state](#gateway-state)) and reset when the gateway restarts.
- `GET /candidate` returns the current front provider/model
  (`{"name", "provider", "model"}`) without rotating the queue; `404` when no
  providers are configured.

## Gateway state

Provider/model identity, counters, response times, cooldowns, and rotation
flags live in an in-memory SQLite database (`src/gateway/state_store.py`,
stdlib only). Compose sets `GATEWAY_STATE_DB=:memory:`, so every gateway start
begins fresh: discovery populates providers and models at startup and refreshes
them periodically, while counters, cooldowns and rotations last only for that
process. `GATEWAY_STATE_DB` can point at a file path if persistent state is
explicitly wanted.

Discovery is discovery-only (no `*_MODELS` env vars; `blacklist.json` is the
only model filter) and runs:

- once at startup (also after `./cli deploy`),
- then every `DISCOVERY_INTERVAL_MINUTES` (default 30 minutes).

A failed/notProbed family keeps its last-known-good models; unknown models are
deactivated, and model rows that lose their provider mapping stay in the
database (shown under the `unassigned` group in `/stats`).

## Deployment layout

- **Client:** Pi, OpenCode, and Claude Code point to the same gateway through
  their respective OpenAI-compatible or Anthropic-compatible API surfaces.
- **Server:** gateway on port `8790`; provider services and credentials stay on
  the server.
- For OpenCode models, the gateway supports two modes:
  - **Free-tier/headless (no key):** leave `OPENCODE_API_KEY` empty during deploy and the gateway runs OpenCode CLI headless (`opencode run`) as the backend (official-client path).
  - **API-key mode:** set `OPENCODE_API_KEY` and the gateway calls the OpenCode inference API directly (for paid/Go/credits external-API use).
- For Codex models, the gateway is headless-only and sign-in based: when the host is signed in to the Codex CLI (`codex login`), its visible models are added automatically and served via `codex exec --json`. `./cli deploy` copies the workstation's Codex sign-in (`auth.json`, `config.toml`, `models_cache.json`) into the deploy-managed directory `~/.config/model-fallback-gateway/codex-home/` (copy-if-missing, so container-refreshed tokens survive redeploys). MCP server entries are removed from the deployed `config.toml` because this deployment does not provide MCP servers, and the top-level key `check_for_update_on_startup = false` is written into it so the pinned Codex never checks for updates on startup. Compose bind-mounts that directory into the container at `/root/codex-home` (`CODEX_HOME=/root/codex-home`, kept separate from the CLI's own install under `/root/.codex`). OpenCode's free-tier headless mode needs no credentials (its free models are anonymous), so nothing is embedded for it.
  - **Refresh-token caveat:** the embedded sign-in is a cloned ChatGPT refresh-token chain. If the workstation Codex CLI and the deployed gateway both refresh it, the refresh token rotates and the one that refreshed second may be invalidated (need `codex login` again, then redeploy to re-seed). In practice the gateway is the main consumer, so this is usually fine; to avoid it entirely, sign in once on the Docker host instead of embedding.
- For free-pi models, the gateway is headless-only and sign-in based: it reads the free-pi `credentials.json` token from the agent dir, discovers free models from the free-pi `/client-version` catalog, and serves them with the `pi` CLI plus the provider-registration extension. `./cli deploy` copies the workstation's free-pi agent files into `~/.config/model-fallback-gateway/freepi-agent/` (copy-if-missing), and Compose bind-mounts the directory at `/root/freepi-agent` (`PI_CODING_AGENT_DIR=/root/freepi-agent`). Tool-bearing requests use the MCP bridge with a per-run agent dir that reuses the sign-in files and a `pi` MCP config; `pi` runs with `--no-builtin-tools`.

## Client configuration

Deploy the server first (see [Server configuration](#server-configuration)). Then configure clients to point at the gateway.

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
  "models": ["nemotron", "lfm-3-1.7b"]
}
```

Each entry in `models` is a case-insensitive substring filter applied to every
provider's model ID, so `nemotron` removes every NVIDIA Nemotron variant.
Provider models are always discovered from their catalogs; there are no
`*_MODELS` pin lists to maintain (`GATEWAY_MODELS` only sets the client-facing
model name, usually `auto`). Discovery also runs at startup and then every
`DISCOVERY_INTERVAL_MINUTES` (default 30). Codex is
auto-detected: when the host is signed in to the Codex CLI, its visible models
(from the CLI's model cache) join the chain right behind the OpenCode models:

- `CODEX_ENABLED` (default `true`) enables the auto-detected Codex family; set it to `false` to skip it.
- `CODEX_COMMAND` overrides the codex binary (default `codex`; the image sets `/usr/local/bin/codex`).
- `CODEX_HOME` overrides the Codex home directory (default `~/.codex`), used for both the sign-in probe and the model cache.
- Requests that carry client `tools` go through the MCP bridge by default:
  Codex decides which tools to call, the client executes them locally, and the
  bridge only relays the calls. Codex runs with `sandbox: "read-only"` and
  `approvals_reviewer: "auto_review"` so its built-in tools cannot edit files
  or run commands in the container. The bridge adds developer instructions
  telling the model to use only the MCP tools; if the model still uses a
  built-in tool, the gateway restarts the turn with a corrective instruction,
  up to `MCP_BRIDGE_MAX_RETRIES` (default `3`, `0` disables). The MCP child
  is a stdio child of the CLI: no new port, service, or secret. Requests
  without tools still use `codex exec --json`.

FreePi is configured in the same file:

- `FREEPI_ENABLED` (default `true`) enables free-pi free models.
- `FREEPI_COMMAND` overrides the pi binary (default `pi`; the image sets `/usr/local/bin/pi`).
- `FREEPI_AGENT_DIR` overrides the free-pi agent dir (default `PI_CODING_AGENT_DIR` or `~/.free-pi/agent`).
- `FREEPI_BASE_URL` overrides the free-pi API base used for the catalog fetch and provider registration.

FreePi requests that carry client `tools` go through the MCP bridge by default:
the gateway gives `pi` a per-run agent dir (reusing sign-in files) with an
`mcp.json` exposing only the `gwbridge` server, and runs `pi` with
`--no-builtin-tools` so container-side built-ins cannot shadow the client's
tools. Requests without tools keep the plain headless `pi` path.

Kilo is configured in the same file:

- `KILO_ENABLED` (default `true`) enables keyless Kilo free models.
- `KILO_BASE_URL` overrides the default
  `https://ai-gateway.kilo.ai/api/v1`.
- `KILO_API_KEY` is optional and only raises anonymous rate limits.

Z.AI is configured the same way:

- `ZAI_API_KEY` is required for the free models; without it the family is
  omitted entirely (deploy accepts it optionally and omits the provider on a
  blank answer).
- `ZAI_ENABLED` (default `true`) toggles the Z.AI free models.
- `ZAI_BASE_URL` overrides `https://api.z.ai/api/paas/v4`.

OpenCode and Freebuff use the same discovery-only rules:

- `OPENCODE_BASE_URL` overrides the OpenCode inference API base used for the
  catalog fetch and requests (default `https://opencode.ai/inference/openai/v1`).
- `FREEBUFF_BASE_URL` overrides the local Freebuff proxy base URL (default
  `http://127.0.0.1:8787/v1`).

### CLI

Use the executable `./cli` (or `python3 -m src.ops.management`) for deploy/management:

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

On first run, deploy creates missing protected configuration files from the
checked-in examples. It prompts for optional OpenCode/Gemini/Z.AI API keys
(press Enter to skip either); Freebuff is never prompted for. Existing provider
keys are kept on subsequent runs. Gemini keys are validated against Google when
provided, and Z.AI keys against its `/models` endpoint; if a key is rejected,
deploy prompts again. Freebuff is fully
managed by deploy and is never prompted for: deploy persists a random admin
password in the protected `freebuff.env`, starts Freebuff, logs in as the
configured admin, and creates (or reuses) a dedicated regular user for the
gateway. Its API key is provisioned automatically and stored in `gateway.env`;
a configured key that Freebuff rejects is replaced the same way. Neither
password nor API key is printed. The admin password is rotated to the persisted
value when Freebuff starts. Deploy also creates the protected config
directory (`~/.config/model-fallback-gateway`, mode `0700`) and copies in
any missing example configs (`gateway.env`, `freebuff.env`,
`blacklist.json`); existing configuration files are preserved and client
configuration examples are not copied or modified. Deploy creates the missing persistent Freebuff data volume while keeping it
external to Compose so `docker compose down -v` cannot remove its data. The
gateway needs no state volume.

Deploy runs on the client and talks to the Docker engine selected by
`DOCKER_HOST` (for example `ssh://user@host`). Compose reads `gateway.env` and
`freebuff.env` on the client and sends their values to the engine, and the image
build context comes from the client, so provider key updates apply without
copying files to the engine host. The gateway and Freebuff ports are checked on
the engine host (the `DOCKER_HOST` hostname), and the bind-mounted config
(`blacklist.json`, `codex-home`, `freepi-agent`) is copied to the engine host
through the Docker API before the stack starts. `codex-home` and `freepi-agent`
are copied with skip-existing semantics so tokens refreshed inside the container
survive redeploys.

`purge` removes only known install-folder config files in
`~/.config/model-fallback-gateway` (`gateway.env`, `freebuff.env`,
`blacklist.json`, and the deploy marker if present) after confirmation; it does
not touch repo config templates, unrelated files/symlinks, or paths outside that
folder.

`compose.yaml` manages the gateway and Freebuff together.
Freebuff is built automatically from a pinned
[upstream revision](https://github.com/HengXin666/freebuff-proxy) with the SSE
empty-line fix applied; the initial build needs network access to GitHub and to
download Bun. OpenCode candidates use `OPENCODE_API_KEY` when set and call the
OpenCode inference API directly; without it they run the OpenCode CLI headless.
Codex and free-pi are headless sign-in providers whose model lists are cached
at startup. OpenCode, Kilo, and free-pi free models are discovered from their catalogs and
Freebuff free models from the local proxy catalog when the gateway starts, so
restart the gateway after deploying to refresh them. The gateway image also
installs the OpenCode, Codex, free-pi, and Pi CLIs used by the headless and
CLI versions are pinned in the `Dockerfile` (`opencode --version`,
`CODEX_RELEASE`) and self-update is disabled on every path, each with the
vendor's documented switch: `OPENCODE_DISABLE_AUTOUPDATE=1` and
`FREEPI_NO_AUTO_UPDATE=1` in the image, and
`check_for_update_on_startup = false` written as a top-level key into the
deploy-managed `codex-home/config.toml` by `./cli deploy`, so a running
container never drifts off the image it was built from.
MCP-bridge paths.

`next` (`POST /cooldown`) rotates for the lifetime of the gateway process:
the successor is promoted to front immediately and the model demoted by that call is flagged rotated-away, so
following requests use the successor and repeated `next` calls walk the list
without an intervening request. The demoted candidate is moved to the back of
the queue, so rotation keeps moving forward instead of bouncing back once a
request clears its flag: sibling models of the same provider are nexted first,
then the next provider's models in queue order. The rotated-away model is not
revived as a last resort — if the successor errors, the gateway walks on to
further candidates instead — and its flag clears once another candidate
succeeds. A new `next` releases the previous rotation, so models you already
rotated past are still available to the fallback chain. A failure cooldown
does not block `next`; it always advances in queue order, and rotating to a
candidate clears its failure cooldown so the next request actually tries it
instead of skipping to whatever sits behind it. `--scope model`
(default) rotates to the next candidate; `--scope provider` rotates away from
the whole provider family. Rotation is a no-op when no other candidate is
available.

Failure cooldowns are separate: quota/rate-limit/auth errors cool the whole
provider family, while 400/404/409/422 and 503 (including 503s from the
free-pi CLI) cool only the failing model, so a sibling model can serve the
next request.

The gateway mounts the blacklist read-only.

## How the MCP tool bridge works

The design and failure modes are in
[`docs/mcp-tool-bridge.md`](docs/mcp-tool-bridge.md). In short: for a
tool-bearing request on a headless provider, the gateway spawns
`opencode run`, `codex exec --json`, or `pi --print --mode json --no-session`
with a per-run stdio MCP server (`gwbridge`) that exposes the request's tools.
A `tools/call` blocks on the loopback-only `POST /internal/bridge/call`; the
gateway answers the client with `tool_calls` / `tool_use` and keeps the CLI
process parked. The client's next request carries the tool results, which
unblock the MCP call and let the CLI finish its turn. No prompt is re-sent:
the CLI owns its history. The prompt itself is written to the CLI's stdin
rather than passed as an argument, because Linux caps a single argv element
at 128 KiB and a tool-using history exceeds that (`E2BIG`). Parked calls expire after 600 seconds, idle sessions
after one hour, and the bridge keeps at most 32 sessions. OpenCode's built-in
tools are denied via per-run top-level permissions, free-pi (`pi`) runs with
`--no-builtin-tools`, and Codex gets a corrective retry when it ignores the
MCP tools (capped by `MCP_BRIDGE_MAX_RETRIES`). Tool-bearing requests on
HTTP-API providers (OpenCode API mode, Kilo, Gemini, Freebuff) use the
provider's native tool-calling path instead of the bridge.

## Tool argument repair

Models memorise one harness's tool dialect: Claude Code names the file
argument `file_path`, while pi and OpenCode call it `path`. A call with the
wrong spelling is rejected by the client before it runs, e.g. OpenCode v2:
`Invalid arguments for tool "read": - path: Missing key`.

[`src/gateway/tool_arguments.py`](src/gateway/tool_arguments.py) renames such
a key back, and it is schema-driven rather than a guess: the request's own tool
schemas say which property is missing, and a key is renamed only when it is the
same word modulo case/separators, or belongs to one known alias group
(`path`/`file_path`/`filePath`/`file`/`dir`, and the old/new text pairs). Every
tool-using response is already buffered (for textual tool-call repair), so the
repair costs no extra buffering: buffered completions are rewritten in place
and streamed fragments are folded into the last argument delta, which clients
concatenate into exactly the repaired arguments. Anything the schema cannot
justify is left untouched, so the client still reports its own accurate error.
`[gateway] repaired tool arguments from <provider>` marks a rewrite.

## Tool-call coverage

`tests/exerciser.py` drives both client surfaces (OpenAI-compatible
`/v1/chat/completions` and Anthropic `/v1/messages`) through one tool flow —
create a file, edit it, then read it back with the shell — against every
provider the gateway reports in `GET /stats`, reading the current front with
`GET /candidate` and rotating the queue with `POST /cooldown` between rounds. Tool calls are executed by the harness,
exactly where a client would execute them.

Nothing outside a fresh temporary directory is read or written. The shell tool
runs inside `bubblewrap` when it is installed (read-only filesystem, private
network and process namespaces, the sandbox as working directory) and
otherwise falls back to a confined `sh -c` with a clean environment, a 20 s
timeout, a denylist for network/privilege tools, and absolute paths mapped into
the sandbox the same way the file tools map them.

It is a plain HTTP client: it knows nothing about Docker. It takes the host
from `ops.management.docker_host()` — the same resolver the CLI uses, so
`DOCKER_TEST_HOST` / `DOCKER_HOST` are honoured — and `--base-url` overrides it.
`http://127.0.0.1:8790` is the last resort. If
the gateway does not answer `/healthz`, the run aborts before the first case
instead of reporting a screen of skips.

`--self-check` skips all of that: it starts a gateway in-process in front of a
deterministic stub model (one provider of which always refuses), so the
exerciser's own surfaces, sandbox, judging and skip classification can be
checked with no model calls and no network.

```sh
./tests/exerciser.py                     # host from ./cli check / Docker resolver
./tests/exerciser.py --self-check        # stub gateway, checks the tool itself
./tests/exerciser.py --clients anthropic --timeout 120
./tests/exerciser.py --provider kilo                # only Kilo candidates
./tests/exerciser.py --model glm-5.3-flash          # only this model id
./tests/exerciser.py --base-url http://other-host:8790
```

`--provider` (provider family, e.g. `kilo`) and `--model` (exact model id)
restrict the run to matching candidates; the queue is rotated to the first
match and stops once all matching candidates are covered. An unmatched filter
aborts with exit status `2`.

The report separates all three outcomes and never counts a skip as a pass:

- `PASS` — the model created the file, edited it to the expected content, and
  read that content back through the shell tool.
- `FAIL` — the provider answered but the file never reached that state (for
example the model replied without calling a tool).
- `SKIP` — the intended provider served nothing (429, quota, timeout, so the
gateway fell back to another provider) or the walk never reached it.

Attribution comes from `GET /stats` counter deltas, not from the response
`model` field: fallback happens inside the gateway, so the model that answered
is the one whose success counter moved. Exit status is `1` when any case
failed, `2` when the gateway is unreachable, `0` otherwise.

## Tests

```sh
python3 -m pytest
```

Development tooling (Ruff formatting/linting and the full test suite,
pinned in `requirements-dev.txt`) is enforced by hooks — Ruff runs at
commit time and the full test suite (`pytest`) runs at push time (~30s;
docs-only changes skip pytest) — install them once per clone. Formatting/lint rules are
configured in
`pyproject.toml`; note
that `ruff format` cannot add type hints, so missing annotations in `src/`
are rejected by Ruff's `ANN` lint rules during `ruff check`/pre-commit
(tests are exempt):

```sh
pip install -r requirements-dev.txt
pre-commit install                       # once per clone; runs Ruff at commit time
pre-commit install --hook-type pre-push # once per clone; runs pytest at push time
ruff format src tests cli
ruff check src tests cli
```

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
  and Pi coding-agent CLI used for the headless free-pi provider path (the
  gateway ships its own provider-registration extension).
