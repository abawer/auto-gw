# auto-gw

An OpenAI-compatible fallback gateway for Pi and OpenCode. Clients use one
model, `auto`; the server owns provider routing, credentials, and the configurable
OpenCode model list. The gateway is implemented in Python.

## System diagram

```mermaid
flowchart LR
  subgraph Client
    PI["Pi agents<br/>model: auto"]
    OC["OpenCode<br/>model: fallback/auto"]
  end

  subgraph Server
    GW["Fallback Gateway :8790<br/>model list and routing"]
    BL["blacklist.json<br/>models: nemotron"]
    GEM["Gemini native API"]
    FREE["Freebuff :8787"]
    KILO["Kilo free models<br/>keyless"]
  end

  PI -->|"auto"| GW
  OC -->|"fallback/auto"| GW
  BL -. read-only policy .-> GW
  GW -->|"OpenCode model candidates"| ZEN["OpenCode inference API"]
  GW -->|"headless exec"| CODEX["Codex CLI<br/>user-signed"]
  GW -->|"fallback"| KILO
  GW -->|"fallback"| GEM
  GW --> FREE
```

## Request flow

The gateway exposes `GET /v1/models` and `POST /v1/chat/completions` on
`<server-host>:8790`. It advertises only `auto`, then tries providers in order:

1. Each model in the server's `OPENCODE_MODELS`, after model-family blacklist filtering.
2. Codex CLI models, auto-discovered when the host is signed in to the Codex
   CLI (`codex login status`), from the CLI's model cache (`~/.codex`), after
   blacklist filtering. Codex is headless-only: the gateway runs `codex exec`
   as a subprocess under the user's sign-in and uses `--json` events.
3. Kilo free models discovered from Kilo's public `/models` catalog, after
   blacklist filtering. Opaque auto-routers (`kilo-auto/*`, `openrouter/*`) and
   tools-only models are skipped so a filtered weak model cannot be served.
4. Google Gemini native API.
5. Freebuff.

The server blacklist excludes model IDs containing `nemotron`; entries are
case-insensitive substrings applied to OpenCode model IDs, Codex model slugs,
and Kilo catalog IDs, so entries like `nvidia/nemotron` or `lfm-3-1.7b` also work. OpenCode quota,
unavailable-model, and payment errors are retryable, so the gateway continues
to the next candidate/provider. On a retryable error the gateway itself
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
model changes. Use `KILO_MODELS` for a fixed model list, or `KILO_ENABLED=false`
to disable Kilo entirely. Free models may log prompts; do not send confidential
data.

### Which model served a request?

Pi and OpenCode only show the requested `fallback/auto`. The gateway reports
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

- `GET /stats` (and `./cli stats`) returns in-memory usage counters and
  `last_used_at` timestamps per proxy/model, sorted by most recent use (reset on
  restart).

## Deployment layout

- **Client:** Pi and OpenCode each have a thin provider config pointing to the
  server gateway and expose only `auto`.
- **Server:** gateway on port `8790`; provider services and credentials stay on
  the server.
- For OpenCode models, the gateway supports two modes:
  - **Free-tier/headless (no key):** leave `OPENCODE_API_KEY` empty during deploy and the gateway runs OpenCode CLI headless (`opencode run`) as the backend (official-client path).
  - **API-key mode:** set `OPENCODE_API_KEY` and the gateway calls the OpenCode inference API directly (for paid/Go/credits external-API use).
- For Codex models, the gateway is headless-only and sign-in based: when the host is signed in to the Codex CLI (`codex login`), its visible models are added automatically and served via `codex exec --json`. `./cli deploy` copies the workstation's Codex sign-in (`auth.json`, `config.toml`, `models_cache.json`) into the deploy-managed directory `~/.config/model-fallback-gateway/codex-home/` (copy-if-missing, so container-refreshed tokens survive redeploys). MCP server entries are removed from the deployed `config.toml` because this deployment does not provide MCP servers. Compose bind-mounts that directory into the container at `/root/codex-home` (`CODEX_HOME=/root/codex-home`, kept separate from the CLI's own install under `/root/.codex`). OpenCode's free-tier headless mode needs no credentials (its free models are anonymous), so nothing is embedded for it.
  - **Refresh-token caveat:** the embedded sign-in is a cloned ChatGPT refresh-token chain. If the workstation Codex CLI and the deployed gateway both refresh it, the refresh token rotates and the one that refreshed second may be invalidated (need `codex login` again, then redeploy to re-seed). In practice the gateway is the main consumer, so this is usually fine; to avoid it entirely, sign in once on the Docker host instead of embedding.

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

Each entry in `models` is a case-insensitive substring filter applied to
OpenCode model IDs, Codex model slugs, and Kilo catalog IDs, so `nemotron`
removes every NVIDIA Nemotron variant. The OpenCode candidate list remains in `gateway.env` as
`OPENCODE_MODELS`. Codex is auto-detected: when the host is signed in to the
Codex CLI, its visible models (from the CLI's model cache) join the chain
right behind the OpenCode models:

- `CODEX_ENABLED` (default `true`) enables the auto-detected Codex family; set it to `false` to skip it.
- `CODEX_COMMAND` overrides the codex binary (default `codex`; the image sets `/usr/local/bin/codex`).
- `CODEX_HOME` overrides the Codex home directory (default `~/.codex`), used for both the sign-in probe and the model cache.
- Requests that carry client `tools` go through the Codex app-server bridge:
  Codex then decides which tools to call and the client executes them
  locally; the bridge only relays the calls.
  Bridge threads run with `sandbox: "read-only"` and
  `approvalPolicy: "never"` in a non-project working directory, so the
  container cannot edit files or run commands. That sandbox is deliberate:
  the bridge adds developer instructions telling the model to use only the
  client's dynamic tools (never its built-in file/shell tools, which would
  run in the container), so edits execute on the client instead of failing
  against the read-only container workspace. If the model still uses its
  built-in tools or ends with a read-only refusal and no client tool call,
  the bridge starts corrective turns naming the client tools instead of
  relaying the refusal, up to `CODEX_BRIDGE_MAX_RETRIES` (default `3`,
  `0` disables). The bridge is a stdio child
  of the gateway: no new port, service, or secret. Requests without tools
  still use `codex exec --json`.

Kilo is configured in the same file:

- `KILO_ENABLED` (default `true`) enables keyless Kilo free models.
- `KILO_BASE_URL` overrides the default
  `https://ai-gateway.kilo.ai/api/v1`.
- `KILO_MODELS` accepts an explicit comma-separated list; leave it empty (or
  `auto`) to discover free models from the catalog.
- `KILO_API_KEY` is optional and only raises anonymous rate limits.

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
checked-in examples. It prompts for provider API keys (OpenCode/Gemini/Freebuff;
press Enter to skip any key). Existing provider keys are kept on subsequent
runs. Gemini keys are validated against Google when provided; if a key is
rejected, deploy prompts again. If a Freebuff key is configured but missing or
invalid, deploy persists a random admin password in the protected `freebuff.env`,
starts Freebuff, logs in as the configured admin, and creates a dedicated
regular user for the gateway. Its API key is stored in `gateway.env`; neither
password nor API key is printed. The admin password is rotated to the persisted
value when Freebuff starts. Deploy also creates the protected config
directory (`~/.config/model-fallback-gateway`, mode `0700`) and copies in
any missing example configs (`gateway.env`, `freebuff.env`,
`blacklist.json`); existing configuration files are preserved and client
configuration examples are not copied or modified. Deploy creates missing
persistent Docker volumes while keeping them external to Compose so
`docker compose down -v` cannot remove their data.

`purge` removes only known install-folder config files in
`~/.config/model-fallback-gateway` (`gateway.env`, `freebuff.env`,
`blacklist.json`, and the deploy marker if present) after confirmation; it does
not touch repo config templates, unrelated files/symlinks, or paths outside that
folder.

`compose.yaml` manages the gateway and Freebuff together.
Freebuff is built automatically from a pinned
[upstream revision](https://github.com/HengXin666/freebuff-proxy) with the SSE
empty-line fix applied; the initial build needs network access to GitHub and to
download Bun. OpenCode candidates are tried directly against the OpenCode API and
rely on the client's OpenCode auth headers; if the client has no/invalid
OpenCode auth, the gateway can still fall back to other providers. Kilo free
models are discovered from Kilo's public catalog when the gateway starts, so
restart the gateway after deploying to refresh them.

`next` (`POST /cooldown`) durably rotates: the successor is promoted to front
immediately and the model demoted by that call is flagged rotated-away, so
following requests use the successor and repeated `next` calls walk the list
without an intervening request. The demoted candidate is moved to the back of
the queue, so rotation keeps moving forward instead of bouncing back once a
request clears its flag: sibling models of the same provider are nexted first,
then the next provider's models in queue order. The rotated-away model is not
revived as a last resort — if the successor errors, the gateway walks on to
further candidates instead — and its flag clears once another candidate
succeeds. A new `next` releases the previous rotation, so models you already
rotated past are still available to the fallback chain. A failure cooldown
does not block `next`; it always advances in queue order. `--scope model`
(default) rotates to the next candidate; `--scope provider` rotates away from
the whole provider family. Rotation is a no-op when no other candidate is
available.

The gateway mounts the blacklist read-only.

## Tests

```sh
python3 -m pytest
```

Development tooling (Ruff formatting/linting and the full test suite,
pinned in `requirements-dev.txt`) is enforced by a pre-commit hook — a
commit is aborted unless Ruff passes and all tests pass (~30s) — install
it once per clone. Formatting/lint rules are configured in
`pyproject.toml`; note
that `ruff format` cannot add type hints, so missing annotations in `src/`
are rejected by Ruff's `ANN` lint rules during `ruff check`/pre-commit
(tests are exempt):

```sh
pip install -r requirements-dev.txt
pre-commit install            # once per clone; runs Ruff at commit time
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
