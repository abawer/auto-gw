# Deployment layout — design

Status: **implemented**. Provisioning lives in `src/ops/deploy.py`,
`src/ops/management.py` (`./cli`), and `compose.yaml` + `Dockerfile`.

## Shape

- **Client:** Pi, OpenCode, and Claude Code point to the same gateway through
  their respective OpenAI-compatible or Anthropic-compatible API surfaces.
- **Server:** gateway on port `8790`; provider services and credentials stay on
  the server.

## Provider backends

For OpenCode models, the gateway supports two modes:

- **Free-tier/headless (no key):** leave `OPENCODE_API_KEY` empty during deploy
  and the gateway runs OpenCode CLI headless (`opencode run`) as the backend
  (official-client path).
- **API-key mode:** set `OPENCODE_API_KEY` and the gateway calls the OpenCode
  inference API directly (for paid/Go/credits external-API use).

For Codex models, the gateway is headless-only and sign-in based: when the host
is signed in to the Codex CLI (`codex login`), its visible models are added
automatically and served via `codex exec --json`. `./cli deploy` copies the
workstation's Codex sign-in (`auth.json`, `config.toml`, `models_cache.json`)
into the deploy-managed directory
`~/.config/model-fallback-gateway/codex-home/` (copy-if-missing, so
container-refreshed tokens survive redeploys). MCP server entries are removed
from the deployed `config.toml` because this deployment does not provide MCP
servers, and the top-level key `check_for_update_on_startup = false` is written
into it so the pinned Codex never checks for updates on startup. Compose
bind-mounts that directory into the container at `/root/codex-home`
(`CODEX_HOME=/root/codex-home`, kept separate from the CLI's own install under
`/root/.codex`). OpenCode's free-tier headless mode needs no credentials (its
free models are anonymous), so nothing is embedded for it.

- **Refresh-token caveat:** the embedded sign-in is a cloned ChatGPT
  refresh-token chain. If the workstation Codex CLI and the deployed gateway
  both refresh it, the refresh token rotates and the one that refreshed second
  may be invalidated (need `codex login` again, then redeploy to re-seed). In
  practice the gateway is the main consumer, so this is usually fine; to avoid
  it entirely, sign in once on the Docker host instead of embedding.

For free-pi models, the gateway is headless-only and sign-in based: it reads the
free-pi `credentials.json` token from the agent dir, discovers free models from
the free-pi `/client-version` catalog, and serves them with the `pi` CLI plus
the provider-registration extension. `./cli deploy` copies the workstation's
free-pi agent files into
`~/.config/model-fallback-gateway/freepi-agent/` (copy-if-missing), and Compose
bind-mounts the directory at `/root/freepi-agent`
(`PI_CODING_AGENT_DIR=/root/freepi-agent`). Tool-bearing requests use the MCP
bridge with a per-run agent dir that reuses the sign-in files and a `pi` MCP
config; `pi` runs with `--no-builtin-tools`.

## Pinning and self-update

`compose.yaml` manages the gateway and Freebuff together. Freebuff is built
automatically from a pinned
[upstream revision](https://github.com/HengXin666/freebuff-proxy) with the SSE
empty-line fix applied; the initial build needs network access to GitHub and to
download Bun. OpenCode candidates use `OPENCODE_API_KEY` when set and call the
OpenCode inference API directly; without it they run the OpenCode CLI headless.
Codex and free-pi are headless sign-in providers whose model lists are cached at
startup. OpenCode, Kilo, and free-pi free models are discovered from their
catalogs and Freebuff free models from the local proxy catalog when the gateway
starts, so restart the gateway after deploying to refresh them.

The gateway image also installs the OpenCode, Codex, free-pi, and Pi CLIs used
by the headless and MCP-bridge paths. CLI versions are pinned in the `Dockerfile`
(`opencode --version`, `CODEX_RELEASE`) and self-update is disabled on every
path, each with the vendor's documented switch: `OPENCODE_DISABLE_AUTOUPDATE=1`
and `FREEPI_NO_AUTO_UPDATE=1` in the image, and
`check_for_update_on_startup = false` written as a top-level key into the
deploy-managed `codex-home/config.toml` by `./cli deploy`, so a running
container never drifts off the image it was built from.

## Engine host

`deploy` runs on the client and talks to the Docker engine selected by
`DOCKER_HOST` (for example `ssh://user@host`). Compose reads `gateway.env`
and `freebuff.env` on the client and sends their values to the engine, and
the image build context comes from the client, so provider key updates apply
without copying files to the engine host. The gateway and Freebuff ports are
checked on the engine host (the `DOCKER_HOST` hostname), and the bind-mounted
config (`blacklist.json`, `codex-home`, `freepi-agent`) is copied to the engine
host through the Docker API before the stack starts. `codex-home` and
`freepi-agent` are copied with skip-existing semantics so tokens refreshed
inside the container survive redeploys.

## purge

`purge` removes only known install-folder config files in
`~/.config/model-fallback-gateway` (`gateway.env`, `freebuff.env`,
`blacklist.json`, and the deploy marker if present) after confirmation; it
does not touch repo config templates, unrelated files/symlinks, or paths
outside that folder.

## Rotation (`./cli next`)

`next` (`POST /cooldown`) rotates for the lifetime of the gateway process: the
successor is promoted to front immediately and the model demoted by that call is
flagged rotated-away, so following requests use the successor and repeated
`next` calls walk the list without an intervening request. The demoted
candidate is moved to the back of the queue, so rotation keeps moving forward
instead of bouncing back once a request clears its flag: sibling models of the
same provider are nexted first, then the next provider's models in queue order.
The rotated-away model is not revived as a last resort — if the successor
errors, the gateway walks on to further candidates instead — and its flag clears
once another candidate succeeds. A new `next` releases the previous rotation, so
models you already rotated past are still available to the fallback chain. A
failure cooldown does not block `next`; it always advances in queue order, and
rotating to a candidate clears its failure cooldown so the next request actually
tries it instead of skipping to whatever sits behind it. `--scope model`
(default) rotates to the next candidate; `--scope provider` rotates away from
the whole provider family. Rotation is a no-op when no other candidate is
available.

Failure cooldowns are separate: quota/rate-limit/auth errors cool the whole
provider family, while 400/404/409/422 and 503 (including 503s from the free-pi
CLI) cool only the failing model, so a sibling model can serve the next request.
