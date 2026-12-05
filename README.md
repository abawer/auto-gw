# auto-gw

An OpenAI-compatible fallback gateway for Pi and OpenCode. Clients use one
model, `auto`; the server owns provider routing, credentials, and the configurable
OpenCode model list. Both the gateway and auth bridge are implemented in Python.

## System diagram

```mermaid
flowchart LR
  subgraph Client
    PI["Pi agents<br/>model: auto"]
    OC["OpenCode<br/>model: fallback/auto"]
  end

  subgraph Server
    GW["Fallback Gateway :8790<br/>model list and routing"]
    BL["blacklist.json<br/>providers: github-copilot<br/>models: nemotron"]
    BR["Auth Bridge 127.0.0.1:8791"]
    DB[("OpenCode DB<br/>read-only")]
    GEM["Gemini native API"]
    GWEB["Gemini web proxy :8085"]
    G4F["g4f :1337"]
    FREE["Freebuff :8787"]
  end

  PI -->|"auto"| GW
  OC -->|"fallback/auto"| GW
  BL -. read-only policy .-> GW
  BL -. read-only policy .-> BR
  GW -->|"OpenCode model candidates"| BR
  BR --> DB
  BR -->|"OpenCode Go"| ZEN["OpenCode inference API"]
  GW -. "GitHub Copilot skipped by blacklist" .-> COP["Copilot bridge route"]
  GW -->|"fallback"| GEM
  GW --> GWEB
  GW --> G4F
  GW --> FREE
```

## Request flow

The gateway exposes `GET /v1/models` and `POST /v1/chat/completions` on
`<server-host>:8790`. It advertises only `auto`, then tries providers in order:

1. Each model in the server's `OPENCODE_MODELS`, after model-family blacklist filtering.
2. GitHub Copilot, unless `github-copilot` is in the provider blacklist.
3. Google Gemini native API.
4. Gemini web proxy.
5. g4f.
6. Freebuff.

The current server blacklist disables GitHub Copilot and excludes model IDs
containing `nemotron`. OpenCode quota, unavailable-model, and payment errors
are retryable, so the gateway continues to the next candidate/provider.

## Deployment layout

- **Client:** Pi and OpenCode each have a thin provider config pointing to the
  server gateway and expose only `auto`.
- **Server:** gateway on port `8790`; auth bridge on loopback `127.0.0.1:8791`;
  provider services and credentials stay on the server.
- The bridge reads the server's OpenCode SQLite database read-only. Its OpenCode Go
  route is used by the gateway; Copilot is currently blacklisted at the gateway.

## Client configuration

On the server, run `python3 deploy.py`. On the first successful deployment it
prints `FALLBACK_API_KEY=<value>` once. Copy the value after `=` into each
client config; it is the gateway password, not a provider API key. If you miss
the output, the value is stored in the server's protected
`~/.config/model-fallback-gateway/gateway.env`.

Use the server's reachable hostname or IP in place of `<server-host>` in the
examples. Merge these settings into the existing files if they already exist:

- **OpenCode:** `~/.config/opencode/opencode.json`. Merge
  [`opencode.json.example`](config/opencode.json.example), set its
  `Authorization` header to `Bearer <printed-value>`, and its `baseURL` to
  `http://<server-host>:8790/v1`. OpenCode selects `fallback/auto`; the
  gateway model ID is `auto`.
- **Pi:** merge [`pi-models.json.example`](config/pi-models.json.example) into
  `~/.pi/agent/models.json`, replacing `apiKey` with the printed value. Merge
  [`pi-settings.json.example`](config/pi-settings.json.example) into
  `~/.pi/agent/settings.json` to select `fallback/auto` by default. Set
  `baseUrl` to `http://<server-host>:8790/v1`.

Keep the real key only in the server's protected environment file and each
client's local config; do not commit it.

## Server configuration

Keep actual secrets in protected files under
`~/.config/model-fallback-gateway/`; do not commit them. Example templates are
in [`config/`](config/). The blacklist is a separate JSON file at
`~/.config/model-fallback-gateway/blacklist.json`, mounted read-only in both
containers:

```json
{
  "providers": ["github-copilot"],
  "models": ["nemotron"]
}
```

`providers` contains provider IDs to skip. Each entry in `models` is a
case-insensitive substring filter applied to OpenCode model IDs. The candidate
list remains in `gateway.env` as `OPENCODE_MODELS`.

Deploy or update the stack on the server from this directory:

```sh
python3 deploy.py
```

On first deployment, `deploy.py` generates a random `FALLBACK_API_KEY`, stores
it in the protected `gateway.env`, and prints it once after Compose starts
successfully. It preserves any existing key and never rotates it on later
deployments. If startup fails, it keeps the key pending and prints it after a
later successful run.

`compose.yaml` manages the gateway, auth bridge, Freebuff, g4f, and Gemini web
proxy together. Freebuff is built automatically from a pinned
[upstream revision](https://github.com/HengXin666/freebuff-proxy) with the SSE
empty-line fix applied; the initial build needs network access to GitHub and to
download Bun. It expects protected `gateway.env`, `copilot-bridge.env`,
`freebuff.env`, and `blacklist.json` files under
`~/.config/model-fallback-gateway/`, plus the existing Gemini proxy config/data
directories and named data volumes.

The gateway and bridge mount the same blacklist read-only. The bridge also
mounts the OpenCode database read-only at `/db`.

## Tests

```sh
python3 -m unittest discover -s tests -v
```
