# auto-gw

An OpenAI-compatible fallback gateway for Pi and OpenCode. Clients use one
model, `auto`; the server owns provider routing, credentials, and the configurable
OpenCode model list. The gateway and OpenCode auth bridge are implemented in
Python.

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
    BR["OpenCode Auth Bridge 127.0.0.1:8791"]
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
  GW -->|"fallback"| GEM
  GW --> GWEB
  GW --> G4F
  GW --> FREE
```

## Request flow

The gateway exposes `GET /v1/models` and `POST /v1/chat/completions` on
`<server-host>:8790`. It advertises only `auto`, then tries providers in order:

1. Each model in the server's `OPENCODE_MODELS`, after model-family blacklist filtering.
2. Google Gemini native API.
3. Gemini web proxy.
4. g4f.
5. Freebuff.

The server blacklist excludes model IDs containing `nemotron`. OpenCode quota,
unavailable-model, and payment errors are retryable, so the gateway continues
to the next candidate/provider. The gateway sets `reasoning_effort` to at least
`medium` on forwarded requests (preserving higher client values such as `high`).
For Google-native requests, the gateway caches returned tool-call
`thought_signature` values per session (flushing on new sessions or mid-session
provider fallbacks) and restores them when Pi/OpenCode omit signatures on
follow-up turns, falling back to Google's documented
`skip_thought_signature_validator` marker when no cached signature exists.
Existing signatures are preserved.

## Deployment layout

- **Client:** Pi and OpenCode each have a thin provider config pointing to the
  server gateway and expose only `auto`.
- **Server:** gateway on port `8790`; OpenCode auth bridge on loopback
  `127.0.0.1:8791`;
  provider services and credentials stay on the server.
- The bridge reuses the active credentials already stored in the server's
  OpenCode SQLite database at `~/.local/share/opencode/opencode.db`, mounted
  read-only. No separate OpenCode API key is prompted for; an invalid or expired
  credential is discovered when a request reaches OpenCode. It forwards
  authenticated OpenCode models, including OpenCode Go.

## Client configuration

On the server, run `python3 deploy.py`.
On first setup, the deploy script also securely prompts for the Gemini and
Freebuff provider API keys and stores them in that same protected file. Existing
provider keys are kept on subsequent runs.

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
  "models": ["nemotron"]
}
```

Each entry in `models` is a case-insensitive substring filter applied to
OpenCode model IDs. The candidate list remains in `gateway.env` as
`OPENCODE_MODELS`.
`OPENCODE_BRIDGE_API_KEY` is an internal secret shared by `gateway.env` and
`opencode-bridge.env`. Deploy generates it on first setup and stores it in both
protected files, so it does not need to be entered manually. It reuses a
matching existing key and stops if the two files already contain conflicting
keys.

Deploy or update the stack on the server from this directory:

```sh
python3 deploy.py
```

On first run, `deploy.py` creates any missing protected configuration files from
the checked-in examples and generates the bridge key. It validates new Gemini
keys against Google, prompting again if a key is rejected. If the
Freebuff key is missing, deploy persists a random admin password in the
protected `freebuff.env`, starts Freebuff, logs in as the configured admin, and
creates a dedicated regular user for the gateway. Its API key is stored in
`gateway.env`; neither password nor API key is printed. The admin password is
rotated to the persisted value when Freebuff starts. Deploy also creates the
server-side Gemini proxy and OpenCode data directories. Existing configuration
files are preserved; client configuration examples are not copied or modified.
Deploy creates missing persistent Docker volumes while keeping them external to
Compose so `docker compose down -v` cannot remove their data.

`compose.yaml` manages the gateway, auth bridge, Freebuff, g4f, and Gemini web
proxy together. Freebuff is built automatically from a pinned
[upstream revision](https://github.com/HengXin666/freebuff-proxy) with the SSE
empty-line fix applied; the initial build needs network access to GitHub and to
download Bun. OpenCode fallback is optional: to enable it, install and sign in
to OpenCode on the Docker host so its auth database exists at
`~/.local/share/opencode/opencode.db`. A client's database is not shared with
the gateway. Without server-side credentials, OpenCode candidates are
unavailable, but the gateway can still fall back to other providers. Gemini
proxy can start in guest mode; add account cookies later through its admin UI.

The gateway and OpenCode auth bridge mount the same blacklist read-only. The
bridge also mounts the OpenCode database read-only at `/db`.

## Tests

```sh
python3 -m unittest discover -s tests -v
```

## License

This project's original code is provided under the
[PolyForm Noncommercial License 1.0.0](LICENSE). Third-party projects retain
their respective licenses.

## Third-party projects

This stack uses or builds from these upstream projects:

- [Gemini Web to OpenAI Proxy](https://github.com/Avasz/gemini-web-to-openai-proxy) —
  `ghcr.io/avasz/gemini-web-to-openai-proxy:latest`.
- [g4f](https://github.com/xtekky/gpt4free) — `hlohaus789/g4f:latest-slim`.
- [Freebuff Proxy](https://github.com/HengXin666/freebuff-proxy) — built locally
  from a pinned upstream revision with the documented SSE workaround applied.
