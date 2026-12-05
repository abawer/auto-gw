# auto-gw

An OpenAI-compatible fallback gateway for Pi and OpenCode. NUC clients use one
model, `auto`; Chuwi owns provider routing, credentials, and the configurable
OpenCode model list.

See [the system diagram](docs/system-diagram.md).

## Request flow

The gateway exposes `GET /v1/models` and `POST /v1/chat/completions` on
`192.168.1.241:8790`. It advertises only `auto`, then tries providers in order:

1. Each model in Chuwi's `OPENCODE_MODELS`, after model-family blacklist filtering.
2. GitHub Copilot, unless `github-copilot` is in the provider blacklist.
3. Google Gemini native API.
4. Gemini web proxy.
5. g4f.
6. Freebuff.

The current Chuwi blacklist disables GitHub Copilot and excludes model IDs
containing `nemotron`. OpenCode quota, unavailable-model, and payment errors
are retryable, so the gateway continues to the next candidate/provider.

## Deployment layout

- **NUC:** Pi and OpenCode each have a thin provider config pointing to the
  Chuwi gateway and expose only `auto`.
- **Chuwi:** gateway on `192.168.1.241:8790`; auth bridge on loopback
  `127.0.0.1:8791`; provider services and credentials stay on Chuwi.
- The bridge reads Chuwi's OpenCode SQLite database read-only. Its OpenCode Go
  route is used by the gateway; Copilot is currently blacklisted at the gateway.

## Chuwi configuration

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

Build the images on Chuwi from this directory:

```sh
docker build -t model-fallback-gateway:local -f Dockerfile .
docker build -t copilot-auth-bridge:local -f Dockerfile.bridge .
```

The gateway needs the `gateway.env` file and a read-only mount of the blacklist
at `/config/blacklist.json`. The bridge additionally needs its protected
`copilot-bridge.env` file and a read-only mount of the OpenCode database at
`/db`.

## Tests

```sh
node --test server.test.mjs
python3 -m unittest copilot_bridge_test.py
```
