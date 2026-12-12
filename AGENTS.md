# AGENTS.md

Guidance for coding agents working in this repo. For user-facing docs
(deployment, client setup), see [`README.md`](README.md) — keep it in sync
when behavior changes.

## Project

`auto-gw` is an OpenAI-compatible fallback gateway (Python 3.12, **stdlib
only** — no runtime dependencies). Clients (Pi, OpenCode) send every request
to one model, `auto`; the server owns provider routing and credentials.

## Architecture

| Module | Role |
| --- | --- |
| `src/gateway/serve.py`, `src/gateway/fallback_server.py` | Server bootstrap (`ThreadingHTTPServer`) |
| `src/gateway/gateway_handler.py` | Endpoints: `GET /v1/models`, `POST /v1/chat/completions`, `POST /cooldown` (intentional rotation), `GET /healthz`, `GET /stats` |
| `src/gateway/forwarding.py` | Fallback chain; streamed/chunked response relay |
| `src/providers/adapter.py` | Upstream provider calls and retry/cooldown policy |
| `src/ops/config.py` | Env + blacklist validation; provider/model selection (incl. Kilo, Codex) |
| `src/providers/kilo.py` | Kilo free-model discovery (fetched once at startup) |
| `src/providers/codex.py` | Codex sign-in probe + model-cache discovery (once at startup) |
| `src/headless/opencode/runner.py` | Headless `opencode run` backend, used when `OPENCODE_API_KEY` is empty |
| `src/headless/codex/runner.py` | Headless `codex exec --json` backend (user-signed CLI) |
| `src/headless/codex/appserver.py` | Codex app-server stdio JSON-RPC transport (per-thread queues, parked tool calls) |
| `src/headless/codex/bridge.py` | Codex `dynamicTools` bridge: session state machine, tool-call parking, replay |
| `src/headless/runner.py` | Shared headless prompt rendering / error classification |
| `src/gateway/thought_signatures.py`, `src/gateway/signature_capture.py` | Google `thought_signature` cache per session |
| `src/gateway/tool_call_repair.py`, `src/gateway/reasoning.py` | Textual tool-call fence repair; `reasoning_effort` floor |
| `src/gateway/gateway_stats.py` | In-memory per-proxy/model counters behind `GET /stats` |
| `src/gateway/gateway_errors.py` | `GatewayRequestError` |
| `src/ops/management.py`, `src/ops/deploy.py` | `./cli deploy\|check\|logs\|stats\|next\|purge`; provisioning and secrets bootstrap |

## Request flow — invariants not to break

Fallback order (port `8790`):

1. `OPENCODE_MODELS`, after blacklist filtering
2. Codex CLI models (headless; auto-discovered from the signed-in host CLI's
   model cache), after blacklist filtering
3. Kilo free models (skip opaque routers `kilo-auto/*`, `openrouter/*` and
   tools-only models), after blacklist filtering
4. Google Gemini native API
5. Freebuff (`:8787`)

- Blacklist (`/config/blacklist.json`, mounted read-only): `models` entries
  are case-insensitive substrings matched against OpenCode, Codex, and Kilo IDs.
- Retryable upstream errors (quota, payment, unavailable model) continue to
  the next candidate/provider. On error the gateway itself rotates: the
  failing candidate is demoted to the back of the queue and the first 2xx
  responder is promoted to front (by identity, not snapshot index).
- `./cli next` (`POST /cooldown`, default scope `model`) durably rotates:
  the successor is promoted to front immediately and the candidate demoted
  by that call is flagged `intentionally_rotated` — skipped until the next
  rotation or another candidate succeeds. The demoted candidate is moved to
  the back of the queue, so repeated `next` calls walk forward instead of
  bouncing back once a request clears the flag: sibling models of the same
  provider first, then the next provider's models. `provider` scope demotes
  the whole family. An earlier rotation is released when `next` rotates
  again, so fallback can still reach it. Skipped candidates stay behind the
  active ones. Transient failure cooldowns do not block `next`: it walks the
  queue order. Repeated `next` walks the list; no successor means no-op.
- `reasoning_effort` is floored at `medium`; higher client values are kept.
- Codex bridge invariants: the Codex thread owns history after seeding, so a
  changed client history prefix resets the thread; parked calls return
  `tool_calls` immediately and are answered by the next request's `tool`
  messages; parallel calls are batched; identical retried POSTs replay the
  stored decision; parked calls expire and idle sessions are reaped; a
  transport crash fails in-flight work and the next request starts a fresh
  thread; unknown server requests get a JSON-RPC error instead of parking.
- Thought signatures flush on new session or mid-session provider fallback,
  with Google's `skip_thought_signature_validator` marker as last resort.
- The resolved provider is observable: `X-Fallback-Provider` header,
  upstream `model` in the response body, `[gateway] served by …` log line,
  and `GET /stats`.

OpenCode backend has two modes: with `OPENCODE_API_KEY` the gateway calls the
inference API directly; without it, it runs the OpenCode CLI headless.

Codex is headless-only and sign-in based: at startup the gateway probes
`codex login status`; when signed in, the visible models from the CLI's model
cache (`$CODEX_HOME/models_cache.json`, default `~/.codex`) join the fallback
chain behind the OpenCode models and are served via `codex exec --json`
(sandbox/approval policy left to the CLI's own config, plus
`--skip-git-repo-check` because the container cwd is not a git repo).
`CODEX_ENABLED=false` opts out. Requests that carry client `tools` instead
go to the Codex app-server bridge: the
gateway spawns `codex app-server --listen stdio://` as a stdio child (one per
gateway, no new port or compose service) and answers its `item/tool/call`
requests with OpenAI `tool_calls`, so the client executes tools locally. Bridge
threads use `sandbox: "read-only"`, `approvalPolicy: "never"`, a non-project
cwd, and the existing `CODEX_HOME`. When client dynamic tools are present,
the bridge adds a developer instruction requiring the model to use only
those dynamic tools for file or shell work; built-in Codex tools run in
the container, so they are never used for client-scoped operations. As an
enforcement backstop, the bridge polices completed turns: if client tools
exist but the model used built-ins or ended in a read-only refusal with no
dynamic call, it starts corrective turns naming the client tools (capped
by `CODEX_BRIDGE_MAX_RETRIES`, default 3) instead of relaying the refusal.
Requests without tools keep the `codex exec` path. In compose, the deploy-managed
`~/.config/model-fallback-gateway/codex-home` is bind-mounted into the
container at `/root/codex-home` (not `/root/.codex`, which holds the CLI
install) with `CODEX_HOME=/root/codex-home`; `./cli deploy` seeds it from
the workstation's sign-in (copy-if-missing). Caveat: embedded auth is a
cloned ChatGPT refresh-token chain — concurrent refresh by workstation and
gateway can invalidate the other; re-login + redeploy re-seeds.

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
./cli check    # compose state/health + gateway reachability
./cli logs     # gateway logs (-f follow, -a all services)
./cli stats    # per-proxy/model usage from GET /stats
./cli purge    # remove stack + install-folder configs (interactive)
```

A pre-commit hook (`.pre-commit-config.yaml`) runs Ruff at commit time and
aborts the commit if anything needs fixing — re-`git add` the formatted
files and commit again. It also runs the full test suite (`pytest`) on
every commit and aborts if any test fails (~30s; requires
`pip install -r requirements-dev.txt`). Install it once per clone with
`pre-commit install`. Run format + lint + tests before finishing any change.

Running bare (`python3 -m src.gateway.serve`) needs the env config and
`/config/blacklist.json`; the container/CLI path is the realistic way to run.

## Config and secrets

- Real secrets live only in `~/.config/model-fallback-gateway/`
  (`gateway.env`, `freebuff.env`, `blacklist.json`). Templates are in
  [`config/`](config/) (`*.env.example`, `blacklist.json.example`,
  `opencode.json.example`, `pi-*.json.example`).
- Never commit or print real API keys, passwords, or cookies.
- Kilo: `KILO_ENABLED`, `KILO_MODELS` (empty/`auto` = catalog discovery),
  `KILO_API_KEY` (optional; raises the anonymous rate limit).
- Codex: `CODEX_ENABLED` (default on; auto-detected when the CLI is signed
  in), `CODEX_COMMAND`, `CODEX_HOME` (default `~/.codex`),
  `CODEX_BRIDGE_MAX_RETRIES` (default `3`, range 0-10; cap on bridge
  corrective retries when the model ignores client tools). Requests that
  carry client `tools` go through the Codex app-server bridge.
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
- Volumes are declared `external: true` on purpose so
  `docker compose down -v` cannot destroy data. Don't remove that.
- The gateway image (`Dockerfile`) copies only `src/`; dev dependencies
  (`requirements-dev.txt`) never enter the image.
- Bind-mount paths (`${HOME}/.config/...`) resolve on the Docker daemon
  host, not necessarily where you run the CLI.

## Development conventions

- No new runtime dependencies. Dev-only tools go in `requirements-dev.txt`
  (pinned), never in the image.
- Ruff config lives in `pyproject.toml` (line length 88, rules
  `E`/`F`/`I`/`ANN`).
  `E501` is deliberately ignored: the formatter wraps code, but long string
  literals (mostly in tests) can't be split safely — don't manually split
  them or re-enable the rule. `ANN401` is ignored because untyped JSON
  payloads legitimately use `Any`.
- Annotate every function in `src/` (parameters and return types) — Ruff's
  `ANN` rules enforce this via `ruff check`/pre-commit, but the formatter
  (`ruff format`) cannot add or infer types. Tests are exempt
  (`tests/**` per-file ignore). Use `from __future__ import annotations`
  where annotations reference types not yet defined or avoid import cycles.
- Format only `src/`, `tests/`, and `cli` — not `freebuff/`, `exerciser.sh`,
  or log files.
- Small single-purpose modules; private helpers prefixed `_`. Pass explicit
  values production callers actually supply (an `environ` mapping, a config
  path, provider dicts) rather than reading globals/env deep in logic.
- Keep functions short — aim for no more than ~40 lines of code. Extract a
  helper for each distinct step, and a shared utility when logic repeats,
  instead of letting a function grow or copy-pasting blocks. When touching
  a longer function, split it rather than adding to it.
- Don't add test-only hooks, flags, or branches to production code to make
  testing easier. Keep production code clean and patch/mock from the tests
  instead (`unittest.mock.patch` on module attributes, `SimpleNamespace`
  fakes — see `tests/`).
- Tests mirror modules: `tests/test_<module>.py` (unittest style, helpers in
  `tests/gateway_support.py`). Add or update tests with any behavior change.
- Update `README.md` when endpoints, env vars, fallback order, or CLI
  commands change; keep this file accurate when architecture changes.

## Repo hygiene

- Leave untracked local artifacts alone (`exerciser.sh`, `exerciser.log`,
  `gateway-logs-on-failure-*.log`).
- `.gitignore` already covers `*.env` (except `*.env.example`), `*.db`, and
  `__pycache__/` — don't add real config files to the repo to work around it.
