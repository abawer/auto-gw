# Request flow and routing — design

Status: **implemented**. Routing lives in `src/gateway/forwarding.py` (fallback
chain, streamed relay), `src/providers/adapter.py` (upstream calls and retry
policy), `src/ops/config.py` (env validation, provider selection),
`src/gateway/state_store.py` (counters, scoring, rotation),
`src/gateway/discovery.py` (startup + interval discovery), and
`src/gateway/reasoning.py` / `src/gateway/thought_signatures.py` for the two
request-shaping rules below.

## Endpoints

The gateway exposes `GET /v1/models`, `POST /v1/chat/completions`, and an
Anthropic-compatible `POST /v1/messages` (plus `/v1/messages/count_tokens`) on
`<server-host>:8790`. It advertises only `auto`, then tries providers in order:

## Provider chain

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

## Client tools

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
loopback-only and token-guarded; never expose it through a reverse proxy. See
[`mcp-tool-bridge.md`](mcp-tool-bridge.md).

## Blacklist, retries and rotation

The server blacklist excludes model IDs containing `nemotron`; entries are
case-insensitive substrings applied to every discovered provider's model ID
(OpenCode, Codex, free-pi, Kilo, Z.AI, Freebuff, and Gemini), so entries like
`nvidia/nemotron` or `lfm-3-1.7b` also work. OpenCode quota,
unavailable-model, payment, and unprocessable-entity (422) errors are
retryable, so the gateway continues to the next candidate/provider. On a
retryable error the gateway itself rotates: the failing candidate is demoted to
the back of the queue and the request walks on to the next candidate, whose
success promotes it there; the next request is ordered by the score
(see [Model scoring and selection](#model-scoring-and-selection)).

When every candidate fails with a rotation-causing error (401/402/403/408/425/429/502/503/504/507), the gateway suppresses the upstream body and returns its own message with the same status (`All providers are temporarily unavailable`, or `Provider request rejected`), so clients never see provider internals the gateway already rotated past. Non-rotation errors (for example a 400 about the request itself) are relayed verbatim, since the gateway cannot fix those.

The gateway sets `reasoning_effort` to at least `medium` on forwarded requests
(preserving higher client values such as `high`).

For Google-native requests, the gateway caches returned tool-call
`thought_signature` values per session (flushing on new sessions or mid-session
provider fallbacks) and restores them when Pi/OpenCode omit signatures on
follow-up turns, falling back to Google's documented
`skip_thought_signature_validator` marker when no cached signature exists.
Existing signatures are preserved.

## Kilo access

Kilo access is keyless by default and is shared by all clients behind the
gateway. Set `KILO_API_KEY` to a free Kilo account key to raise anonymous rate
limits; free models stay free. The catalog is fetched once at startup, so restart or redeploy to pick up
model changes. Use `KILO_ENABLED=false` to disable Kilo entirely. Free models
may log prompts; do not send confidential data.

## Gateway state and discovery

Provider/model identity, counters, response times, scores, and rotation
flags live in SQLite (`src/gateway/state_store.py`, stdlib only) in a file
mounted on its own Docker volume:

```text
compose.yaml
  gateway-db:/data              (named volume, container path /data)
  GATEWAY_STATE_DB=/data/gateway-state.db
  gateway-db (external volume, fixed name)
```

State survives restarts, redeploys, and image upgrades; `./cli purge` removes
the volume (`docker volume rm gateway-db`) so a purge starts clean. The schema
carries a `schema_version` marker (`SCHEMA_VERSION` in
`src/gateway/state_store.py`); a file whose version or columns this build does
not understand is wiped automatically and logged with a warning instead of
failing to start (there are no migrations). `:memory:` is the explicit
opt-out for ephemeral deployments (and all tests) — set `GATEWAY_STATE_DB=:memory:`.
If the gateway ever starts without the volume mounted (e.g. a bare
`docker run`), it falls back to a temporary file and logs a warning.

Discovery is discovery-only (no `*_MODELS` env vars; `blacklist.json` is the
only model filter) and runs:

- once at startup (also after `./cli deploy`),
- then every `DISCOVERY_INTERVAL_MINUTES` (default 30 minutes).

A failed/notProbed family keeps its last-known-good models; unknown models are
deactivated, and model rows that lose their provider mapping stay in the
database (shown under the `unassigned` group in `/stats`). Blacklisted models
are the exception: they are deleted from the database on the discovery pass
(e.g. adding `flint` to `blacklist.json` removes `flint-v1.1-free` entirely),
so they show up neither as a candidate nor under `unassigned` in `/stats`.

## Model scoring and selection

Discovery scores each model's capability from keyless benchmark feeds and stores
that capability score directly in `models.score`. Selection and `/stats`
ordering both use that score.

```text
discovery (catalog)                request path
-----------------                  -----------
models.dev/OpenRouter/             client -> /v1/chat/completions
LCB/ALL-Bench/EvalPlus                     |
       |                                  v
   capability_score           forwarding: walk candidates by queue_rows()
       |                      (rotation_head first, then flagged last,
       v                       score desc, non-transient error tiebreaker,
score = capability_score                position)
       |                                  |
       +--------> models.score <----------+
                       |            outcome recorded (success or failure)
                       v                    updates counters, records errors
              /stats sorted by score  -> next request re-ranks
```

The score *is* the trial heuristic: it is the capability score from benchmark
feeds (higher capability = higher priority). A model that keeps failing is not
demoted by score changes; instead, non-transient errors are recorded and used
as a tiebreaker (prefer no error, then earliest error). Stored `position` only
breaks score ties. `/cooldown` flags the demoted candidate (served last) and
marks its successor as `rotation_head`, so the successor is served next even
when an older higher-scoring candidate outranks it.

A model with a known capability and no recorded attempts keeps its full
capability score; outcomes do not change the score (score is rank-based).

Exemplar — `/candidate` and the top of `/stats` after a mix of outcomes:

```json
// GET /candidate
{"name": "freebuff-Solar-Pro-4", "provider": "freebuff", "model": "Solar-Pro-4"}

// GET /stats -> proxies[0..2] (flat, sorted by score desc)
{"model": "Solar-Pro-4", "provider": "freebuff", "score": 74.0, "available": true, "requests": {"total": 0, "succeeded": 0, "failed": 0}}
{"model": "flint-v1.1-free", "provider": "opencode", "score": 73.0, "available": false, "requests": {"total": 0, "succeeded": 0, "failed": 0}}
{"model": "upstage/solar-mini-4-5-free", "provider": "kilo", "score": 66.0, "available": true, "requests": {"total": 5, "succeeded": 5, "failed": 0}}
```

The top entry is the highest score among available models; intentional
rotation excludes a model from the front even if its raw score is high.
Failures do not lower `score` (score is rank-based), but non-transient errors
are recorded and used as a tiebreaker. A model with a known capability and no
recorded attempts keeps its full capability score, so the highest-capability
untested model outranks a lower-capability proven one.

Edge — repeated `./cli next` walks score order and wraps. Each rotation marks
the successor as the rotation head, so `/candidate` returns it regardless of
the older candidates' scores:

```sh
./cli next   # cooled_down Solar-Pro-4, next DeepSeek-V4.1-Flash
./cli next   # cooled_down DeepSeek-V4.1-Flash, next glm-4.7-flash
./cli next   # cooled_down glm-4.7-flash, next Solar-Pro-4  # wrapped
```

```json
// GET /candidate after the first rotation
{"name": "freebuff-deepseek-v4-1-flash", "provider": "freebuff", "model": "DeepSeek-V4.1-Flash"}
```

## Which model served a request?

OpenAI-compatible clients show the requested `fallback/auto` (or `auto`). The
gateway reports the resolved provider and upstream model in a few places:

- The response headers `X-Fallback-Provider` (for example
  `kilo-stealth-tinsel-alpha`) and `X-Fallback-Model` (for example
  `stealth/tinsel-alpha`), plus the upstream `model` field in the response
  body.
- One log line per served request:

```sh
./cli logs -f | grep 'served by'
# [gateway] served by kilo-stealth-tinsel-alpha (stealth/tinsel-alpha) status=200 mode=stream
```

`mode=stream` marks streamed responses; `mode=buffered` marks buffered ones.

- `GET /stats` (and `./cli stats`) returns counters (`total`, `succeeded`,
  `failed`) plus `last_used_at` / `last_success_at` / `last_failure_at` /
  `last_non_transient_error_at`, `last_error` (truncated detail from the last
  failure), `rotated` counters, the rank-based `score` with its
  `score_source` (`exact_bench`, `fuzzy:<model>`, or `spec_prior`; the CLI
  prefixes estimated scores with `~`; see
  [Model scoring and selection](#model-scoring-and-selection)), and the
  queue ordering. `proxies` is a flat list with a `provider` field; `providers`
  groups the same models per provider. The current (front) model's `name` is
  wrapped in asterisks (for example `"name": "**Solar-Pro-4**"`) in both
  views. The `current` field summarises the same front candidate unwrapped
  (`{"provider", "model", "key"}`, `null` when nothing is selectable), and
  `./cli stats` prints it as a `current: <provider>/<model>` line above the
  table.
  Stats are backed by the SQLite file on
  the `gateway-db` volume (see [Gateway state and discovery](#gateway-state-and-discovery))
  and survive restarts/redeploys.
- `GET /candidate` returns the model a request would try now — the
  highest-ranked eligible model — as `{"name", "provider", "model"}` without
  rotating anything; `404` when no providers are configured.
