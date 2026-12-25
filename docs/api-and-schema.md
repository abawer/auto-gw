# API endpoints and database schema — design

Status: **implemented**. Endpoints live in `src/gateway/gateway_handler.py` and
`src/gateway/forwarding.py`; database logic in `src/gateway/state_store.py`.

## API endpoints

### Standard OpenAI/Anthropic surfaces

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/v1/models` | Returns `{"object":"list","data":[{"id":"auto",...}]}` |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat (forwarded to provider) |
| `POST` | `/v1/messages` | Anthropic Messages (translated to chat payload) |
| `POST` | `/v1/messages/count_tokens` | Anthropic token counting (forwarded) |

### Gateway management

| Method | Path | Description | Response |
|--------|------|-------------|----------|
| `GET` | `/healthz` | Health check | `200 ok` |
| `GET` | `/stats` | Usage stats and queue | JSON snapshot |
| `GET` | `/candidate` | Current front provider/model | `{"name","provider","model"}` or `404` |
| `POST` | `/cooldown` | Rotate away from current candidate (path name kept for compatibility; no failure cooldown) | JSON with `cooled_down`/`next` |
| `POST` | `/internal/bridge/call` | MCP tool bridge (loopback only) | JSON with `tool_calls`/`error` |

#### `/stats` response

`proxies` is a flat list of full model entries (each carrying `provider` and
the blended `score`) sorted by `score` descending; `providers` groups the same
entries per provider, and each provider's `models` list is score-sorted too.
The current (front) model's `name` is wrapped in asterisks (for example
`"name": "**Solar-Pro-4**"`) in both the flat list and the grouped view.
`./cli stats` prints that wrapped `name` as the MODEL column value.
The example shows one model; a real snapshot includes every discovered model.

```json
{
  "started_at": "2026-12-25T08:06:39Z",
  "last_used_at": null,
  "totals": {"total": 0, "succeeded": 0, "failed": 0, "rotated": 0},
  "proxies": [
    {
      "key": "ea9222762cf849a394b966afb91fd6dc",
      "name": "Solar-Pro-4",
      "label": "freebuff-solar-pro-4",
      "model": "Solar-Pro-4",
      "active": true,
      "position": 26,
      "intentionally_rotated": false,
      "available": true,
      "last_used_at": null,
      "last_success_at": null,
      "last_failure_at": null,
      "requests": {"total": 0, "succeeded": 0, "failed": 0},
      "rotated": 0,
      "latency_ema_ms": null,
      "latency_samples": 0,
      "capability_score": 74.0,
      "score": 81.8,
      "provider": "freebuff"
    }
  ],
  "providers": [
    {
      "key": "freebuff",
      "active": true,
      "intentionally_rotated": false,
      "last_discovery_at": "2026-12-25T10:19:13Z",
      "last_discovery_error": null,
      "requests": {"total": 0, "succeeded": 0, "failed": 0, "rotated": 0},
      "models": [
        {
          "key": "ea9222762cf849a394b966afb91fd6dc",
          "name": "Solar-Pro-4",
          "label": "freebuff-solar-pro-4",
          "model": "Solar-Pro-4",
          "active": true,
          "position": 26,
          "intentionally_rotated": false,
          "available": true,
          "last_used_at": null,
          "last_success_at": null,
          "last_failure_at": null,
          "requests": {"total": 0, "succeeded": 0, "failed": 0},
          "rotated": 0,
          "latency_ema_ms": null,
          "latency_samples": 0,
          "capability_score": 74.0,
          "score": 81.8
        }
      ]
    }
  ]
}
```

`./cli stats` renders the same flat `proxies` list as a table (model, provider,
score, request counters, rotation count, last used).

#### `/cooldown` request/response

This endpoint only performs intentional rotation. Failures never set a
cooldown; they lower the model's `score` via `record_outcome`.

```json
// Request
{"scope": "model"} // or "provider"

// Response (200)
{
  "cooled_down": {"name": "kilo-stealth", "model": "tinsel-alpha", "scope": "model"},
  "next": {"name": "codex", "model": "codex-code"}
}
```

## Database schema

State lives in SQLite at `/data/gateway-state.db` inside the gateway container
(the `gateway-db` volume, see [`deployment-layout.md`](deployment-layout.md)),
with the `schema_version` column stamped to `SCHEMA_VERSION` (`2`). If the
database exists but has a missing/mismatched version or lacks the expected
`models`/`providers` columns, it is wiped automatically (dropped and rebuilt)
and a warning is logged — no migrations. Set `GATEWAY_STATE_DB=:memory:` to
opt out of persistence (state resets on restart); `./cli purge` removes the
`gateway-db` volume along with the services and install configs.

### providers table

```sql
CREATE TABLE providers (
  key TEXT PRIMARY KEY,                    -- "kilo", "codex", etc.
  active INTEGER NOT NULL DEFAULT 1,       -- 1=active, 0=failed/notProbed
  position INTEGER NOT NULL DEFAULT 0,     -- queue order (score tiebreaker)
  intentionally_rotated INTEGER NOT NULL DEFAULT 0, -- flagged by POST /cooldown
  last_discovery_at TEXT,                 -- ISO timestamp of last successful catalog fetch
  last_discovery_error TEXT                -- error message if last discovery failed
);
```

### models table

```sql
CREATE TABLE models (
  key TEXT PRIMARY KEY,                    -- "kilo-stealth-tinsel-alpha"
  provider_key TEXT REFERENCES providers(key) ON DELETE SET NULL,
  name TEXT NOT NULL,                     -- human-readable name
  position INTEGER NOT NULL DEFAULT 0,     -- queue order (score tiebreaker)
  intentionally_rotated INTEGER NOT NULL DEFAULT 0, -- flagged by POST /cooldown
  rotation_head INTEGER NOT NULL DEFAULT 0, -- successor served first after /cooldown
  attempts INTEGER NOT NULL DEFAULT 0,     -- total requests to this model
  successes INTEGER NOT NULL DEFAULT 0,   -- successful requests
  failures INTEGER NOT NULL DEFAULT 0,    -- failed requests
  rotated INTEGER NOT NULL DEFAULT 0,     -- times rotated away by /cooldown
  latency_ema_ms REAL,                    -- exponential moving average latency
  latency_samples INTEGER NOT NULL DEFAULT 0, -- count for EMA
  last_used_at TEXT,                      -- ISO timestamp of last request
  last_success_at TEXT,                   -- ISO timestamp of last success
  last_failure_at TEXT,                   -- ISO timestamp of last failure
  label TEXT,                             -- optional display label
  config TEXT,                            -- JSON for provider-specific config
  capability_score REAL,                  -- benchmark/spec capability (0..100)
  score REAL                              -- blended ranking score (see below)
);

CREATE INDEX idx_models_provider ON models(provider_key);
CREATE INDEX idx_models_position ON models(position);
```

## Model scoring and ranking

Discovery assigns each model a capability score from keyless benchmark feeds
(`models.dev`, OpenRouter, LiveCodeBench, ALL-Bench, EvalPlus); the ranker
keeps its per-model scores in memory and reuses them when a feed is unavailable
(no disk cache), applying a spec-based prior when no benchmark matches. The
gateway blends that with observed reliability and stores the result in
`models.score`:

```
score = round(0.70 * capability_score + 0.30 * rel * 100 - 0.10 * latency_ema_ms, 2)
rel   = (successes + 0.5 * 5) / (attempts + 5)
```

`score` is never null (unscored rows use a neutral capability of 50). A model
with a known capability and no recorded attempts is scored optimistically
(reliability 1.0), so the best untested model is tried before a
lower-capability proven one; its first outcome moves it to the normal smoothed
estimate. It is recomputed on reconciliation and after every recorded outcome
(success *and* failure), so a failing untested model cannot keep its optimistic
score.

The score is also the serving order (`StateStore.queue_rows`, used by
`provider_snapshot()`): `rotation_head` first, then `intentionally_rotated`,
`score` descending, smoothed success ratio, latency, and `position`. A request
tries the top-ranked available model, except that `/cooldown` marks its
successor as `rotation_head` so that successor is next even if an older
higher-scoring model exists. `position` only breaks score ties; flagged
candidates are walked last. Failures need no cooldown because they already
sink `score`.
`/stats` sorts both `proxies` and each provider's `models` by `score` descending.

Exemplar — a proven lower-capability model and an untested higher-capability
model:

| model | capability | attempts | successes | score | available |
|-------|-----------|----------|-----------|-------|-----------|
| Solar-Pro-4 | 74 | 0 | 0 | 81.8 | true |
| upstage/solar-mini-4-5-free | 66 | 5 | 5 | 68.7 | true |

The untested model is tried first: with no recorded attempts it is scored
optimistically (reliability 1.0), so 0.7*74 + 30 = 81.8 beats the proven
5/5 model's 0.7*66 + 0.3*0.75*100 = 68.7. Its first outcome moves it to the
smoothed estimate (1/1 -> 69.3), and further successes raise it again.

### Discovery and state rebuild

- At startup and every `DISCOVERY_INTERVAL_MINUTES` (default 30):
  - Fresh provider/model list from catalogs
  - New providers/models added with `active=1`
  - Missing models set `active=0` (stay in DB for stats)
  - Providers with no models become `active=0`
  - `last_discovery_at`/`last_discovery_error` updated

### Failure handling

No failure cooldown exists. Every success and failure calls `record_outcome`,
which updates counters and recomputes `score`; the next request simply picks
the new highest-ranked candidate.

```text
Before: m1 capability 70, 0 attempts, score 79.0  <- tried first
        m2 capability 66, 0 attempts, score 76.2
After m1 fails: m1 0/1, score 61.5
                m2 capability 66, 0 attempts, score 76.2  <- tried next
```

### Rotation

- `POST /cooldown` with scope `model` or `provider`:
  - Rotates away from the rotation head, or the highest-scoring eligible model
  - Walks the score-ordered list and wraps around at the end
  - Sets `rotation_head=1` on the successor, so it is served on the next request
  - Flags the demoted candidate `intentionally_rotated=1`, served last
  - Clears flags and the head when another candidate succeeds (or the head fails)
  - Returns `cooled_down` (what was rotated) and `next` (what's now front)

```sh
./cli next   # cooled_down Solar-Pro-4 (81.8), next DeepSeek-V4.1-Flash (78.2)
./cli next   # cooled_down DeepSeek-V4.1-Flash, next glm-4.7-flash (76.9)
./cli next   # cooled_down glm-4.7-flash, next Solar-Pro-4  # wrapped
```

### Stats

- `score`: blended ranking score (see [Model scoring and ranking](#model-scoring-and-ranking));
  `capability_score` is the benchmark/spec component only
- `attempts`/`successes`/`failures` (exposed as `requests.total`/`succeeded`/`failed`): incremented on every request
- `latency_ema_ms`: exponential moving average of successful response times
- `last_used_at`/`last_success_at`/`last_failure_at`: ISO timestamps
- `rotated`: count of times this model was rotated away by `/cooldown`
- Unassigned models (lost provider mapping) appear as a `providers` entry with key `unassigned` and `active: false`
- Blacklisted models are deleted from the database on discovery, so they do not appear at all (not even under `unassigned`)

### Internal routes

- `/internal/bridge/call`: Loopback-only for MCP tool bridge; token-guarded
- Never expose internal routes through reverse proxy