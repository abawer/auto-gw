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
| `POST` | `/v1/messages/count_tokens` | Rough input-token estimate (local, no provider call) |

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
the rank-based `score`) sorted by `score` descending; `providers` groups the same
entries per provider, and each provider's `models` list is score-sorted too.
The current (front) model's `name` is wrapped in asterisks (for example
`"name": "**Solar-Pro-4**"`) in both the flat list and the grouped view.
`current` summarises the front candidate unwrapped
(`{"provider", "model", "key"}`), or `null` when no candidate is selectable.
The example shows one model; a real snapshot includes every discovered model.

```json
{
  "started_at": "2026-12-25T08:06:39Z",
  "last_used_at": null,
  "totals": {"total": 0, "succeeded": 0, "failed": 0, "rotated": 0},
  "current": {
    "provider": "freebuff",
    "model": "Solar-Pro-4",
    "key": "ea9222762cf849a394b966afb91fd6dc"
  },
  "proxies": [
    {
      "key": "ea9222762cf849a394b966afb91fd6dc",
      "name": "Solar-Pro-4",
      "label": "freebuff-solar-pro-4",
      "model": "Solar-Pro-4",
      "active": true,
      "position": 26,
      "intentionally_rotated": false,
      "rotation_head": false,
      "available": true,
      "last_used_at": null,
      "last_success_at": null,
      "last_failure_at": null,
      "last_non_transient_error_at": null,
      "last_error_at": null,
      "last_error": null,
      "requests": {"total": 0, "succeeded": 0, "failed": 0},
      "rotated": 0,
      "score": 74.0,
      "score_source": "spec_prior",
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
          "rotation_head": false,
          "available": true,
          "last_used_at": null,
          "last_success_at": null,
          "last_failure_at": null,
          "last_non_transient_error_at": null,
          "last_error": null,
          "requests": {"total": 0, "succeeded": 0, "failed": 0},
          "rotated": 0,
          "score": 74.0,
          "score_source": "spec_prior"
        }
      ]
    }
  ]
}
```

`./cli stats` prints `current` as a `current: <provider>/<model>` line, then
renders the flat `proxies` list as a table (model, provider, score, requests,
rotated count, last used, last error time, last error reason — `-`
when none). Scores whose `score_source` is an estimated `spec_prior` or
`fuzzy:*` value are prefixed with `~`. The `position` column is internal row
order for ties, so it is not shown; serving order is by `score`.

```
current: freebuff/Solar-Pro-4
totals: requests=70 rotated=0

MODEL              PROVIDER  SCORE  REQUESTS  ROTATED  LAST USED             LAST ERROR AT           ERROR REASON
-----------------  --------  -----  --------  -------  --------------------  ----------------------  ------------
**Solar-Pro-4**    freebuff ~74.00        70        0  2026-12-26T13:43:14Z  2026-12-26T13:41:02Z    No Freebuff account can afford model Solar Pro 4 (session units exhausted). 1 account(s) tried...
gpt-oss-20b        freepi     73.00         3        0  2026-12-26T13:44:17Z  2026-12-26T13:44:01Z    HTTP 429
```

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
with the `schema_version` column stamped to `SCHEMA_VERSION` (`3`). If the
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
  attempts INTEGER NOT NULL DEFAULT 0,     -- requests to this model
  successes INTEGER NOT NULL DEFAULT 0,   -- successful requests
  failures INTEGER NOT NULL DEFAULT 0,    -- failed requests
  rotated INTEGER NOT NULL DEFAULT 0,     -- times rotated away by /cooldown
  last_used_at TEXT,                      -- ISO timestamp of last request
  last_success_at TEXT,                   -- ISO timestamp of last success
  last_failure_at TEXT,                   -- ISO timestamp of last failure
  last_non_transient_error_at TEXT,       -- ISO timestamp of last non-transient error
  last_error_at TEXT,                     -- ISO timestamp of the last recorded failure (alias of last_failure_at)
  last_error TEXT,                        -- truncated detail of the last recorded failure
  label TEXT,                             -- optional display label
  config TEXT,                            -- JSON for provider-specific config
  score REAL,                             -- rank-based score (see below)
  score_source TEXT                       -- exact_bench, fuzzy:<model>, or spec_prior
);

CREATE INDEX idx_models_provider ON models(provider_key);
CREATE INDEX idx_models_position ON models(position);
```

## Model scoring and ranking

Discovery assigns each model a capability score from keyless benchmark feeds
(`models.dev`, OpenRouter, LiveCodeBench, ALL-Bench, EvalPlus); the ranker
keeps its per-model scores in memory and reuses them when a feed is unavailable
(no disk cache), applying a spec-based prior when no benchmark matches. The
score stored in `models.score` is the capability score directly (rank-based):
higher capability = higher score = higher priority.

```
score = capability_score
```

The score is also the serving order (`StateStore.queue_rows`, used by
`provider_snapshot()`): `rotation_head` first, then `intentionally_rotated`,
`score` descending, non-transient error status (prefer no error, then earliest
error), and `position`. A request tries the top-ranked available model, except
that `/cooldown` marks its successor as `rotation_head` so that successor is
next even if an older higher-scoring model exists. `position` only breaks score
ties; flagged candidates are walked last. Failures need no cooldown because
they are reflected in the non-transient error tiebreaker.
`/stats` sorts both `proxies` and each provider's `models` by `score` descending.

Exemplar — a proven high-usage model and an untested higher-capability model:

| model | capability | attempts | successes | score | available |
|-------|-----------|----------|-----------|-------|-----------|
| Solar-Pro-4 | 74 | 70 | 70 | 74.0 | true |
| Muse-Spark-1.3 | 73 | 0 | 0 | 73.0 | true |

The untested model is tried first: with no recorded attempts it keeps its full
capability score (74.0), which beats the proven 5/5 model's 66.0. Its first
outcome does not change the score (score is rank-based).

### Discovery and state rebuild

- At startup and every `DISCOVERY_INTERVAL_MINUTES` (default 30):
  - Fresh provider/model list from catalogs
  - New providers/models added with `active=1`
  - Missing models set `active=0` (stay in DB for stats)
  - Providers with no models become `active=0`
  - `last_discovery_at`/`last_discovery_error` updated

### Failure handling

No failure cooldown exists. Every success and failure calls `record_outcome`,
which updates counters and records non-transient errors; the next request
picks the highest-ranked candidate, with non-transient error status as a
tiebreaker (prefer no error, then earliest error).

```text
Before: m1 capability 70, 0 attempts, score 70.0  <- tried first
        m2 capability 66, 0 attempts, score 66.0
After m1 fails (non-transient): m1 0/1, score 70.0, last_non_transient_error_at set
                m2 capability 66, 0 attempts, score 66.0  <- tried next
                (m1 still has higher score, but m2 is preferred due to no error)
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
./cli next   # cooled_down Solar-Pro-4 (74.00), next DeepSeek-V4.1-Flash (66.00)
./cli next   # cooled_down DeepSeek-V4.1-Flash, next Solar-Mini-4.5 (66.00)
./cli next   # cooled_down Solar-Mini-4.5, next Solar-Pro-4  # wrapped
```

### Stats

- `score`: rank-based score (capability score from benchmark feeds); higher = higher priority
- `attempts`/`successes`/`failures` (exposed as `requests.total`/`succeeded`/`failed`): incremented on every request
- `rotation_head`: whether this model is marked as the next to serve after a `/cooldown` rotation
- `last_non_transient_error_at`: ISO timestamp of the last non-transient error (tiebreaker for candidate selection)
- `last_used_at`/`last_success_at`/`last_failure_at`: ISO timestamps
- `rotated`: count of times this model was rotated away by `/cooldown`
- Unassigned models (lost provider mapping) appear as a `providers` entry with key `unassigned` and `active: false`
- Blacklisted models are deleted from the database on discovery, so they do not appear at all (not even under `unassigned`)

### Internal routes

- `/internal/bridge/call`: Loopback-only for MCP tool bridge; token-guarded
- Never expose internal routes through reverse proxy