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
| `POST` | `/cooldown` | Rotate away from current candidate | JSON with `cooled_down`/`successor` |
| `POST` | `/internal/bridge/call` | MCP tool bridge (loopback only) | JSON with `tool_calls`/`error` |

#### `/stats` response

```json
{
  "total": 123,
  "succeeded": 100,
  "failed": 23,
  "providers": {
    "kilo": {
      "total": 50,
      "succeeded": 40,
      "failed": 10,
      "models": {
        "kilo-stealth-tinsel-alpha": {
          "total": 30,
          "succeeded": 25,
          "failed": 5,
          "latency_ema_ms": 850.5,
          "latency_samples": 10,
          "last_used_at": "2024-06-01T12:00:00Z",
          "last_success_at": "2024-06-01T12:00:00Z",
          "last_failure_at": "2024-06-01T11:30:00Z",
          "rotated": 2
        }
      },
      "cooldown_until": 0,
      "intentionally_rotated": false
    }
  },
  "unassigned": []
}
```

#### `/cooldown` request/response

```json
// Request
{"scope": "model"} // or "provider"

// Response (200)
{
  "cooled_down": {"name": "kilo-stealth", "model": "tinsel-alpha", "scope": "model"},
  "successor": {"name": "codex", "model": "codex-code"}
}
```

## Database schema

SQLite in-memory by default (`GATEWAY_STATE_DB=:memory:`), or file for persistence.

### providers table

```sql
CREATE TABLE providers (
  key TEXT PRIMARY KEY,                    -- "kilo", "codex", etc.
  active INTEGER NOT NULL DEFAULT 1,       -- 1=active, 0=failed/notProbed
  position INTEGER NOT NULL DEFAULT 0,     -- fallback order
  cooldown_until REAL NOT NULL DEFAULT 0, -- Unix timestamp for family cooldown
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
  position INTEGER NOT NULL DEFAULT 0,     -- fallback order within provider
  cooldown_until REAL NOT NULL DEFAULT 0, -- Unix timestamp for model cooldown
  intentionally_rotated INTEGER NOT NULL DEFAULT 0, -- flagged by POST /cooldown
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
  config TEXT                             -- JSON for provider-specific config
);

CREATE INDEX idx_models_provider ON models(provider_key);
CREATE INDEX idx_models_position ON models(position);
```

## Key behaviors

### Discovery and state rebuild

- At startup and every `DISCOVERY_INTERVAL_MINUTES` (default 30):
  - Fresh provider/model list from catalogs
  - New providers/models added with `active=1`
  - Missing models set `active=0` (stay in DB for stats)
  - Providers with no models become `active=0`
  - `last_discovery_at`/`last_discovery_error` updated

### Cooldowns

- **Family cooldown** (quota/rate-limit/auth): sets `providers.cooldown_until`
- **Model cooldown** (400/404/409/422/503): sets `models.cooldown_until`
- `cooldown_until` is Unix timestamp; 0 means not cooling

### Rotation

- `POST /cooldown` with scope `model` or `provider`:
  - Demotes current candidate to back of queue, sets `intentionally_rotated=1`
  - Promotes next candidate to front
  - Clears `intentionally_rotated` when another candidate succeeds
  - Returns `cooled_down` (what was rotated) and `successor` (what's now front)

### Stats

- `attempts`, `successes`, `failures`: incremented on every request
- `latency_ema_ms`: exponential moving average of successful response times
- `last_used_at`/`last_success_at`/`last_failure_at`: ISO timestamps
- `rotated`: count of times this model was rotated away by `/cooldown`
- Unassigned models (lost provider mapping) appear under `"unassigned": []` in `/stats`

### Internal routes

- `/internal/bridge/call`: Loopback-only for MCP tool bridge; token-guarded
- Never expose internal routes through reverse proxy