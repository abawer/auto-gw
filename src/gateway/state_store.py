# State is persisted per model; a schema mismatch is wiped with a warning.
# ruff: noqa: T201
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from src.gateway.provider_names import provider_family, utc_now_iso

SUCCESS_PRIOR = 0.5
SUCCESS_PRIOR_WEIGHT = 5.0
LATENCY_MIN_SAMPLES = 3
LATENCY_EMA_ALPHA = 0.3

# The gateway's default state DB is a file on the gateway's persistent volume
# (``gateway-db:/data``), so scores, counters, cooldowns and rotations survive
# restarts/redeploys. ``:memory:`` is the explicit opt-out for ephemeral
# deployments (and all tests).
DEFAULT_STATE_DB_PATH = "/data/gateway-state.db"
# Bumped whenever the on-disk schema changes in a way old builds cannot
# read. A file-backed DB whose schema version does not match is wiped
# automatically (with a warning) instead of refusing to start or running
# migrations.
SCHEMA_VERSION = 1


_SCHEMA = """
CREATE TABLE IF NOT EXISTS providers (
  key TEXT PRIMARY KEY,
  active INTEGER NOT NULL DEFAULT 1,
  position INTEGER NOT NULL DEFAULT 0,
  cooldown_until REAL NOT NULL DEFAULT 0,
  intentionally_rotated INTEGER NOT NULL DEFAULT 0,
  last_discovery_at TEXT,
  last_discovery_error TEXT
);
CREATE TABLE IF NOT EXISTS models (
  key TEXT PRIMARY KEY,
  provider_key TEXT REFERENCES providers(key) ON DELETE SET NULL,
  name TEXT NOT NULL,
  position INTEGER NOT NULL DEFAULT 0,
  cooldown_until REAL NOT NULL DEFAULT 0,
  intentionally_rotated INTEGER NOT NULL DEFAULT 0,
  attempts INTEGER NOT NULL DEFAULT 0,
  successes INTEGER NOT NULL DEFAULT 0,
  failures INTEGER NOT NULL DEFAULT 0,
  rotated INTEGER NOT NULL DEFAULT 0,
  latency_ema_ms REAL,
  latency_samples INTEGER NOT NULL DEFAULT 0,
  last_used_at TEXT,
  last_success_at TEXT,
  last_failure_at TEXT,
  label TEXT,
  config TEXT,
  capability_score REAL,
  score REAL
);
CREATE INDEX IF NOT EXISTS idx_models_provider ON models(provider_key);
CREATE INDEX IF NOT EXISTS idx_models_position ON models(position);
CREATE INDEX IF NOT EXISTS idx_models_name ON models(name);
CREATE INDEX IF NOT EXISTS idx_providers_filter
  ON providers(active, cooldown_until, intentionally_rotated);
"""

# Membership lives on models.provider_key (NULL means unassigned). The
# indexed FK is the single join key for selection and stats.
_MODEL_SELECT = """
SELECT m.key, m.name, m.label, m.position, m.cooldown_until, m.intentionally_rotated,
       m.attempts, m.successes, m.failures, m.rotated,
       m.latency_ema_ms, m.latency_samples,
       m.last_used_at, m.last_success_at, m.last_failure_at,
       m.capability_score, m.score,
       p.key AS provider_key, p.position AS provider_position,
       p.active AS provider_active, p.cooldown_until AS provider_cooldown_until,
       p.intentionally_rotated AS provider_intentionally_rotated,
       p.last_discovery_at, p.last_discovery_error
FROM models AS m
JOIN providers AS p ON p.key = m.provider_key
"""

# Blended score (capability 70% + smoothed reliability 30%) -> queue position.
# Indexed filters run first; the small candidate set is sorted in memory by
# these mutable stats columns.
_SELECTION_ORDER = """
ORDER BY
  COALESCE(m.score, -1.0) DESC,
  (m.successes + ? * ?) / (m.attempts + ?) DESC,
  CASE WHEN m.latency_samples >= ? AND m.latency_ema_ms IS NOT NULL THEN 0 ELSE 1 END,
  COALESCE(m.latency_ema_ms, 1.0e12) ASC,
  p.position ASC, m.position ASC
"""

# Serving order. Same blended score and smoothed ratio as ``_SELECTION_ORDER``
# (named parameters so the queue filter and the ranking stay one query), but
# the fallback queue position is only a tiebreaker: score decides what is
# tried. A candidate demoted by ``POST /cooldown`` is flagged and stays behind
# the un-flagged ones until a success clears the flags, so manual rotation
# still steers the next request.
_QUEUE_ORDER = """
ORDER BY
  m.intentionally_rotated ASC,
  COALESCE(m.score, -1.0) DESC,
  (m.successes + :prior * :prior_weight) / (m.attempts + :prior_weight) DESC,
  CASE
    WHEN m.latency_samples >= :latency_samples AND m.latency_ema_ms IS NOT NULL
    THEN 0 ELSE 1
  END,
  COALESCE(m.latency_ema_ms, 1.0e12) ASC,
  m.position ASC
"""


def _empty_counter() -> dict[str, int]:
    return {"total": 0, "succeeded": 0, "failed": 0}


def _counter(row: Mapping[str, object]) -> dict[str, int]:
    return {
        "total": int(row["attempts"]),
        "succeeded": int(row["successes"]),
        "failed": int(row["failures"]),
    }


def _remaining_ms(until: float, now: float) -> float | None:
    remaining = (until - now) * 1000
    return round(remaining, 1) if remaining > 0 else None


def _compute_model_score(
    capability_score: object,
    attempts: int,
    successes: int,
) -> float:
    """Blend benchmark capability with observed reliability into a 0..100 score.

    Mirrors the example route score: 70% capability, 30% smoothed success
    ratio (prior 0.5, weight 5). Unscored/legacy models get a neutral
    capability of 50 so the score is never None. A model with a known
    capability and no recorded attempts is scored optimistically (rel 1.0)
    so the best untested model is tried before a lower-capability proven
    one; the first outcome moves it to the normal smoothed estimate.
    """
    known_capability = isinstance(capability_score, (int, float)) and not isinstance(
        capability_score, bool
    )
    cap = float(capability_score) if known_capability else 50.0
    if attempts <= 0 and known_capability:
        rel = 1.0
    else:
        rel = (successes + SUCCESS_PRIOR * SUCCESS_PRIOR_WEIGHT) / (
            attempts + SUCCESS_PRIOR_WEIGHT
        )
    return round(0.70 * cap + 0.30 * rel * 100.0, 2)


def _refresh_model_score(conn: sqlite3.Connection, key: str) -> float | None:
    row = conn.execute(
        "SELECT capability_score, attempts, successes FROM models WHERE key = ?",
        (key,),
    ).fetchone()
    if row is None:
        return None
    score = _compute_model_score(
        row["capability_score"],
        int(row["attempts"]),
        int(row["successes"]),
    )
    conn.execute("UPDATE models SET score = ? WHERE key = ?", (score, key))
    return score


_SECRET_CONFIG_FIELDS = frozenset({"apiKey"})


def _persisted_config(config: Mapping[str, object]) -> dict[str, object]:
    """Store adapter config without credentials (merged from env on rebuild)."""
    return {
        key: value for key, value in config.items() if key not in _SECRET_CONFIG_FIELDS
    }


def _deactivate_family(
    conn: sqlite3.Connection,
    family: str,
    now_iso: str,
    error: str | None,
) -> None:
    """Record a discovery error or retire a family no longer configured."""
    if error is not None:
        conn.execute(
            "UPDATE providers SET last_discovery_at = ?, "
            "last_discovery_error = ? WHERE key = ?",
            (now_iso, error, family),
        )
        return
    conn.execute(
        "UPDATE providers SET active = 0, last_discovery_at = ?, "
        "last_discovery_error = NULL WHERE key = ?",
        (now_iso, family),
    )
    conn.execute(
        "UPDATE models SET provider_key = NULL WHERE provider_key = ?",
        (family,),
    )


def _reconcile_models(
    conn: sqlite3.Connection,
    family: str,
    items: Iterable[Mapping[str, object]],
    next_position: int,
) -> int:
    """Insert/update this family's models; return the next free position."""
    existing = {
        row["name"]: row["key"]
        for row in conn.execute(
            "SELECT name, key FROM models WHERE provider_key = ?", (family,)
        )
    }
    for config in items:
        name = str(config.get("model") or "")
        if not name:
            continue
        key = existing.pop(name, None)
        if key is None:
            key = _reuse_or_create_model(conn, family, config, name, next_position)
            next_position += 1
        capability_score = config.get("capabilityScore")
        if isinstance(capability_score, (int, float)):
            # Capability is per-model and only refreshed when the ranker
            # actually reports it, so a partial feed never wipes a stored
            # score for models it did not list.
            conn.execute(
                "UPDATE models SET capability_score = ? WHERE key = ?",
                (float(capability_score), key),
            )
        conn.execute(
            "UPDATE models SET provider_key = ?, config = ?, label = ? WHERE key = ?",
            (
                family,
                json.dumps(_persisted_config(config)),
                str(config.get("name") or ""),
                key,
            ),
        )
        _refresh_model_score(conn, key)
    # Models that vanished from this provider stay as unassigned rows.
    if existing:
        conn.executemany(
            "UPDATE models SET provider_key = NULL WHERE key = ?",
            [(key,) for key in existing.values()],
        )
    return next_position


def _reuse_or_create_model(
    conn: sqlite3.Connection,
    family: str,
    config: Mapping[str, object],
    name: str,
    position: int,
) -> str:
    """Reuse an unassigned row with the same name, or create a fresh one."""
    row = conn.execute(
        "SELECT key FROM models WHERE name = ? AND provider_key IS NULL LIMIT 1",
        (name,),
    ).fetchone()
    key = row["key"] if row is not None else uuid.uuid4().hex
    capability_score = config.get("capabilityScore")
    conn.execute(
        """
        INSERT INTO models
          (key, provider_key, name, label, position, attempts, successes, failures,
           capability_score)
        VALUES (?, ?, ?, ?, ?, 0, 0, 0, ?)
        """,
        (
            key,
            family,
            name,
            str(config.get("name") or ""),
            position,
            float(capability_score)
            if isinstance(capability_score, (int, float))
            else None,
        ),
    )
    return key


def _snapshot_model(
    row: Mapping[str, object], provider: Mapping[str, object] | None, now: float
) -> dict[str, object]:
    """One model's stats view, including availability in its current context."""
    model_cooldown = _remaining_ms(float(row["cooldown_until"]), now)
    provider_cooldown = (
        _remaining_ms(float(provider["cooldown_until"]), now)
        if provider is not None
        else None
    )
    active = bool(provider is not None and provider["active"])
    return {
        "key": row["key"],
        "name": row["name"],
        "label": row.get("label"),
        "model": row["name"],
        "active": active,
        "position": row["position"],
        "cooldown_until": row["cooldown_until"],
        "cooldown_remaining_ms": model_cooldown,
        "intentionally_rotated": bool(row["intentionally_rotated"]),
        "available": bool(
            active
            and provider is not None
            and model_cooldown is None
            and provider_cooldown is None
            and not row["intentionally_rotated"]
            and not provider["intentionally_rotated"]
        ),
        "last_used_at": row["last_used_at"],
        "last_success_at": row["last_success_at"],
        "last_failure_at": row["last_failure_at"],
        "requests": _counter(row),
        "rotated": row["rotated"],
        "latency_ema_ms": row["latency_ema_ms"],
        "latency_samples": row["latency_samples"],
        "capability_score": row["capability_score"],
        "score": row["score"]
        if row["score"] is not None
        else _compute_model_score(
            row["capability_score"],
            int(row["attempts"]),
            int(row["successes"]),
        ),
    }


def _score_sort_key(item: Mapping[str, object]) -> tuple[float, str, str]:
    """Sort key putting higher scored models first, then recent, then name."""
    score = item.get("score")
    return (
        -1.0 if not isinstance(score, (int, float)) else -float(score),
        str(item.get("last_used_at") or ""),
        str(item.get("name") or ""),
    )


def _sum_snapshot_entries(
    entries: list[dict[str, object]], totals: dict[str, int]
) -> tuple[dict[str, int], str | None]:
    """Aggregate request counters and the most recent use across model views."""
    requests = _empty_counter()
    used = None
    for entry in entries:
        for key in ("total", "succeeded", "failed"):
            requests[key] += entry["requests"][key]
            totals[key] += entry["requests"][key]
        if entry["last_used_at"] and (used is None or entry["last_used_at"] > used):
            used = entry["last_used_at"]
    return {**requests, "rotated": sum(e["rotated"] for e in entries)}, used


def _recent_model(item: Mapping[str, object]) -> tuple[int, str, str]:
    """Sort key putting recently used models before never-used ones."""
    recent = item.get("last_used_at")
    return (
        0 if recent else 1,
        recent or "",
        str(item.get("key") or item.get("name") or ""),
    )


class StateStore:
    """Single SQLite accessor for provider/model identity, state, and stats.

    One connection guarded by one re-entrant lock; writes use explicit
    ``BEGIN IMMEDIATE`` transactions. Membership is an indexed FK on
    ``models.provider_key``; credentials and prompts never live in this DB.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        now: Callable[[], float] | None = None,
        started_at: str | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._now = now or time.time
        self._started_at = started_at or utc_now_iso()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self.db_path, check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        if self.db_path == ":memory:":
            # Ephemeral: build the schema before the version check below has
            # nothing to inspect. File-backed stores create the schema only
            # after the version check, so a legacy file never trips CREATE.
            self._conn.executescript(_SCHEMA)
            self._conn.execute(
                "CREATE TABLE schema_version (id INTEGER PRIMARY KEY, value INTEGER)"
            )
            self._conn.execute(
                "INSERT INTO schema_version (id, value) VALUES (1, ?)",
                (SCHEMA_VERSION,),
            )
            return
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout = 5000")
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            # Schema is checked/wiped before anything is created, so a legacy
            # file (missing columns) never trips a CREATE TABLE IF NOT EXISTS.
            self._ensure_schema_version()

    def _ensure_schema_version(self) -> None:
        """Verify (or wipe) the persisted schema version.

        File-backed databases carry a ``schema_version`` marker. If it is
        missing, or does not match :data:`SCHEMA_VERSION`, or the current
        tables lack columns this build writes, the data predates or is
        incompatible with this build, so every table is dropped and the schema
        rebuilt from scratch (with a warning in the log) rather than refused or
        migrated. In-memory databases have no durable state to preserve and are
        left untouched.
        """
        if self.db_path == ":memory:":
            return
        tables = {
            str(row[0])
            for row in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        marker = (
            self._conn.execute(
                "SELECT value FROM schema_version WHERE id = 1"
            ).fetchone()
            if "schema_version" in tables
            else None
        )
        version = marker["value"] if marker is not None else None
        columns_ok = "models" in tables and self._schema_columns_ok()
        if version == SCHEMA_VERSION and columns_ok:
            return
        # No migrations: drop every table and rebuild from _SCHEMA.
        if version is None:
            print(
                "[state] database has no schema version; wiping state database "
                "(start fresh).",
                flush=True,
            )
        elif not columns_ok:
            print(
                f"[state] database schema version {version} is missing expected "
                "columns; wiping state database (start fresh).",
                flush=True,
            )
        else:
            print(
                f"[state] database schema version {version} != {SCHEMA_VERSION}; "
                "wiping state database (start fresh).",
                flush=True,
            )
        self._rebuild_schema()

    def _schema_columns_ok(self) -> bool:
        """True when the current tables carry every column this build writes."""
        columns = {
            table: {
                row["name"] for row in self._conn.execute(f"PRAGMA table_info({table})")
            }
            for table in ("models", "providers")
        }
        model_required = {"key", "name", "provider_key", "attempts", "score"}
        provider_required = {"key", "active", "cooldown_until"}
        return bool(model_required <= columns.get("models", set())) and bool(
            provider_required <= columns.get("providers", set())
        )

    def _rebuild_schema(self) -> None:
        """Drop every table and recreate the schema, stamping the version.

        Idempotent so a wipe can be retried (or the marker re-stamped) without
        tripping ``CREATE TABLE schema_version`` on a leftover table.
        """
        self._conn.executescript(
            """
            DROP TABLE IF EXISTS schema_version;
            DROP TABLE IF EXISTS models;
            DROP TABLE IF EXISTS providers;
            """
        )
        self._conn.executescript(_SCHEMA)
        self._conn.execute(
            "CREATE TABLE schema_version (id INTEGER PRIMARY KEY, value INTEGER)"
        )
        self._conn.execute(
            "INSERT INTO schema_version (id, value) VALUES (1, ?)", (SCHEMA_VERSION,)
        )

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _epoch(self, now: float | None = None) -> float:
        return self._now() if now is None else now

    def _iso(self, epoch: float | None = None) -> str:
        value = self._epoch() if epoch is None else epoch
        return (
            datetime.fromtimestamp(value, UTC)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z")
        )

    @staticmethod
    def _family(config: Mapping[str, object]) -> str:
        return str(config.get("providerFamily") or provider_family(config.get("name")))

    @staticmethod
    def _params(keys: Iterable[str], prefix: str = "k") -> tuple[str, list[str]]:
        values = list(keys)
        return ",".join(f":{prefix}{i}" for i in range(len(values))), values

    def key_for(self, provider_key: str, name: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT key FROM models
                WHERE provider_key = ? AND name = ?
                """,
                (provider_key, name),
            ).fetchone()
            return row["key"] if row is not None else None

    def reconcile(
        self,
        configs: Iterable[Mapping[str, object]],
        *,
        errors: Mapping[str, str] | None = None,
        attempted_families: Iterable[str] | None = None,
    ) -> dict[str, object]:
        """Reconcile a discovery run into the DB without losing model state.

        Membership is updated per provider via ``models.provider_key``: new
        models are inserted (with a fresh key), models that disappeared from a
        provider become unassigned (rows stay for stats), and surviving
        keys/stats/cooldowns are untouched. A family in ``errors`` is left
        untouched (last-known good) and only its discovery error is recorded.
        Blacklisted models are deleted separately by ``run_discovery`` (via
        ``remove_blacklisted``), so they never linger as unassigned rows.
        """
        configs = list(configs)
        errors = dict(errors or {})
        attempted = list(
            dict.fromkeys(
                [
                    *(attempted_families or []),
                    *(self._family(c) for c in configs),
                    *errors,
                ]
            )
        )
        grouped: dict[str, list[Mapping[str, object]]] = {}
        for config in configs:
            grouped.setdefault(self._family(config), []).append(config)
        now_iso = self._iso()
        with self._transaction() as conn:
            before_members = {
                (r["provider_key"], r["key"])
                for r in conn.execute(
                    "SELECT provider_key, key FROM models WHERE provider_key IS NOT NULL"
                )
            }
            next_position = conn.execute(
                "SELECT COALESCE(MAX(position), -1) + 1 FROM models"
            ).fetchone()[0]
            for family in attempted:
                items = grouped.get(family)
                if items is None:
                    _deactivate_family(conn, family, now_iso, errors.get(family))
                    continue
                conn.execute(
                    """
                    INSERT INTO providers
                      (key, active, position, last_discovery_at, last_discovery_error)
                    VALUES (?, 1, ?, ?, NULL)
                    ON CONFLICT(key) DO UPDATE SET
                      active = 1,
                      last_discovery_at = excluded.last_discovery_at,
                      last_discovery_error = NULL
                    """,
                    (family, attempted.index(family), now_iso),
                )
                next_position = _reconcile_models(conn, family, items, next_position)
            after_members = {
                (r["provider_key"], r["key"])
                for r in conn.execute(
                    "SELECT provider_key, key FROM models WHERE provider_key IS NOT NULL"
                )
            }
        return {
            "providers": len({p for p, _ in after_members}),
            "models": len({m for _, m in after_members}),
            "added": len(after_members - before_members),
            "removed": len(before_members - after_members),
            "errors": errors,
        }

    def refresh_capability_scores(
        self,
        configs: Iterable[Mapping[str, object]],
        scored_models: Iterable[str],
    ) -> None:
        """Store capability scores only for models the ranker returned data for.

        Other models keep the capability score (and therefore the blended
        ``score``) they already had, so a partial feed refresh never wipes
        older measurements.
        """
        scored = set(scored_models)
        updates: list[tuple[str, float]] = []
        for config in configs:
            name = str(config.get("model") or "")
            score = config.get("capabilityScore")
            if not name or name not in scored:
                continue
            if not isinstance(score, (int, float)):
                continue
            updates.append((name, float(score)))
        if not updates:
            return
        with self._transaction() as conn:
            for name, capability_score in updates:
                # Capability is per-model (same model name in another provider
                # keeps its own score), so only the models named in the configs
                # that reported data are refreshed.
                for row in conn.execute(
                    "SELECT key FROM models WHERE name = ?", (name,)
                ).fetchall():
                    conn.execute(
                        "UPDATE models SET capability_score = ? WHERE key = ?",
                        (capability_score, row["key"]),
                    )
                    _refresh_model_score(conn, row["key"])

    def saved_configs(self) -> list[dict[str, object]]:
        """Adapter configs persisted for mapped models (no credentials)."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT m.key, m.name, m.config, p.key AS provider_key
                FROM models AS m
                JOIN providers AS p ON p.key = m.provider_key
                WHERE p.active = 1 AND m.config IS NOT NULL
                ORDER BY p.position, m.position
                """
            ).fetchall()
        configs = []
        for row in rows:
            try:
                stored = json.loads(row["config"])
            except (TypeError, ValueError):
                continue
            if not isinstance(stored, dict):
                continue
            configs.append(
                {
                    "providerFamily": row["provider_key"],
                    "model": row["name"],
                    **stored,
                }
            )
        return configs

    def deactivate_all(self) -> None:
        with self._transaction() as conn:
            conn.execute("UPDATE models SET provider_key = NULL")
            conn.execute("UPDATE providers SET active = 0")

    def remove_blacklisted(self, exclusions: Iterable[str]) -> int:
        """Delete model rows whose names match a blacklist entry.

        Entries are case-insensitive substrings, the same rule the catalog
        filter uses. Without this, reconciliation would leave a blacklisted
        model as an ``unassigned`` row (kept for stats), so it would still
        appear in ``/stats`` despite never being served again.
        """
        lowered = [entry.lower() for entry in exclusions]
        if not lowered:
            return 0
        with self._transaction() as conn:
            keys = [
                str(row["key"])
                for row in conn.execute("SELECT key, name FROM models").fetchall()
                if any(entry in str(row["name"]).lower() for entry in lowered)
            ]
            if keys:
                conn.executemany(
                    "DELETE FROM models WHERE key = ?", [(key,) for key in keys]
                )
        return len(keys)

    def _provider_key(self, conn: sqlite3.Connection, key: str) -> str | None:
        row = conn.execute(
            "SELECT provider_key FROM models WHERE key = ?", (key,)
        ).fetchone()
        return row["provider_key"] if row is not None else None

    def active_rows(
        self,
        *,
        include_cooling: bool = True,
        include_flagged: bool = True,
        now: float | None = None,
    ) -> list[dict[str, object]]:
        clauses = ["p.active = 1"]
        params: list[object] = []
        if not include_cooling:
            epoch = self._epoch(now)
            clauses.append("m.cooldown_until <= ?")
            clauses.append("p.cooldown_until <= ?")
            params.extend([epoch, epoch])
        if not include_flagged:
            clauses.append("m.intentionally_rotated = 0")
            clauses.append("p.intentionally_rotated = 0")
        query = f"{_MODEL_SELECT} WHERE {' AND '.join(clauses)} ORDER BY m.position ASC"
        with self._lock:
            return [dict(row) for row in self._conn.execute(query, params)]

    def _selection_query(
        self,
        conn: sqlite3.Connection,
        *,
        include_cooling: bool,
        include_flagged: bool,
        exclude: Iterable[str] = (),
        now: float | None = None,
    ) -> list[dict[str, object]]:
        clauses = ["p.active = 1"]
        params: list[object] = []
        if not include_cooling:
            epoch = self._epoch(now)
            clauses.append("m.cooldown_until <= ?")
            clauses.append("p.cooldown_until <= ?")
            params.extend([epoch, epoch])
        if not include_flagged:
            clauses.append("m.intentionally_rotated = 0")
            clauses.append("p.intentionally_rotated = 0")
        excluded = sorted(set(exclude))
        if excluded:
            placeholders, excluded_values = self._params(excluded)
            clauses.append(f"m.key NOT IN ({placeholders})")
            params.extend(excluded_values)
        params.extend(
            [
                SUCCESS_PRIOR_WEIGHT,
                SUCCESS_PRIOR,
                SUCCESS_PRIOR_WEIGHT,
                LATENCY_MIN_SAMPLES,
            ]
        )
        query = f"{_MODEL_SELECT} WHERE {' AND '.join(clauses)} {_SELECTION_ORDER}"
        return [dict(row) for row in conn.execute(query, params)]

    def select_candidates(
        self,
        *,
        exclude: Iterable[str] = (),
        limit: int | None = None,
        include_cooling: bool = False,
        include_flagged: bool = False,
        now: float | None = None,
    ) -> list[dict[str, object]]:
        """Filtered join used for selection and /candidate."""
        with self._lock:
            rows = self._selection_query(
                self._conn,
                include_cooling=include_cooling,
                include_flagged=include_flagged,
                exclude=exclude,
                now=now,
            )
            if limit is not None:
                return rows[:limit]
            return rows

    def _rows_for_snapshot(
        self,
    ) -> tuple[
        list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]
    ]:
        with self._lock:
            providers = [
                dict(row)
                for row in self._conn.execute(
                    "SELECT * FROM providers ORDER BY position, key"
                )
            ]
            models = [
                dict(row)
                for row in self._conn.execute("SELECT * FROM models ORDER BY position")
            ]
            membership = [
                dict(row)
                for row in self._conn.execute(
                    "SELECT provider_key, key AS model_key FROM models "
                    "WHERE provider_key IS NOT NULL"
                )
            ]
        return providers, models, membership

    def stats_snapshot(self) -> dict[str, object]:
        """Unfiltered grouped view of every provider and model in the DB.

        Includes inactive/cooling/zero-count rows and models left without a
        provider after a catalog change (shown under an ``unassigned`` group).
        The current (front) model's ``name`` is wrapped in asterisks so the
        entry can be spotted in the output.
        """
        providers, models, membership = self._rows_for_snapshot()
        snapshot = _build_snapshot(
            providers,
            models,
            membership,
            self._epoch(),
            self._started_at,
        )
        current_key = self._current_model_key()
        if current_key is not None:
            _mark_current_model(snapshot, current_key)
        return snapshot

    def _current_model_key(self) -> str | None:
        rows = self.select_candidates(limit=1)
        if not rows:
            return None
        return str(rows[0]["key"])

    def record_outcome(
        self,
        key: str,
        outcome: str,
        *,
        latency_ms: float | None = None,
    ) -> None:
        """Record one attempt's outcome and successful-response latency."""
        if outcome not in ("success", "failure"):
            raise ValueError(f"Unknown outcome: {outcome}")
        now = self._iso()
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT latency_ema_ms, latency_samples FROM models WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return
            if outcome == "success":
                ema = row["latency_ema_ms"]
                samples = int(row["latency_samples"])
                if latency_ms is not None:
                    ema = (
                        latency_ms
                        if samples == 0 or ema is None
                        else ema + LATENCY_EMA_ALPHA * (latency_ms - ema)
                    )
                    samples += 1
                conn.execute(
                    """
                    UPDATE models SET attempts = attempts + 1,
                      successes = successes + 1,
                      latency_ema_ms = ?, latency_samples = ?,
                      last_used_at = ?, last_success_at = ?
                    WHERE key = ?
                    """,
                    (ema, samples, now, now, key),
                )
                _refresh_model_score(conn, key)
            else:
                conn.execute(
                    """
                    UPDATE models SET attempts = attempts + 1,
                      failures = failures + 1, last_failure_at = ?
                    WHERE key = ?
                    """,
                    (now, key),
                )
                # Failures lower the smoothed success ratio, so they must move
                # the blended score too; otherwise a model that keeps failing
                # would keep the optimistic untested score and be retried.
                _refresh_model_score(conn, key)

    def in_cooldown(self, key: str, *, now: float | None = None) -> bool:
        epoch = self._epoch(now)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT m.cooldown_until AS model_until,
                       p.cooldown_until AS provider_until
                FROM models AS m
                JOIN providers AS p ON p.key = m.provider_key
                WHERE m.key = ?
                """,
                (key,),
            ).fetchone()
            if row is None:
                return False
            return epoch < max(float(row["model_until"]), float(row["provider_until"]))

    def cool_down(
        self,
        key: str,
        scope: str | None,
        seconds: float,
        *,
        now: float | None = None,
    ) -> None:
        if scope is None or seconds <= 0:
            return
        until = self._epoch(now) + seconds
        with self._transaction() as conn:
            provider_key = self._provider_key(conn, key)
            if provider_key is None:
                return
            if scope == "provider":
                conn.execute(
                    "UPDATE providers SET cooldown_until = ? WHERE key = ?",
                    (until, provider_key),
                )
            elif scope == "model":
                conn.execute(
                    "UPDATE models SET cooldown_until = ? WHERE key = ?",
                    (until, key),
                )

    def clear_cooldown(
        self, key: str | None = None, *, provider_key: str | None = None
    ) -> None:
        with self._transaction() as conn:
            if key is not None and provider_key is None:
                provider_key = self._provider_key(conn, key)
            if key is not None:
                conn.execute(
                    "UPDATE models SET cooldown_until = 0 WHERE key = ?", (key,)
                )
            if provider_key is not None:
                conn.execute(
                    "UPDATE providers SET cooldown_until = 0 WHERE key = ?",
                    (provider_key,),
                )

    def _reorder(
        self,
        conn: sqlite3.Connection,
        ordered: list[tuple[str, str]],
        *,
        front_provider: str | None = None,
        back_providers: Iterable[str] = (),
    ) -> None:
        for position, (_provider, key) in enumerate(ordered):
            conn.execute(
                "UPDATE models SET position = ? WHERE key = ?", (position, key)
            )
        provider_rows = [
            row["key"]
            for row in conn.execute("SELECT key FROM providers ORDER BY position")
        ]
        back = set(back_providers)
        providers = [p for p in provider_rows if p not in back]
        if front_provider and front_provider in providers:
            providers.remove(front_provider)
            providers.insert(0, front_provider)
        providers.extend(p for p in provider_rows if p in back)
        for position, family in enumerate(providers):
            conn.execute(
                "UPDATE providers SET position = ? WHERE key = ?", (position, family)
            )

    def promote(self, key: str) -> bool:
        """Promote a successful model to the front and clear rotation flags."""
        with self._transaction() as conn:
            provider_key = self._provider_key(conn, key)
            if provider_key is None:
                return False
            conn.execute("UPDATE models SET intentionally_rotated = 0")
            conn.execute("UPDATE providers SET intentionally_rotated = 0")
            conn.execute("UPDATE models SET cooldown_until = 0 WHERE key = ?", (key,))
            conn.execute(
                "UPDATE providers SET cooldown_until = 0 WHERE key = ?",
                (provider_key,),
            )
            current = [
                (r["provider_key"], r["key"])
                for r in conn.execute(
                    """
                    SELECT provider_key, key
                    FROM models
                    WHERE provider_key IS NOT NULL
                    ORDER BY position
                    """
                )
            ]
            target = (provider_key, key)
            ordered = [target] + [item for item in current if item != target]
            self._reorder(conn, ordered, front_provider=provider_key)
        return True

    def demote(self, key: str) -> bool:
        """Move a failing model to the back, keeping skipped models behind."""
        with self._transaction() as conn:
            provider_key = self._provider_key(conn, key)
            if provider_key is None:
                return False
            current = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT m.key, m.provider_key, m.intentionally_rotated,
                           p.intentionally_rotated AS provider_intentionally_rotated
                    FROM models AS m
                    JOIN providers AS p ON p.key = m.provider_key
                    ORDER BY m.position
                    """
                )
            ]
            active = [
                r
                for r in current
                if not (
                    r["intentionally_rotated"] or r["provider_intentionally_rotated"]
                )
            ]
            flagged = [r for r in current if r not in active]
            target = next((r for r in active if r["key"] == key), None)
            if target is not None:
                active.remove(target)
                active.append(target)
            ordered = [(r["provider_key"], r["key"]) for r in active + flagged]
            self._reorder(conn, ordered)
        return True

    def queue_rows(
        self,
        *,
        include_cooling: bool = True,
        include_flagged: bool = True,
        now: float | None = None,
    ) -> list[dict[str, object]]:
        """Candidates in serving order: blended score, then the queue position.

        The blended score already carries capability (70%) and observed
        reliability (30%), so ranking on it is the trial heuristic: an untested
        high-capability model outranks a proven low-capability one, and a model
        that keeps failing sinks on its own counters. Position (promote/demote/
        rotate) breaks score ties only.
        """
        with self._lock:
            return self._queue_rows(
                self._conn,
                include_cooling=include_cooling,
                include_flagged=include_flagged,
                now=now,
            )

    def _queue_rows(
        self,
        conn: sqlite3.Connection,
        *,
        include_cooling: bool = True,
        include_flagged: bool = True,
        now: float | None = None,
    ) -> list[dict[str, object]]:
        clauses = ["p.active = 1"]
        params: dict[str, object] = {
            "prior": SUCCESS_PRIOR,
            "prior_weight": SUCCESS_PRIOR_WEIGHT,
            "latency_samples": LATENCY_MIN_SAMPLES,
        }
        if not include_cooling:
            epoch = self._epoch(now)
            clauses.append("m.cooldown_until <= :epoch")
            clauses.append("p.cooldown_until <= :epoch")
            params["epoch"] = epoch
        if not include_flagged:
            clauses.append("m.intentionally_rotated = 0")
            clauses.append("p.intentionally_rotated = 0")
        query = f"{_MODEL_SELECT} WHERE {' AND '.join(clauses)} {_QUEUE_ORDER}"
        return [dict(row) for row in conn.execute(query, params)]

    def rotate_front(
        self, scope: str = "model"
    ) -> tuple[dict[str, object] | None, dict[str, object] | None]:
        """Intentionally rotate away from the candidate that would serve now.

        The front is the highest-ranked eligible model, matching what a request
        would try. Manual rotation overrides transient cooldowns but never
        revives a previously rotated-away model: the demoted candidates are
        flagged (skipped until another rotation or a success clears flags) and
        moved to the back of the queue, so they stay behind the active
        candidates and are reached last if the request path falls that far.
        """
        with self._transaction() as conn:
            rows = self._queue_rows(conn, include_cooling=True, include_flagged=True)
            eligible = [
                row
                for row in rows
                if not row["intentionally_rotated"]
                and not row["provider_intentionally_rotated"]
            ]
            if not eligible:
                return None, None
            front = eligible[0]
            successor = next(
                (
                    row
                    for row in eligible[1:]
                    if scope != "provider"
                    or row["provider_key"] != front["provider_key"]
                ),
                None,
            )
            if successor is None:
                return None, None
            demoted = [
                row
                for row in rows
                if (scope == "model" and row["key"] == front["key"])
                or (
                    scope == "provider" and row["provider_key"] == front["provider_key"]
                )
            ]
            demoted_keys = {row["key"] for row in demoted}
            eligible_keys = {row["key"] for row in eligible}
            conn.execute("UPDATE models SET intentionally_rotated = 0")
            conn.execute("UPDATE providers SET intentionally_rotated = 0")
            for entry in demoted:
                conn.execute(
                    "UPDATE models SET intentionally_rotated = 1, rotated = rotated + 1 "
                    "WHERE key = ?",
                    (entry["key"],),
                )
            if scope == "provider":
                conn.execute(
                    "UPDATE providers SET intentionally_rotated = 1 WHERE key = ?",
                    (front["provider_key"],),
                )
            remaining = [
                row
                for row in eligible
                if row["key"] != successor["key"] and row["key"] not in demoted_keys
            ]
            flagged_others = [
                row
                for row in rows
                if row["key"] not in eligible_keys and row["key"] not in demoted_keys
            ]
            ordered = [successor, *remaining, *flagged_others, *demoted]
            self._reorder(
                conn,
                [(row["provider_key"], row["key"]) for row in ordered],
                front_provider=successor["provider_key"],
                back_providers=[front["provider_key"]] if scope == "provider" else [],
            )
            conn.execute(
                "UPDATE models SET cooldown_until = 0 WHERE key = ?",
                (successor["key"],),
            )
            conn.execute(
                "UPDATE providers SET cooldown_until = 0 WHERE key = ?",
                (successor["provider_key"],),
            )
        return demoted[0], successor


_STORE: StateStore | None = None


def get_store() -> StateStore:
    global _STORE
    if _STORE is None:
        _STORE = StateStore()
    return _STORE


def set_store(store: StateStore | None) -> None:
    global _STORE
    _STORE = store


def init_store(db_path: str | None = None) -> StateStore:
    global _STORE
    _STORE = StateStore(db_path or DEFAULT_STATE_DB_PATH)
    return _STORE


def _mark_current_model(snapshot: dict[str, object], key: str) -> None:
    """Wrap the current (front) model's ``name`` in asterisks.

    The entry appears in both the flat ``proxies`` view and the grouped
    ``providers`` view, so every copy is marked.
    """
    for entry in snapshot["proxies"]:
        if str(entry["key"]) == key:
            entry["name"] = f"**{entry['name']}**"
    for provider in snapshot["providers"]:
        for entry in provider["models"]:
            if str(entry["key"]) == key:
                entry["name"] = f"**{entry['name']}**"


def _build_snapshot(
    providers: list[dict[str, object]],
    models: list[dict[str, object]],
    membership: list[dict[str, object]],
    now: float,
    started_at: str,
) -> dict[str, object]:
    """Assemble the stats view from raw rows (used by :meth:`stats_snapshot`).

    ``proxies`` is a flat list of model entries (each carrying ``provider`` and
    the blended ``score``) sorted highest-score first, so callers can rank or
    pick a single model without walking provider groups. ``providers`` keeps
    the grouped view, also sorted by score within each group.
    """
    keys_by_provider: dict[str, list[str]] = {str(p["key"]): [] for p in providers}
    mapped_keys: set[str] = set()
    for row in membership:
        keys_by_provider.setdefault(str(row["provider_key"]), []).append(
            str(row["model_key"])
        )
        mapped_keys.add(str(row["model_key"]))
    model_by_key = {str(m["key"]): m for m in models}
    unassigned = [m for m in models if str(m["key"]) not in mapped_keys]

    provider_items: list[dict[str, object]] = []
    totals = _empty_counter()
    totals["rotated"] = 0
    last_used_at: str | None = None
    for provider in providers:
        entries = [
            _snapshot_model(model_by_key[key], provider, now)
            for key in keys_by_provider.get(str(provider["key"]), [])
            if key in model_by_key
        ]
        entries.sort(key=_score_sort_key)
        requests, used = _sum_snapshot_entries(entries, totals)
        if used and (last_used_at is None or used > last_used_at):
            last_used_at = used
        provider_cooldown = _remaining_ms(float(provider["cooldown_until"]), now)
        provider_items.append(
            {
                "key": provider["key"],
                "active": bool(provider["active"]),
                "cooldown_until": provider["cooldown_until"],
                "cooldown_remaining_ms": provider_cooldown,
                "intentionally_rotated": bool(provider["intentionally_rotated"]),
                "last_discovery_at": provider["last_discovery_at"],
                "last_discovery_error": provider["last_discovery_error"],
                "requests": requests,
                "models": entries,
            }
        )
    unassigned_entries = [_snapshot_model(m, None, now) for m in unassigned]
    if unassigned_entries:
        requests, used = _sum_snapshot_entries(unassigned_entries, totals)
        if used and (last_used_at is None or used > last_used_at):
            last_used_at = used
        provider_items.append(
            {
                "key": "unassigned",
                "active": False,
                "cooldown_until": 0,
                "cooldown_remaining_ms": None,
                "intentionally_rotated": False,
                "last_discovery_at": None,
                "last_discovery_error": None,
                "requests": requests,
                "models": unassigned_entries,
            }
        )

    provider_items.sort(key=lambda item: str(item["key"]))
    provider_items.sort(
        key=lambda item: max(
            (str(m.get("last_used_at") or "") for m in item["models"]), default=""
        ),
        reverse=True,
    )
    provider_items.sort(
        key=lambda item: 0 if any(m.get("last_used_at") for m in item["models"]) else 1
    )
    # Flatten every model with its provider, ranked by blended score (then
    # recency, then name) for the ``proxies`` view.
    flat_models = [
        {**entry, "provider": item["key"]}
        for item in provider_items
        for entry in item["models"]
    ]
    flat_models.sort(key=_score_sort_key)
    return {
        "started_at": started_at,
        "last_used_at": last_used_at,
        "totals": totals,
        "proxies": flat_models,
        "providers": provider_items,
    }
