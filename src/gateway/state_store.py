from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.gateway.provider_names import provider_family, utc_now_iso

USER_VERSION = 4
SUCCESS_PRIOR = 0.5
SUCCESS_PRIOR_WEIGHT = 5.0
LATENCY_MIN_SAMPLES = 3
LATENCY_EMA_ALPHA = 0.3

DEFAULT_STATE_DB_PATH = "/data/gateway.db"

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
  config TEXT
);
CREATE TABLE IF NOT EXISTS providers_to_models (
  provider_key TEXT NOT NULL REFERENCES providers(key) ON DELETE CASCADE,
  model_key TEXT NOT NULL REFERENCES models(key) ON DELETE CASCADE,
  PRIMARY KEY (provider_key, model_key)
);
CREATE INDEX IF NOT EXISTS idx_models_position ON models(position);
CREATE INDEX IF NOT EXISTS idx_models_name ON models(name);
CREATE INDEX IF NOT EXISTS idx_ptm_model ON providers_to_models(model_key, provider_key);
CREATE INDEX IF NOT EXISTS idx_ptm_position ON providers_to_models(provider_key, model_key);
CREATE INDEX IF NOT EXISTS idx_providers_filter
  ON providers(active, cooldown_until, intentionally_rotated);
"""

# Membership is authoritative in providers_to_models; models carries no
# provider back-key. The mapping is the join key for selection and stats.
_MODEL_SELECT = """
SELECT m.key, m.name, m.label, m.position, m.cooldown_until, m.intentionally_rotated,
       m.attempts, m.successes, m.failures, m.rotated,
       m.latency_ema_ms, m.latency_samples,
       m.last_used_at, m.last_success_at, m.last_failure_at,
       p.key AS provider_key, p.position AS provider_position,
       p.active AS provider_active, p.cooldown_until AS provider_cooldown_until,
       p.intentionally_rotated AS provider_intentionally_rotated,
       p.last_discovery_at, p.last_discovery_error
FROM models AS m
JOIN providers_to_models AS ptm ON ptm.model_key = m.key
JOIN providers AS p ON p.key = ptm.provider_key
"""

# Smoothed success ratio (prior 0.5, weight 5) -> latency EMA with min samples
# -> queue position. Indexed filters run first; the small candidate set is
# sorted in memory by these mutable stats columns.
_SELECTION_ORDER = """
ORDER BY
  (m.successes + ? * ?) / (m.attempts + ?) DESC,
  CASE WHEN m.latency_samples >= ? AND m.latency_ema_ms IS NOT NULL THEN 0 ELSE 1 END,
  COALESCE(m.latency_ema_ms, 1.0e12) ASC,
  p.position ASC, m.position ASC
"""


def _empty_counter() -> dict[str, int]:
    return {"total": 0, "succeeded": 0, "failed": 0}


def _counter(row: Mapping[str, Any]) -> dict[str, int]:
    return {
        "total": int(row["attempts"]),
        "succeeded": int(row["successes"]),
        "failed": int(row["failures"]),
    }


def _remaining_ms(until: float, now: float) -> float | None:
    remaining = (until - now) * 1000
    return round(remaining, 1) if remaining > 0 else None


_SECRET_CONFIG_FIELDS = frozenset({"apiKey"})


def _persisted_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Store adapter config without credentials (merged from env on rebuild)."""
    return {
        key: value for key, value in config.items() if key not in _SECRET_CONFIG_FIELDS
    }


class StateStore:
    """Single SQLite accessor for provider/model identity, state, and stats.

    One connection guarded by one re-entrant lock; writes use explicit
    ``BEGIN IMMEDIATE`` transactions. ``providers_to_models`` is the only
    membership source (no provider back-key on ``models``); credentials and
    prompts never live in this database.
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
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout = 5000")
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            self._migrate()

    def _migrate(self) -> None:
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version > USER_VERSION:
            raise RuntimeError(
                f"Gateway database version {version} is newer than supported "
                f"version {USER_VERSION}"
            )
        if version == 0:
            self._conn.executescript(_SCHEMA)
            self._conn.execute(f"PRAGMA user_version = {USER_VERSION}")
            return
        # v1 stored membership on models.provider_key and had no per-model
        # config; v2 introduced providers_to_models; v3 persisted non-secret
        # adapter configs for last-known-good rebuilds. Upgrade in place.
        columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(models)").fetchall()
        }
        if version < 2:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS providers_to_models ("
                "provider_key TEXT NOT NULL REFERENCES providers(key) ON DELETE CASCADE,"
                "model_key TEXT NOT NULL REFERENCES models(key) ON DELETE CASCADE,"
                "PRIMARY KEY (provider_key, model_key))"
            )
            if "provider_key" in columns:
                self._conn.execute(
                    "INSERT OR IGNORE INTO providers_to_models (provider_key, model_key) "
                    "SELECT provider_key, key FROM models"
                )
        if version < 3:
            self._conn.execute("ALTER TABLE models ADD COLUMN config TEXT")
        if version < 4:
            self._conn.execute("ALTER TABLE models ADD COLUMN label TEXT")
        self._conn.execute(f"PRAGMA user_version = {USER_VERSION}")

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
            datetime.fromtimestamp(value, timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z")
        )

    @staticmethod
    def _family(config: Mapping[str, Any]) -> str:
        return str(config.get("providerFamily") or provider_family(config.get("name")))

    @staticmethod
    def _params(keys: Iterable[str], prefix: str = "k") -> tuple[str, list[str]]:
        values = list(keys)
        return ",".join(f":{prefix}{i}" for i in range(len(values))), values

    def key_for(self, provider_key: str, name: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT m.key FROM models AS m
                JOIN providers_to_models AS ptm ON ptm.model_key = m.key
                WHERE ptm.provider_key = ? AND m.name = ?
                """,
                (provider_key, name),
            ).fetchone()
            return row["key"] if row is not None else None

    def reconcile(
        self,
        configs: Iterable[Mapping[str, Any]],
        *,
        errors: Mapping[str, str] | None = None,
        attempted_families: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Reconcile a discovery run into the DB without losing model state.

        Membership is updated per provider through ``providers_to_models``:
        new models are inserted (with a fresh key), disappeared mappings are
        deleted (model rows stay for stats), and surviving keys/stats/cooldowns
        are untouched. A family in ``errors`` is left untouched (last-known
        good) and only its discovery error is recorded.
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
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for config in configs:
            grouped.setdefault(self._family(config), []).append(config)
        now_iso = self._iso()
        with self._transaction() as conn:
            before_members = {
                (r["provider_key"], r["model_key"])
                for r in conn.execute(
                    "SELECT provider_key, model_key FROM providers_to_models"
                )
            }
            next_position = conn.execute(
                "SELECT COALESCE(MAX(position), -1) + 1 FROM models"
            ).fetchone()[0]
            for family in attempted:
                items = grouped.get(family)
                if items is None:
                    if family in errors:
                        conn.execute(
                            "UPDATE providers SET last_discovery_at = ?, "
                            "last_discovery_error = ? WHERE key = ?",
                            (now_iso, errors[family], family),
                        )
                        continue
                    # Family deliberately no longer configured/discovered.
                    conn.execute(
                        "UPDATE providers SET active = 0, last_discovery_at = ?, "
                        "last_discovery_error = NULL WHERE key = ?",
                        (now_iso, family),
                    )
                    conn.execute(
                        "DELETE FROM providers_to_models WHERE provider_key = ?",
                        (family,),
                    )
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
                existing = {
                    r["name"]: r["key"]
                    for r in conn.execute(
                        """
                        SELECT m.name, m.key FROM models AS m
                        JOIN providers_to_models AS ptm ON ptm.model_key = m.key
                        WHERE ptm.provider_key = ?
                        """,
                        (family,),
                    )
                }
                for config in items:
                    name = str(config.get("model") or "")
                    if not name:
                        continue
                    key = existing.pop(name, None)
                    if key is None:
                        key = conn.execute(
                            """
                            SELECT m.key FROM models AS m
                            WHERE m.name = ?
                              AND NOT EXISTS (
                                SELECT 1 FROM providers_to_models AS ptm
                                WHERE ptm.model_key = m.key
                              )
                            LIMIT 1
                            """,
                            (name,),
                        ).fetchone()
                        key = key["key"] if key is not None else uuid.uuid4().hex
                        conn.execute(
                            """
                            INSERT INTO models
                              (key, name, label, position, attempts, successes, failures)
                            VALUES (?, ?, ?, ?, 0, 0, 0)
                            """,
                            (key, name, str(config.get("name") or ""), next_position),
                        )
                        next_position += 1
                    conn.execute(
                        """
                        INSERT INTO providers_to_models (provider_key, model_key)
                        VALUES (?, ?)
                        ON CONFLICT(provider_key, model_key) DO NOTHING
                        """,
                        (family, key),
                    )
                    conn.execute(
                        "UPDATE models SET config = ?, label = ? WHERE key = ?",
                        (
                            json.dumps(_persisted_config(config)),
                            str(config.get("name") or ""),
                            key,
                        ),
                    )
                # Models that vanished from this provider leave membership;
                # their rows (and stats) remain, unassigned.
                if existing:
                    conn.executemany(
                        "DELETE FROM providers_to_models WHERE provider_key = ? "
                        "AND model_key = ?",
                        [(family, key) for key in existing.values()],
                    )
            after_members = {
                (r["provider_key"], r["model_key"])
                for r in conn.execute(
                    "SELECT provider_key, model_key FROM providers_to_models"
                )
            }
        return {
            "providers": len({p for p, _ in after_members}),
            "models": len({m for _, m in after_members}),
            "added": len(after_members - before_members),
            "removed": len(before_members - after_members),
            "errors": errors,
        }

    def saved_configs(self) -> list[dict[str, Any]]:
        """Adapter configs persisted for mapped models (no credentials)."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT m.key, m.name, m.config, p.key AS provider_key
                FROM models AS m
                JOIN providers_to_models AS ptm ON ptm.model_key = m.key
                JOIN providers AS p ON p.key = ptm.provider_key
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
            conn.execute("DELETE FROM providers_to_models")
            conn.execute("UPDATE providers SET active = 0")

    def _provider_key(self, conn: sqlite3.Connection, key: str) -> str | None:
        row = conn.execute(
            "SELECT provider_key FROM providers_to_models WHERE model_key = ?",
            (key,),
        ).fetchone()
        return row["provider_key"] if row is not None else None

    def active_rows(
        self,
        *,
        include_cooling: bool = True,
        include_flagged: bool = True,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["p.active = 1"]
        params: list[Any] = []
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
    ) -> list[dict[str, Any]]:
        clauses = ["p.active = 1"]
        params: list[Any] = []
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
    ) -> list[dict[str, Any]]:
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
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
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
                    "SELECT provider_key, model_key FROM providers_to_models"
                )
            ]
        return providers, models, membership

    def stats_snapshot(self) -> dict[str, Any]:
        """Unfiltered grouped view of every provider and model in the DB.

        Includes inactive/cooling/zero-count rows and models left without a
        provider after a catalog change (shown under an ``unassigned`` group).
        """
        providers, models, membership = self._rows_for_snapshot()
        now = self._epoch()
        keys_by_provider: dict[str, list[str]] = {p["key"]: [] for p in providers}
        mapped_keys: set[str] = set()
        for row in membership:
            keys_by_provider.setdefault(row["provider_key"], []).append(
                row["model_key"]
            )
            mapped_keys.add(row["model_key"])
        model_by_key = {m["key"]: m for m in models}
        unassigned = [m for m in models if m["key"] not in mapped_keys]

        def build_model(
            row: Mapping[str, Any], provider: Mapping[str, Any] | None
        ) -> dict[str, Any]:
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
            }

        def _sum_entries(
            entries: list[dict[str, Any]], totals: dict[str, int]
        ) -> tuple[dict[str, int], str | None]:
            requests = _empty_counter()
            used = None
            for entry in entries:
                for key in ("total", "succeeded", "failed"):
                    requests[key] += entry["requests"][key]
                    totals[key] += entry["requests"][key]
                if entry["last_used_at"] and (
                    used is None or entry["last_used_at"] > used
                ):
                    used = entry["last_used_at"]
            return {**requests, "rotated": sum(e["rotated"] for e in entries)}, used

        provider_items: list[dict[str, Any]] = []
        totals = _empty_counter()
        totals["rotated"] = 0
        last_used_at = None
        for provider in providers:
            entries = [
                build_model(model_by_key[key], provider)
                for key in keys_by_provider.get(provider["key"], [])
                if key in model_by_key
            ]
            requests, used = _sum_entries(entries, totals)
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
        unassigned_entries = [build_model(m, None) for m in unassigned]
        if unassigned_entries:
            requests, used = _sum_entries(unassigned_entries, totals)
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

        def _recent(item: Mapping[str, Any]) -> tuple[int, str, str]:
            recent = item.get("last_used_at")
            return (
                0 if recent else 1,
                recent or "",
                str(item.get("key") or item.get("name") or ""),
            )

        provider_items.sort(key=lambda item: item["key"])
        provider_items.sort(
            key=lambda item: max(
                (m["last_used_at"] or "" for m in item["models"]), default=""
            ),
            reverse=True,
        )
        provider_items.sort(
            key=lambda item: 0 if any(m["last_used_at"] for m in item["models"]) else 1
        )
        proxies = {
            item["key"]: sorted(item["models"], key=_recent) for item in provider_items
        }
        return {
            "started_at": self._started_at,
            "last_used_at": last_used_at,
            "totals": totals,
            "proxies": proxies,
            "providers": provider_items,
        }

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
            else:
                conn.execute(
                    """
                    UPDATE models SET attempts = attempts + 1,
                      failures = failures + 1, last_failure_at = ?
                    WHERE key = ?
                    """,
                    (now, key),
                )

    def in_cooldown(self, key: str, *, now: float | None = None) -> bool:
        epoch = self._epoch(now)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT m.cooldown_until AS model_until,
                       p.cooldown_until AS provider_until
                FROM models AS m
                JOIN providers_to_models AS ptm ON ptm.model_key = m.key
                JOIN providers AS p ON p.key = ptm.provider_key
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
                    SELECT ptm.provider_key, m.key
                    FROM models AS m
                    JOIN providers_to_models AS ptm ON ptm.model_key = m.key
                    ORDER BY m.position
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
                    SELECT m.key, m.intentionally_rotated,
                           p.intentionally_rotated AS provider_intentionally_rotated
                    FROM models AS m
                    JOIN providers_to_models AS ptm ON ptm.model_key = m.key
                    JOIN providers AS p ON p.key = ptm.provider_key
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
            ordered = [
                (self._provider_key(conn, r["key"]), r["key"]) for r in active + flagged
            ]
            self._reorder(conn, ordered)
        return True

    def _queue_rows(
        self,
        conn: sqlite3.Connection,
        *,
        include_cooling: bool = True,
        include_flagged: bool = True,
    ) -> list[dict[str, Any]]:
        clauses = ["p.active = 1"]
        params: list[Any] = []
        if not include_cooling:
            epoch = self._epoch()
            clauses.append("m.cooldown_until <= ?")
            clauses.append("p.cooldown_until <= ?")
            params.extend([epoch, epoch])
        if not include_flagged:
            clauses.append("m.intentionally_rotated = 0")
            clauses.append("p.intentionally_rotated = 0")
        query = f"{_MODEL_SELECT} WHERE {' AND '.join(clauses)} ORDER BY m.position ASC"
        return [dict(row) for row in conn.execute(query, params)]

    def rotate_front(
        self, scope: str = "model"
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Intentionally rotate away from the front candidate.

        Manual rotation overrides transient cooldowns but never revives a
        previously rotated-away model. Demoted candidates are moved to the back
        and flagged; the successor is promoted to front immediately. Ordering
        follows the durable queue (position), not success ranking.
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
            ordered = [successor] + remaining + flagged_others + demoted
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
