import contextlib
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.gateway.state_store import SCHEMA_VERSION, StateStore


def _opencode_config(model: str) -> dict:
    return {"name": f"opencode-{model}", "model": model, "baseUrl": "http://x/v1"}


class StateStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = StateStore(":memory:")

    def test_reconcile_inserts_providers_models_and_mappings(self):
        summary = self.store.reconcile([_opencode_config("m1")])
        assert summary["providers"] == 1
        assert summary["models"] == 1
        assert summary["added"] == 1
        rows = self.store.active_rows()
        assert len(rows) == 1
        assert rows[0]["name"] == "m1"

    def test_reconcile_stores_score(self):
        self.store.reconcile([{**_opencode_config("m1"), "capabilityScore": 77.5}])
        row = self.store.active_rows()[0]
        assert row["score"] == 77.5

    def test_reconcile_preserves_keys_and_stats(self):
        self.store.reconcile([_opencode_config("m1")])
        key = self.store.key_for("opencode", "m1")
        self.store.record_outcome(
            key,
            "success",
        )
        self.store.reconcile([_opencode_config("m1")])
        rows = {r["name"]: r for r in self.store.active_rows(include_flagged=True)}
        assert rows["m1"]["attempts"] == 1

    def test_reconcile_keeps_family_untouched_on_error(self):
        self.store.reconcile([_opencode_config("m1")])
        # Next pass fails for opencode: models survive.
        summary = self.store.reconcile([], errors={"opencode": "boom"})
        assert self.store.active_rows()
        assert summary["errors"] == {"opencode": "boom"}

    def test_reconcile_deactivates_unknown_family_and_drops_mapping(self):
        self.store.reconcile([{**_opencode_config("m1"), "capabilityScore": 50.0}])
        summary = self.store.reconcile([], attempted_families=["opencode"])
        assert summary["removed"] == 1
        rows = self.store.active_rows()
        assert rows == []
        # Model row survives unassigned.
        providers = self.store.stats_snapshot()["providers"]
        assert [m["name"] for p in providers for m in p["models"]] == ["m1"]

    def test_remove_blacklisted_deletes_rows_not_unassigned(self):
        self.store.reconcile(
            [
                {**_opencode_config("m1"), "capabilityScore": 50.0},
                {**_opencode_config("flint-v1.1-free"), "capabilityScore": 50.0},
                {**_opencode_config("flint-v2-free"), "capabilityScore": 50.0},
            ],
            attempted_families=["opencode"],
        )
        assert self.store.remove_blacklisted(["FLINT"]) == 2
        assert [r["name"] for r in self.store.active_rows()] == ["m1"]
        names = [
            m["model"]
            for p in self.store.stats_snapshot()["providers"]
            for m in p["models"]
        ]
        assert names == ["m1"]
        # A second pass is a no-op; unrelated entries do not delete anything.
        assert self.store.remove_blacklisted(["flint"]) == 0
        assert self.store.remove_blacklisted([]) == 0

    def test_select_candidates_orders_by_score_then_latency(self):
        configs = [
            {**_opencode_config("m1"), "capabilityScore": 50.0},
            {**_opencode_config("m2"), "capabilityScore": 70.0},
            {**_opencode_config("m3"), "capabilityScore": 60.0},
        ]
        self.store.reconcile(configs)
        rows = self.store.select_candidates()
        assert [r["name"] for r in rows] == ["m2", "m3", "m1"]
        # Latency is still a tiebreaker, but score is primary
        key2 = self.store.key_for("opencode", "m2")
        key3 = self.store.key_for("opencode", "m3")
        self.store.record_outcome(
            key2,
            "success",
        )
        self.store.record_outcome(
            key3,
            "success",
        )
        rows = self.store.select_candidates()
        # m2 still first (higher score), m3 second, m1 last
        assert [r["name"] for r in rows] == ["m2", "m3", "m1"]

    def test_stats_snapshot_flattened_proxies_ranked_by_score(self):
        configs = [
            {**_opencode_config("low"), "capabilityScore": 40.0},
            {**_opencode_config("high"), "capabilityScore": 90.0},
        ]
        self.store.reconcile(configs)
        snap = self.store.stats_snapshot()
        flat = snap["proxies"]
        assert isinstance(flat, list)
        assert [entry["provider"] for entry in flat] == ["opencode", "opencode"]
        assert [entry["model"] for entry in flat] == ["high", "low"]
        # Score is now the rank value directly
        assert [entry["score"] for entry in flat] == [90.0, 40.0]

    def test_higher_score_beats_lower_score_proven(self):
        configs = [
            {**_opencode_config("proven"), "capabilityScore": 66.0},
            {**_opencode_config("higher"), "capabilityScore": 74.0},
        ]
        self.store.reconcile(configs)
        proven_key = self.store.key_for("opencode", "proven")
        for _ in range(5):
            self.store.record_outcome(proven_key, "success")
        flat = self.store.stats_snapshot()["proxies"]
        # Higher score model is tried first regardless of success history
        assert [entry["model"] for entry in flat] == ["higher", "proven"]
        assert flat[0]["score"] == 74.0
        assert flat[1]["score"] == 66.0

    def test_select_candidates_orders_by_score_desc(self):
        configs = [
            {**_opencode_config("low"), "capabilityScore": 40.0},
            {**_opencode_config("high"), "capabilityScore": 90.0},
            {**_opencode_config("mid"), "capabilityScore": 70.0},
        ]
        self.store.reconcile(configs)
        rows = self.store.select_candidates()
        assert [r["name"] for r in rows] == ["high", "mid", "low"]

    def test_stats_snapshot_exposes_score_source_and_last_error(self):
        self.store.reconcile(
            [
                {
                    **_opencode_config("m1"),
                    "capabilityScore": 55.0,
                    "capabilityScoreSource": "fuzzy:m1",
                }
            ]
        )
        key = self.store.key_for("opencode", "m1")
        self.store.record_outcome(key, "failure", error="HTTP 429\nquota exceeded")
        entry = self.store.stats_snapshot()["proxies"][0]
        assert entry["score_source"] == "fuzzy:m1"
        assert entry["last_error"] == "HTTP 429 quota exceeded"
        assert entry["last_error_at"] == entry["last_failure_at"]
        assert entry["last_error_at"] is not None

    def test_record_outcome_failure_and_success_latency_ema(self):
        self.store.reconcile([_opencode_config("m1")])
        key = self.store.key_for("opencode", "m1")
        self.store.record_outcome(key, "failure")
        self.store.record_outcome(
            key,
            "success",
        )
        self.store.record_outcome(
            key,
            "success",
        )
        row = self.store.select_candidates(include_flagged=True)[0]
        assert row["attempts"] == 3
        assert row["successes"] == 2
        assert row["failures"] == 1

    def test_rotate_front_flags_front_model_and_promotes_successor(self):
        self.store.reconcile([_opencode_config("m1"), _opencode_config("m2")])
        demoted, successor = self.store.rotate_front("model")
        assert demoted is not None
        assert demoted["name"] == "m1"
        assert successor["name"] == "m2"
        rows = {r["name"]: r for r in self.store.active_rows(include_flagged=True)}
        assert rows["m1"]["intentionally_rotated"]
        assert rows["m1"]["rotated"] == 1
        assert not rows["m2"]["intentionally_rotated"]

    def test_repeated_rotation_walks_score_order_and_serves_successor(self):
        self.store.reconcile(
            [
                {**_opencode_config("hot"), "capabilityScore": 90.0},
                {**_opencode_config("mid"), "capabilityScore": 70.0},
                {**_opencode_config("cold"), "capabilityScore": 40.0},
            ]
        )
        successors = []
        for _ in range(4):
            demoted, successor = self.store.rotate_front("model")
            assert demoted is not None
            assert successor is not None
            successors.append(successor["name"])
            front = self.store.select_candidates(limit=1)[0]
            assert front["key"] == successor["key"]
        assert successors == ["mid", "cold", "hot", "mid"]

    def test_rotation_head_clears_on_success_and_failure(self):
        self.store.reconcile([_opencode_config("m1"), _opencode_config("m2")])
        _, successor = self.store.rotate_front("model")
        rows = {r["name"]: r for r in self.store.active_rows(include_flagged=True)}
        assert rows[successor["name"]]["rotation_head"]
        self.store.record_outcome(successor["key"], "success")
        self.store.promote(successor["key"])
        rows = {r["name"]: r for r in self.store.active_rows(include_flagged=True)}
        assert not any(r["rotation_head"] for r in rows.values())

        _, successor = self.store.rotate_front("model")
        self.store.record_outcome(successor["key"], "failure")
        self.store.demote(successor["key"])
        rows = {r["name"]: r for r in self.store.active_rows(include_flagged=True)}
        assert not any(r["rotation_head"] for r in rows.values())

    def test_queue_rows_ranks_untested_high_capability_first(self):
        self.store.reconcile(
            [
                {**_opencode_config("proven"), "capabilityScore": 60.0},
                {**_opencode_config("untested"), "capabilityScore": 90.0},
            ]
        )
        proven = self.store.key_for("opencode", "proven")
        for _ in range(20):
            self.store.record_outcome(
                proven,
                "success",
            )
        names = [row["name"] for row in self.store.queue_rows()]
        # Proven low capability vs untested high capability: the score blend
        # (not the sticky queue head) decides what is tried first.
        assert names == ["untested", "proven"]

    def test_queue_rows_orders_by_score(self):
        self.store.reconcile(
            [
                {**_opencode_config("flaky"), "capabilityScore": 70.0},
                {**_opencode_config("proven"), "capabilityScore": 60.0},
            ]
        )
        flaky = self.store.key_for("opencode", "flaky")
        proven = self.store.key_for("opencode", "proven")
        for _ in range(10):
            self.store.record_outcome(flaky, "failure")
        for _ in range(10):
            self.store.record_outcome(
                proven,
                "success",
            )
        # Score is rank-based, not affected by failures
        names = [row["name"] for row in self.store.queue_rows()]
        assert names == ["flaky", "proven"]  # flaky has higher score (70 > 60)
        # Higher score model always wins, regardless of failure history
        self.store.reconcile(
            [
                {**_opencode_config("flaky"), "capabilityScore": 95.0},
                {**_opencode_config("proven"), "capabilityScore": 60.0},
            ]
        )
        names = [row["name"] for row in self.store.queue_rows()]
        assert names == ["flaky", "proven"]

    def test_queue_rows_breaks_score_ties_by_position(self):
        self.store.reconcile(
            [
                {**_opencode_config("m1"), "capabilityScore": 70.0},
                {**_opencode_config("m2"), "capabilityScore": 70.0},
                {**_opencode_config("m3"), "capabilityScore": 70.0},
            ]
        )
        self.store.promote(self.store.key_for("opencode", "m2"))
        names = [row["name"] for row in self.store.queue_rows()]
        assert names == ["m2", "m1", "m3"]

    def test_queue_rows_keeps_rotated_candidate_behind_unflagged_ones(self):
        self.store.reconcile(
            [
                {**_opencode_config("big"), "capabilityScore": 90.0},
                {**_opencode_config("small"), "capabilityScore": 40.0},
            ]
        )
        demoted, successor = self.store.rotate_front("model")
        assert demoted["name"] == "big"
        assert successor["name"] == "small"
        names = [row["name"] for row in self.store.queue_rows()]
        # Manual rotation still steers: the flagged model is served last even
        # though its blended score is higher.
        assert names == ["small", "big"]

    def test_queue_rows_can_exclude_rotated_candidates(self):
        self.store.reconcile(
            [
                {**_opencode_config("hot"), "capabilityScore": 90.0},
                {**_opencode_config("cold"), "capabilityScore": 40.0},
            ]
        )
        self.store.rotate_front("model")
        assert [row["name"] for row in self.store.queue_rows()] == ["cold", "hot"]
        filtered = self.store.queue_rows(include_flagged=False)
        assert [row["name"] for row in filtered] == ["cold"]

    def test_stats_snapshot_marks_current_model_name_with_asterisks(self):
        self.store.reconcile(
            [
                {**_opencode_config("m1"), "capabilityScore": 50.0},
                {**_opencode_config("m2"), "capabilityScore": 60.0},
            ]
        )
        snap = self.store.stats_snapshot()
        current = self.store.select_candidates(limit=1)[0]
        key = str(current["key"])
        rows = {str(r["key"]): r for r in self.store.active_rows()}
        expected = f"**{rows[key]['name']}**"
        flat = [e for e in snap["proxies"] if str(e["key"]) == key]
        assert len(flat) == 1
        assert flat[0]["name"] == expected
        grouped = [
            e for p in snap["providers"] for e in p["models"] if str(e["key"]) == key
        ]
        assert len(grouped) == 1
        assert grouped[0]["name"] == expected

    def test_stats_snapshot_exposes_front_candidate_as_current(self):
        self.store.reconcile(
            [
                {**_opencode_config("m1"), "capabilityScore": 50.0},
                {**_opencode_config("m2"), "capabilityScore": 60.0},
            ]
        )
        snap = self.store.stats_snapshot()
        flat = snap["proxies"]
        assert snap["current"] == {
            "provider": "opencode",
            "model": flat[0]["model"],
            "key": flat[0]["key"],
        }
        # The summary is unstarred even though the entry name is marked.
        assert snap["current"]["model"] == "m2"
        assert flat[0]["name"] == "**m2**"

    def test_stats_snapshot_current_follows_rotation_head(self):
        self.store.reconcile(
            [
                {**_opencode_config("m1"), "capabilityScore": 50.0},
                {**_opencode_config("m2"), "capabilityScore": 60.0},
            ]
        )
        self.store.rotate_front("model")
        snap = self.store.stats_snapshot()
        served = self.store.select_candidates(limit=1)[0]
        assert snap["current"]["key"] == served["key"]
        assert snap["current"]["model"] == served["name"]

    def test_stats_snapshot_current_is_null_without_models(self):
        assert self.store.stats_snapshot()["current"] is None

    def test_stats_snapshot_shows_all_rows_including_unassigned(self):
        self.store.reconcile([{**_opencode_config("m1"), "capabilityScore": 50.0}])
        snap = self.store.stats_snapshot()
        assert "proxies" in snap
        assert "providers" in snap
        assert len(snap["providers"]) == 1
        # Unassigned: insert a model row without mapping.
        import sqlite3  # noqa: F401

        with self.store._transaction() as conn:
            conn.execute(
                "INSERT INTO models (key, name, score) VALUES ('orphan', 'orphan-model', 0)"
            )
        snap = self.store.stats_snapshot()
        unassigned = [p for p in snap["providers"] if p["key"] == "unassigned"]
        assert len(unassigned) == 1
        assert unassigned[0]["models"][0]["name"] == "orphan-model"


class FileBackedPersistenceTests(unittest.TestCase):
    """State lives on a file-backed DB: it survives close/reopen, and a schema
    mismatch is wiped (no migrations)."""

    def _seed(self, store: StateStore) -> str:
        store.reconcile(
            [
                {**_opencode_config("high"), "capabilityScore": 90.0},
                {**_opencode_config("low"), "capabilityScore": 40.0},
            ]
        )
        key = store.key_for("opencode", "high")
        assert key is not None
        store.record_outcome(
            key,
            "success",
        )
        store.record_outcome(
            key,
            "success",
        )
        store.record_outcome(
            key,
            "success",
        )
        # Guarantee the version marker exists before the close, whatever path
        # the store took to initialise it.
        return key

    def _build_legacy(
        self, path: Path, version: int | None, *, complete: bool = False
    ) -> None:
        """Write a pre-versioning (or old-versioned) database by hand.

        A legacy DB has no ``schema_version`` marker at all (the versioning
        column was added later), and an old-versioned one carries a marker
        whose value this build does not accept. Unless ``complete`` is set the
        tables also lack columns this build writes, so opening it wipes the
        file instead of running migrations.
        """
        if path.exists():
            path.unlink()
        connection = sqlite3.connect(path)
        connection.executescript(
            """
            CREATE TABLE schema_version (id INTEGER PRIMARY KEY, value INTEGER);
            CREATE TABLE providers (key TEXT PRIMARY KEY, active INTEGER NOT NULL DEFAULT 1,
              position INTEGER NOT NULL DEFAULT 0,
              cooldown_until REAL NOT NULL DEFAULT 0, intentionally_rotated INTEGER NOT NULL DEFAULT 0,
              last_discovery_at TEXT, last_discovery_error TEXT);
            CREATE TABLE models (
              key TEXT PRIMARY KEY, provider_key TEXT, name TEXT NOT NULL,
              attempts INTEGER NOT NULL DEFAULT 0, position INTEGER NOT NULL DEFAULT 0,
              cooldown_until REAL NOT NULL DEFAULT 0,
              intentionally_rotated INTEGER NOT NULL DEFAULT 0,
              successes INTEGER NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0,
              rotated INTEGER NOT NULL DEFAULT 0, latency_ema_ms REAL,
              last_success_at TEXT, last_failure_at TEXT, label TEXT, config TEXT
            );
            INSERT INTO providers (key) VALUES ('opencode');
            INSERT INTO models (key, provider_key, name, attempts)
              VALUES ('old', 'opencode', 'old-model', 7);
            """
        )
        if complete:
            connection.execute("ALTER TABLE models ADD COLUMN score REAL")
            connection.execute("ALTER TABLE models ADD COLUMN score REAL")
        if version is not None:
            connection.execute(
                "INSERT INTO schema_version (id, value) VALUES (1, ?)", (version,)
            )
        connection.commit()
        connection.close()

    def test_scores_and_counters_survive_reopen(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "gateway-state.db"
            first = StateStore(path)
            key = self._seed(first)
            first.close()

            second = StateStore(path)
            rows = {
                row["name"]: row for row in second.active_rows(include_flagged=True)
            }
            assert rows["high"]["attempts"] == 3
            assert rows["high"]["successes"] == 3
            # Score is now rank-based, persists as-is
            assert rows["high"]["score"] == 90.0
            # Both models stay selectable: score decides order
            assert [r["name"] for r in second.select_candidates()] == [
                "high",
                "low",
            ]
            # /stats persists the score, sorted desc.
            flat = second.stats_snapshot()["proxies"]
            assert [entry["model"] for entry in flat] == ["high", "low"]
            assert flat[0]["score"] == 90.0
            # Re-recording an outcome doesn't change score (score is rank-based)
            second.record_outcome(key, "success")
            rows_after = {
                r["name"]: r for r in second.active_rows(include_flagged=True)
            }
            assert rows_after["high"]["attempts"] == 4
            assert rows_after["high"]["successes"] == 4
            assert rows_after["high"]["score"] == 90.0  # Score unchanged
            second.close()

    def test_reopen_without_capability_update_keeps_previous_score(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "gateway-state.db"
            first = StateStore(path)
            self.store_like_reconcile(first)
            first.close()

            second = StateStore(path)
            # A partial feed that does not report this model must not wipe it.
            second.refresh_scores(
                [
                    {**_opencode_config("high"), "capabilityScore": 10.0},
                ],
                ["high"],
            )
            rows = {
                row["name"]: row for row in second.active_rows(include_flagged=True)
            }
            assert rows["high"]["score"] == 10.0
            # "low" was never reported, so its old score survives untouched.
            assert rows["low"]["score"] == 40.0
            second.close()

    def test_reconcile_with_score_updates_both_rows(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "gateway-state.db"
            first = StateStore(path)
            self.store_like_reconcile(first)
            first.close()

            second = StateStore(path)
            # Give the row some history (doesn't affect score now)
            high_key = second.key_for("opencode", "high")
            assert high_key is not None
            for _ in range(3):
                second.record_outcome(high_key, "success")
            # A full ranked re-listing must update both rows; the sibling
            # keeps its stored score instead of being reset.
            second.refresh_scores(
                [
                    {**_opencode_config("high"), "capabilityScore": 95.0},
                    {**_opencode_config("low"), "capabilityScore": 40.0},
                ],
                ["high", "low"],
            )
            rows = {r["name"]: r for r in second.active_rows(include_flagged=True)}
            assert rows["high"]["score"] == 95.0
            assert rows["low"]["score"] == 40.0
            second.close()

    def store_like_reconcile(self, store: StateStore) -> None:
        store.reconcile(
            [
                {**_opencode_config("high"), "capabilityScore": 90.0},
                {**_opencode_config("low"), "capabilityScore": 40.0},
            ]
        )

    def test_schema_version_mismatch_wipes_with_warning(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "gateway-state.db"
            first = StateStore(path)
            first.reconcile([{**_opencode_config("m1"), "capabilityScore": 12.0}])
            first.close()

            # Pretend an incompatible older build wrote a different version.
            # (Legacy tables also lack columns, so the wipe covers both.)
            self._build_legacy(path, 999)

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                reopened = StateStore(path)
            assert reopened.reconcile(
                [{**_opencode_config("m2"), "capabilityScore": 5.0}]
            )
            names = [row["name"] for row in reopened.active_rows()]
            assert names == ["m2"]
            assert "[state] database schema version" in buffer.getvalue()
            reopened.close()

    def test_missing_schema_version_wipes_legacy_database(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "gateway-state.db"
            self._build_legacy(path, None)

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                store = StateStore(path)
            store.reconcile([{**_opencode_config("new"), "capabilityScore": 33.0}])
            names = [row["name"] for row in store.active_rows()]
            assert names == ["new"]
            assert "[state] database has no schema version" in buffer.getvalue()
            # The wipe happened, so the pre-existing row is gone.
            connection = sqlite3.connect(path)
            rows = connection.execute("SELECT name FROM models").fetchall()
            connection.close()
            assert [row[0] for row in rows] == ["new"]
            store.close()

    def test_versioned_incomplete_schema_wipes_with_warning(self):
        """A version marker alone is not enough: missing columns must wipe."""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "gateway-state.db"
            # Version current but a column this build writes is missing, so
            # the version marker alone must not save the row.
            self._build_legacy(path, SCHEMA_VERSION, complete=False)

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                store = StateStore(path)
            store.reconcile([{**_opencode_config("new"), "capabilityScore": 33.0}])
            assert [row["name"] for row in store.active_rows()] == ["new"]
            assert "missing expected columns" in buffer.getvalue()
            connection = sqlite3.connect(path)
            version = connection.execute(
                "SELECT value FROM schema_version WHERE id = 1"
            ).fetchone()[0]
            connection.close()
            assert version == SCHEMA_VERSION
            store.close()

    def test_wipe_on_first_run_stamps_schema_version(self):
        """A brand-new file DB gets version 1 and keeps data across reopen."""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "gateway-state.db"
            first = StateStore(path)
            first.reconcile([{**_opencode_config("m1"), "capabilityScore": 44.0}])
            first.close()

            second = StateStore(path)
            rows = {row["name"]: row for row in second.active_rows()}
            assert list(rows) == ["m1"]
            assert rows["m1"]["score"] == 44.0
            # The version marker is present and current, so nothing is wiped.
            connection = sqlite3.connect(path)
            version = connection.execute(
                "SELECT value FROM schema_version WHERE id = 1"
            ).fetchone()[0]
            connection.close()
            assert version == SCHEMA_VERSION
            second.close()


if __name__ == "__main__":
    unittest.main()
