import unittest

from src.gateway.state_store import StateStore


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

    def test_reconcile_stores_capability_score(self):
        self.store.reconcile([{**_opencode_config("m1"), "capabilityScore": 77.5}])
        row = self.store.active_rows()[0]
        assert row["capability_score"] == 77.5

    def test_reconcile_preserves_keys_stats_and_cooldowns(self):
        self.store.reconcile([_opencode_config("m1")])
        key = self.store.key_for("opencode", "m1")
        self.store.record_outcome(key, "success", latency_ms=10.0)
        self.store.cool_down(key, "model", 60)
        self.store.reconcile([_opencode_config("m1")])
        rows = {r["name"]: r for r in self.store.active_rows(include_flagged=True)}
        assert rows["m1"]["attempts"] == 1
        assert rows["m1"]["latency_samples"] == 1
        assert self.store.in_cooldown(key)

    def test_reconcile_keeps_family_untouched_on_error(self):
        self.store.reconcile([_opencode_config("m1")])
        # Next pass fails for opencode: models survive.
        summary = self.store.reconcile([], errors={"opencode": "boom"})
        assert self.store.active_rows()
        assert summary["errors"] == {"opencode": "boom"}

    def test_reconcile_deactivates_unknown_family_and_drops_mapping(self):
        self.store.reconcile([_opencode_config("m1")])
        summary = self.store.reconcile([], attempted_families=["opencode"])
        assert summary["removed"] == 1
        rows = self.store.active_rows()
        assert rows == []
        # Model row survives unassigned.
        providers = self.store.stats_snapshot()["providers"]
        assert [m["name"] for p in providers for m in p["models"]] == ["m1"]

    def test_select_candidates_orders_by_success_ratio_then_latency(self):
        configs = [
            _opencode_config("m1"),
            _opencode_config("m2"),
            _opencode_config("m3"),
        ]
        self.store.reconcile(configs)
        rows = self.store.select_candidates()
        assert [r["name"] for r in rows] == ["m1", "m2", "m3"]
        key1 = self.store.key_for("opencode", "m1")
        key2 = self.store.key_for("opencode", "m2")
        self.store.key_for("opencode", "m3")
        self.store.record_outcome(key1, "success", latency_ms=100.0)
        self.store.record_outcome(key1, "success", latency_ms=200.0)
        self.store.record_outcome(key1, "success", latency_ms=300.0)
        self.store.record_outcome(key2, "success", latency_ms=1.0)
        self.store.record_outcome(key2, "success", latency_ms=2.0)
        self.store.record_outcome(key2, "success", latency_ms=3.0)
        rows = self.store.select_candidates()
        assert [r["name"] for r in rows] == ["m2", "m1", "m3"]

    def test_stats_snapshot_flattened_proxies_ranked_by_capability_score(self):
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
        # Blended score: 70% capability + 30% smoothed success (prior 0.5).
        assert [entry["score"] for entry in flat] == [78.0, 43.0]
        assert flat[0]["capability_score"] == 90.0

    def test_select_candidates_prefers_higher_capability_score_when_tied(self):
        configs = [
            {**_opencode_config("low"), "capabilityScore": 40.0},
            {**_opencode_config("high"), "capabilityScore": 90.0},
            {**_opencode_config("mid"), "capabilityScore": 70.0},
        ]
        self.store.reconcile(configs)
        rows = self.store.select_candidates()
        assert [r["name"] for r in rows] == ["high", "mid", "low"]

    def test_record_outcome_failure_and_success_latency_ema(self):
        self.store.reconcile([_opencode_config("m1")])
        key = self.store.key_for("opencode", "m1")
        self.store.record_outcome(key, "failure")
        self.store.record_outcome(key, "success", latency_ms=50.0)
        self.store.record_outcome(key, "success", latency_ms=70.0)
        row = self.store.select_candidates(include_cooling=True, include_flagged=True)[
            0
        ]
        assert row["attempts"] == 3
        assert row["successes"] == 2
        assert row["failures"] == 1
        assert row["latency_samples"] == 2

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

    def test_stats_snapshot_shows_all_rows_including_unassigned(self):
        self.store.reconcile([_opencode_config("m1")])
        snap = self.store.stats_snapshot()
        assert "proxies" in snap
        assert "providers" in snap
        assert len(snap["providers"]) == 1
        # Unassigned: insert a model row without mapping.
        import sqlite3  # noqa: F401

        with self.store._transaction() as conn:
            conn.execute(
                "INSERT INTO models (key, name) VALUES ('orphan', 'orphan-model')"
            )
        snap = self.store.stats_snapshot()
        unassigned = [p for p in snap["providers"] if p["key"] == "unassigned"]
        assert len(unassigned) == 1
        assert unassigned[0]["models"][0]["name"] == "orphan-model"


if __name__ == "__main__":
    unittest.main()
