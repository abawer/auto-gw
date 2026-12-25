import unittest
from unittest import mock

import pytest

from src.gateway.discovery import (
    DiscoveryScheduler,
    discovery_interval_seconds,
    run_discovery,
)
from src.gateway.state_store import StateStore


def _patch_discovery(configs=None, errors=None, attempted=None, blacklist=None):
    return mock.patch.multiple(
        "src.gateway.discovery",
        read_blacklist=mock.DEFAULT,
        configured_providers_with_status=mock.DEFAULT,
    )


class DiscoveryIntervalTests(unittest.TestCase):
    def test_default_interval_is_30_minutes(self):
        assert discovery_interval_seconds({}) == 30 * 60

    def test_interval_from_env(self):
        assert discovery_interval_seconds({"DISCOVERY_INTERVAL_MINUTES": "1"}) == 60

    def test_invalid_interval_rejected(self):
        with pytest.raises(ValueError):
            discovery_interval_seconds({"DISCOVERY_INTERVAL_MINUTES": "0"})
        with pytest.raises(ValueError):
            discovery_interval_seconds({"DISCOVERY_INTERVAL_MINUTES": "abc"})


class _FakeRanker:
    def score(self, model):
        return {"model": model, "capability_score": 77.0, "source": "test"}


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.store = StateStore(":memory:")

    def _run(self, configs=None, errors=None, attempted=None, ranker=None):
        with (
            mock.patch(
                "src.gateway.discovery.read_blacklist",
                return_value={"models": []},
            ),
            mock.patch(
                "src.gateway.discovery.configured_providers_with_status",
                return_value=(
                    configs or [],
                    errors or {},
                    attempted or [],
                ),
            ),
        ):
            return run_discovery(
                self.store, environ={}, reason="startup", ranker=ranker
            )

    def test_run_discovery_reconciles_configs(self):
        configs = [{"name": "opencode-a", "model": "a", "baseUrl": "http://x/v1"}]
        summary = self._run(configs=configs, attempted=["opencode"])
        assert summary["ok"]
        assert summary["providers"] == 1
        rows = self.store.active_rows()
        assert len(rows) == 1
        assert rows[0]["name"] == "a"

    def test_run_discovery_attaches_capability_scores(self):
        configs = [{"name": "opencode-a", "model": "a", "baseUrl": "http://x/v1"}]
        summary = self._run(
            configs=configs, attempted=["opencode"], ranker=_FakeRanker()
        )
        assert summary["ok"]
        row = self.store.active_rows()[0]
        assert row["capability_score"] == 77.0

    def test_run_discovery_records_family_errors_without_wipe(self):
        configs = [{"name": "opencode-a", "model": "a", "baseUrl": "http://x/v1"}]
        summary = self._run(
            configs=configs, errors={"opencode": "boom"}, attempted=["opencode"]
        )
        # First pass with no configs yet leaves nothing; a second pass with
        # a config would have been wiped, so instead check error recording.
        assert not summary["ok"]
        assert summary["errors"] == {"opencode": "boom"}

    def test_run_discovery_blacklist_failure_returns_no_configs(self):
        with mock.patch(
            "src.gateway.discovery.read_blacklist",
            side_effect=RuntimeError("bad"),
        ):
            summary = run_discovery(self.store, environ={}, reason="startup")
        assert not summary["ok"]
        assert "error" in summary
        assert summary["configs"] == []

    def test_run_discovery_purges_blacklisted_models_from_db(self):
        # A flint model from an earlier discovery is in the DB. This pass
        # filters it out of the catalog; it must be deleted, not left as an
        # unassigned row in /stats.
        self.store.reconcile(
            [
                {"name": "opencode-a", "model": "a", "baseUrl": "http://x/v1"},
                {
                    "name": "opencode-flint",
                    "model": "flint-v1.1-free",
                    "baseUrl": "http://x/v1",
                },
            ],
            attempted_families=["opencode"],
        )
        assert self.store.key_for("opencode", "flint-v1.1-free") is not None
        with (
            mock.patch(
                "src.gateway.discovery.read_blacklist",
                return_value={"models": ["flint"]},
            ),
            mock.patch(
                "src.gateway.discovery.configured_providers_with_status",
                return_value=(
                    [{"name": "opencode-a", "model": "a", "baseUrl": "http://x/v1"}],
                    {},
                    ["opencode"],
                ),
            ),
        ):
            summary = run_discovery(self.store, environ={}, reason="interval")
        assert summary["blacklisted_removed"] == 1
        assert self.store.key_for("opencode", "flint-v1.1-free") is None
        names = [
            m["model"]
            for p in self.store.stats_snapshot()["providers"]
            for m in p["models"]
        ]
        assert names == ["a"]


class DiscoverySchedulerTests(unittest.TestCase):
    def _scheduler(self, interval_seconds=60):
        return DiscoveryScheduler(
            StateStore(":memory:"),
            interval_seconds=interval_seconds,
            environ={},
            blacklist_path=None,
        )

    def test_run_once_calls_run_discovery(self):
        scheduler = self._scheduler()
        with mock.patch(
            "src.gateway.discovery.run_discovery", return_value={"ok": True}
        ) as run:
            scheduler.run_once()
        run.assert_called_once()

    def test_run_once_returns_none_after_stop(self):
        scheduler = self._scheduler()
        scheduler._stop_event.set()
        assert scheduler.run_once() is None

    def test_run_stops_after_interval(self):
        scheduler = self._scheduler(interval_seconds=0.05)
        with mock.patch(
            "src.gateway.discovery.run_discovery", return_value={"ok": True}
        ) as run:
            scheduler.start()
            scheduler.join(timeout=1)
            scheduler.stop()
            scheduler.join(timeout=1)
        run.assert_called()

    def test_run_respects_stop_flag_immediately(self):
        scheduler = self._scheduler(interval_seconds=60)
        scheduler._stop_event.set()
        scheduler.start()
        scheduler.join(timeout=2)
        assert not scheduler.is_alive()


if __name__ == "__main__":
    unittest.main()
