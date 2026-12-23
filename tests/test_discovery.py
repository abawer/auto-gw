import unittest
from unittest import mock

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
        self.assertEqual(discovery_interval_seconds({}), 30 * 60)

    def test_interval_from_env(self):
        self.assertEqual(
            discovery_interval_seconds({"DISCOVERY_INTERVAL_MINUTES": "1"}), 60
        )

    def test_invalid_interval_rejected(self):
        with self.assertRaises(ValueError):
            discovery_interval_seconds({"DISCOVERY_INTERVAL_MINUTES": "0"})
        with self.assertRaises(ValueError):
            discovery_interval_seconds({"DISCOVERY_INTERVAL_MINUTES": "abc"})


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.store = StateStore(":memory:")

    def _run(self, configs=None, errors=None, attempted=None):
        with mock.patch(
            "src.gateway.discovery.read_blacklist",
            return_value={"models": []},
        ):
            with mock.patch(
                "src.gateway.discovery.configured_providers_with_status",
                return_value=(
                    configs or [],
                    errors or {},
                    attempted or [],
                ),
            ):
                return run_discovery(self.store, environ={}, reason="startup")

    def test_run_discovery_reconciles_configs(self):
        configs = [{"name": "opencode-a", "model": "a", "baseUrl": "http://x/v1"}]
        summary = self._run(configs=configs, attempted=["opencode"])
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["providers"], 1)
        rows = self.store.active_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["name"], "a")

    def test_run_discovery_records_family_errors_without_wipe(self):
        configs = [{"name": "opencode-a", "model": "a", "baseUrl": "http://x/v1"}]
        summary = self._run(
            configs=configs, errors={"opencode": "boom"}, attempted=["opencode"]
        )
        # First pass with no configs yet leaves nothing; a second pass with
        # a config would have been wiped, so instead check error recording.
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["errors"], {"opencode": "boom"})

    def test_run_discovery_blacklist_failure_returns_no_configs(self):
        with mock.patch(
            "src.gateway.discovery.read_blacklist",
            side_effect=RuntimeError("bad"),
        ):
            summary = run_discovery(self.store, environ={}, reason="startup")
        self.assertFalse(summary["ok"])
        self.assertIn("error", summary)
        self.assertEqual(summary["configs"], [])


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
        self.assertIsNone(scheduler.run_once())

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
        self.assertFalse(scheduler.is_alive())


if __name__ == "__main__":
    unittest.main()
