import unittest
from unittest import mock

from src.gateway.gateway_stats import GatewayStats


class GatewayStatsTests(unittest.TestCase):
    def test_snapshot_includes_known_providers(self):
        with mock.patch(
            "src.gateway.gateway_stats.utc_now_iso",
            return_value="2026-01-01T00:00:00Z",
        ):
            stats = GatewayStats(
                providers=[
                    {"name": "opencode-big-pickle", "model": "big-pickle"},
                    {"name": "middle-proxy", "model": "middle-model"},
                    {"name": "freepi-free-pi-model-one", "model": "model-one"},
                    {
                        "name": "freebuff-deepseek-v4-flash",
                        "model": "DeepSeek-V4.1-Flash",
                    },
                    {
                        "name": "freepi-free-pi-defense-model-two",
                        "model": "model-two",
                    },
                ],
            )
        snap = stats.snapshot()
        self.assertEqual(
            list(snap["proxies"].keys()),
            ["freebuff", "freepi", "middle-proxy", "opencode"],
        )  # all null last_used, stable by name
        self.assertEqual(snap["proxies"]["freebuff"][0]["model"], "DeepSeek-V4.1-Flash")
        self.assertEqual(snap["proxies"]["opencode"][0]["requests"]["total"], 0)
        self.assertEqual(len(snap["proxies"]["freepi"]), 2)
        self.assertEqual(
            {model["model"] for model in snap["proxies"]["freepi"]},
            {"model-one", "model-two"},
        )

    def test_snapshot_sorted_by_most_recent_proxy_then_model(self):
        clock = iter(
            [
                "2026-01-01T00:00:00Z",  # started
                "2026-01-01T00:01:00Z",
                "2026-01-01T00:02:00Z",
                "2026-01-01T00:03:00Z",
            ]
        )
        with mock.patch(
            "src.gateway.gateway_stats.utc_now_iso", side_effect=lambda: next(clock)
        ):
            stats = GatewayStats()

            stats.record_attempt("opencode-big-pickle", "big-pickle")
            stats.record_success("opencode-big-pickle", "big-pickle")

            stats.record_attempt("kilo-stealth/tinsel-alpha", "stealth/tinsel-alpha")
            stats.record_success("kilo-stealth/tinsel-alpha", "stealth/tinsel-alpha")

            stats.record_attempt("opencode-deepseek", "deepseek-v4.1-flash-free")
            stats.record_success("opencode-deepseek", "deepseek-v4.1-flash-free")

        snap = stats.snapshot()
        self.assertEqual(snap["started_at"], "2026-01-01T00:00:00Z")
        self.assertEqual(snap["last_used_at"], "2026-01-01T00:03:00Z")
        self.assertEqual(list(snap["proxies"].keys()), ["opencode", "kilo"])
        self.assertEqual(
            [m["model"] for m in snap["proxies"]["opencode"]],
            ["deepseek-v4.1-flash-free", "big-pickle"],
        )
        self.assertEqual(snap["proxies"]["kilo"][0]["model"], "stealth/tinsel-alpha")

    def test_failure_keeps_counts_but_not_last_used(self):
        clock = iter(["2026-01-01T00:00:00Z"])
        with mock.patch(
            "src.gateway.gateway_stats.utc_now_iso", side_effect=lambda: next(clock)
        ):
            stats = GatewayStats()

            stats.record_attempt("middle-proxy", "middle-model")
            stats.record_failure("middle-proxy", "middle-model")

        snap = stats.snapshot()
        self.assertIsNone(snap["last_used_at"])
        model = snap["proxies"]["middle-proxy"][0]
        self.assertIsNone(model["last_used_at"])
        self.assertEqual(model["requests"], {"total": 1, "succeeded": 0, "failed": 1})
        self.assertEqual(model["rotated"], 0)
        self.assertEqual(snap["totals"], {"total": 1, "succeeded": 0, "failed": 1})

    def test_record_rotated_increments_per_model_counter(self):
        stats = GatewayStats(
            providers=[
                {"name": "opencode-big-pickle", "model": "big-pickle"},
                {"name": "opencode-deepseek", "model": "deepseek-v4.1-flash-free"},
            ]
        )
        stats.record_rotated("opencode-big-pickle", "big-pickle")
        stats.record_rotated("opencode-big-pickle", "big-pickle")
        stats.record_attempt("freepi-free-pi-model-one", "model-one")
        stats.record_success("freepi-free-pi-model-one", "model-one")

        snap = stats.snapshot()
        models = {m["model"]: m for m in snap["proxies"]["opencode"]}
        self.assertEqual(models["big-pickle"]["rotated"], 2)
        self.assertEqual(models["deepseek-v4.1-flash-free"]["rotated"], 0)
        freepi = {m["model"]: m for m in snap["proxies"]["freepi"]}
        self.assertEqual(freepi["model-one"]["requests"]["succeeded"], 1)
        self.assertNotIn("rotated", snap["totals"])


if __name__ == "__main__":
    unittest.main()
