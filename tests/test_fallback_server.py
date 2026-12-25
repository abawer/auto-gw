import stat
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from src.gateway.fallback_server import FallbackServer
from src.providers.adapter import ProviderAdapter
from tests.gateway_support import GatewayTestCase


class FallbackServerTests(GatewayTestCase):
    def test_headless_opencode_kills_hanging_cli_on_stderr_quota_error_and_falls_back(
        self,
    ):
        with TemporaryDirectory() as directory:
            fake_cli = Path(directory) / "opencode"
            fake_cli.write_text(
                f"#!{sys.executable}\n"
                "import sys, time\n"
                "sys.stderr.write('timestamp=2026-12-06T14:36:28Z level=ERROR run=1 "
                'message="stream error" small=false agent=build '
                'error.error="AI_APICallError: Free usage limit reached."\\n\')\n'
                "sys.stderr.flush()\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            fake_cli.chmod(fake_cli.stat().st_mode | stat.S_IEXEC)

            backup_url, backup = self.start_upstream(
                lambda payload: {
                    "status": 200,
                    "body": b'{"choices":[{"message":{"role":"assistant","content":"from-backup"}}]}',
                }
            )
            server, gateway_url = self.start_gateway(
                [
                    {
                        "name": "opencode-big-pickle",
                        "model": "big-pickle",
                        "opencodeHeadless": True,
                        "opencodeCommand": str(fake_cli),
                        "headlessTimeoutSeconds": 30,
                        "headlessCooldownSeconds": 60,
                        "retryStatuses": [429, 502, 503],
                        "retryOnNetworkError": True,
                    },
                    {
                        "name": "opencode-second",
                        "model": "second-free",
                        "opencodeHeadless": True,
                        "opencodeCommand": str(fake_cli),
                        "headlessTimeoutSeconds": 30,
                        "headlessCooldownSeconds": 60,
                        "retryStatuses": [429, 502, 503],
                        "retryOnNetworkError": True,
                    },
                    {
                        "name": "google-native",
                        "baseUrl": backup_url + "/v1",
                        "model": "gemini-3.5-flash-lite",
                    },
                ]
            )
            started = time.monotonic()
            status, headers, body = self.request(
                gateway_url + "/v1",
                "/chat/completions",
                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            elapsed = time.monotonic() - started
            assert status == 200
            assert headers.get("X-Fallback-Provider") == "google-native"
            assert b"from-backup" in body
            assert elapsed < 5.0
            assert len(backup.calls) == 1
            # Promotion happens on the handler thread after the response is
            # relayed, so the client can observe the pre-promotion order.
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if server.provider_snapshot()[0].name == "google-native":
                    break
                time.sleep(0.05)
            # The errored big-pickle was demoted to the back by the gateway
            # itself before google-native was promoted to the front.
            assert [p.name for p in server.provider_snapshot()] == [
                "google-native",
                "opencode-second",
                "opencode-big-pickle",
            ]
            assert server.provider_snapshot()[1].in_cooldown()
            assert server.provider_snapshot()[2].in_cooldown()

    def test_http_429_cools_down_whole_provider_family_and_skips_siblings(self):
        # Both kilo models share one upstream in this test via the same URL;
        # distinguish calls by the model sent in the body instead.
        seen_models = []

        def kilo_respond(payload):
            seen_models.append(payload.get("model"))
            if payload.get("model") == "m1":
                return {"status": 429, "body": b'{"error":"rate limit"}'}
            return {"status": 200, "body": b'{"ok":"sibling"}'}

        kilo_url, _ = self.start_upstream(kilo_respond)
        backup_url, backup = self.start_upstream(
            lambda payload: {"status": 200, "body": b'{"ok":"backup"}'}
        )
        server, gateway_url = self.start_gateway(
            [
                {
                    "name": "kilo-m1",
                    "providerFamily": "kilo",
                    "providerCooldownSeconds": 60,
                    "baseUrl": kilo_url + "/v1",
                    "model": "m1",
                    "retryStatuses": [429],
                },
                {
                    "name": "kilo-m2",
                    "providerFamily": "kilo",
                    "providerCooldownSeconds": 60,
                    "baseUrl": kilo_url + "/v1",
                    "model": "m2",
                    "retryStatuses": [429],
                },
                {
                    "name": "backup",
                    "baseUrl": backup_url + "/v1",
                    "model": "backup-model",
                },
            ]
        )
        status, headers, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 200
        assert headers.get("X-Fallback-Provider") == "backup"
        # Sibling model under the same provider family was never attempted.
        assert seen_models == ["m1"]
        assert len(backup.calls) == 1
        candidates = {c.name: c for c in server.provider_snapshot()}
        assert candidates["kilo-m1"].provider is candidates["kilo-m2"].provider
        assert candidates["kilo-m1"].in_cooldown()
        assert candidates["kilo-m2"].in_cooldown()

    def test_http_404_cools_down_only_that_model_sibling_still_tried(self):
        seen_models = []

        def kilo_respond(payload):
            seen_models.append(payload.get("model"))
            if payload.get("model") == "m1":
                return {"status": 404, "body": b'{"error":"model not found"}'}
            return {"status": 200, "body": b'{"ok":"sibling"}'}

        kilo_url, _ = self.start_upstream(kilo_respond)
        backup_url, backup = self.start_upstream(
            lambda payload: {"status": 200, "body": b'{"ok":"backup"}'}
        )
        server, gateway_url = self.start_gateway(
            [
                {
                    "name": "kilo-m1",
                    "providerFamily": "kilo",
                    "providerCooldownSeconds": 60,
                    "baseUrl": kilo_url + "/v1",
                    "model": "m1",
                    "retryStatuses": [404],
                },
                {
                    "name": "kilo-m2",
                    "providerFamily": "kilo",
                    "providerCooldownSeconds": 60,
                    "baseUrl": kilo_url + "/v1",
                    "model": "m2",
                    "retryStatuses": [404],
                },
                {
                    "name": "backup",
                    "baseUrl": backup_url + "/v1",
                    "model": "backup-model",
                },
            ]
        )
        status, headers, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 200
        assert headers.get("X-Fallback-Provider") == "kilo-m2"
        assert seen_models == ["m1", "m2"]
        assert len(backup.calls) == 0
        candidates = {c.name: c for c in server.provider_snapshot()}
        assert candidates["kilo-m1"].in_cooldown()
        assert not candidates["kilo-m2"].in_cooldown()

    def test_http_503_cools_down_only_that_model_sibling_still_tried(self):
        seen_models = []

        def kilo_respond(payload):
            seen_models.append(payload.get("model"))
            if payload.get("model") == "m1":
                return {"status": 503, "body": b'{"error":"upstream 503"}'}
            return {"status": 200, "body": b'{"ok":"sibling"}'}

        kilo_url, _ = self.start_upstream(kilo_respond)
        backup_url, backup = self.start_upstream(
            lambda payload: {"status": 200, "body": b'{"ok":"backup"}'}
        )
        server, gateway_url = self.start_gateway(
            [
                {
                    "name": "kilo-m1",
                    "providerFamily": "kilo",
                    "providerCooldownSeconds": 60,
                    "baseUrl": kilo_url + "/v1",
                    "model": "m1",
                    "retryStatuses": [503],
                },
                {
                    "name": "kilo-m2",
                    "providerFamily": "kilo",
                    "providerCooldownSeconds": 60,
                    "baseUrl": kilo_url + "/v1",
                    "model": "m2",
                    "retryStatuses": [503],
                },
                {
                    "name": "backup",
                    "baseUrl": backup_url + "/v1",
                    "model": "backup-model",
                },
            ]
        )
        status, headers, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 200
        assert headers.get("X-Fallback-Provider") == "kilo-m2"
        assert seen_models == ["m1", "m2"]
        assert len(backup.calls) == 0
        candidates = {c.name: c for c in server.provider_snapshot()}
        assert candidates["kilo-m1"].in_cooldown()
        assert not candidates["kilo-m2"].in_cooldown()

    def _freebuff_fallthrough(self, status):
        freebuff_url, freebuff = self.start_upstream(
            lambda payload: {"status": status, "body": b""}
        )
        backup_url, backup = self.start_upstream(
            lambda payload: {"status": 200, "body": b'{"ok":"backup"}'}
        )
        server, gateway_url = self.start_gateway(
            [
                {
                    "name": "freebuff",
                    "providerFamily": "freebuff",
                    "providerCooldownSeconds": 60,
                    "baseUrl": freebuff_url + "/v1",
                    "model": "Solar-Mini-4.5",
                    "retryStatuses": [403, 409, 429, 502, 503],
                },
                {
                    "name": "backup",
                    "baseUrl": backup_url + "/v1",
                    "model": "backup-model",
                },
            ]
        )
        received, headers, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        candidates = {c.name: c for c in server.provider_snapshot()}
        return {
            "status": received,
            "served_by": headers.get("X-Fallback-Provider"),
            "body": body,
            "freebuff_calls": len(freebuff.calls),
            "backup_calls": len(backup.calls),
            "freebuff_cooled": candidates["freebuff"].in_cooldown(),
        }

    def test_freebuff_403_falls_through_instead_of_ending_the_chain(self):
        result = self._freebuff_fallthrough(403)
        assert result["status"] == 200
        assert result["served_by"] == "backup"
        assert b"backup" in result["body"]
        assert result["freebuff_calls"] == 1
        assert result["backup_calls"] == 1
        assert result["freebuff_cooled"]

    def test_freebuff_409_falls_through_instead_of_ending_the_chain(self):
        result = self._freebuff_fallthrough(409)
        assert result["status"] == 200
        assert result["served_by"] == "backup"
        assert result["freebuff_calls"] == 1
        assert result["backup_calls"] == 1
        assert result["freebuff_cooled"]

    def test_headless_budget_skips_remaining_headless_models_for_fallback(self):
        with TemporaryDirectory() as directory:
            fake_cli = Path(directory) / "opencode"
            fake_cli.write_text(
                f"#!{sys.executable}\nimport time\ntime.sleep(5)\n",
                encoding="utf-8",
            )
            fake_cli.chmod(fake_cli.stat().st_mode | stat.S_IEXEC)

            backup_url, backup = self.start_upstream(
                lambda payload: {"status": 200, "body": b'{"ok":"backup"}'}
            )
            server = FallbackServer(
                ("127.0.0.1", 0),
                [
                    {
                        "name": "opencode-1",
                        "model": "m1",
                        "opencodeHeadless": True,
                        "opencodeCommand": str(fake_cli),
                        "headlessTimeoutSeconds": 0.25,
                        "retryStatuses": [429, 502, 503],
                        "retryOnNetworkError": True,
                    },
                    {
                        "name": "opencode-2",
                        "model": "m2",
                        "opencodeHeadless": True,
                        "opencodeCommand": str(fake_cli),
                        "headlessTimeoutSeconds": 0.25,
                        "retryStatuses": [429, 502, 503],
                        "retryOnNetworkError": True,
                    },
                    {
                        "name": "google-native",
                        "baseUrl": backup_url + "/v1",
                        "model": "gemini-3.5-flash-lite",
                    },
                ],
            )
            server.headless_budget_seconds = 0.2
            gateway_url = self.start_server(server)
            started = time.monotonic()
            status, headers, body = self.request(
                gateway_url + "/v1",
                "/chat/completions",
                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            elapsed = time.monotonic() - started
            assert status == 200
            assert headers.get("X-Fallback-Provider") == "google-native"
            assert body == b'{"ok":"backup"}'
            assert elapsed < 2.0
            assert len(backup.calls) == 1

    def test_headless_budget_skips_remaining_codex_models_for_fallback(self):
        with TemporaryDirectory() as directory:
            fake_cli = Path(directory) / "codex"
            fake_cli.write_text(
                f"#!{sys.executable}\nimport time\ntime.sleep(5)\n",
                encoding="utf-8",
            )
            fake_cli.chmod(fake_cli.stat().st_mode | stat.S_IEXEC)

            backup_url, backup = self.start_upstream(
                lambda payload: {"status": 200, "body": b'{"ok":"backup"}'}
            )
            server = FallbackServer(
                ("127.0.0.1", 0),
                [
                    {
                        "name": "codex-gpt-6-luna",
                        "model": "gpt-6-luna",
                        "codexHeadless": True,
                        "codexCommand": str(fake_cli),
                        "headlessTimeoutSeconds": 0.25,
                        "retryStatuses": [429, 502, 503],
                        "retryOnNetworkError": True,
                    },
                    {
                        "name": "codex-gpt-5-6-luna",
                        "model": "gpt-5.6-luna",
                        "codexHeadless": True,
                        "codexCommand": str(fake_cli),
                        "headlessTimeoutSeconds": 0.25,
                        "retryStatuses": [429, 502, 503],
                        "retryOnNetworkError": True,
                    },
                    {
                        "name": "google-native",
                        "baseUrl": backup_url + "/v1",
                        "model": "gemini-3.5-flash-lite",
                    },
                ],
            )
            server.headless_budget_seconds = 0.2
            gateway_url = self.start_server(server)
            started = time.monotonic()
            status, headers, body = self.request(
                gateway_url + "/v1",
                "/chat/completions",
                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            elapsed = time.monotonic() - started
            assert status == 200
            assert headers.get("X-Fallback-Provider") == "google-native"
            assert body == b'{"ok":"backup"}'
            assert elapsed < 2.0
            assert len(backup.calls) == 1

    def test_promotes_successful_provider_to_front_for_subsequent_requests(self):
        calls = []

        def limited(payload):
            calls.append("limited")
            return {"status": 429, "body": b'{"error":"limited"}'}

        def healthy(payload):
            calls.append("healthy")
            return {"status": 200, "body": b'{"ok":true}'}

        limited_url, _ = self.start_upstream(limited)
        healthy_url, _ = self.start_upstream(healthy)
        server, gateway_url = self.start_gateway(
            [
                {
                    "name": "limited",
                    "baseUrl": limited_url + "/v1",
                    "model": "m1",
                    "retryStatuses": [429],
                },
                {"name": "healthy", "baseUrl": healthy_url + "/v1", "model": "m2"},
            ]
        )

        for _ in range(2):
            status, headers, body = self.request(
                gateway_url + "/v1",
                "/chat/completions",
                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert status == 200
            assert headers.get("X-Fallback-Provider") == "healthy"
            assert body == b'{"ok":true}'

        assert calls == ["limited", "healthy", "healthy"]
        assert [provider.name for provider in server.provider_snapshot()] == [
            "healthy",
            "limited",
        ]

    def test_provider_promotion_is_thread_safe_under_concurrency(self):
        def a(payload):
            return {"status": 200, "body": b'{"ok":"a"}'}

        def b(payload):
            return {"status": 200, "body": b'{"ok":"b"}'}

        a_url, _ = self.start_upstream(a)
        b_url, _ = self.start_upstream(b)
        server, gateway_url = self.start_gateway(
            [
                {"name": "a", "baseUrl": a_url + "/v1", "model": "m1"},
                {"name": "b", "baseUrl": b_url + "/v1", "model": "m2"},
            ]
        )

        results = []
        lock = threading.Lock()

        def worker():
            status, headers, _ = self.request(
                gateway_url + "/v1",
                "/chat/completions",
                {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            with lock:
                results.append((status, headers.get("X-Fallback-Provider")))

        threads = [threading.Thread(target=worker) for _ in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        assert len(results) == 12
        assert all(status == 200 for status, _ in results)
        assert all(name in {"a", "b"} for _, name in results)
        snapshot = server.provider_snapshot()
        assert len(snapshot) == 2
        assert sorted(provider.name for provider in snapshot) == ["a", "b"]
        assert snapshot[0].name in {"a", "b"}

    def test_server_holds_adapter_instances_not_raw_dicts(self):
        providers = [
            {"name": "p1", "baseUrl": "http://127.0.0.1:1/v1", "model": "m1"},
            {"name": "p2", "baseUrl": "http://127.0.0.1:2/v1", "model": "m2"},
        ]
        server = FallbackServer(("127.0.0.1", 0), providers, ["auto"])
        try:
            snapshot = server.provider_snapshot()
            assert len(snapshot) == 2
            assert all(isinstance(p, ProviderAdapter) for p in snapshot)
            assert [p.name for p in snapshot] == ["p1", "p2"]
            assert all(hasattr(p, "execute") for p in snapshot)
        finally:
            server.server_close()

    def test_request_tries_the_highest_scored_model_not_the_queue_head(self):
        low_url, low = self.start_upstream(
            lambda _payload: {"status": 200, "body": b'{"ok":"low"}'}
        )
        high_url, high = self.start_upstream(
            lambda _payload: {"status": 200, "body": b'{"ok":"high"}'}
        )
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "opencode-low",
                    "baseUrl": low_url + "/v1",
                    "model": "low",
                    "capabilityScore": 40.0,
                },
                {
                    "name": "opencode-high",
                    "baseUrl": high_url + "/v1",
                    "model": "high",
                    "capabilityScore": 90.0,
                },
            ]
        )
        status, headers, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 200
        assert body == b'{"ok":"high"}'
        # The first entry in the queue is not sticky: the blended score decides
        # which model a request tries first.
        assert headers.get("X-Fallback-Provider") == "opencode-high"
        assert len(high.calls) == 1
        assert len(low.calls) == 0

    def test_serving_order_follows_recorded_outcomes(self):
        providers = [
            {
                "name": f"opencode-{model}",
                "baseUrl": "http://127.0.0.1:1/v1",
                "model": model,
                "capabilityScore": score,
            }
            for model, score in (("good", 60.0), ("bad", 70.0))
        ]
        server = FallbackServer(("127.0.0.1", 0), providers, ["auto"])
        try:
            assert [p.model for p in server.provider_snapshot()] == ["bad", "good"]
            bad = server.provider_snapshot()[0]
            for _ in range(20):
                server.record_outcome(bad, "failure")
            # The failing model sinks below the proven one on its own counters.
            assert [p.model for p in server.provider_snapshot()] == ["good", "bad"]
        finally:
            server.server_close()

    def test_rotation_still_advances_after_a_fully_failed_request(self):
        providers = [
            {
                "name": f"p-{model}",
                "providerCooldownSeconds": 60,
                "baseUrl": "http://127.0.0.1:1/v1",
                "model": model,
            }
            for model in ("a", "b", "c", "d")
        ]
        server = FallbackServer(("127.0.0.1", 0), providers, ["auto"])
        try:
            server.rotate_front("model")
            server.rotate_front("model")
            # Simulate one request in which every candidate failed: each is
            # demoted to the back and left in a failure cooldown.
            for adapter in server.provider_snapshot():
                server.demote_provider(adapter)
                adapter.mark_cooldown("provider")

            demoted, successor = server.rotate_front("model")

            assert demoted is not None
            assert successor is not None
            # Only the latest rotation is skipped, and it stays behind the
            # active candidates so it can never become the front again.
            flagged = [p for p in server.provider_snapshot() if p.intentionally_rotated]
            assert len(flagged) == 1
            assert server.provider_snapshot()[0] is not flagged[0]
        finally:
            server.server_close()

    def test_model_rotation_walks_siblings_then_moves_to_next_provider(self):
        providers = [
            {
                "name": f"opencode-{model}",
                "providerFamily": "opencode",
                "baseUrl": "http://127.0.0.1:1/v1",
                "model": model,
            }
            for model in ("a", "b")
        ]
        providers.append(
            {
                "name": "kilo-c",
                "providerFamily": "kilo",
                "baseUrl": "http://127.0.0.1:2/v1",
                "model": "c",
            }
        )
        server = FallbackServer(("127.0.0.1", 0), providers, ["auto"])
        try:
            demoted, successor = server.rotate_front("model")
            assert (demoted.name, successor.name) == ("opencode-a", "opencode-b")
            # An intervening successful request clears the rotation flag;
            # rotation must still move forward, not bounce back to opencode-a.
            server.promote_adapter(successor)

            demoted, successor = server.rotate_front("model")
            # Only once the opencode family is exhausted does rotation reach
            # the next provider's model in queue order.
            assert (demoted.name, successor.name) == ("opencode-b", "kilo-c")
        finally:
            server.server_close()

    def test_model_rotation_between_family_siblings_after_success(self):
        providers = [
            {
                "name": f"opencode-{model}",
                "providerFamily": "opencode",
                "baseUrl": "http://127.0.0.1:1/v1",
                "model": model,
            }
            for model in ("a", "b", "c")
        ]
        server = FallbackServer(("127.0.0.1", 0), providers, ["auto"])
        try:
            _, successor = server.rotate_front("model")
            assert successor.name == "opencode-b"
            server.promote_adapter(successor)

            _, successor = server.rotate_front("model")

            assert successor.name == "opencode-c"
        finally:
            server.server_close()

    def test_rejects_empty_provider_or_model_lists(self):
        with pytest.raises(ValueError, match="Provider list is required"):
            FallbackServer(("127.0.0.1", 0), [])
        with pytest.raises(ValueError, match="valid gateway model"):
            FallbackServer(
                ("127.0.0.1", 0),
                [{"baseUrl": "http://127.0.0.1:1/v1"}],
                [],
            )


if __name__ == "__main__":
    unittest.main()
