import json
import unittest
from http.client import HTTPConnection
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pytest

from tests.gateway_support import GatewayTestCase, wait_until


class GatewayHandlerTests(GatewayTestCase):
    def test_serves_without_client_auth_and_only_enabled_models(self):
        _, gateway_url = self.start_gateway(
            [{"baseUrl": "http://127.0.0.1:1/v1", "model": "unused"}],
            ["auto", "google/gemini-3.5-flash-lite"],
        )
        status, _, body = self.request(gateway_url + "/v1", "/models")
        assert status == 200
        result = json.loads(body)
        assert [model["id"] for model in result["data"]] == [
            "auto",
            "google/gemini-3.5-flash-lite",
        ]
        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "opencode/nemotron-free", "messages": []},
        )
        assert status == 400
        assert b"not enabled" in body

    def test_rejects_malformed_and_oversized_requests(self):
        _, gateway_url = self.start_gateway(
            [{"baseUrl": "http://127.0.0.1:1/v1", "model": "unused"}]
        )
        request = Request(  # noqa: S310 - test-only local HTTP
            gateway_url + "/v1/chat/completions",
            data=b"not-json",
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(HTTPError) as malformed:
            urlopen(request, timeout=5)  # noqa: S310 - test-only local HTTP
        assert malformed.value.code == 400
        host = urlsplit(gateway_url).hostname
        port = urlsplit(gateway_url).port
        connection = HTTPConnection(host, port, timeout=5)
        connection.putrequest("POST", "/v1/chat/completions")
        connection.putheader("Content-Type", "application/json")
        connection.putheader("Content-Length", str(20 * 1024 * 1024 + 1))
        connection.endheaders()
        too_large = connection.getresponse()
        assert too_large.status == 413
        connection.close()

    def test_healthz_reports_ok_and_unknown_routes_404(self):
        _, gateway_url = self.start_gateway(
            [{"baseUrl": "http://127.0.0.1:1/v1", "model": "unused"}]
        )

        status, _, body = self.request(gateway_url, "/healthz")
        assert (status, body) == (200, b"ok")

        status, _, body = self.request(gateway_url, "/v1/unknown")
        assert status == 404
        assert json.loads(body)["error"]["message"] == "Not found"

    def test_stats_endpoint_reports_usage_sorted_by_most_recent(self):
        def responder(body):
            assert body["model"] == "model-a"
            return {
                "status": 200,
                "headers": {"Content-Type": "application/json"},
                "body": b'{"ok":true}',
            }

        upstream_url, _ = self.start_upstream(responder)
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "opencode-model-a",
                    "baseUrl": upstream_url + "/v1",
                    "model": "model-a",
                },
                {
                    "name": "middle-proxy",
                    "baseUrl": "http://127.0.0.1:1/v1",
                    "model": "middle-model",
                },
            ]
        )

        status, _, _ = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {
                "model": "auto",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
            },
        )
        assert status == 200

        status, _, body = self.request(gateway_url, "/stats")
        assert status == 200
        stats = json.loads(body)
        assert "started_at" in stats
        assert "last_used_at" in stats
        flat = stats["proxies"]
        if isinstance(flat, list):
            model_stats = next(
                entry for entry in flat if entry.get("model") == "model-a"
            )
            assert model_stats["provider"] == "opencode"
            assert isinstance(model_stats["score"], (int, float))
            scores = [entry["score"] for entry in flat]
            assert scores == sorted(scores, reverse=True)
        else:
            assert next(iter(flat)) == "opencode"
            model_stats = flat["opencode"][0]
        assert model_stats["model"] == "model-a"
        assert model_stats["requests"]["succeeded"] == 1
        assert model_stats["last_used_at"] is not None

    def test_cooldown_endpoint_rotates_front_provider_and_increments_stats(self):
        first_url, _ = self.start_upstream(
            lambda _body: {"status": 200, "body": b'{"ok":"first"}'}
        )
        second_url, second = self.start_upstream(
            lambda _body: {"status": 200, "body": b'{"ok":"second"}'}
        )
        server, gateway_url = self.start_gateway(
            [
                {
                    "name": "opencode-first",
                    "providerFamily": "opencode",
                    "providerCooldownSeconds": 60,
                    "baseUrl": first_url + "/v1",
                    "model": "first-model",
                },
                {
                    "name": "opencode-second",
                    "providerFamily": "opencode",
                    "providerCooldownSeconds": 60,
                    "baseUrl": second_url + "/v1",
                    "model": "second-model",
                },
            ]
        )

        status, _, body = self.request(gateway_url, "/cooldown", {"scope": "model"})
        assert status == 200
        cooldown_info = json.loads(body)
        assert cooldown_info["cooled_down"]["model"] == "first-model"
        assert cooldown_info["next"]["model"] == "second-model"
        # Rotation is immediate: the successor is front before any request
        # succeeds, and the demoted model is flagged.
        snapshot = server.provider_snapshot()
        assert [p.model for p in snapshot] == ["second-model", "first-model"]
        assert snapshot[1].intentionally_rotated
        assert not snapshot[0].intentionally_rotated

        status, headers, resp_body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 200
        assert headers.get("X-Fallback-Provider") == "opencode-second"
        assert resp_body == b'{"ok":"second"}'
        assert len(second.calls) == 1

        status, _, stats_body = self.request(gateway_url, "/stats")
        assert status == 200
        stats = json.loads(stats_body)
        proxies = stats["proxies"]
        if isinstance(proxies, dict):
            by_model = {m["model"]: m for m in proxies["opencode"]}
        else:
            by_model = {m["model"]: m for m in proxies}
        assert by_model["first-model"]["rotated"] == 1
        assert by_model["second-model"]["requests"]["succeeded"] == 1
        # The successor's success lands the rotation: flags are cleared. The
        # flag is cleared after the response is relayed, so wait for it.
        assert wait_until(
            lambda: not any(p.intentionally_rotated for p in server.provider_snapshot())
        ), [(p.name, p.intentionally_rotated) for p in server.provider_snapshot()]

    def test_candidate_endpoint_reports_front_without_rotating(self):
        server, gateway_url = self.start_gateway(
            [
                {
                    "name": "opencode-first",
                    "providerFamily": "opencode",
                    "baseUrl": "http://127.0.0.1:1/v1",
                    "model": "first-model",
                },
                {
                    "name": "kilo-second",
                    "providerFamily": "kilo",
                    "baseUrl": "http://127.0.0.1:1/v1",
                    "model": "second-model",
                },
            ]
        )
        status, _, body = self.request(gateway_url, "/candidate")
        assert status == 200
        assert json.loads(body) == {
            "name": "opencode-first",
            "provider": "opencode",
            "model": "first-model",
        }
        assert server.front_candidate().model == "first-model"

        status, _, _ = self.request(gateway_url, "/cooldown", {"scope": "model"})
        assert status == 200
        status, _, body = self.request(gateway_url, "/candidate")
        assert status == 200
        assert json.loads(body)["model"] == "second-model"

        with server.providers_lock:
            server.store.reconcile([], attempted_families=["opencode", "kilo"])
        status, _, body = self.request(gateway_url, "/candidate")
        assert status == 404
        assert b"No providers configured" in body

    def test_cooldown_endpoint_handles_invalid_scope_and_empty_providers(self):
        _, gateway_url = self.start_gateway(
            [
                {
                    "name": "opencode-first",
                    "baseUrl": "http://127.0.0.1:1/v1",
                    "model": "m1",
                }
            ]
        )
        status, _, body = self.request(gateway_url, "/cooldown", {"scope": "invalid"})
        assert status == 400
        assert b"Invalid cooldown scope" in body

        server, empty_url = self.start_gateway(
            [
                {
                    "name": "opencode-first",
                    "baseUrl": "http://127.0.0.1:1/v1",
                    "model": "m1",
                }
            ]
        )
        with server.providers_lock:
            server.store.reconcile([], attempted_families=["opencode"])
        status, _, body = self.request(empty_url, "/cooldown", {"scope": "provider"})
        assert status == 400
        assert b"No providers configured" in body

    def test_cooldown_endpoint_is_noop_when_no_successor_available(self):
        server, gateway_url = self.start_gateway(
            [
                {
                    "name": "opencode-first",
                    "providerFamily": "opencode",
                    "providerCooldownSeconds": 60,
                    "baseUrl": "http://127.0.0.1:1/v1",
                    "model": "first-model",
                },
                {
                    "name": "opencode-second",
                    "providerFamily": "opencode",
                    "providerCooldownSeconds": 60,
                    "baseUrl": "http://127.0.0.1:1/v1",
                    "model": "second-model",
                },
            ]
        )
        # Provider scope would cool the whole family, so there is no
        # successor in another family: rotation is a no-op (twice), with
        # no state change and no rotated stat recorded.
        for _ in range(2):
            status, _, body = self.request(
                gateway_url, "/cooldown", {"scope": "provider"}
            )
            assert status == 200
            data = json.loads(body)
            assert data["cooled_down"] is None
            assert data["next"] is None

        assert [p.model for p in server.provider_snapshot()] == [
            "first-model",
            "second-model",
        ]
        assert not any(p.intentionally_rotated for p in server.provider_snapshot())
        assert not any(p.in_cooldown() for p in server.provider_snapshot())
        stats = server.store.stats_snapshot()
        proxies = stats["proxies"]
        if isinstance(proxies, dict):
            models = {m["model"]: m for m in proxies["opencode"]}
        else:
            models = {m["model"]: m for m in proxies}
        assert models["first-model"]["rotated"] == 0

    def test_repeated_cooldown_walks_the_list_without_intervening_request(self):
        server, gateway_url = self.start_gateway(
            [
                {
                    "name": f"p-{model}",
                    "providerCooldownSeconds": 60,
                    "baseUrl": "http://127.0.0.1:1/v1",
                    "model": model,
                }
                for model in ("m1", "m2", "m3")
            ]
        )

        status, _, body = self.request(gateway_url, "/cooldown", {})
        assert status == 200
        data = json.loads(body)
        # No scope in payload defaults to model rotation.
        assert data["cooled_down"]["model"] == "m1"
        assert data["next"]["model"] == "m2"

        status, _, body = self.request(gateway_url, "/cooldown", {})
        assert status == 200
        data = json.loads(body)
        assert data["cooled_down"]["model"] == "m2"
        assert data["next"]["model"] == "m3"

        snapshot = server.provider_snapshot()
        assert [p.model for p in snapshot] == ["m3", "m1", "m2"]
        by_model = {p.model: p for p in snapshot}
        # Only the candidate demoted by the latest rotation stays skipped; the
        # earlier one is released so fallback can still reach it. The demoted
        # candidate sits at the back so the next rotation cannot bounce to it.
        assert not by_model["m1"].intentionally_rotated
        assert by_model["m2"].intentionally_rotated
        assert not by_model["m3"].intentionally_rotated

    def test_manual_rotation_clears_successor_failure_cooldown(self):
        first_url, first = self.start_upstream(
            lambda _body: {"status": 200, "body": b'{"ok":"first"}'}
        )
        second_url, second = self.start_upstream(
            lambda _body: {"status": 200, "body": b'{"ok":"second"}'}
        )
        third_url, third = self.start_upstream(
            lambda _body: {"status": 200, "body": b'{"ok":"third"}'}
        )
        server, gateway_url = self.start_gateway(
            [
                {
                    "name": "opencode-first",
                    "providerFamily": "opencode",
                    "providerCooldownSeconds": 300,
                    "baseUrl": first_url + "/v1",
                    "model": "first-model",
                },
                {
                    "name": "freepi-second",
                    "providerFamily": "freepi",
                    "providerCooldownSeconds": 300,
                    "baseUrl": second_url + "/v1",
                    "model": "second-model",
                },
                {
                    "name": "kilo-third",
                    "providerFamily": "kilo",
                    "providerCooldownSeconds": 300,
                    "baseUrl": third_url + "/v1",
                    "model": "third-model",
                },
            ]
        )
        # The successor is still cooling from an earlier failure when the
        # user rotates to it; the manual rotation must win.
        server.provider_snapshot()[1].mark_cooldown("provider")

        status, _, _ = self.request(gateway_url, "/cooldown", {"scope": "model"})
        assert status == 200
        assert not server.provider_snapshot()[0].in_cooldown()

        status, headers, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 200
        assert headers.get("X-Fallback-Provider") == "freepi-second"
        assert body == b'{"ok":"second"}'
        assert len(first.calls) == 0
        assert len(second.calls) == 1
        assert len(third.calls) == 0

    def test_gateway_rotates_on_error_and_never_revives_rotated_model(self):
        first_url, first = self.start_upstream(
            lambda _body: {"status": 200, "body": b'{"ok":"first"}'}
        )
        second_url, second = self.start_upstream(
            lambda _body: {"status": 429, "body": b'{"error":"limited"}'}
        )
        third_url, third = self.start_upstream(
            lambda _body: {"status": 200, "body": b'{"ok":"third"}'}
        )
        server, gateway_url = self.start_gateway(
            [
                {
                    "name": "first",
                    "providerCooldownSeconds": 60,
                    "baseUrl": first_url + "/v1",
                    "model": "first-model",
                    "retryStatuses": [429],
                },
                {
                    "name": "second",
                    "providerCooldownSeconds": 60,
                    "baseUrl": second_url + "/v1",
                    "model": "second-model",
                    "retryStatuses": [429],
                },
                {
                    "name": "third",
                    "providerCooldownSeconds": 60,
                    "baseUrl": third_url + "/v1",
                    "model": "third-model",
                },
            ]
        )
        status, _, _ = self.request(gateway_url, "/cooldown", {"scope": "model"})
        assert status == 200

        status, headers, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        # The successor errored, so the gateway itself rotated onward to
        # the third candidate instead of reviving the rotated first model.
        assert status == 200
        assert headers.get("X-Fallback-Provider") == "third"
        assert body == b'{"ok":"third"}'
        assert len(first.calls) == 0
        assert len(second.calls) == 1
        assert len(third.calls) == 1
        # Promotion lands after the response was relayed to this client.
        assert wait_until(
            lambda: (
                server.provider_snapshot()[0].name == "third"
                and not any(p.intentionally_rotated for p in server.provider_snapshot())
            )
        ), [(p.name, p.intentionally_rotated) for p in server.provider_snapshot()]

    def test_all_candidates_failing_does_not_revive_rotated_model(self):
        urls = {}
        calls = {}
        for name in ("first", "second", "third"):
            url, upstream = self.start_upstream(
                lambda _body: {"status": 429, "body": b'{"error":"limited"}'}
            )
            urls[name] = url
            calls[name] = upstream
        server, gateway_url = self.start_gateway(
            [
                {
                    "name": name,
                    "providerCooldownSeconds": 60,
                    "baseUrl": urls[name] + "/v1",
                    "model": f"{name}-model",
                    "retryStatuses": [429],
                }
                for name in ("first", "second", "third")
            ]
        )
        status, _, _ = self.request(gateway_url, "/cooldown", {"scope": "model"})
        assert status == 200

        status, _headers, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 429
        # The gateway suppresses the upstream 429 body once every candidate is
        # exhausted; the client still sees the status but not the provider text.
        assert b"limited" not in body
        assert json.loads(body)["error"]["message"] == (
            "All providers are temporarily unavailable"
        )
        assert len(calls["first"].calls) == 0
        assert len(calls["second"].calls) == 1
        assert len(calls["third"].calls) == 1
        # Rotation has not landed (nobody succeeded), so first stays flagged
        # and a following ./cli next can walk on from the current front.
        by_name = {p.name: p for p in server.provider_snapshot()}
        assert by_name["first"].intentionally_rotated


if __name__ == "__main__":
    unittest.main()
