import json
import unittest
from http.client import HTTPConnection
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from tests.gateway_support import GatewayTestCase


class GatewayHandlerTests(GatewayTestCase):
    def test_serves_without_client_auth_and_only_enabled_models(self):
        _, gateway_url = self.start_gateway(
            [{"baseUrl": "http://127.0.0.1:1/v1", "model": "unused"}],
            ["auto", "google/gemini-3.5-flash-lite"],
        )
        status, _, body = self.request(gateway_url + "/v1", "/models")
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertEqual(
            [model["id"] for model in result["data"]],
            ["auto", "google/gemini-3.5-flash-lite"],
        )
        status, _, body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "opencode/nemotron-free", "messages": []},
        )
        self.assertEqual(status, 400)
        self.assertIn(b"not enabled", body)

    def test_rejects_malformed_and_oversized_requests(self):
        _, gateway_url = self.start_gateway(
            [{"baseUrl": "http://127.0.0.1:1/v1", "model": "unused"}]
        )
        request = Request(
            gateway_url + "/v1/chat/completions",
            data=b"not-json",
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(HTTPError) as malformed:
            urlopen(request, timeout=5)
        self.assertEqual(malformed.exception.code, 400)
        host = urlsplit(gateway_url).hostname
        port = urlsplit(gateway_url).port
        connection = HTTPConnection(host, port, timeout=5)
        connection.putrequest("POST", "/v1/chat/completions")
        connection.putheader("Content-Type", "application/json")
        connection.putheader("Content-Length", str(20 * 1024 * 1024 + 1))
        connection.endheaders()
        too_large = connection.getresponse()
        self.assertEqual(too_large.status, 413)
        connection.close()

    def test_healthz_reports_ok_and_unknown_routes_404(self):
        _, gateway_url = self.start_gateway(
            [{"baseUrl": "http://127.0.0.1:1/v1", "model": "unused"}]
        )

        status, _, body = self.request(gateway_url, "/healthz")
        self.assertEqual((status, body), (200, b"ok"))

        status, _, body = self.request(gateway_url, "/v1/unknown")
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body)["error"]["message"], "Not found")

    def test_stats_endpoint_reports_usage_sorted_by_most_recent(self):
        def responder(body):
            self.assertEqual(body["model"], "model-a")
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
        self.assertEqual(status, 200)

        status, _, body = self.request(gateway_url, "/stats")
        self.assertEqual(status, 200)
        stats = json.loads(body)
        self.assertIn("started_at", stats)
        self.assertIn("last_used_at", stats)
        self.assertEqual(list(stats["proxies"].keys())[0], "opencode")
        model_stats = stats["proxies"]["opencode"][0]
        self.assertEqual(model_stats["model"], "model-a")
        self.assertEqual(model_stats["requests"]["succeeded"], 1)
        self.assertIsNotNone(model_stats["last_used_at"])

    def test_cooldown_endpoint_rotates_front_provider_and_increments_stats(self):
        first_url, _ = self.start_upstream(
            lambda _body: {"status": 200, "body": b'{"ok":"first"}'}
        )
        second_url, second = self.start_upstream(
            lambda _body: {"status": 200, "body": b'{"ok":"second"}'}
        )
        _, gateway_url = self.start_gateway(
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
        self.assertEqual(status, 200)
        cooldown_info = json.loads(body)
        self.assertEqual(cooldown_info["cooled_down"]["model"], "first-model")
        self.assertEqual(cooldown_info["next"]["model"], "second-model")

        status, headers, resp_body = self.request(
            gateway_url + "/v1",
            "/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("X-Fallback-Provider"), "opencode-second")
        self.assertEqual(resp_body, b'{"ok":"second"}')
        self.assertEqual(len(second.calls), 1)

        status, _, stats_body = self.request(gateway_url, "/stats")
        self.assertEqual(status, 200)
        stats = json.loads(stats_body)
        by_model = {m["model"]: m for m in stats["proxies"]["opencode"]}
        self.assertEqual(by_model["first-model"]["rotated"], 1)
        self.assertEqual(by_model["second-model"]["requests"]["succeeded"], 1)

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
        self.assertEqual(status, 400)
        self.assertIn(b"Invalid cooldown scope", body)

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
            server.providers.clear()
        status, _, body = self.request(empty_url, "/cooldown", {"scope": "provider"})
        self.assertEqual(status, 400)
        self.assertIn(b"No providers configured", body)

    def test_cooldown_endpoint_returns_none_next_when_all_others_in_cooldown(self):
        _, gateway_url = self.start_gateway(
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
        status, _, _ = self.request(gateway_url, "/cooldown", {"scope": "provider"})
        self.assertEqual(status, 200)

        status, _, body = self.request(gateway_url, "/cooldown", {"scope": "provider"})
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["cooled_down"]["model"], "first-model")
        self.assertIsNone(data["next"])


if __name__ == "__main__":
    unittest.main()
