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
                    "name": "g4f",
                    "baseUrl": "http://127.0.0.1:1/v1",
                    "model": "gemini-3.8-flash",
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


if __name__ == "__main__":
    unittest.main()
