import unittest

from src.gateway.reasoning import (
    DEFAULT_MINIMUM_REASONING_EFFORT,
    ensure_minimum_reasoning_effort,
)
from tests.gateway_support import GatewayTestCase


class ReasoningTests(unittest.TestCase):
    def test_ensure_minimum_reasoning_effort_raises_low_values_only(self):
        for requested, expected in [
            (None, "medium"),
            ("none", "medium"),
            ("minimal", "medium"),
            ("LOW", "medium"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
        ]:
            with self.subTest(requested=requested):
                payload = {}
                if requested is not None:
                    payload["reasoning_effort"] = requested
                ensure_minimum_reasoning_effort(payload)
                assert payload["reasoning_effort"] == expected
        assert DEFAULT_MINIMUM_REASONING_EFFORT == "medium"


class ReasoningGatewayTests(GatewayTestCase):
    def test_enforces_minimum_medium_reasoning_effort_for_all_providers(self):
        first_url, first = self.start_upstream(
            lambda payload: {"status": 429, "body": b"limited"}
        )
        second_url, second = self.start_upstream(
            lambda payload: {"status": 200, "body": b"ok"}
        )
        server, gateway_url = self.start_gateway(
            [
                {
                    "name": "first",
                    "baseUrl": first_url + "/v1",
                    "model": "m1",
                    "retryStatuses": [429],
                    # A 429 now cools the provider down; disable it here so this
                    # test isolates reasoning-effort shaping on both providers.
                    "providerCooldownSeconds": 0,
                },
                {"name": "second", "baseUrl": second_url + "/v1", "model": "m2"},
            ]
        )
        # Keep deterministic order; this test validates payload shaping, not promotion.
        server.promote_provider = lambda index: None
        server.promote_adapter = lambda adapter: None
        server.demote_provider = lambda adapter: None

        for requested, expected in [
            (None, "medium"),
            ("none", "medium"),
            ("minimal", "medium"),
            ("LOW", "medium"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
        ]:
            seen_first = len(first.calls)
            seen_second = len(second.calls)
            payload = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
            if requested is not None:
                payload["reasoning_effort"] = requested
            status, _, _ = self.request(
                gateway_url + "/v1", "/chat/completions", payload
            )
            assert status == 200
            # Serving follows the blended score, so the 429 site is retried
            # only until it ranks below the healthy one; whatever was attempted
            # carries the shaped effort.
            attempts = first.calls[seen_first:] + second.calls[seen_second:]
            assert attempts
            assert all(call[1]["reasoning_effort"] == expected for call in attempts)


if __name__ == "__main__":
    unittest.main()
