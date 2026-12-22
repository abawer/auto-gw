import json
import unittest
from unittest import mock
from urllib.error import URLError

from src.providers.opencode import (
    discover_opencode_free_models,
    fetch_opencode_models,
    filter_opencode_free_models,
)


def _model(model_id, *, type="chat", price=0, tools=True):
    return {
        "id": model_id,
        "type": type,
        "cost": {
            "text": {
                "input": {"price": price},
                "output": {"price": price},
            }
        },
        "capabilities": {"tools": {"supported": tools}},
    }


CATALOG = [
    _model("big-pickle"),
    _model("paid-model", price=1),
    _model("image-model", type="image"),
    _model("no-tools-free", tools=False),
    _model("nemotron-free"),
    _model("big-pickle"),
    {
        "id": "flag-free",
        "type": "chat",
        "isFree": True,
        "capabilities": {"tools": {"supported": True}},
    },
    {"id": "bad id!", "type": "chat", "isFree": True},
    None,
]


class OpenCodeCatalogTests(unittest.TestCase):
    def test_keeps_free_chat_tool_capable_models_in_catalog_order(self):
        self.assertEqual(
            filter_opencode_free_models(CATALOG),
            ["big-pickle", "nemotron-free", "flag-free"],
        )

    def test_filters_blacklisted_models(self):
        self.assertEqual(
            filter_opencode_free_models(CATALOG, ["nemotron"]),
            ["big-pickle", "flag-free"],
        )

    def test_accepts_models_payload(self):
        self.assertEqual(
            filter_opencode_free_models({"data": [_model("free-one")]}),
            ["free-one"],
        )
        self.assertEqual(filter_opencode_free_models(None), [])

    def test_fetches_catalog_without_authorization_by_default(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = json.dumps({"data": CATALOG}).encode()

        with mock.patch(
            "src.providers.opencode.urlopen", return_value=response
        ) as open_url:
            entries = fetch_opencode_models("https://opencode.test/v1")

        self.assertEqual(len(entries), len(CATALOG))
        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, "https://opencode.test/v1/models")
        self.assertIsNone(request.get_header("Authorization"))

    def test_fetches_catalog_with_bearer_key_when_configured(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = json.dumps({"data": CATALOG}).encode()

        with mock.patch(
            "src.providers.opencode.urlopen", return_value=response
        ) as open_url:
            fetch_opencode_models("https://opencode.test/v1", api_key="sk-test")

        request = open_url.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer sk-test")

    def test_discovery_fetches_and_filters_the_catalog(self):
        with mock.patch(
            "src.providers.opencode.fetch_opencode_models", return_value=CATALOG
        ) as fetch:
            models = discover_opencode_free_models(
                "https://opencode.test/v1",
                ["nemotron"],
                api_key="sk-test",
                timeout=3,
            )

        fetch.assert_called_once_with(
            "https://opencode.test/v1", api_key="sk-test", timeout=3
        )
        self.assertEqual(models, ["big-pickle", "flag-free"])

    def test_discovery_surfaces_fetch_failures(self):
        with mock.patch(
            "src.providers.opencode.urlopen",
            side_effect=URLError("offline"),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "Unable to fetch OpenCode model catalog"
            ):
                discover_opencode_free_models("https://opencode.test/v1")


if __name__ == "__main__":
    unittest.main()
