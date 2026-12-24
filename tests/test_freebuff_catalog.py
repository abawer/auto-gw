import json
import unittest
from unittest import mock
from urllib.error import URLError

import pytest

from src.providers.freebuff import (
    discover_freebuff_free_models,
    fetch_freebuff_models,
    filter_freebuff_free_models,
)

CATALOG = [
    {"id": "deepseek/deepseek-v4-flash", "pool": "daily", "available": True},
    {"id": "mimo/mimo-v2.5", "pool": "daily", "available": True},
    {"id": "z-ai/glm-5.2", "pool": "referral", "available": True},
    {"id": "anthropic/claude-fable-5", "pool": "limited_offer"},
    {"id": "helper-model", "pool": "helper"},
    {"id": "openai/gpt-5.6-luna", "pool": "premium", "available": True},
    {"id": "premium-flag", "pool": "daily", "premium": True},
    {"id": "unavailable-model", "pool": "daily", "available": False},
    {"id": "hidden-free", "isFree": False},
    {"id": "bad id", "pool": "daily"},
    {"id": "deepseek/deepseek-v4-flash", "pool": "daily"},
    None,
]


class FreebuffCatalogTests(unittest.TestCase):
    def test_keeps_free_models_in_catalog_order(self):
        assert filter_freebuff_free_models(CATALOG) == [
            "deepseek/deepseek-v4-flash",
            "mimo/mimo-v2.5",
            "z-ai/glm-5.2",
            "anthropic/claude-fable-5",
            "helper-model",
        ]

    def test_filters_blacklisted_models(self):
        assert filter_freebuff_free_models(CATALOG, ["mimo", "glm"]) == [
            "deepseek/deepseek-v4-flash",
            "anthropic/claude-fable-5",
            "helper-model",
        ]

    def test_accepts_models_payload(self):
        assert filter_freebuff_free_models(
            {"data": [{"id": "deepseek/deepseek-v4-flash", "pool": "daily"}]}
        ) == ["deepseek/deepseek-v4-flash"]
        assert filter_freebuff_free_models(None) == []

    def test_fetches_catalog_with_bearer_key(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = json.dumps({"data": CATALOG}).encode()

        with mock.patch(
            "src.providers.freebuff.urlopen", return_value=response
        ) as open_url:
            entries = fetch_freebuff_models("http://127.0.0.1:8787/v1", "sk-test")

        assert len(entries) == len(CATALOG)
        request = open_url.call_args.args[0]
        assert request.full_url == "http://127.0.0.1:8787/v1/models"
        assert request.get_header("Authorization") == "Bearer sk-test"

    def test_discovery_fetches_and_filters_the_catalog(self):
        with mock.patch(
            "src.providers.freebuff.fetch_freebuff_models", return_value=CATALOG
        ) as fetch:
            models = discover_freebuff_free_models(
                "http://127.0.0.1:8787/v1",
                "sk-test",
                ["glm"],
                timeout=3,
            )

        fetch.assert_called_once_with("http://127.0.0.1:8787/v1", "sk-test", timeout=3)
        assert models == [
            "deepseek/deepseek-v4-flash",
            "mimo/mimo-v2.5",
            "anthropic/claude-fable-5",
            "helper-model",
        ]

    def test_discovery_surfaces_fetch_failures(self):
        with (
            mock.patch(
                "src.providers.freebuff.urlopen",
                side_effect=URLError("offline"),
            ),
            pytest.raises(RuntimeError, match="Unable to fetch Freebuff model catalog"),
        ):
            discover_freebuff_free_models("http://127.0.0.1:8787/v1", "sk-test")


if __name__ == "__main__":
    unittest.main()
