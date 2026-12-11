import json
import unittest
from unittest import mock
from urllib.error import URLError

from src.providers.kilo import (
    discover_kilo_free_models,
    fetch_kilo_models,
    filter_kilo_free_models,
)

CATALOG = [
    {
        "id": "kilo-auto/free",
        "isFree": True,
        "supported_parameters": ["tools", "max_tokens"],
    },
    {
        "id": "openrouter/free",
        "isFree": True,
        "supported_parameters": ["tools", "max_tokens"],
    },
    {
        "id": "nvidia/nemotron-3.5-lightning:free",
        "isFree": True,
        "supported_parameters": ["tools", "max_tokens"],
    },
    {
        "id": "particle-ai/particle-1:free",
        "isFree": True,
        "supported_parameters": ["tools", "max_tokens"],
    },
    {
        "id": "google/gemma-4-31b-it:free",
        "isFree": True,
        "supported_parameters": ["tools", "max_tokens"],
    },
    {
        "id": "scaledown/toolcall:free",
        "isFree": True,
        "supported_parameters": ["tools", "tool_choice"],
    },
    {
        "id": "no-tools:free",
        "isFree": True,
        "supported_parameters": ["max_tokens"],
    },
    {
        "id": "suffix/only:free",
        "isFree": False,
        "supported_parameters": ["tools", "max_tokens"],
    },
    {
        "id": "paid/model",
        "isFree": False,
        "supported_parameters": ["tools", "max_tokens"],
    },
    {
        "id": "particle-ai/particle-1:free",
        "isFree": True,
        "supported_parameters": ["tools", "max_tokens"],
    },
]


class KiloCatalogTests(unittest.TestCase):
    def test_keeps_free_tool_capable_models_in_catalog_order(self):
        self.assertEqual(
            filter_kilo_free_models(CATALOG),
            [
                "nvidia/nemotron-3.5-lightning:free",
                "particle-ai/particle-1:free",
                "google/gemma-4-31b-it:free",
                "suffix/only:free",
            ],
        )

    def test_filters_blacklisted_and_router_models(self):
        self.assertEqual(
            filter_kilo_free_models(CATALOG, ["nemotron"]),
            [
                "particle-ai/particle-1:free",
                "google/gemma-4-31b-it:free",
                "suffix/only:free",
            ],
        )
        self.assertEqual(
            filter_kilo_free_models(CATALOG, ["nvidia/nemotron", "particle"]),
            [
                "google/gemma-4-31b-it:free",
                "suffix/only:free",
            ],
        )

    def test_excludes_tools_only_and_non_tool_models(self):
        selected = filter_kilo_free_models(CATALOG)
        self.assertNotIn("scaledown/toolcall:free", selected)
        self.assertNotIn("no-tools:free", selected)

    def test_accepts_a_models_payload_and_ignores_invalid_entries(self):
        self.assertEqual(
            filter_kilo_free_models(
                {
                    "data": [
                        None,
                        {"id": ""},
                        {
                            "id": "particle-ai/particle-1:free",
                            "isFree": True,
                            "supported_parameters": ["tools", "max_tokens"],
                        },
                    ]
                }
            ),
            ["particle-ai/particle-1:free"],
        )
        self.assertEqual(filter_kilo_free_models(None), [])

    def test_fetches_the_public_model_catalog_without_authorization(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = json.dumps({"data": CATALOG}).encode()

        with mock.patch(
            "src.providers.kilo.urlopen", return_value=response
        ) as open_url:
            entries = fetch_kilo_models("https://kilo.test/api/v1")

        self.assertEqual(len(entries), len(CATALOG))
        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, "https://kilo.test/api/v1/models")
        self.assertIsNone(request.get_header("Authorization"))

    def test_discovery_fetches_and_filters_the_catalog(self):
        with mock.patch(
            "src.providers.kilo.fetch_kilo_models", return_value=CATALOG
        ) as fetch:
            models = discover_kilo_free_models(
                base_url="https://kilo.test/api/v1",
                exclusions=["nemotron"],
                timeout=3,
            )

        fetch.assert_called_once_with("https://kilo.test/api/v1", 3)
        self.assertEqual(
            models,
            [
                "particle-ai/particle-1:free",
                "google/gemma-4-31b-it:free",
                "suffix/only:free",
            ],
        )

    def test_discovery_surfaces_fetch_failures(self):
        with mock.patch(
            "src.providers.kilo.urlopen",
            side_effect=URLError("offline"),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "Unable to fetch Kilo model catalog"
            ):
                discover_kilo_free_models("https://kilo.test/api/v1")


if __name__ == "__main__":
    unittest.main()
