import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.config import (
    configured_models,
    configured_open_code_models,
    configured_providers,
    read_blacklist,
)


class ConfigTests(unittest.TestCase):
    def test_reads_blacklist_and_filters_open_code_model_families(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "blacklist.json"
            path.write_text(json.dumps({"models": ["Nemotron"]}))
            self.assertEqual(
                read_blacklist(path),
                {"models": ["nemotron"]},
            )
        self.assertEqual(
            configured_open_code_models(
                "deepseek-v4.1-flash-free,nemotron-3.5-lightning-free,Big-Pickle",
                "nemotron",
            ),
            ["deepseek-v4.1-flash-free", "Big-Pickle"],
        )
        with self.assertRaisesRegex(ValueError, "valid model IDs"):
            configured_open_code_models("big-pickle,big-pickle", ["nemotron"])

    def test_orders_open_code_candidates_before_native_and_proxy_providers(self):
        environ = {
            "OPENCODE_API_KEY": "test-opencode-key",
            "GEMINI_API_KEY": "test-gemini-key",
            "FREEBUFF_API_KEY": "test-freebuff-key",
            "OPENCODE_MODELS": "big-pickle,nemotron-test",
        }
        providers = configured_providers(
            {"models": ["nemotron"]},
            environ,
        )
        self.assertEqual(
            [provider["name"] for provider in providers],
            [
                "opencode-big-pickle",
                "google-native",
                "gemini-proxy",
                "g4f",
                "freebuff",
            ],
        )
        self.assertEqual(
            providers[0]["baseUrl"],
            "https://opencode.ai/inference/openai/v1",
        )
        self.assertEqual(providers[0]["apiKey"], "test-opencode-key")
        self.assertTrue(providers[0]["forwardOpenCodeSession"])
        self.assertFalse(providers[0]["opencodeHeadless"])
        self.assertTrue(providers[1]["addMissingGoogleThoughtSignatures"])
        self.assertIn(400, providers[0]["retryStatuses"])
        self.assertIn(402, providers[0]["retryStatuses"])
        provider_urls = {
            provider["name"]: provider["baseUrl"]
            for provider in providers
            if provider["name"] in {"gemini-proxy", "g4f", "freebuff"}
        }
        self.assertEqual(
            provider_urls,
            {
                "gemini-proxy": "http://127.0.0.1:8085/v1",
                "g4f": "http://127.0.0.1:1337/v1",
                "freebuff": "http://127.0.0.1:8787/v1",
            },
        )
        for provider in providers:
            self.assertTrue(provider.get("retryOnNetworkError"))
            self.assertIn(502, provider.get("retryStatuses", []))
            self.assertIn(503, provider.get("retryStatuses", []))
        self.assertEqual(configured_models("auto"), ["auto"])

    def test_uses_headless_opencode_mode_when_api_key_is_missing(self):
        environ = {
            "GEMINI_API_KEY": "test-gemini-key",
            "FREEBUFF_API_KEY": "test-freebuff-key",
            "OPENCODE_MODELS": "big-pickle",
        }
        providers = configured_providers({"models": []}, environ)
        self.assertTrue(providers[0]["opencodeHeadless"])
        self.assertNotIn("apiKey", providers[0])

    def test_rejects_invalid_gateway_model_lists(self):
        for configured in ("", "auto,auto", "bad model", "x" * 129):
            with self.subTest(configured=configured):
                with self.assertRaisesRegex(ValueError, "unique model IDs"):
                    configured_models(configured)


if __name__ == "__main__":
    unittest.main()
