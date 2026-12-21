import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from src.ops.config import (
    configured_blacklist,
    configured_models,
    configured_open_code_models,
    configured_providers,
    discover_freepi_free_models,
    fetch_freepi_catalog,
    read_blacklist,
)
from src.providers.kilo import filter_kilo_free_models

KILO_CATALOG = [
    {
        "id": "kilo-auto/free",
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
]


def _environ(**extra):
    values = {
        "OPENCODE_API_KEY": "test-opencode-key",
        "GEMINI_API_KEY": "test-gemini-key",
        "FREEBUFF_API_KEY": "test-freebuff-key",
        "OPENCODE_MODELS": "big-pickle,nemotron-test",
    }
    values.update(extra)
    return values


class FreePiDiscoveryTests(unittest.TestCase):
    def _agent_dir(self, root: Path) -> Path:
        (root / "credentials.json").write_text(
            json.dumps({"token": "test-token"}), encoding="utf-8"
        )
        return root

    def test_fetch_freepi_catalog_uses_agent_token(self) -> None:
        with TemporaryDirectory() as directory:
            root = self._agent_dir(Path(directory))
            captured = {}

            def fake_fetch(url, headers, timeout=10.0):
                captured["url"] = url
                captured["headers"] = headers
                return {"models": [{"id": "model-one", "free": True}]}

            with mock.patch("src.ops.config._fetch_json", side_effect=fake_fetch):
                models = fetch_freepi_catalog(root, base_url="https://api.example.com")
            self.assertEqual(captured["url"], "https://api.example.com/client-version")
            self.assertEqual(captured["headers"]["authorization"], "Bearer test-token")
            self.assertEqual(models, [{"id": "model-one", "free": True}])

    def test_discover_freepi_free_models_filters_to_free(self) -> None:
        catalog = [
            {"id": "free-one", "free": True},
            {"id": "free-allowance", "access": "free"},
            {"id": "free-unlimited", "access": "free_unlimited"},
            {"id": "premium", "access": "premium_only"},
            {"id": "not-free", "free": False},
            {"id": "unavailable", "free": True, "unavailable": True},
            {"id": "defense-free", "free": True, "section": "defense"},
            {"id": "bad id!", "free": True},
        ]
        with TemporaryDirectory() as directory:
            root = self._agent_dir(Path(directory))
            with mock.patch(
                "src.ops.config.fetch_freepi_catalog", return_value=catalog
            ):
                self.assertEqual(
                    discover_freepi_free_models(root),
                    [
                        ("free-pi", "free-one"),
                        ("free-pi", "free-allowance"),
                        ("free-pi", "free-unlimited"),
                        ("free-pi-defense", "defense-free"),
                    ],
                )

    def test_discover_freepi_free_models_respects_blacklist(self) -> None:
        catalog = [
            {"id": "gemma-4-26b-a4b-it", "free": True},
            {"id": "gemma-4-31b-it", "free": True},
        ]
        with TemporaryDirectory() as directory:
            root = self._agent_dir(Path(directory))
            with mock.patch(
                "src.ops.config.fetch_freepi_catalog", return_value=catalog
            ):
                self.assertEqual(
                    discover_freepi_free_models(root, ["26b"]),
                    [("free-pi", "gemma-4-31b-it")],
                )

    def test_discover_freepi_free_models_requires_credentials(self) -> None:
        with TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                discover_freepi_free_models(Path(directory))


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

    def test_blacklist_accepts_provider_scoped_entries(self):
        self.assertEqual(
            configured_blacklist({"models": ["NVIDIA/Nemotron", "lfm-3-1.7b"]}),
            {"models": ["nvidia/nemotron", "lfm-3-1.7b"]},
        )

    def test_freepi_is_enabled_by_default(self):
        with TemporaryDirectory() as directory:
            with (
                mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
                mock.patch("src.ops.config.codex_signed_in", return_value=False),
            ):
                providers = configured_providers(
                    {"models": []},
                    _environ(
                        FREEPI_AGENT_DIR=directory,
                        FREEPI_MODELS="free-pi:particle",
                    ),
                )
        names = [provider["name"] for provider in providers]
        self.assertIn("freepi-free-pi-particle", names)

    def test_orders_open_code_and_kilo_candidates_before_native_and_proxy_providers(
        self,
    ):
        with (
            mock.patch(
                "src.ops.config.discover_kilo_free_models",
                side_effect=lambda base_url, exclusions: filter_kilo_free_models(
                    KILO_CATALOG, exclusions
                ),
            ),
            mock.patch("src.ops.config.codex_signed_in", return_value=True),
            mock.patch(
                "src.ops.config.discover_codex_models",
                return_value=["gpt-6-luna", "gpt-5.6-luna"],
            ),
        ):
            providers = configured_providers(
                {"models": ["nemotron"]},
                _environ(FREEPI_ENABLED="false"),
            )
        self.assertEqual(
            [provider["name"] for provider in providers],
            [
                "opencode-big-pickle",
                "codex-gpt-6-luna",
                "codex-gpt-5-6-luna",
                "kilo-particle-ai-particle-1-free",
                "kilo-google-gemma-4-31b-it-free",
                "google-native",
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
        codex = next(p for p in providers if p["name"] == "codex-gpt-6-luna")
        self.assertEqual(codex["providerFamily"], "codex")
        self.assertTrue(codex["codexHeadless"])
        self.assertEqual(codex["codexCommand"], "codex")
        self.assertNotIn("apiKey", codex)
        self.assertNotIn("baseUrl", codex)
        google = next(p for p in providers if p["name"] == "google-native")
        self.assertTrue(google["addMissingGoogleThoughtSignatures"])
        self.assertIn(400, providers[0]["retryStatuses"])
        self.assertIn(402, providers[0]["retryStatuses"])
        kilo = next(p for p in providers if p["name"].startswith("kilo-"))
        self.assertEqual(kilo["providerFamily"], "kilo")
        self.assertEqual(kilo["providerCooldownSeconds"], 60)
        self.assertEqual(kilo["baseUrl"], "https://ai-gateway.kilo.ai/api/v1")
        self.assertNotIn("apiKey", kilo)
        self.assertIn(422, kilo["retryStatuses"])
        self.assertIn(429, kilo["retryStatuses"])
        self.assertIn(502, kilo["retryStatuses"])
        self.assertNotIn("forwardClientAuthorization", kilo)
        provider_urls = {
            provider["name"]: provider["baseUrl"]
            for provider in providers
            if provider["name"] in {"freebuff"}
        }
        self.assertEqual(
            provider_urls,
            {
                "freebuff": "http://127.0.0.1:8787/v1",
            },
        )
        for provider in providers:
            self.assertTrue(provider.get("retryOnNetworkError"))
            self.assertIn(502, provider.get("retryStatuses", []))
            self.assertIn(503, provider.get("retryStatuses", []))
        freebuff = next(p for p in providers if p["name"] == "freebuff")
        # The free web-backed provider answers 403/409 when its upstream channel
        # is blocked or busy; both must fall through to the next candidate.
        self.assertIn(403, freebuff["retryStatuses"])
        self.assertIn(409, freebuff["retryStatuses"])
        self.assertEqual(configured_models("auto"), ["auto"])

    def test_uses_headless_opencode_mode_when_api_key_is_missing(self):
        environ = {
            "GEMINI_API_KEY": "test-gemini-key",
            "FREEBUFF_API_KEY": "test-freebuff-key",
            "OPENCODE_MODELS": "big-pickle",
        }
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
        ):
            providers = configured_providers({"models": []}, environ)
        self.assertTrue(providers[0]["opencodeHeadless"])
        self.assertNotIn("apiKey", providers[0])

    def test_codex_skipped_when_not_signed_in(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
        ):
            providers = configured_providers({"models": []}, _environ())
        self.assertFalse(any(p["name"].startswith("codex-") for p in providers))

    def test_codex_can_be_disabled(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=True),
            mock.patch(
                "src.ops.config.discover_codex_models",
                return_value=["gpt-6-luna"],
            ),
        ):
            providers = configured_providers(
                {"models": []},
                _environ(CODEX_ENABLED="false"),
            )
        self.assertFalse(any(p["name"].startswith("codex-") for p in providers))

    def test_codex_candidates_carry_corrective_retry_setting(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=True),
            mock.patch(
                "src.ops.config.discover_codex_models",
                return_value=["gpt-6-luna"],
            ),
        ):
            providers = configured_providers({"models": []}, _environ())
        codex = next(p for p in providers if p["name"] == "codex-gpt-6-luna")
        self.assertEqual(codex["mcpBridgeMaxRetries"], 3)

    def test_mcp_bridge_max_retries_env_override(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=True),
            mock.patch(
                "src.ops.config.discover_codex_models",
                return_value=["gpt-6-luna"],
            ),
        ):
            providers = configured_providers(
                {"models": []}, _environ(MCP_BRIDGE_MAX_RETRIES="5")
            )
        codex = next(p for p in providers if p["name"] == "codex-gpt-6-luna")
        self.assertEqual(codex["mcpBridgeMaxRetries"], 5)

    def test_mcp_bridge_max_retries_invalid_env_rejected(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=True),
            mock.patch(
                "src.ops.config.discover_codex_models",
                return_value=["gpt-6-luna"],
            ),
        ):
            with self.assertRaises(ValueError):
                configured_providers(
                    {"models": []}, _environ(MCP_BRIDGE_MAX_RETRIES="many")
                )

    def test_codex_discovery_failure_does_not_break_other_providers(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=True),
            mock.patch(
                "src.ops.config.discover_codex_models",
                side_effect=RuntimeError("cache unreadable"),
            ),
        ):
            providers = configured_providers({"models": []}, _environ())
        self.assertFalse(any(p["name"].startswith("codex-") for p in providers))
        self.assertIn("google-native", [p["name"] for p in providers])

    def test_adds_optional_kilo_api_key(self):
        with mock.patch(
            "src.ops.config.discover_kilo_free_models",
            side_effect=lambda base_url, exclusions: filter_kilo_free_models(
                KILO_CATALOG, exclusions
            ),
        ):
            providers = configured_providers(
                {"models": []},
                _environ(KILO_API_KEY="test-kilo-key"),
            )
        kilo = next(p for p in providers if p["name"].startswith("kilo-"))
        self.assertEqual(kilo["apiKey"], "test-kilo-key")

    def test_kilo_can_be_disabled_or_configured_explicitly(self):
        disabled = configured_providers(
            {"models": []},
            _environ(KILO_ENABLED="false"),
        )
        self.assertFalse(any(p["name"].startswith("kilo-") for p in disabled))

        explicit = configured_providers(
            {"models": ["nemotron"]},
            _environ(
                KILO_MODELS=(
                    "particle-ai/particle-1:free,nvidia/nemotron-3.5-lightning:free"
                )
            ),
        )
        self.assertEqual(
            [p["name"] for p in explicit if p["name"].startswith("kilo-")],
            ["kilo-particle-ai-particle-1-free"],
        )

    def test_kilo_catalog_failure_does_not_break_other_providers(self):
        with mock.patch(
            "src.ops.config.discover_kilo_free_models",
            side_effect=RuntimeError("catalog offline"),
        ):
            providers = configured_providers(
                {"models": []},
                _environ(),
            )
        self.assertFalse(any(p["name"].startswith("kilo-") for p in providers))
        self.assertIn("google-native", [p["name"] for p in providers])

    def test_rejects_invalid_gateway_and_kilo_model_lists(self):
        for configured in ("", "auto,auto", "bad model", "x" * 129):
            with self.subTest(configured=configured):
                with self.assertRaisesRegex(ValueError, "unique model IDs"):
                    configured_models(configured)
        with self.assertRaisesRegex(ValueError, "KILO_MODELS"):
            configured_providers(
                {"models": []},
                _environ(KILO_MODELS="bad model"),
            )


if __name__ == "__main__":
    unittest.main()
