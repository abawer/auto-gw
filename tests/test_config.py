import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import pytest

from src.ops.config import (
    configured_blacklist,
    configured_models,
    configured_providers,
    configured_providers_with_status,
    discover_freepi_free_models,
    fetch_freepi_catalog,
    read_blacklist,
)
from src.providers.kilo import filter_kilo_free_models
from src.providers.opencode import filter_opencode_free_models
from src.providers.zai import ZAI_FREE_MODELS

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
            assert captured["url"] == "https://api.example.com/client-version"
            assert captured["headers"]["authorization"] == "Bearer test-token"
            assert models == [{"id": "model-one", "free": True}]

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
                assert discover_freepi_free_models(root) == [
                    ("free-pi", "free-one"),
                    ("free-pi", "free-allowance"),
                    ("free-pi", "free-unlimited"),
                    ("free-pi-defense", "defense-free"),
                ]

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
                assert discover_freepi_free_models(root, ["26b"]) == [
                    ("free-pi", "gemma-4-31b-it")
                ]

    def test_discover_freepi_free_models_requires_credentials(self) -> None:
        with TemporaryDirectory() as directory, pytest.raises(RuntimeError):
            discover_freepi_free_models(Path(directory))


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        # Keep unit tests from hitting real CLIs, network, or sleeping.
        self._patches = [
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
            mock.patch("src.ops.config.discover_codex_models", return_value=[]),
            mock.patch("src.ops.config.discover_freebuff_free_models", return_value=[]),
            mock.patch("src.ops.config.discover_opencode_free_models", return_value=[]),
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.discover_freepi_free_models", return_value=[]),
            mock.patch("src.ops.config.time.sleep"),
        ]
        for patcher in self._patches:
            patcher.start()

    def tearDown(self) -> None:
        for patcher in reversed(self._patches):
            patcher.stop()

    def test_reads_blacklist_and_filters_open_code_model_families(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "blacklist.json"
            path.write_text(json.dumps({"models": ["Nemotron"]}))
            blacklist = read_blacklist(path)
        assert blacklist == {"models": ["nemotron"]}
        catalog = [
            {
                "id": model_id,
                "type": "chat",
                "isFree": True,
                "capabilities": {"tools": {"supported": True}},
            }
            for model_id in (
                "deepseek-v4.1-flash-free",
                "nemotron-3.5-lightning-free",
                "Big-Pickle",
            )
        ]
        assert filter_opencode_free_models(catalog, blacklist["models"]) == [
            "deepseek-v4.1-flash-free",
            "Big-Pickle",
        ]

    def test_blacklist_accepts_provider_scoped_entries(self):
        assert configured_blacklist({"models": ["NVIDIA/Nemotron", "lfm-3-1.7b"]}) == {
            "models": ["nvidia/nemotron", "lfm-3-1.7b"]
        }

    def test_freepi_is_enabled_by_default(self):
        with (
            TemporaryDirectory() as directory,
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
            mock.patch(
                "src.ops.config.discover_freepi_free_models",
                return_value=[("free-pi", "particle")],
            ),
        ):
            providers = configured_providers(
                {"models": []},
                _environ(FREEPI_AGENT_DIR=directory),
            )
        names = [provider["name"] for provider in providers]
        assert "freepi-free-pi-particle" in names

    def test_orders_open_code_and_kilo_candidates_before_native_and_proxy_providers(
        self,
    ):
        with (
            mock.patch(
                "src.ops.config.discover_opencode_free_models",
                return_value=["big-pickle", "nemotron-test"],
            ),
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
            mock.patch(
                "src.ops.config.discover_freebuff_free_models",
                return_value=["Solar-Mini-4.5"],
            ),
        ):
            providers = configured_providers(
                {"models": ["nemotron"]},
                _environ(FREEPI_ENABLED="false"),
            )
        assert [provider["name"] for provider in providers] == [
            "opencode-big-pickle",
            "codex-gpt-6-luna",
            "codex-gpt-5-6-luna",
            "kilo-particle-ai-particle-1-free",
            "kilo-google-gemma-4-31b-it-free",
            "google-native",
            "freebuff-solar-mini-4-5",
        ]
        assert providers[0]["baseUrl"] == "https://opencode.ai/inference/openai/v1"
        assert providers[0]["apiKey"] == "test-opencode-key"
        assert providers[0]["forwardOpenCodeSession"]
        assert not providers[0]["opencodeHeadless"]
        codex = next(p for p in providers if p["name"] == "codex-gpt-6-luna")
        assert codex["providerFamily"] == "codex"
        assert codex["codexHeadless"]
        assert codex["codexCommand"] == "codex"
        assert "apiKey" not in codex
        assert "baseUrl" not in codex
        google = next(p for p in providers if p["name"] == "google-native")
        assert google["addMissingGoogleThoughtSignatures"]
        assert 400 in providers[0]["retryStatuses"]
        assert 402 in providers[0]["retryStatuses"]
        kilo = next(p for p in providers if p["name"].startswith("kilo-"))
        assert kilo["providerFamily"] == "kilo"
        assert "providerCooldownSeconds" not in kilo
        assert kilo["baseUrl"] == "https://ai-gateway.kilo.ai/api/v1"
        assert "apiKey" not in kilo
        assert 422 in kilo["retryStatuses"]
        assert 429 in kilo["retryStatuses"]
        assert 502 in kilo["retryStatuses"]
        assert "forwardClientAuthorization" not in kilo
        provider_urls = {
            provider["name"]: provider["baseUrl"]
            for provider in providers
            if provider["name"].startswith("freebuff")
        }
        assert provider_urls == {"freebuff-solar-mini-4-5": "http://127.0.0.1:8787/v1"}
        for provider in providers:
            assert provider.get("retryOnNetworkError")
            assert 502 in provider.get("retryStatuses", [])
            assert 503 in provider.get("retryStatuses", [])
        freebuff = next(p for p in providers if p["name"].startswith("freebuff"))
        # The free web-backed provider answers 403/409 when its upstream channel
        # is blocked or busy; both must fall through to the next candidate.
        assert 403 in freebuff["retryStatuses"]
        assert 409 in freebuff["retryStatuses"]
        assert 428 in freebuff["retryStatuses"]
        assert configured_models("auto") == ["auto"]

    def test_discovers_opencode_free_models(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
            mock.patch(
                "src.ops.config.discover_opencode_free_models",
                return_value=["big-pickle", "iceman-free"],
            ) as discover,
        ):
            providers = configured_providers(
                {"models": ["nemotron"]},
                _environ(OPENCODE_API_KEY="", FREEPI_ENABLED="false"),
            )
        assert [p["name"] for p in providers if p["name"].startswith("opencode-")] == [
            "opencode-big-pickle",
            "opencode-iceman-free",
        ]
        discover.assert_called_once_with(
            "https://opencode.ai/inference/openai/v1",
            ["nemotron"],
            api_key=None,
        )
        assert all(
            p["opencodeHeadless"]
            for p in providers
            if p["name"].startswith("opencode-")
        )

    def test_opencode_discovery_failure_does_not_break_other_providers(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
            mock.patch(
                "src.ops.config.discover_opencode_free_models",
                side_effect=RuntimeError("catalog offline"),
            ),
        ):
            providers = configured_providers(
                {"models": []},
                _environ(OPENCODE_API_KEY="", FREEPI_ENABLED="false"),
            )
        assert not any(p["name"].startswith("opencode-") for p in providers)
        assert "google-native" in [p["name"] for p in providers]

    def test_discovers_freebuff_free_models(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
            mock.patch(
                "src.ops.config.discover_freebuff_free_models",
                return_value=["deepseek/deepseek-v4-flash"],
            ) as discover,
        ):
            providers = configured_providers(
                {"models": ["mimo"]},
                _environ(FREEPI_ENABLED="false"),
            )
        freebuff = [p for p in providers if p["name"].startswith("freebuff-")]
        assert [p["name"] for p in freebuff] == ["freebuff-deepseek-deepseek-v4-flash"]
        discover.assert_called_once_with(
            "http://127.0.0.1:8787/v1",
            "test-freebuff-key",
            ["mimo"],
        )
        assert freebuff[0]["providerFamily"] == "freebuff"
        assert freebuff[0]["model"] == "deepseek/deepseek-v4-flash"

    def test_freebuff_discovery_retries_then_gives_up_without_breaking_chain(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
            mock.patch(
                "src.ops.config.discover_freebuff_free_models",
                side_effect=RuntimeError("proxy not ready"),
            ) as discover,
            mock.patch("src.ops.config.time.sleep") as sleep,
        ):
            providers = configured_providers(
                {"models": []},
                _environ(FREEPI_ENABLED="false"),
            )
        assert discover.call_count == 5
        assert sleep.call_count == 4
        assert not any(p["name"].startswith("freebuff-") for p in providers)
        assert "google-native" in [p["name"] for p in providers]

    def test_freebuff_discovery_recovers_after_transient_failure(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
            mock.patch(
                "src.ops.config.discover_freebuff_free_models",
                side_effect=[RuntimeError("starting"), ["mimo/mimo-v2.5"]],
            ) as discover,
            mock.patch("src.ops.config.time.sleep") as sleep,
        ):
            providers = configured_providers(
                {"models": []},
                _environ(FREEPI_ENABLED="false"),
            )
        assert discover.call_count == 2
        sleep.assert_called_once()
        assert "freebuff-mimo-mimo-v2-5" in [p["name"] for p in providers]

    def test_zai_candidates_follow_kilo_and_precede_gemini(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
            mock.patch("src.ops.config.discover_freebuff_free_models", return_value=[]),
        ):
            providers = configured_providers(
                {"models": []}, _environ(ZAI_API_KEY="test-zai-key")
            )
        zai = [p for p in providers if p["providerFamily"] == "zai"]
        assert [p["model"] for p in zai] == list(ZAI_FREE_MODELS)
        assert (
            next((p for p in providers if p["providerFamily"] == "google-native"), None)
            is not None
        )
        assert providers.index(zai[0]) < providers.index(
            next(p for p in providers if p["providerFamily"] == "google-native")
        )

    def test_zai_provider_fields_and_credentials(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
            mock.patch("src.ops.config.discover_freebuff_free_models", return_value=[]),
        ):
            providers = configured_providers(
                {"models": []}, _environ(ZAI_API_KEY="test-zai-key")
            )
        zai = next(p for p in providers if p["providerFamily"] == "zai")
        assert zai["name"] == "zai-glm-4-7-flash"
        assert zai["baseUrl"] == "https://api.z.ai/api/paas/v4"
        assert zai["apiKey"] == "test-zai-key"
        assert "providerCooldownSeconds" not in zai
        assert zai["retryStatuses"] == [
            400,
            401,
            402,
            403,
            404,
            422,
            429,
            500,
            502,
            503,
            504,
        ]
        assert zai["retryOnNetworkError"]

    def test_zai_uses_a_custom_base_url(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
            mock.patch("src.ops.config.discover_freebuff_free_models", return_value=[]),
        ):
            providers = configured_providers(
                {"models": []},
                _environ(
                    ZAI_API_KEY="test-zai-key",
                    ZAI_BASE_URL="https://zai.example.test/api/paas/v4",
                ),
            )
        zai = next(p for p in providers if p["providerFamily"] == "zai")
        assert zai["baseUrl"] == "https://zai.example.test/api/paas/v4"

    def test_zai_is_skipped_without_an_api_key(self):
        providers = configured_providers({"models": []}, _environ(ZAI_ENABLED="true"))
        assert not any(p["providerFamily"] == "zai" for p in providers)

    def test_zai_can_be_disabled(self):
        providers = configured_providers(
            {"models": []},
            _environ(ZAI_API_KEY="test-zai-key", ZAI_ENABLED="false"),
        )
        assert not any(p["providerFamily"] == "zai" for p in providers)

    def test_zai_models_respect_the_blacklist(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
            mock.patch("src.ops.config.discover_freebuff_free_models", return_value=[]),
        ):
            providers = configured_providers(
                {"models": ["GLM-4.7"]},
                _environ(ZAI_API_KEY="test-zai-key"),
            )
        models = [p["model"] for p in providers if p["providerFamily"] == "zai"]
        assert models == ["glm-4.5-flash", "glm-4.6v-flash"]

    def test_zai_discovery_failure_reports_the_family(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
            mock.patch("src.ops.config.discover_freebuff_free_models", return_value=[]),
            mock.patch(
                "src.ops.config.discover_zai_free_models",
                side_effect=RuntimeError("Z.AI API key is not configured"),
            ),
        ):
            providers, errors, attempted = configured_providers_with_status(
                {"models": []}, _environ(ZAI_API_KEY="test-zai-key")
            )
        assert not any(p["providerFamily"] == "zai" for p in providers)
        assert "Z.AI API key is not configured" in errors["zai"]
        assert "zai" in attempted

    def test_uses_headless_opencode_mode_when_api_key_is_missing(self):
        environ = {
            "GEMINI_API_KEY": "test-gemini-key",
            "FREEBUFF_API_KEY": "test-freebuff-key",
            "FREEPI_ENABLED": "false",
        }
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
            mock.patch(
                "src.ops.config.discover_opencode_free_models",
                return_value=["big-pickle"],
            ),
            mock.patch("src.ops.config.discover_freebuff_free_models", return_value=[]),
        ):
            providers = configured_providers({"models": []}, environ)
        assert providers[0]["opencodeHeadless"]
        assert "apiKey" not in providers[0]

    def test_codex_skipped_when_not_signed_in(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
        ):
            providers = configured_providers({"models": []}, _environ())
        assert not any(p["name"].startswith("codex-") for p in providers)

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
        assert not any(p["name"].startswith("codex-") for p in providers)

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
        assert codex["mcpBridgeMaxRetries"] == 3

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
        assert codex["mcpBridgeMaxRetries"] == 5

    def test_mcp_bridge_max_retries_invalid_env_rejected(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=True),
            mock.patch(
                "src.ops.config.discover_codex_models",
                return_value=["gpt-6-luna"],
            ),
            pytest.raises(ValueError),
        ):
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
        assert not any(p["name"].startswith("codex-") for p in providers)
        assert "google-native" in [p["name"] for p in providers]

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
        assert kilo["apiKey"] == "test-kilo-key"

    def test_kilo_can_be_disabled(self):
        disabled = configured_providers(
            {"models": []},
            _environ(KILO_ENABLED="false"),
        )
        assert not any(p["name"].startswith("kilo-") for p in disabled)

    def test_kilo_catalog_failure_does_not_break_other_providers(self):
        with mock.patch(
            "src.ops.config.discover_kilo_free_models",
            side_effect=RuntimeError("catalog offline"),
        ):
            providers = configured_providers(
                {"models": []},
                _environ(),
            )
        assert not any(p["name"].startswith("kilo-") for p in providers)
        assert "google-native" in [p["name"] for p in providers]

    def test_rejects_invalid_gateway_model_lists(self):
        for configured in ("", "auto,auto", "bad model", "x" * 129):
            with (
                self.subTest(configured=configured),
                pytest.raises(ValueError, match="unique model IDs"),
            ):
                configured_models(configured)

    def test_blacklist_applies_to_every_provider_and_ignores_stale_model_pins(self):
        with (
            mock.patch("src.ops.config.discover_kilo_free_models", return_value=[]),
            mock.patch("src.ops.config.codex_signed_in", return_value=False),
            mock.patch("src.ops.config.discover_opencode_free_models", return_value=[]),
            mock.patch(
                "src.ops.config.discover_freebuff_free_models", return_value=[]
            ) as discover_freebuff,
        ):
            providers = configured_providers(
                {"models": ["gemini"]},
                _environ(
                    FREEPI_ENABLED="false",
                    OPENCODE_MODELS="big-pickle",
                    FREEBUFF_MODELS="Solar-Mini-4.5",
                    KILO_MODELS="particle-ai/particle-1:free",
                    FREEPI_MODELS="free-pi:particle",
                ),
            )
        names = [p["name"] for p in providers]
        assert "google-native" not in names
        assert not any(name.startswith("opencode-") for name in names)
        assert not any(name.startswith("freebuff-") for name in names)
        discover_freebuff.assert_called_once_with(
            "http://127.0.0.1:8787/v1", "test-freebuff-key", ["gemini"]
        )


if __name__ == "__main__":
    unittest.main()
