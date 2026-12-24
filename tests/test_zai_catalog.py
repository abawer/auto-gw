import unittest

import pytest

from src.providers.zai import (
    DEFAULT_ZAI_BASE_URL,
    ZAI_FREE_MODELS,
    discover_zai_free_models,
    filter_zai_free_models,
)


class ZaiCatalogTests(unittest.TestCase):
    def test_lists_the_published_free_models_in_priority_order(self):
        assert filter_zai_free_models() == list(ZAI_FREE_MODELS)

    def test_filters_blacklisted_models_case_insensitively(self):
        assert filter_zai_free_models(["GLM-4.5"]) == [
            "glm-4.7-flash",
            "glm-4.6v-flash",
        ]
        assert filter_zai_free_models(["fl ash"]) == list(ZAI_FREE_MODELS)

    def test_skips_blank_and_non_string_exclusions(self):
        assert filter_zai_free_models(["", "  ", None, 7]) == list(ZAI_FREE_MODELS)

    def test_blacklisting_every_model_yields_no_candidates(self):
        assert filter_zai_free_models(list(ZAI_FREE_MODELS)) == []

    def test_discovery_requires_an_api_key(self):
        for missing in (None, "", "   "):
            with (
                self.subTest(key=missing),
                pytest.raises(RuntimeError, match="not configured"),
            ):
                discover_zai_free_models(missing)

    def test_discovery_returns_the_filtered_static_list(self):
        assert discover_zai_free_models("test-zai-key", ["glm-4.6v-flash"]) == [
            "glm-4.7-flash",
            "glm-4.5-flash",
        ]

    def test_default_base_url_is_the_openai_compatible_endpoint(self):
        assert DEFAULT_ZAI_BASE_URL.startswith("https://api.z.ai/")


if __name__ == "__main__":
    unittest.main()
