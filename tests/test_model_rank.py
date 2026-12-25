import unittest

from src.gateway.model_rank import (
    ModelRanker,
    build_benchmark_index,
    normalize_model_name,
    score_model,
)


class ModelRankTests(unittest.TestCase):
    def test_normalize_model_name_strips_provider_and_tags(self):
        assert normalize_model_name("openai/gpt-5.2:free") == "gpt 5 2"
        assert normalize_model_name("Gemma-4-31B-IT") == "gemma 4 31b"

    def test_score_model_uses_exact_benchmark(self):
        alias_to_canon = {"my model": "my model"}
        specs = {}
        scores = {"my model": 88.5}
        scored = score_model(
            "my-model",
            alias_to_canon=alias_to_canon,
            specs=specs,
            scores=scores,
        )
        assert scored["capability_score"] == 88.5
        assert scored["source"] == "exact_bench"

    def test_score_model_uses_spec_prior_for_unknown_model(self):
        scored = score_model(
            "mystery-pro-preview",
            alias_to_canon={},
            specs={"mystery pro": {"reasoning": True, "ctx": 128000}},
            scores={},
        )
        assert scored["source"] == "spec_prior"
        # pro base 74 + reasoning 8
        assert scored["capability_score"] == 82.0

    def test_build_benchmark_index_and_ranker_score(self):
        feeds = {
            "models_dev": {
                "providers": {
                    "p": {
                        "models": {
                            "acme/foo-pro": {
                                "canonical_model_id": "foo-pro",
                                "reasoning": True,
                                "limit": {"context": 1000},
                            }
                        }
                    }
                }
            },
            "openrouter": {"data": []},
            "evalplus": {"foo-pro": {"pass@1": {"humaneval+": 77.0}}},
            "all_bench": {"llm": []},
            "livecodebench": {"performances": []},
        }
        alias, specs, scores = build_benchmark_index(feeds)
        assert alias["foo pro"] == "foo pro"
        assert specs["foo pro"]["reasoning"] is True
        assert scores["foo pro"] == 77.0

        ranker = ModelRanker(
            fetcher=lambda _url: (_ for _ in ()).throw(AssertionError("no fetch"))
        )
        ranker._alias_to_canon, ranker._specs, ranker._scores = alias, specs, scores
        ranker._loaded = True
        ranked = ranker.rank(["unknown-lite", "foo-pro"])
        assert [item["model"] for item in ranked] == ["foo-pro", "unknown-lite"]


if __name__ == "__main__":
    unittest.main()
