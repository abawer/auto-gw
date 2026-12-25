# Logs intentionally use print(..., flush=True) for container stdout.
# ruff: noqa: T201
from __future__ import annotations

import json
import re
import time
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from difflib import get_close_matches

# Benchmark feeds are re-fetched at most once every 24 hours unless a shorter
# TTL is injected for tests. Scores are never written to disk.
CACHE_TTL_SECONDS = 86400

KEYLESS_SOURCES = {
    "models_dev": "https://models.dev/api.json",
    "openrouter": "https://openrouter.ai/api/v1/models",
    "livecodebench": "https://livecodebench.github.io/leaderboard/data.json",
    "all_bench": "https://raw.githubusercontent.com/all-bench/all-bench.github.io/main/data.json",
    "evalplus": "https://evalplus.github.io/results.json",
}

_SOURCE_TIMEOUT_SECONDS = 15.0
_FUZZY_CUTOFF = 0.84

_TRAILING_TAGS = re.compile(
    r"(:free|-free|-latest|-efficient|-it|-instruct|-preview|-thinking)$"
)
_SEPARATORS = re.compile(r"[-_.:/]+")


def normalize_model_name(value: str) -> str:
    name = (value or "").lstrip("~").split("/")[-1].lower()
    name = _TRAILING_TAGS.sub("", name)
    return _SEPARATORS.sub(" ", name).strip()


def _fetch_json(url: str, timeout: float = _SOURCE_TIMEOUT_SECONDS) -> object:
    request = urllib.request.Request(  # noqa: S310 - configured public URL
        url,
        headers={"accept": "application/json", "user-agent": "model-fallback-gateway"},
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return json.load(response)


def load_benchmark_feeds(
    *,
    sources: Mapping[str, str] | None = None,
    fetcher: Callable[[str], object] | None = None,
    feeds: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Fetch benchmark feeds (no disk cache).

    Returns whatever data the fetchers returned: a feed that fails or yields no
    data is simply absent from the mapping, so callers can keep the previous
    value for that feed. Scores are only refreshed per model where a ranker
    actually returns data (see ``ModelRanker.update_scores``).
    """
    if feeds is not None:
        return dict(feeds)
    sources = dict(KEYLESS_SOURCES if sources is None else sources)
    get = fetcher or _fetch_json
    result: dict[str, object] = {}
    for name, url in sources.items():
        try:
            value = get(url)
        except Exception:
            value = {}
        if value:
            result[name] = value
    return result


def _as_dict(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _as_list(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def _index_models_dev(
    feed: object, alias_to_canon: dict[str, str], specs: dict[str, dict[str, object]]
) -> None:
    providers = _as_dict(_as_dict(feed).get("providers"))
    for provider in providers.values():
        models = _as_dict(_as_dict(provider).get("models"))
        for model_id, info in models.items():
            if not isinstance(model_id, str):
                continue
            info_map = _as_dict(info)
            canonical = info_map.get("canonical_model_id") or model_id
            if not isinstance(canonical, str) or not canonical:
                canonical = model_id
            canon = normalize_model_name(canonical)
            alias_to_canon[normalize_model_name(model_id)] = canon
            limit = _as_dict(info_map.get("limit"))
            context = limit.get("context")
            specs[canon] = {
                "reasoning": bool(info_map.get("reasoning")),
                "ctx": int(context) if isinstance(context, (int, float)) else 0,
            }


def _index_openrouter(
    feed: object, alias_to_canon: dict[str, str], specs: dict[str, dict[str, object]]
) -> None:
    for item in _as_list(_as_dict(feed).get("data")):
        model = _as_dict(item)
        model_id = model.get("id")
        if not isinstance(model_id, str) or not model_id:
            continue
        canonical = model.get("canonical_slug") or model_id
        if not isinstance(canonical, str) or not canonical:
            canonical = model_id
        canon = normalize_model_name(canonical)
        alias_to_canon[normalize_model_name(model_id)] = canon
        params = {str(param) for param in _as_list(model.get("supported_parameters"))}
        context = model.get("context_length")
        specs.setdefault(
            canon,
            {
                "reasoning": "reasoning" in params or "include_reasoning" in params,
                "ctx": int(context) if isinstance(context, (int, float)) else 0,
            },
        )


def _index_evalplus(feed: object, scores: dict[str, float]) -> None:
    for model_name, metrics in _as_dict(feed).items():
        if not isinstance(model_name, str) or not isinstance(metrics, dict):
            continue
        pass1 = metrics.get("pass@1")
        value = None
        if isinstance(pass1, dict):
            value = pass1.get("humaneval+") or pass1.get("humaneval")
        if value is None:
            value = metrics.get("humaneval+")
        if isinstance(value, (int, float)):
            scores[normalize_model_name(model_name)] = float(value)


def _index_all_bench(feed: object, scores: dict[str, float]) -> None:
    for item in _as_list(_as_dict(feed).get("llm")):
        row = _as_dict(item)
        name = row.get("name")
        value = row.get("lcb")
        if value is None:
            value = row.get("gpqa")
        if isinstance(name, str) and isinstance(value, (int, float)):
            scores[normalize_model_name(name)] = float(value)


def _index_livecodebench(feed: object, scores: dict[str, float]) -> None:
    grouped: dict[str, list[float]] = {}
    for item in _as_list(_as_dict(feed).get("performances")):
        row = _as_dict(item)
        model = row.get("model")
        value = row.get("pass@1")
        if isinstance(model, str) and isinstance(value, (int, float)):
            grouped.setdefault(normalize_model_name(model), []).append(float(value))
    for key, values in grouped.items():
        scores[key] = round(sum(values) / len(values), 2)


def build_benchmark_index(
    feeds: Mapping[str, object],
) -> tuple[dict[str, str], dict[str, dict[str, object]], dict[str, float]]:
    alias_to_canon: dict[str, str] = {}
    specs: dict[str, dict[str, object]] = {}
    scores: dict[str, float] = {}

    _index_models_dev(feeds.get("models_dev", {}), alias_to_canon, specs)
    _index_openrouter(feeds.get("openrouter", {}), alias_to_canon, specs)
    _index_evalplus(feeds.get("evalplus", {}), scores)
    _index_all_bench(feeds.get("all_bench", {}), scores)
    _index_livecodebench(feeds.get("livecodebench", {}), scores)
    return alias_to_canon, specs, scores


def _spec_prior(canon: str, specs: Mapping[str, dict[str, object]]) -> float:
    base = 65.0
    if "pro" in canon:
        base = 74.0
    elif "lite" in canon:
        base = 46.0
    elif "flash" in canon or "mini" in canon:
        base = 58.0
    spec = specs.get(canon) or {}
    if spec.get("reasoning"):
        base += 8.0
    return base


def score_model(
    model: str,
    *,
    alias_to_canon: Mapping[str, str],
    specs: Mapping[str, dict[str, object]],
    scores: Mapping[str, float],
) -> dict[str, object]:
    clean = normalize_model_name(model)
    canon = alias_to_canon.get(clean, clean)

    if canon in scores:
        capability_score = float(scores[canon])
        source = "exact_bench"
    else:
        match = get_close_matches(canon, list(scores.keys()), n=1, cutoff=_FUZZY_CUTOFF)
        if match:
            capability_score = float(scores[match[0]])
            source = f"fuzzy:{match[0]}"
        else:
            capability_score = _spec_prior(canon, specs)
            source = "spec_prior"

    return {
        "model": model,
        "canonical": canon,
        "capability_score": round(capability_score, 2),
        "source": source,
    }


class ModelRanker:
    """Scores model IDs by capability.

    Benchmark feeds are fetched on a TTL schedule. Capability scores are kept
    per canonical model: when a feed only returns data for some models, those
    models' scores are updated and every other model keeps its previous
    score, so refresh cycles never wipe older measurements.
    """

    def __init__(
        self,
        *,
        ttl_seconds: int = CACHE_TTL_SECONDS,
        sources: Mapping[str, str] | None = None,
        fetcher: Callable[[str], object] | None = None,
        feeds: Mapping[str, object] | None = None,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.sources = dict(KEYLESS_SOURCES if sources is None else sources)
        self.fetcher = fetcher
        self._feeds = dict(feeds) if feeds is not None else None
        self._loaded_at = 0.0
        self._alias_to_canon: dict[str, str] = {}
        self._specs: dict[str, dict[str, object]] = {}
        self._scores: dict[str, float] = {}

    def _refresh(self) -> None:
        feeds = load_benchmark_feeds(
            sources=self.sources,
            fetcher=self.fetcher,
            feeds=self._feeds,
        )
        alias_to_canon, specs, scores = build_benchmark_index(feeds)
        if not scores and not alias_to_canon:
            # Feeds failed/missing: keep the last known index instead of
            # wiping it, so scoring stays stable.
            print("[rank] benchmark feeds unavailable; keeping last scores", flush=True)
            return
        # Merge per model: new data wins, models without data keep theirs.
        merged_scores = dict(self._scores)
        merged_scores.update(scores)
        self._scores = merged_scores
        # Aliases/specs are global index data; refresh them fully so removed
        # model aliases stop matching, but keep old scores for all models.
        self._alias_to_canon = alias_to_canon
        self._specs = {**self._specs, **specs}
        self._feeds = feeds
        self._loaded_at = time.monotonic()

    def ensure_loaded(self) -> None:
        if (
            self._feeds is None
            or time.monotonic() - self._loaded_at >= self.ttl_seconds
        ):
            self._refresh()

    def score(self, model: str) -> dict[str, object]:
        self.ensure_loaded()
        return score_model(
            model,
            alias_to_canon=self._alias_to_canon,
            specs=self._specs,
            scores=self._scores,
        )

    def rank(self, models: Iterable[str]) -> list[dict[str, object]]:
        ranked = [self.score(model) for model in models]
        return sorted(
            ranked, key=lambda item: float(item["capability_score"]), reverse=True
        )
