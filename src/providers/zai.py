from __future__ import annotations

from collections.abc import Iterable
from typing import Any

DEFAULT_ZAI_BASE_URL = "https://api.z.ai/api/paas/v4"
# Z.AI publishes these as free on the standard API, but its `/models` catalog
# lists only paid models, so free discovery is a static list.
ZAI_FREE_MODELS = ("glm-4.7-flash", "glm-4.5-flash", "glm-4.6v-flash")


def _is_blacklisted(model_id: str, exclusions: Iterable[str]) -> bool:
    lowered = model_id.lower()
    return any(exclusion in lowered for exclusion in exclusions)


def filter_zai_free_models(exclusions: Iterable[Any] = ()) -> list[str]:
    """Return Z.AI free model IDs in priority order after blacklist filtering."""
    lowered_exclusions = [
        exclusion.strip().lower()
        for exclusion in exclusions
        if isinstance(exclusion, str) and exclusion.strip()
    ]
    return [
        model_id
        for model_id in ZAI_FREE_MODELS
        if not _is_blacklisted(model_id, lowered_exclusions)
    ]


def discover_zai_free_models(
    api_key: str | None, exclusions: Iterable[str] = ()
) -> list[str]:
    """Return the static Z.AI free model list, requiring a configured API key."""
    if not (api_key or "").strip():
        raise RuntimeError("Z.AI API key is not configured")
    return filter_zai_free_models(exclusions)
