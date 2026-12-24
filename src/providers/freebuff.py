from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from urllib.error import URLError
from urllib.request import Request, urlopen

DEFAULT_FREEBUFF_BASE_URL = "http://127.0.0.1:8787/v1"
DEFAULT_FREEBUFF_CATALOG_TIMEOUT_SECONDS = 8.0


def _catalog_entries(value: object) -> list[object]:
    if isinstance(value, dict):
        value = value.get("data") or value.get("models")
    return value if isinstance(value, list) else []


def _is_blacklisted(model_id: str, exclusions: Iterable[str]) -> bool:
    lowered = model_id.lower()
    return any(exclusion in lowered for exclusion in exclusions)


def _is_valid_model_id(model_id: str) -> bool:
    return (
        bool(model_id)
        and len(model_id) <= 128
        and model_id[0].isascii()
        and model_id[0].isalnum()
        and all(
            character.isascii() and (character.isalnum() or character in "._:-/")
            for character in model_id
        )
    )


def _is_free_entry(entry: Mapping[str, object]) -> bool:
    if entry.get("available") is False:
        return False
    if entry.get("premium") is True or entry.get("isFree") is False:
        return False
    pool = entry.get("pool")
    return not (isinstance(pool, str) and pool.strip().lower() == "premium")


def filter_freebuff_free_models(
    entries: object, exclusions: Iterable[object] = ()
) -> list[str]:
    """Return unique free Freebuff model IDs in catalog order."""
    lowered_exclusions = [
        exclusion.strip().lower()
        for exclusion in exclusions
        if isinstance(exclusion, str) and exclusion.strip()
    ]
    selected = []
    seen = set()
    for entry in _catalog_entries(entries):
        if not isinstance(entry, dict):
            continue
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        model_id = model_id.strip()
        if model_id in seen or not _is_valid_model_id(model_id):
            continue
        if not _is_free_entry(entry):
            continue
        if _is_blacklisted(model_id, lowered_exclusions):
            continue
        seen.add(model_id)
        selected.append(model_id)
    return selected


def fetch_freebuff_models(
    base_url: str,
    api_key: str | None,
    timeout: float = DEFAULT_FREEBUFF_CATALOG_TIMEOUT_SECONDS,
) -> list[object]:
    """Fetch the local Freebuff proxy model catalog."""
    headers = {"Accept": "application/json", "User-Agent": "auto-gw"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(  # noqa: S310 - configured upstream URL
        base_url.rstrip("/") + "/models",
        headers=headers,
        method="GET",
    )
    with urlopen(request, timeout=timeout) as response:  # noqa: S310 - configured upstream URL
        payload = json.loads(response.read().decode("utf-8"))
    entries = _catalog_entries(payload)
    if not entries:
        raise ValueError("Freebuff models endpoint returned no model entries")
    return entries


def discover_freebuff_free_models(
    base_url: str,
    api_key: str | None,
    exclusions: Iterable[str] = (),
    *,
    timeout: float = DEFAULT_FREEBUFF_CATALOG_TIMEOUT_SECONDS,
) -> list[str]:
    """Fetch and filter Freebuff free models, raising RuntimeError on failures."""
    try:
        entries = fetch_freebuff_models(base_url, api_key, timeout=timeout)
    except (URLError, TimeoutError, OSError, ValueError) as error:
        raise RuntimeError(
            f"Unable to fetch Freebuff model catalog: {error}"
        ) from error
    return filter_freebuff_free_models(entries, exclusions)
