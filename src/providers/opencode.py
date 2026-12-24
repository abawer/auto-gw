from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from urllib.error import URLError
from urllib.request import Request, urlopen

DEFAULT_OPENCODE_CATALOG_TIMEOUT_SECONDS = 8.0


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


def _is_zero_price(value: object) -> bool:
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0
    )


def _is_free_entry(entry: Mapping[str, object]) -> bool:
    cost = entry.get("cost")
    text = cost.get("text") if isinstance(cost, dict) else None
    if isinstance(text, dict):
        input_block = text.get("input")
        output_block = text.get("output")
        input_price = (
            input_block.get("price") if isinstance(input_block, dict) else None
        )
        output_price = (
            output_block.get("price") if isinstance(output_block, dict) else None
        )
        return _is_zero_price(input_price) and _is_zero_price(output_price)
    return entry.get("isFree") is True


def _supports_tools(entry: Mapping[str, object]) -> bool:
    capabilities = entry.get("capabilities")
    tools = capabilities.get("tools") if isinstance(capabilities, dict) else None
    return isinstance(tools, dict) and tools.get("supported") is True


def filter_opencode_free_models(
    entries: object, exclusions: Iterable[object] = ()
) -> list[str]:
    """Return unique free, chat, tool-capable OpenCode model IDs in catalog order."""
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
        if entry.get("type") != "chat":
            continue
        if not _is_free_entry(entry):
            continue
        if not _supports_tools(entry):
            continue
        if _is_blacklisted(model_id, lowered_exclusions):
            continue
        seen.add(model_id)
        selected.append(model_id)
    return selected


def fetch_opencode_models(
    base_url: str,
    api_key: str | None = None,
    timeout: float = DEFAULT_OPENCODE_CATALOG_TIMEOUT_SECONDS,
) -> list[object]:
    """Fetch the OpenCode model catalog from the inference API."""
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
        raise ValueError("OpenCode models endpoint returned no model entries")
    return entries


def discover_opencode_free_models(
    base_url: str,
    exclusions: Iterable[str] = (),
    *,
    api_key: str | None = None,
    timeout: float = DEFAULT_OPENCODE_CATALOG_TIMEOUT_SECONDS,
) -> list[str]:
    """Fetch and filter OpenCode free models, raising RuntimeError on failures."""
    try:
        entries = fetch_opencode_models(base_url, api_key=api_key, timeout=timeout)
    except (URLError, TimeoutError, OSError, ValueError) as error:
        raise RuntimeError(
            f"Unable to fetch OpenCode model catalog: {error}"
        ) from error
    return filter_opencode_free_models(entries, exclusions)
