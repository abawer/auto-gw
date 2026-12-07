import json
from urllib.error import URLError
from urllib.request import Request, urlopen

DEFAULT_KILO_BASE_URL = "https://ai-gateway.kilo.ai/api/v1"
DEFAULT_KILO_CATALOG_TIMEOUT_SECONDS = 8.0
ROUTER_PREFIXES = ("kilo-auto/", "openrouter/")
TOOLS_ONLY_PARAMETERS = frozenset({"tools", "tool_choice"})


def _catalog_entries(value):
    if isinstance(value, dict):
        value = value.get("data")
    return value if isinstance(value, list) else []


def _is_free_entry(entry):
    if entry.get("isFree") is True:
        return True
    model_id = entry.get("id")
    return isinstance(model_id, str) and model_id.endswith(":free")


def _is_blacklisted(model_id, exclusions):
    lowered = model_id.lower()
    return any(exclusion in lowered for exclusion in exclusions)


def _is_router_model(model_id):
    lowered = model_id.lower()
    return any(lowered.startswith(prefix) for prefix in ROUTER_PREFIXES)


def _supports_agent_tools(entry):
    parameters = entry.get("supported_parameters")
    if not isinstance(parameters, list):
        return False
    normalized = {parameter for parameter in parameters if isinstance(parameter, str)}
    if "tools" not in normalized:
        return False
    if normalized.issubset(TOOLS_ONLY_PARAMETERS):
        return False
    return True


def filter_kilo_free_models(entries, exclusions=()):
    """Return unique free, tool-capable Kilo model IDs in catalog order."""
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
        if model_id in seen:
            continue
        if not _is_free_entry(entry):
            continue
        if _is_router_model(model_id):
            continue
        if _is_blacklisted(model_id, lowered_exclusions):
            continue
        if not _supports_agent_tools(entry):
            continue
        seen.add(model_id)
        selected.append(model_id)
    return selected


def fetch_kilo_models(
    base_url=DEFAULT_KILO_BASE_URL,
    timeout=DEFAULT_KILO_CATALOG_TIMEOUT_SECONDS,
):
    """Fetch the public Kilo model catalog without authentication."""
    request = Request(
        base_url.rstrip("/") + "/models",
        headers={"Accept": "application/json"},
        method="GET",
    )
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    entries = _catalog_entries(payload)
    if not entries:
        raise ValueError("Kilo models endpoint returned no model entries")
    return entries


def _load_catalog(base_url, timeout, catalog):
    if catalog is None:
        return fetch_kilo_models(base_url, timeout)
    if callable(catalog):
        return catalog(base_url=base_url, timeout=timeout)
    return catalog


def discover_kilo_free_models(
    base_url=DEFAULT_KILO_BASE_URL,
    exclusions=(),
    timeout=DEFAULT_KILO_CATALOG_TIMEOUT_SECONDS,
    catalog=None,
):
    """Fetch and filter Kilo free models, raising RuntimeError on fetch failures."""
    try:
        entries = _load_catalog(base_url, timeout, catalog)
    except (URLError, TimeoutError, OSError, ValueError) as error:
        raise RuntimeError(f"Unable to fetch Kilo model catalog: {error}") from error
    return filter_kilo_free_models(entries, exclusions)
