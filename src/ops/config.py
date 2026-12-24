# CLI output is intentionally written to stdout/stderr.
# ruff: noqa: T201
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path

from src.gateway.tool_bridge import DEFAULT_MAX_CORRECTIVE_RETRIES
from src.providers.codex import (
    DEFAULT_CODEX_COMMAND,
    codex_home,
    codex_signed_in,
    discover_codex_models,
)
from src.providers.freebuff import (
    DEFAULT_FREEBUFF_BASE_URL,
    discover_freebuff_free_models,
)
from src.providers.kilo import DEFAULT_KILO_BASE_URL, discover_kilo_free_models
from src.providers.opencode import discover_opencode_free_models
from src.providers.zai import (
    DEFAULT_ZAI_BASE_URL,
    discover_zai_free_models,
)

DEFAULT_FREEPI_COMMAND = "pi"
FREEPI_RETRY_STATUSES = [400, 401, 402, 403, 404, 422, 429, 502, 503]

BLACKLIST_PATH = "/config/blacklist.json"
DEFAULT_OPEN_CODE_BASE_URL = "https://opencode.ai/inference/openai/v1"
KILO_RETRY_STATUSES = [400, 401, 402, 403, 404, 422, 429, 500, 502, 503, 504]
CODEX_RETRY_STATUSES = [400, 401, 402, 403, 404, 422, 429, 502, 503]
# Z.AI serves its free Flash models on the standard API; its `/models` catalog
# omits them, so they are a static list. Quota/rate-limit/auth failures cool
# the whole family and unprocessable requests cool only the model.
ZAI_RETRY_STATUSES = [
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
# The free web-backed provider answers 403/409 (empty body) when its upstream
# channel is blocked or busy; those must fall through instead of ending the
# chain, so the client never sees its raw 403/409.
FREEBUFF_RETRY_STATUSES = [
    400,
    401,
    402,
    403,
    404,
    408,
    409,
    422,
    428,
    429,
    500,
    502,
    503,
    504,
]
DISABLED_VALUES = {"0", "false", "no", "off"}
PROVIDER_SLUG_SEPARATOR_PATTERN = re.compile(r"[^a-z0-9]+")
MAX_CODEX_BRIDGE_RETRIES = 10
FREEBUFF_DISCOVERY_ATTEMPTS = 5
FREEBUFF_DISCOVERY_RETRY_SECONDS = 1.0


def _valid_model(value: str | None, separators: str) -> bool:
    return (
        bool(value)
        and len(value) <= 128
        and value[0].isascii()
        and value[0].isalnum()
        and all(
            character.isascii() and (character.isalnum() or character in separators)
            for character in value
        )
    )


def configured_models(configured: str | None = None) -> list[str]:
    configured = (
        os.environ.get("GATEWAY_MODELS", "auto") if configured is None else configured
    )
    values = [value.strip() for value in configured.split(",") if value.strip()]
    error = "GATEWAY_MODELS must be a comma-separated list of unique model IDs"
    if not values or len(set(values)) != len(values):
        raise ValueError(error)
    if any(not _valid_model(value, "._:/-") for value in values):
        raise ValueError(error)
    return values


def _exclusions(excluded: str | Iterable[str]) -> list[str]:
    values = excluded.split(",") if isinstance(excluded, str) else excluded
    return [value.strip().lower() for value in values if value.strip()]


def _is_blacklisted(model: str, exclusions: Iterable[str]) -> bool:
    lowered = model.lower()
    return any(exclusion in lowered for exclusion in exclusions)


def _valid_blacklist_entry(entry: object) -> bool:
    return isinstance(entry, str) and len(entry) <= 128 and _valid_model(entry, "._:-/")


def configured_blacklist(value: object) -> dict[str, list[str]]:
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("models"), list)
        or any(not _valid_blacklist_entry(entry) for entry in value["models"])
        or len({entry.lower() for entry in value["models"]}) != len(value["models"])
    ):
        raise ValueError(
            "blacklist.json must contain a unique string array named models"
        )
    return {"models": [entry.lower() for entry in value["models"]]}


def read_blacklist(path: str | Path = BLACKLIST_PATH) -> dict[str, list[str]]:
    with Path(path).open(encoding="utf-8") as blacklist_file:
        return configured_blacklist(json.load(blacklist_file))


def _env_enabled(
    environ: Mapping[str, str], name: str, *, default: bool = True
) -> bool:
    configured = environ.get(name)
    if configured is None or not configured.strip():
        return default
    return configured.strip().lower() not in DISABLED_VALUES


def _provider_slug(model: str) -> str:
    slug = PROVIDER_SLUG_SEPARATOR_PATTERN.sub("-", model.lower()).strip("-")
    return slug or "model"


def _discover_kilo_models(
    base_url: str, exclusions: Iterable[str]
) -> tuple[list[str], str | None]:
    try:
        return discover_kilo_free_models(base_url=base_url, exclusions=exclusions), None
    except RuntimeError as error:
        print(f"[fallback] skipping Kilo models: {error}", flush=True)
        return [], str(error)


def _kilo_provider(base_url: str, model: str, api_key: str | None) -> dict[str, object]:
    provider = {
        "name": f"kilo-{_provider_slug(model)}",
        "providerFamily": "kilo",
        "providerCooldownSeconds": 60,
        "baseUrl": base_url,
        "model": model,
        "retryStatuses": list(KILO_RETRY_STATUSES),
        "retryOnNetworkError": True,
    }
    if api_key:
        provider["apiKey"] = api_key
    return provider


def _codex_command(environ: Mapping[str, str]) -> str:
    return (environ.get("CODEX_COMMAND") or "").strip() or DEFAULT_CODEX_COMMAND


def _freepi_agent_dir(environ: Mapping[str, str]) -> str | None:
    configured = (environ.get("FREEPI_AGENT_DIR") or "").strip() or (
        environ.get("PI_CODING_AGENT_DIR") or ""
    ).strip()
    if configured:
        return configured
    default_dir = Path("~/.free-pi/agent").expanduser()
    return str(default_dir) if default_dir.is_dir() else None


def _kilo_providers(
    environ: Mapping[str, str], exclusions: str | Iterable[str]
) -> tuple[list[dict[str, object]], str | None]:
    if not _env_enabled(environ, "KILO_ENABLED"):
        return [], None
    base_url = (
        environ.get("KILO_BASE_URL", DEFAULT_KILO_BASE_URL).strip()
        or DEFAULT_KILO_BASE_URL
    )
    api_key = (environ.get("KILO_API_KEY") or "").strip() or None
    models, error = _discover_kilo_models(base_url, exclusions)
    if error is not None:
        return [], error
    return [_kilo_provider(base_url, model, api_key) for model in models], None


def _provider_credentials(environ: Mapping[str, str]) -> dict[str, str | None]:
    gemini_api_key = (environ.get("GEMINI_API_KEY") or "").strip() or None
    freebuff_api_key = (environ.get("FREEBUFF_API_KEY") or "").strip() or None
    return {"gemini": gemini_api_key, "freebuff": freebuff_api_key}


def _open_code_provider(
    base_url: str, command: str, model: str, api_key: str | None
) -> dict[str, object]:
    provider = {
        "name": f"opencode-{model}",
        "providerFamily": "opencode",
        "providerCooldownSeconds": 300,
        "baseUrl": base_url,
        "model": model,
        "opencodeHeadless": not bool(api_key),
        "opencodeCommand": command,
        "retryStatuses": [400, 401, 402, 403, 404, 422, 429, 502, 503],
        "retryOnNetworkError": True,
        "forwardOpenCodeSession": True,
    }
    if api_key:
        provider["apiKey"] = api_key
    return provider


def _discover_open_code_models(
    base_url: str,
    exclusions: Iterable[str],
    api_key: str | None,
) -> tuple[list[str], str | None]:
    try:
        return (
            discover_opencode_free_models(base_url, exclusions, api_key=api_key),
            None,
        )
    except RuntimeError as error:
        print(f"[fallback] skipping OpenCode models: {error}", flush=True)
        return [], str(error)


def _open_code_providers(
    environ: Mapping[str, str],
    exclusions: Iterable[str],
    api_key: str | None,
) -> tuple[list[dict[str, object]], str | None]:
    base_url = (
        environ.get("OPENCODE_BASE_URL", DEFAULT_OPEN_CODE_BASE_URL).strip()
        or DEFAULT_OPEN_CODE_BASE_URL
    )
    command = environ.get("OPENCODE_COMMAND", "opencode")
    models, error = _discover_open_code_models(base_url, exclusions, api_key)
    if error is not None:
        return [], error
    return [
        _open_code_provider(base_url, command, model, api_key) for model in models
    ], None


def _mcp_bridge_max_retries(environ: Mapping[str, str]) -> int:
    configured = (environ.get("MCP_BRIDGE_MAX_RETRIES") or "").strip()
    if not configured:
        return DEFAULT_MAX_CORRECTIVE_RETRIES
    try:
        value = int(configured)
    except ValueError:
        value = -1
    if not 0 <= value <= MAX_CODEX_BRIDGE_RETRIES:
        raise ValueError(
            "MCP_BRIDGE_MAX_RETRIES must be an integer between 0 and "
            f"{MAX_CODEX_BRIDGE_RETRIES}"
        )
    return value


def _codex_provider(
    command: str,
    model: str,
    max_corrective_retries: int = DEFAULT_MAX_CORRECTIVE_RETRIES,
) -> dict[str, object]:
    return {
        "name": f"codex-{_provider_slug(model)}",
        "providerFamily": "codex",
        "providerCooldownSeconds": 300,
        "model": model,
        "codexHeadless": True,
        "codexCommand": command,
        "mcpBridgeMaxRetries": max_corrective_retries,
        "retryStatuses": list(CODEX_RETRY_STATUSES),
        "retryOnNetworkError": True,
    }


def _codex_providers(
    environ: Mapping[str, str], exclusions: str | Iterable[str]
) -> tuple[list[dict[str, object]], str | None]:
    if not _env_enabled(environ, "CODEX_ENABLED"):
        return [], None
    command = _codex_command(environ)
    if not codex_signed_in(command):
        return [], None
    try:
        models = discover_codex_models(codex_home(environ), exclusions)
    except RuntimeError as error:
        print(f"[fallback] skipping Codex models: {error}", flush=True)
        return [], str(error)
    retries = _mcp_bridge_max_retries(environ)
    return [_codex_provider(command, model, retries) for model in models], None


DEFAULT_FREEBI_BASE_URL = "https://api.freepi.ai"
FREEPI_FREE_ACCESS = frozenset({"free_unlimited", "free"})


def _freepi_token(agent_dir: str | Path) -> str:
    credentials = Path(agent_dir).expanduser() / "credentials.json"
    try:
        data = json.loads(credentials.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"unable to read {credentials}: {error}") from error
    token = data.get("token") if isinstance(data, dict) else None
    if not isinstance(token, str) or not token:
        raise RuntimeError(f"no free-pi token in {credentials}")
    return token


def _fetch_json(url: str, headers: Mapping[str, str], timeout: float = 10.0) -> object:
    request = urllib.request.Request(url, headers=dict(headers), method="GET")  # noqa: S310 - configured upstream URL
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - configured upstream URL
            return json.load(response)
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"unable to fetch {url}: {error}") from error


def fetch_freepi_catalog(
    agent_dir: str | Path,
    *,
    base_url: str | None = None,
    timeout: float = 10.0,
) -> list[Mapping[str, object]]:
    """Return the free-pi /client-version catalog for the agent-dir sign-in."""
    token = _freepi_token(agent_dir)
    endpoint = (base_url or DEFAULT_FREEBI_BASE_URL).rstrip("/") + "/client-version"
    payload = _fetch_json(
        endpoint,
        {"authorization": f"Bearer {token}", "accept": "application/json"},
        timeout=timeout,
    )
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        raise RuntimeError(f"invalid free-pi catalog from {endpoint}")
    return [model for model in models if isinstance(model, dict)]


def discover_freepi_free_models(
    agent_dir: str | Path,
    exclusions: str | Iterable[str] = (),
    *,
    base_url: str | None = None,
    timeout: float = 10.0,
) -> list[tuple[str, str]]:
    """Return free (provider, model) pairs from the free-pi catalog."""
    lowered_exclusions = _exclusions(exclusions)
    discovered: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for model in fetch_freepi_catalog(agent_dir, base_url=base_url, timeout=timeout):
        if model.get("unavailable") is True:
            continue
        if not (model.get("free") is True or model.get("access") in FREEPI_FREE_ACCESS):
            continue
        model_id = model.get("id")
        if not isinstance(model_id, str) or not _valid_model(model_id, "._:/-"):
            continue
        provider = "free-pi-defense" if model.get("section") == "defense" else "free-pi"
        candidate = (provider, model_id)
        if candidate in seen:
            continue
        if any(exclusion in model_id.lower() for exclusion in lowered_exclusions):
            continue
        seen.add(candidate)
        discovered.append(candidate)
    return discovered


def _freepi_provider(
    command: str,
    model: str,
    agent_dir: str | None,
    provider: str | None,
    max_corrective_retries: int,
) -> dict[str, object]:
    name_model = f"{provider}-{model}" if provider else model
    configured: dict[str, object] = {
        "name": f"freepi-{_provider_slug(name_model)}",
        "providerFamily": "freepi",
        "providerCooldownSeconds": 300,
        "model": model,
        "freepiHeadless": True,
        "freepiCommand": command,
        "mcpBridgeMaxRetries": max_corrective_retries,
        "retryStatuses": list(FREEPI_RETRY_STATUSES),
        "retryOnNetworkError": True,
    }
    if agent_dir:
        configured["freepiAgentDir"] = agent_dir
    if provider:
        configured["freepiProvider"] = provider
    return configured


def _freepi_providers(
    environ: Mapping[str, str], exclusions: str | Iterable[str]
) -> tuple[list[dict[str, object]], str | None]:
    if not _env_enabled(environ, "FREEPI_ENABLED"):
        return [], None
    command = (environ.get("FREEPI_COMMAND") or "").strip() or DEFAULT_FREEPI_COMMAND
    agent_dir = _freepi_agent_dir(environ)
    if not agent_dir:
        return [], None
    if not Path(agent_dir).expanduser().is_dir():
        print(
            f"[fallback] skipping FreePi models: agent dir missing: {agent_dir}",
            flush=True,
        )
        return [], f"agent dir missing: {agent_dir}"
    try:
        discovered = discover_freepi_free_models(
            agent_dir,
            exclusions,
            base_url=(environ.get("FREEPI_BASE_URL") or "").strip() or None,
        )
    except RuntimeError as error:
        print(f"[fallback] skipping FreePi models: {error}", flush=True)
        return [], str(error)
    retries = _mcp_bridge_max_retries(environ)
    return [
        _freepi_provider(command, model, agent_dir, provider, retries)
        for provider, model in discovered
    ], None


def _zai_provider(base_url: str, model: str, zai_api_key: str) -> dict[str, object]:
    return {
        "name": f"zai-{_provider_slug(model)}",
        "providerFamily": "zai",
        "providerCooldownSeconds": 60,
        "baseUrl": base_url,
        "model": model,
        "apiKey": zai_api_key,
        "retryStatuses": list(ZAI_RETRY_STATUSES),
        "retryOnNetworkError": True,
    }


def _zai_providers(
    environ: Mapping[str, str],
    exclusions: str | Iterable[str],
    zai_api_key: str | None,
) -> tuple[list[dict[str, object]], str | None]:
    if not _env_enabled(environ, "ZAI_ENABLED"):
        return [], None
    if not zai_api_key:
        return [], None
    base_url = (
        environ.get("ZAI_BASE_URL", DEFAULT_ZAI_BASE_URL).strip()
        or DEFAULT_ZAI_BASE_URL
    )
    try:
        models = discover_zai_free_models(zai_api_key, exclusions)
    except RuntimeError as error:
        print(f"[fallback] skipping Z.AI models: {error}", flush=True)
        return [], str(error)
    return [_zai_provider(base_url, model, zai_api_key) for model in models], None


def _google_provider(gemini_api_key: str | None) -> dict[str, object]:
    return {
        "name": "google-native",
        "providerFamily": "google-native",
        "providerCooldownSeconds": 60,
        "baseUrl": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-3.5-flash-lite",
        "apiKey": gemini_api_key,
        "omitBodyFields": ["store"],
        "addMissingGoogleThoughtSignatures": True,
        "retryStatuses": [404, 422, 429, 502, 503],
        "retryOnNetworkError": True,
    }


def _discover_freebuff_models(
    base_url: str, api_key: str, exclusions: Iterable[str]
) -> tuple[list[str], str | None]:
    last_error: RuntimeError | None = None
    for attempt in range(FREEBUFF_DISCOVERY_ATTEMPTS):
        try:
            return discover_freebuff_free_models(base_url, api_key, exclusions), None
        except RuntimeError as error:
            last_error = error
            if attempt + 1 < FREEBUFF_DISCOVERY_ATTEMPTS:
                time.sleep(FREEBUFF_DISCOVERY_RETRY_SECONDS)
    print(f"[fallback] skipping Freebuff models: {last_error}", flush=True)
    return [], str(last_error)


def _freebuff_provider(
    base_url: str, model: str, freebuff_api_key: str
) -> dict[str, object]:
    return {
        "name": f"freebuff-{_provider_slug(model)}",
        "providerFamily": "freebuff",
        "providerCooldownSeconds": 60,
        "baseUrl": base_url,
        "model": model,
        "apiKey": freebuff_api_key,
        "retryStatuses": list(FREEBUFF_RETRY_STATUSES),
        "retryOnNetworkError": True,
    }


def _freebuff_providers(
    environ: Mapping[str, str],
    exclusions: str | Iterable[str],
    freebuff_api_key: str | None,
) -> tuple[list[dict[str, object]], str | None]:
    if not freebuff_api_key:
        return [], None
    base_url = (
        environ.get("FREEBUFF_BASE_URL", DEFAULT_FREEBUFF_BASE_URL).strip()
        or DEFAULT_FREEBUFF_BASE_URL
    )
    models, error = _discover_freebuff_models(base_url, freebuff_api_key, exclusions)
    if error is not None:
        return [], error
    return [
        _freebuff_provider(base_url, model, freebuff_api_key) for model in models
    ], None


def _discovery_attempted_families(_environ: Mapping[str, str]) -> list[str]:
    """Families this discovery pass queries or deliberately leaves alone.

    Every family is attempted so reconciliation can deactivate a provider that
    is no longer configured; failures are recorded separately so a broken
    family keeps its last-known-good models.
    """
    return [
        "opencode",
        "codex",
        "freepi",
        "kilo",
        "zai",
        "google-native",
        "freebuff",
    ]


def configured_providers_with_status(
    blacklist: Mapping[str, object] | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, object]], dict[str, str], list[str]]:
    """Discovery result plus per-family errors and attempted families.

    Families in ``errors`` must not be deactivated during reconciliation, so
    their last-known-good models stay available.
    """
    environ = os.environ if environ is None else environ
    blacklist = (
        read_blacklist() if blacklist is None else configured_blacklist(blacklist)
    )
    exclusions = blacklist["models"]
    credentials = _provider_credentials(environ)
    errors: dict[str, str] = {}
    providers: list[dict[str, object]] = []

    def add(result: tuple[list[dict[str, object]], str | None], family: str) -> None:
        built, error = result
        if error is not None:
            errors[family] = error
        providers.extend(built)

    api_key = (environ.get("OPENCODE_API_KEY") or "").strip() or None
    add(_open_code_providers(environ, exclusions, api_key), "opencode")
    add(_codex_providers(environ, exclusions), "codex")
    add(_freepi_providers(environ, exclusions), "freepi")
    add(_kilo_providers(environ, exclusions), "kilo")
    add(
        _zai_providers(
            environ, exclusions, (environ.get("ZAI_API_KEY") or "").strip() or None
        ),
        "zai",
    )
    if credentials["gemini"]:
        providers.append(_google_provider(credentials["gemini"]))
    add(
        _freebuff_providers(environ, exclusions, credentials["freebuff"]),
        "freebuff",
    )
    providers = [
        provider
        for provider in providers
        if not _is_blacklisted(provider["model"], exclusions)
    ]
    return providers, errors, _discovery_attempted_families(environ)


def configured_providers(
    blacklist: Mapping[str, object] | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[dict[str, object]]:
    providers, _errors, _attempted = configured_providers_with_status(
        blacklist, environ
    )
    return providers
