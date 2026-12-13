from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from src.gateway.tool_bridge import DEFAULT_MAX_CORRECTIVE_RETRIES
from src.providers.codex import (
    DEFAULT_CODEX_COMMAND,
    codex_home,
    codex_signed_in,
    discover_codex_models,
)
from src.providers.kilo import (
    DEFAULT_KILO_BASE_URL,
    ROUTER_PREFIXES,
    discover_kilo_free_models,
)

BLACKLIST_PATH = "/config/blacklist.json"
DEFAULT_OPEN_CODE_BASE_URL = "https://opencode.ai/inference/openai/v1"
KILO_RETRY_STATUSES = [400, 401, 402, 403, 404, 429, 500, 502, 503, 504]
CODEX_RETRY_STATUSES = [400, 401, 402, 403, 404, 429, 502, 503]
# The free web-backed provider answers 403/409 (empty body) when its upstream
# channel is blocked or busy; those must fall through instead of ending the
# chain, so the client never sees its raw 403/409.
FREEBUFF_RETRY_STATUSES = [400, 401, 402, 403, 404, 408, 409, 429, 500, 502, 503, 504]
DISABLED_VALUES = {"0", "false", "no", "off"}
PROVIDER_SLUG_SEPARATOR_PATTERN = re.compile(r"[^a-z0-9]+")
MAX_CODEX_BRIDGE_RETRIES = 10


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


def configured_open_code_models(
    configured: str | None = None, excluded: str | Iterable[str] = ()
) -> list[str]:
    configured = (
        os.environ.get("OPENCODE_MODELS", "") if configured is None else configured
    )
    models = [value.strip() for value in configured.split(",") if value.strip()]
    exclusions = _exclusions(excluded)
    error = "OPENCODE_MODELS and blacklist.json must contain valid model IDs"
    if any(not _valid_model(model, "._:-") for model in models + exclusions):
        raise ValueError(error)
    if len(set(models)) != len(models):
        raise ValueError(error)
    return [
        model
        for model in models
        if not any(exclusion in model.lower() for exclusion in exclusions)
    ]


def _valid_blacklist_entry(entry: Any) -> bool:
    return isinstance(entry, str) and len(entry) <= 128 and _valid_model(entry, "._:-/")


def configured_blacklist(value: Any) -> dict[str, list[str]]:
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
    with open(path, encoding="utf-8") as blacklist_file:
        return configured_blacklist(json.load(blacklist_file))


def _env_enabled(environ: Mapping[str, str], name: str) -> bool:
    configured = environ.get(name)
    if configured is None or not configured.strip():
        return True
    return configured.strip().lower() not in DISABLED_VALUES


def _provider_slug(model: str) -> str:
    slug = PROVIDER_SLUG_SEPARATOR_PATTERN.sub("-", model.lower()).strip("-")
    return slug or "model"


def _configured_kilo_models(
    environ: Mapping[str, str], exclusions: str | Iterable[str]
) -> list[str]:
    configured = environ.get("KILO_MODELS", "").strip()
    lowered_exclusions = _exclusions(exclusions)
    if configured and configured.lower() != "auto":
        models = [value.strip() for value in configured.split(",") if value.strip()]
        error = "KILO_MODELS must be a comma-separated list of unique model IDs"
        if not models or len(set(models)) != len(models):
            raise ValueError(error)
        if any(not _valid_model(model, "._:/-") for model in models):
            raise ValueError(error)
        return [
            model
            for model in models
            if not any(model.lower().startswith(prefix) for prefix in ROUTER_PREFIXES)
            and not any(exclusion in model.lower() for exclusion in lowered_exclusions)
        ]

    base_url = (
        environ.get("KILO_BASE_URL", DEFAULT_KILO_BASE_URL).strip()
        or DEFAULT_KILO_BASE_URL
    )
    try:
        return discover_kilo_free_models(
            base_url=base_url,
            exclusions=lowered_exclusions,
        )
    except RuntimeError as error:
        print(f"[fallback] skipping Kilo models: {error}", flush=True)
        return []


def _kilo_provider(base_url: str, model: str, api_key: str | None) -> dict[str, Any]:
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


def _kilo_providers(
    environ: Mapping[str, str], exclusions: str | Iterable[str]
) -> list[dict[str, Any]]:
    if not _env_enabled(environ, "KILO_ENABLED"):
        return []
    base_url = (
        environ.get("KILO_BASE_URL", DEFAULT_KILO_BASE_URL).strip()
        or DEFAULT_KILO_BASE_URL
    )
    api_key = (environ.get("KILO_API_KEY") or "").strip() or None
    models = _configured_kilo_models(environ, exclusions)
    return [_kilo_provider(base_url, model, api_key) for model in models]


def _provider_credentials(environ: Mapping[str, str]) -> dict[str, str | None]:
    gemini_api_key = (environ.get("GEMINI_API_KEY") or "").strip() or None
    freebuff_api_key = (environ.get("FREEBUFF_API_KEY") or "").strip() or None
    return {"gemini": gemini_api_key, "freebuff": freebuff_api_key}


def _open_code_provider(
    base_url: str, command: str, model: str, api_key: str | None
) -> dict[str, Any]:
    provider = {
        "name": f"opencode-{model}",
        "providerFamily": "opencode",
        "providerCooldownSeconds": 300,
        "baseUrl": base_url,
        "model": model,
        "opencodeHeadless": not bool(api_key),
        "opencodeCommand": command,
        "retryStatuses": [400, 401, 402, 403, 404, 429, 502, 503],
        "retryOnNetworkError": True,
        "forwardOpenCodeSession": True,
    }
    if api_key:
        provider["apiKey"] = api_key
    return provider


def _open_code_providers(
    environ: Mapping[str, str], exclusions: str | Iterable[str], api_key: str | None
) -> list[dict[str, Any]]:
    base_url = environ.get("OPENCODE_BASE_URL", DEFAULT_OPEN_CODE_BASE_URL)
    command = environ.get("OPENCODE_COMMAND", "opencode")
    models = configured_open_code_models(environ.get("OPENCODE_MODELS", ""), exclusions)
    return [_open_code_provider(base_url, command, model, api_key) for model in models]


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
) -> dict[str, Any]:
    provider = {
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
    return provider


def _codex_providers(
    environ: Mapping[str, str], exclusions: str | Iterable[str]
) -> list[dict[str, Any]]:
    if not _env_enabled(environ, "CODEX_ENABLED"):
        return []
    command = (environ.get("CODEX_COMMAND") or "").strip() or DEFAULT_CODEX_COMMAND
    if not codex_signed_in(command):
        return []
    try:
        models = discover_codex_models(codex_home(environ), exclusions)
    except RuntimeError as error:
        print(f"[fallback] skipping Codex models: {error}", flush=True)
        return []
    retries = _mcp_bridge_max_retries(environ)
    return [_codex_provider(command, model, retries) for model in models]


def _google_provider(gemini_api_key: str | None) -> dict[str, Any]:
    return {
        "name": "google-native",
        "providerFamily": "google-native",
        "providerCooldownSeconds": 60,
        "baseUrl": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-3.5-flash-lite",
        "apiKey": gemini_api_key,
        "omitBodyFields": ["store"],
        "addMissingGoogleThoughtSignatures": True,
        "retryStatuses": [404, 429, 502, 503],
        "retryOnNetworkError": True,
    }


def _freebuff_provider(freebuff_api_key: str | None) -> dict[str, Any]:
    return {
        "name": "freebuff",
        "providerFamily": "freebuff",
        "providerCooldownSeconds": 60,
        "baseUrl": "http://127.0.0.1:8787/v1",
        "model": "Solar-Mini-4.5",
        "apiKey": freebuff_api_key,
        "retryStatuses": list(FREEBUFF_RETRY_STATUSES),
        "retryOnNetworkError": True,
    }


def _static_providers(
    credentials: Mapping[str, Any],
    environ: Mapping[str, str],
    exclusions: str | Iterable[str],
) -> list[dict[str, Any]]:
    providers = [*_kilo_providers(environ, exclusions)]
    if credentials["gemini"]:
        providers.append(_google_provider(credentials["gemini"]))
    if credentials["freebuff"]:
        providers.append(_freebuff_provider(credentials["freebuff"]))
    return providers


def configured_providers(
    blacklist: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    environ = os.environ if environ is None else environ
    blacklist = (
        read_blacklist() if blacklist is None else configured_blacklist(blacklist)
    )
    credentials = _provider_credentials(environ)
    providers = _open_code_providers(
        environ,
        blacklist["models"],
        environ.get("OPENCODE_API_KEY"),
    )
    providers.extend(_codex_providers(environ, blacklist["models"]))
    providers.extend(
        _static_providers(
            credentials,
            environ,
            blacklist["models"],
        )
    )
    return providers
