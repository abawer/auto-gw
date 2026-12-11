import json
import os
import re

from .kilo_catalog import (
    DEFAULT_KILO_BASE_URL,
    ROUTER_PREFIXES,
    discover_kilo_free_models,
)

BLACKLIST_PATH = "/config/blacklist.json"
DEFAULT_OPEN_CODE_BASE_URL = "https://opencode.ai/inference/openai/v1"
KILO_RETRY_STATUSES = [400, 401, 402, 403, 404, 429, 500, 502, 503, 504]
KILO_DISABLED_VALUES = {"0", "false", "no", "off"}
KILO_SLUG_SEPARATOR_PATTERN = re.compile(r"[^a-z0-9]+")


def _valid_model(value, separators):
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


def configured_models(configured=None):
    configured = os.environ.get("GATEWAY_MODELS", "auto") if configured is None else configured
    values = [value.strip() for value in configured.split(",") if value.strip()]
    error = "GATEWAY_MODELS must be a comma-separated list of unique model IDs"
    if not values or len(set(values)) != len(values):
        raise ValueError(error)
    if any(not _valid_model(value, "._:/-") for value in values):
        raise ValueError(error)
    return values


def _exclusions(excluded):
    values = excluded.split(",") if isinstance(excluded, str) else excluded
    return [value.strip().lower() for value in values if value.strip()]


def configured_open_code_models(configured=None, excluded=()):
    configured = os.environ.get("OPENCODE_MODELS", "") if configured is None else configured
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


def _valid_blacklist_entry(entry):
    return (
        isinstance(entry, str)
        and len(entry) <= 128
        and _valid_model(entry, "._:-/")
    )


def configured_blacklist(value):
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("models"), list)
        or any(not _valid_blacklist_entry(entry) for entry in value["models"])
        or len({entry.lower() for entry in value["models"]}) != len(value["models"])
    ):
        raise ValueError("blacklist.json must contain a unique string array named models")
    return {"models": [entry.lower() for entry in value["models"]]}


def read_blacklist(path=BLACKLIST_PATH):
    with open(path, encoding="utf-8") as blacklist_file:
        return configured_blacklist(json.load(blacklist_file))


def _kilo_enabled(environ):
    configured = environ.get("KILO_ENABLED")
    if configured is None or not configured.strip():
        return True
    return configured.strip().lower() not in KILO_DISABLED_VALUES


def _kilo_slug(model):
    slug = KILO_SLUG_SEPARATOR_PATTERN.sub("-", model.lower()).strip("-")
    return slug or "model"


def _configured_kilo_models(environ, exclusions, kilo_catalog=None):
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

    base_url = environ.get("KILO_BASE_URL", DEFAULT_KILO_BASE_URL).strip() or DEFAULT_KILO_BASE_URL
    try:
        return discover_kilo_free_models(
            base_url=base_url,
            exclusions=lowered_exclusions,
            catalog=kilo_catalog,
        )
    except RuntimeError as error:
        print(f"[fallback] skipping Kilo models: {error}", flush=True)
        return []


def _kilo_provider(base_url, model, api_key):
    provider = {
        "name": f"kilo-{_kilo_slug(model)}",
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


def _kilo_providers(environ, exclusions, kilo_catalog=None):
    if not _kilo_enabled(environ):
        return []
    base_url = environ.get("KILO_BASE_URL", DEFAULT_KILO_BASE_URL).strip() or DEFAULT_KILO_BASE_URL
    api_key = (environ.get("KILO_API_KEY") or "").strip() or None
    models = _configured_kilo_models(environ, exclusions, kilo_catalog=kilo_catalog)
    return [_kilo_provider(base_url, model, api_key) for model in models]


def _provider_credentials(environ):
    gemini_api_key = (environ.get("GEMINI_API_KEY") or "").strip() or None
    freebuff_api_key = (environ.get("FREEBUFF_API_KEY") or "").strip() or None
    return {"gemini": gemini_api_key, "freebuff": freebuff_api_key}


def _open_code_provider(base_url, command, model, api_key):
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


def _open_code_providers(environ, exclusions, api_key):
    base_url = environ.get("OPENCODE_BASE_URL", DEFAULT_OPEN_CODE_BASE_URL)
    command = environ.get("OPENCODE_COMMAND", "opencode")
    models = configured_open_code_models(environ.get("OPENCODE_MODELS", ""), exclusions)
    return [_open_code_provider(base_url, command, model, api_key) for model in models]


def _google_provider(gemini_api_key):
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


def _gemini_proxy_provider():
    return {
        "name": "gemini-proxy",
        "providerFamily": "gemini-proxy",
        "providerCooldownSeconds": 60,
        "baseUrl": "http://127.0.0.1:8085/v1",
        "model": "gemini-auto",
        "retryStatuses": [404, 429, 502, 503],
        "retryOnNetworkError": True,
    }


def _g4f_provider():
    return {
        "name": "g4f",
        "providerFamily": "g4f",
        "providerCooldownSeconds": 60,
        "baseUrl": "http://127.0.0.1:1337/v1",
        "model": "gemini-3.8-flash",
        "extraBody": {"provider": "Gemini"},
        "retryStatuses": [404, 429, 502, 503],
        "retryOnNetworkError": True,
    }


def _freebuff_provider(freebuff_api_key):
    return {
        "name": "freebuff",
        "providerFamily": "freebuff",
        "providerCooldownSeconds": 60,
        "baseUrl": "http://127.0.0.1:8787/v1",
        "model": "Solar-Mini-4.5",
        "apiKey": freebuff_api_key,
        "retryStatuses": [404, 429, 502, 503],
        "retryOnNetworkError": True,
    }


def _static_providers(credentials, environ, exclusions, kilo_catalog=None):
    providers = [*_kilo_providers(environ, exclusions, kilo_catalog=kilo_catalog)]
    if credentials["gemini"]:
        providers.append(_google_provider(credentials["gemini"]))
    providers.append(_gemini_proxy_provider())
    providers.append(_g4f_provider())
    if credentials["freebuff"]:
        providers.append(_freebuff_provider(credentials["freebuff"]))
    return providers


def configured_providers(blacklist=None, environ=None, kilo_catalog=None):
    environ = os.environ if environ is None else environ
    blacklist = read_blacklist() if blacklist is None else configured_blacklist(blacklist)
    credentials = _provider_credentials(environ)
    providers = _open_code_providers(
        environ,
        blacklist["models"],
        environ.get("OPENCODE_API_KEY"),
    )
    providers.extend(
        _static_providers(
            credentials,
            environ,
            blacklist["models"],
            kilo_catalog=kilo_catalog,
        )
    )
    return providers
