import json
import os

BLACKLIST_PATH = "/config/blacklist.json"
DEFAULT_OPEN_CODE_BASE_URL = "https://opencode.ai/inference/openai/v1"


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
        and _valid_model(entry, "._:-")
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


def _provider_credentials(environ):
    gemini_api_key = environ.get("GEMINI_API_KEY")
    freebuff_api_key = environ.get("FREEBUFF_API_KEY")
    if not gemini_api_key:
        raise ValueError("GEMINI_API_KEY is required")
    if not freebuff_api_key:
        raise ValueError("FREEBUFF_API_KEY is required")
    return {"gemini": gemini_api_key, "freebuff": freebuff_api_key}


def _open_code_provider(base_url, command, model, api_key):
    provider = {
        "name": f"opencode-{model}",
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
        "baseUrl": "http://127.0.0.1:8085/v1",
        "model": "gemini-auto",
        "retryStatuses": [404, 429, 502, 503],
        "retryOnNetworkError": True,
    }


def _g4f_provider():
    return {
        "name": "g4f",
        "baseUrl": "http://127.0.0.1:1337/v1",
        "model": "gemini-3.8-flash",
        "extraBody": {"provider": "Gemini"},
        "retryStatuses": [404, 429, 502, 503],
        "retryOnNetworkError": True,
    }


def _freebuff_provider(freebuff_api_key):
    return {
        "name": "freebuff",
        "baseUrl": "http://127.0.0.1:8787/v1",
        "model": "Solar-Mini-4.5",
        "apiKey": freebuff_api_key,
        "retryStatuses": [404, 429, 502, 503],
        "retryOnNetworkError": True,
    }


def _static_providers(credentials):
    return [
        _google_provider(credentials["gemini"]),
        _gemini_proxy_provider(),
        _g4f_provider(),
        _freebuff_provider(credentials["freebuff"]),
    ]


def configured_providers(blacklist=None, environ=None):
    environ = os.environ if environ is None else environ
    blacklist = read_blacklist() if blacklist is None else configured_blacklist(blacklist)
    credentials = _provider_credentials(environ)
    providers = _open_code_providers(
        environ,
        blacklist["models"],
        environ.get("OPENCODE_API_KEY"),
    )
    providers.extend(_static_providers(credentials))
    return providers
