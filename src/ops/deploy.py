#!/usr/bin/env python3
# CLI output is intentionally written to stdout/stderr.
# ruff: noqa: T201
from __future__ import annotations

import getpass
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

PLACEHOLDER_PREFIX = "replace-with-"
# Freebuff is optional and fully managed by deploy: a configured key is
# validated against the local proxy and repaired when invalid; when unset the
# provider is omitted. It is deliberately not prompted for so a deploy never
# blocks on a Freebuff credential the user may not have.
PROVIDER_API_KEYS = (
    (
        "OPENCODE_API_KEY",
        "OpenCode API key (optional; press Enter for free-tier headless mode)",
    ),
    ("GEMINI_API_KEY", "Gemini API key (optional; press Enter to skip)"),
    ("ZAI_API_KEY", "Z.AI API key (optional; press Enter to skip)"),
)
OPTIONAL_PROVIDER_API_KEYS = {"OPENCODE_API_KEY", "GEMINI_API_KEY", "ZAI_API_KEY"}
DATA_VOLUMES = ("freebuff-proxy-data", "gateway-db")
CODEX_CREDENTIAL_FILES = ("auth.json", "config.toml", "models_cache.json")
# Pinned Codex image: the gateway never wants a startup update check/prompt.
CODEX_UPDATE_CHECK_KEY = "check_for_update_on_startup"
FREEPI_AUTH_FILES = (
    "credentials.json",
    "auth.json",
    "settings.json",
    "models-store.json",
    "default-model.json",
    "auto-model.json",
    "agent-drive-offer.json",
    "consent.json",
    "last-seen-version",
    "source-asked",
)
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
ZAI_MODELS_URL = "https://api.z.ai/api/paas/v4/models"
OPENCODE_MODELS_URL = "https://opencode.ai/inference/openai/v1/models"
FREEBUFF_GATEWAY_USERNAME = "fallback-gateway"


class InvalidProviderAPIKey(ValueError):  # noqa: N818 - public API name
    pass


def _env_value(line: str, name: str) -> str | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        return None
    key, value = stripped.split("=", 1)
    if key.strip() != name:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return value


def _configured_env_value(env_path: Path, name: str) -> str | None:
    value = None
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            candidate = _env_value(line, name)
            if candidate is not None:
                value = candidate
    if value is None or value.startswith(PLACEHOLDER_PREFIX):
        return None
    return value


def _is_env_assignment(line: str, name: str) -> bool:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return False
    return stripped.split("=", 1)[0].strip() == name


def _set_env_value(lines: Iterable[str], name: str, value: str) -> list[str]:
    updated = []
    replaced = False
    for line in lines:
        if _is_env_assignment(line, name):
            if not replaced:
                updated.append(f"{name}={value}")
                replaced = True
        else:
            updated.append(line)
    if not replaced:
        updated.append(f"{name}={value}")
    return updated


def _write_private_file(path: Path, parent_dir: Path | str, content: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=parent_dir, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary_file:
            temporary_file.write(content)
        temporary = Path(temporary_name)
        temporary.chmod(0o600)
        temporary.replace(path)
    finally:
        temporary = Path(temporary_name)
        if temporary.exists():
            temporary.unlink()


def _write_env_file(
    env_path: Path, config_dir: Path | str, lines: Iterable[str]
) -> None:
    _write_private_file(env_path, config_dir, "\n".join(lines) + "\n")


def _ensure_example(example: Path, target: Path, config_dir: Path | str) -> None:
    if target.is_symlink():
        raise ValueError(f"{target} must not be a symlink")
    if target.exists():
        if not target.is_file():
            raise ValueError(f"{target} must be a regular file")
        target.chmod(0o600)
        return
    if not example.is_file():
        raise FileNotFoundError(
            f"Required configuration template is missing: {example}"
        )
    _write_private_file(target, config_dir, example.read_text(encoding="utf-8"))


def _ensure_config_examples(project_dir: Path, config_dir: Path) -> None:
    examples = (
        ("gateway.env.example", "gateway.env"),
        ("freebuff.env.example", "freebuff.env"),
        ("blacklist.json.example", "blacklist.json"),
    )
    for example_name, target_name in examples:
        _ensure_example(
            project_dir / "config" / example_name,
            config_dir / target_name,
            config_dir,
        )


def ensure_local_files(
    project_dir: Path | str, config_dir: Path | str, _home_dir: Path | str
) -> None:
    # _home_dir is retained for caller compatibility; no auxiliary per-user
    # service directories are created any more (the Gemini web proxy was
    # sunset — its on-host config/data dirs, if any, are left untouched).
    project_dir = Path(project_dir)
    config_dir = Path(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    config_dir.chmod(0o700)
    _ensure_config_examples(project_dir, config_dir)


def _codex_source_home(home_dir: Path) -> Path:
    configured = os.environ.get("CODEX_HOME", "").strip()
    if configured:
        return Path(configured).expanduser()
    return home_dir / ".codex"


def _freepi_source_home(home_dir: Path) -> Path:
    configured = os.environ.get("PI_CODING_AGENT_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    return home_dir / ".free-pi" / "agent"


def _without_codex_mcp_config(content: str) -> str:
    kept: list[str] = []
    skip_section = False
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped.strip("[]").strip()
            skip_section = section == "mcp_servers" or section.startswith(
                "mcp_servers."
            )
        if skip_section:
            continue
        if stripped.split("=", 1)[0].strip() == "mcp_servers":
            continue
        kept.append(line)
    return "\n".join(kept).rstrip() + "\n"


def _pins_codex_version(content: str) -> str:
    """Force the top-level `check_for_update_on_startup = false` opt-out.

    Codex only honours the key at the top level of `config.toml`, so an
    existing top-level assignment is replaced and the key is written first.
    Assignments inside a table are left alone (they are inert).
    """
    kept: list[str] = []
    in_table = False
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_table = True
        elif (
            not in_table
            and stripped
            and not stripped.startswith("#")
            and stripped.split("=", 1)[0].strip() == CODEX_UPDATE_CHECK_KEY
        ):
            continue
        kept.append(line)
    body = "\n".join(kept).strip("\n")
    pinned = f"{CODEX_UPDATE_CHECK_KEY} = false"
    return f"{pinned}\n{body}\n" if body else f"{pinned}\n"


def _managed_codex_config(content: str) -> str:
    """Return the deploy-managed form of a Codex `config.toml`."""
    return _pins_codex_version(_without_codex_mcp_config(content))


def ensure_codex_credentials(config_dir: Path | str, home_dir: Path | str) -> None:
    """Copy the workstation's Codex sign-in into the deploy-managed home.

    Copy-if-missing: credentials already present in the managed directory are
    kept (so container-refreshed tokens survive redeploys). ``models_cache.json``
    is refreshed when the source is newer, so discovery stays current.
    """
    config_dir = Path(config_dir)
    home_dir = Path(home_dir)
    target = config_dir / "codex-home"
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    target.chmod(0o700)
    source = _codex_source_home(home_dir)
    if not source.is_dir():
        _clean_managed_config(target / "config.toml")
        return
    for name in CODEX_CREDENTIAL_FILES:
        source_file = source / name
        target_file = target / name
        if not source_file.is_file():
            continue
        if name == "config.toml":
            _copy_codex_config(source_file, target_file)
            continue
        if name == "models_cache.json":
            # Always refresh the cache so discovery reflects the latest list,
            # but only when the source actually changed.
            if (
                not target_file.exists()
                or source_file.stat().st_mtime > target_file.stat().st_mtime
            ):
                shutil.copy2(source_file, target_file)
                target_file.chmod(0o600)
            continue
        if target_file.exists():
            continue
        shutil.copy2(source_file, target_file)
        target_file.chmod(0o600)
    _clean_managed_config(target / "config.toml")


def _copy_codex_config(source_file: Path, target_file: Path) -> None:
    """Seed a managed config from the workstation, or clean an existing one."""
    if not target_file.exists():
        target_file.write_text(
            _managed_codex_config(source_file.read_text(encoding="utf-8")),
            encoding="utf-8",
        )
    else:
        _clean_managed_config(target_file)
    if target_file.exists():
        target_file.chmod(0o600)


def _clean_managed_config(path: Path) -> None:
    """Rewrite an existing managed config to drop stale MCP/update settings."""
    if not path.is_file():
        return
    existing = path.read_text(encoding="utf-8")
    cleaned = _managed_codex_config(existing)
    if cleaned != existing:
        path.write_text(cleaned, encoding="utf-8")
        path.chmod(0o600)


def ensure_freepi_credentials(config_dir: Path | str, home_dir: Path | str) -> None:
    """Copy the workstation's free-pi sign-in into the deploy-managed agent dir.

    Copy-if-missing: credentials already present in the managed directory are
    kept (so refreshed tokens survive redeploys).
    """
    config_dir = Path(config_dir)
    home_dir = Path(home_dir)
    target = config_dir / "freepi-agent"
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    target.chmod(0o700)
    source = _freepi_source_home(home_dir)
    if not source.is_dir():
        return
    for name in FREEPI_AUTH_FILES:
        source_file = source / name
        target_file = target / name
        if not source_file.is_file() or target_file.exists():
            continue
        shutil.copy2(source_file, target_file)
        target_file.chmod(0o600)


def _current_env_value(lines: Iterable[str], name: str) -> str | None:
    return next(
        (value for line in lines if (value := _env_value(line, name)) is not None),
        None,
    )


def _provider_key_is_configured(configured: str | None) -> bool:
    if configured is None or configured.startswith(PLACEHOLDER_PREFIX):
        return False
    return configured != ""


def _parse_env_file(env_path: Path) -> list[str]:
    if env_path.is_symlink():
        raise ValueError(f"{env_path} must not be a symlink")
    if not env_path.exists():
        return []
    return env_path.read_text(encoding="utf-8").splitlines()


def _prompt_provider_key(
    name: str,
    label: str,
    prompt: Callable[[str], str],
    validator: Callable[[str, str], None],
) -> str | None:
    while True:
        value = prompt(f"{label} ({name}): ").strip()
        if not value:
            if name in OPTIONAL_PROVIDER_API_KEYS:
                return None
            raise ValueError(f"{name} is required")
        if "\n" in value or "\r" in value:
            raise ValueError(f"{name} must be a single-line value")
        try:
            validator(name, value)
        except InvalidProviderAPIKey:
            print(
                f"{name} was rejected by the provider; please try again.",
                file=sys.stderr,
            )
            continue
        return value


def _ensure_provider_key(
    lines: list[str],
    name: str,
    label: str,
    prompt: Callable[[str], str],
    validator: Callable[[str, str], None],
) -> tuple[list[str], bool]:
    configured = _current_env_value(lines, name)
    if _provider_key_is_configured(configured):
        return lines, False
    value = _prompt_provider_key(name, label, prompt, validator)
    if value is None:
        if name == "OPENCODE_API_KEY":
            print(f"{name} not set; using free-tier headless OpenCode mode.")
        else:
            print(
                f"{name} not set; skipping {name.replace('_API_KEY', '').title()} provider."
            )
        value = ""
    return _set_env_value(lines, name, value), True


def ensure_provider_api_keys(config_dir: Path | str) -> None:
    config_dir = Path(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    config_dir.chmod(0o700)
    env_path = config_dir / "gateway.env"
    lines = _parse_env_file(env_path)
    prompt = getpass.getpass
    validator = validate_provider_api_key
    changed = False
    for name, label in PROVIDER_API_KEYS:
        lines, updated = _ensure_provider_key(lines, name, label, prompt, validator)
        changed = changed or updated
    if changed:
        _write_env_file(env_path, config_dir, lines)


def _env_last_value(lines: Iterable[str], name: str) -> str | None:
    value = None
    for line in lines:
        candidate = _env_value(line, name)
        if candidate is not None:
            value = candidate
    return value


def _persist_if_changed(
    env_path: Path, config_dir: Path | str, lines: list[str], updated: list[str]
) -> None:
    if updated != lines:
        _write_env_file(env_path, config_dir, updated)
    elif env_path.exists():
        env_path.chmod(0o600)
    else:
        _write_env_file(env_path, config_dir, updated)


def ensure_freebuff_admin_credentials(config_dir: Path | str) -> tuple[str, str]:
    config_dir = Path(config_dir)
    env_path = config_dir / "freebuff.env"
    lines = _parse_env_file(env_path)
    username = _env_last_value(lines, "ADMIN_USERNAME")
    password = _env_last_value(lines, "ADMIN_PASSWORD")
    if not username or username.startswith(PLACEHOLDER_PREFIX):
        username = "admin"
    if not password or password.startswith(PLACEHOLDER_PREFIX):
        password = secrets.token_urlsafe(32)
    updated = _set_env_value(lines, "ADMIN_USERNAME", username)
    updated = _set_env_value(updated, "ADMIN_PASSWORD", password)
    _persist_if_changed(env_path, config_dir, lines, updated)
    return username, password


def _freebuff_url(path: str) -> str:
    return f"http://{engine_host()}:8787{path}"


def _freebuff_request(
    path: str, method: str, body: object, cookie: str | None
) -> Request:
    headers = {}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
    if cookie:
        headers["Cookie"] = cookie
    return Request(_freebuff_url(path), data=data, headers=headers, method=method)  # noqa: S310 - configured upstream URL


def _freebuff_json_request(
    path: str,
    method: str = "GET",
    body: object = None,
    cookie: str | None = None,
    timeout: float = 10,
) -> tuple[object, object]:
    request = _freebuff_request(path, method, body, cookie)
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - configured upstream URL
            return json.loads(response.read().decode("utf-8")), response.headers
    except HTTPError as error:
        raise RuntimeError(
            f"Freebuff {method} {path} returned HTTP {error.code}"
        ) from None


def _session_cookie(headers: object) -> str:
    set_cookie = headers.get("Set-Cookie")
    if not set_cookie:
        raise RuntimeError("Freebuff admin login did not return a session cookie")
    return set_cookie.split(";", 1)[0]


def _freebuff_admin_session(username: str, password: str) -> str:
    login, headers = _freebuff_json_request(
        "/api/auth/login",
        method="POST",
        body={"username": username, "password": password},
    )
    if login.get("ok") is not True or login.get("user", {}).get("role") != "admin":
        raise RuntimeError("Unable to authenticate to Freebuff as its admin user")
    return _session_cookie(headers)


def _existing_gateway_user(users: Iterable[object]) -> dict[str, object] | None:
    return next(
        (
            user
            for user in users
            if isinstance(user, dict)
            and user.get("username") == FREEBUFF_GATEWAY_USERNAME
        ),
        None,
    )


def _freebuff_gateway_user(cookie: str) -> object:
    users_response, _ = _freebuff_json_request("/api/users", cookie=cookie)
    users = users_response.get("data")
    if not isinstance(users, list):
        raise RuntimeError("Freebuff returned an invalid user list")
    existing = _existing_gateway_user(users)
    if existing is not None:
        return existing
    created, _ = _freebuff_json_request(
        "/api/users",
        method="POST",
        body={
            "username": FREEBUFF_GATEWAY_USERNAME,
            "password": secrets.token_urlsafe(32),
            "role": "user",
        },
        cookie=cookie,
    )
    return created.get("user")


def ensure_freebuff_gateway_api_key(
    config_dir: Path | str, username: str, password: str
) -> None:
    cookie = _freebuff_admin_session(username, password)
    gateway_user = _freebuff_gateway_user(cookie)
    if not isinstance(gateway_user, dict) or gateway_user.get("role") != "user":
        raise RuntimeError("Freebuff gateway user is missing or is not a regular user")
    api_key = gateway_user.get("apiKey")
    if not isinstance(api_key, str) or not api_key:
        raise RuntimeError("Freebuff did not return an API key for the gateway user")
    env_path = Path(config_dir) / "gateway.env"
    lines = _parse_env_file(env_path)
    _write_env_file(
        env_path,
        config_dir,
        _set_env_value(lines, "FREEBUFF_API_KEY", api_key),
    )


def _key_validation_request(name: str, value: str) -> Request:
    if name == "OPENCODE_API_KEY":
        return Request(
            OPENCODE_MODELS_URL, headers={"Authorization": f"Bearer {value}"}
        )
    if name == "GEMINI_API_KEY":
        return Request(GEMINI_MODELS_URL, headers={"x-goog-api-key": value})
    if name == "ZAI_API_KEY":
        return Request(ZAI_MODELS_URL, headers={"Authorization": f"Bearer {value}"})
    if name == "FREEBUFF_API_KEY":
        return Request(  # noqa: S310 - configured upstream URL
            _freebuff_url("/v1/models"),
            headers={"Authorization": f"Bearer {value}"},
        )
    raise ValueError(f"Unknown provider API key: {name}")


def validate_provider_api_key(name: str, value: str) -> None:
    request = _key_validation_request(name, value)
    try:
        with urlopen(request, timeout=10) as response:  # noqa: S310 - configured upstream URL
            status = response.status
    except HTTPError as error:
        if error.code in {400, 401, 403}:
            raise InvalidProviderAPIKey from None
        if error.code == 429:
            return
        raise RuntimeError(
            f"Unable to validate {name}: provider returned HTTP {error.code}"
        ) from None
    except URLError as error:
        raise RuntimeError(
            f"Unable to reach the provider to validate {name}"
        ) from error
    if status not in {200, 429}:
        raise RuntimeError(
            f"Unable to validate {name}: provider returned HTTP {status}"
        )


def refresh_freebuff_catalog(username: str, password: str) -> bool:
    """Probe the Freebuff upstream catalog so its `/v1/models` is populated."""
    try:
        cookie = _freebuff_admin_session(username, password)
        response, _ = _freebuff_json_request(
            "/api/accounts/refresh",
            method="POST",
            body={},
            cookie=cookie,
            timeout=30,
        )
    except (RuntimeError, OSError, ValueError) as error:
        print(f"[deploy] Freebuff catalog refresh failed: {error}", flush=True)
        return False
    if response.get("ok") is not True:
        print("[deploy] Freebuff catalog refresh returned an error", flush=True)
        return False
    return True


def _freebuff_health() -> str | None:
    try:
        with urlopen(_freebuff_url("/healthz"), timeout=2) as response:  # noqa: S310 - configured upstream URL
            return None if response.status == 200 else f"HTTP {response.status}"
    except HTTPError as error:
        return f"HTTP {error.code}"
    except URLError as error:
        return str(error.reason)


def _wait_for_freebuff(deadline: float) -> None:
    last_error = "service did not become ready"
    while time.monotonic() < deadline:
        last_error = _freebuff_health()
        if last_error is None:
            return
        time.sleep(2)
    raise RuntimeError(f"Freebuff did not become ready: {last_error}")


def prepare_freebuff_for_key_setup(project_dir: Path | str) -> None:
    result = subprocess.run(
        ["docker", "compose", "up", "-d", "freebuff-proxy"],  # noqa: S607 - resolve CLI from PATH
        cwd=project_dir,
        check=False,
    )
    if result.returncode:
        raise RuntimeError("Unable to start Freebuff to validate its API key")
    _wait_for_freebuff(time.monotonic() + 180)


def remove_client_key(config_dir: Path | str) -> None:
    config_dir = Path(config_dir)
    env_path = config_dir / "gateway.env"
    if env_path.is_symlink():
        raise ValueError(f"{env_path} must not be a symlink")
    pending_path = config_dir / ".client-key-print-pending"
    if pending_path.is_symlink():
        raise ValueError(f"{pending_path} must not be a symlink")
    if pending_path.exists():
        pending_path.unlink()
    if not env_path.exists():
        return
    lines = env_path.read_text(encoding="utf-8").splitlines()
    updated = [line for line in lines if _env_value(line, "FALLBACK_API_KEY") is None]
    if updated != lines:
        _write_env_file(env_path, config_dir, updated)


def _ensure_volume(volume_name: str) -> None:
    inspected = subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["docker", "volume", "inspect", volume_name],  # noqa: S607 - resolve CLI from PATH
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if inspected.returncode == 0:
        return
    created = subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["docker", "volume", "create", volume_name],  # noqa: S607 - resolve CLI from PATH
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if created.returncode != 0:
        raise RuntimeError(f"Unable to create Docker volume {volume_name}")


def ensure_gateway_state_volume() -> None:
    """Ensure the durable gateway state volume exists.

    `gateway-db` is declared external in compose.yaml with name `gateway-db`,
    so `docker compose up` recreates it when missing; creating it here too
    keeps local (non-compose) deployments working.
    """
    _ensure_volume("gateway-db")


def ensure_docker_volumes() -> None:
    """Create the persistent data volumes that back the deployed services.

    `freebuff-proxy-data` holds the Freebuff proxy catalog; `gateway-db`
    holds gateway state (scores, counters, cooldowns) on /data inside the
    gateway container. Both are required before `compose up`, otherwise the
    gateway would start without a state volume.
    """
    for volume_name in DATA_VOLUMES:
        _ensure_volume(volume_name)


def engine_host() -> str:
    """Host of the Docker engine for reaching host-network services."""
    docker_host = os.environ.get("DOCKER_HOST", "").strip()
    if not docker_host or docker_host.startswith("unix://"):
        return "127.0.0.1"
    hostname = urlsplit(docker_host).hostname or ""
    if hostname in {"", "127.0.0.1", "localhost", "::1"}:
        return "127.0.0.1"
    return f"[{hostname}]" if ":" in hostname else hostname


def engine_is_local() -> bool:
    """True when the Docker engine shares the client's filesystem."""
    docker_host = os.environ.get("DOCKER_HOST", "").strip()
    if not docker_host or docker_host.startswith("unix://"):
        return True
    hostname = urlsplit(docker_host).hostname or ""
    return hostname in {"", "127.0.0.1", "localhost", "::1"}


def _engine_tar_install(
    config_dir: Path, entries: list[str], *, skip_old: bool
) -> None:
    """Extract local config entries into the engine host via the Docker API."""
    if not entries:
        return
    tar_result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["tar", "-cf", "-", "-C", str(config_dir), *entries],  # noqa: S607 - resolve CLI from PATH
        capture_output=True,
        check=False,
    )
    if tar_result.returncode:
        raise RuntimeError("Unable to package config for the Docker host")
    extract = "tar -xf - -C /config"
    if skip_old:
        extract += " --skip-old-files"
    owner = f"{os.getuid()}:{os.getgid()}"
    paths = " ".join(f"/config/{name}" for name in entries)
    result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [  # noqa: S607 - resolve CLI from PATH
            "docker",
            "run",
            "--rm",
            "-i",
            "-v",
            f"{config_dir}:/config",
            "--entrypoint",
            "sh",
            "model-fallback-gateway:local",
            "-c",
            f"mkdir -p /config && {extract} && chown -R {owner} {paths}",
        ],
        input=tar_result.stdout,
        check=False,
    )
    if result.returncode:
        raise RuntimeError("Unable to sync config to the Docker host")


def sync_engine_config(config_dir: Path) -> None:
    """Make bind-mounted config files available on the Docker engine host."""
    if engine_is_local():
        return
    directories = [
        name
        for name in ("codex-home", "freepi-agent")
        if (config_dir / name).is_dir() and any((config_dir / name).iterdir())
    ]
    _engine_tar_install(config_dir, directories, skip_old=True)
    if (config_dir / "blacklist.json").is_file():
        _engine_tar_install(config_dir, ["blacklist.json"], skip_old=False)


def _freebuff_key_is_valid(api_key: str | None) -> bool:
    if not api_key:
        return False
    try:
        validate_provider_api_key("FREEBUFF_API_KEY", api_key)
    except InvalidProviderAPIKey:
        return False
    return True


def _ensure_freebuff_access(project_dir: Path, config_dir: Path) -> tuple[str, str]:
    admin_username, admin_password = ensure_freebuff_admin_credentials(config_dir)
    prepare_freebuff_for_key_setup(project_dir)
    freebuff_key = _configured_env_value(config_dir / "gateway.env", "FREEBUFF_API_KEY")
    if not _freebuff_key_is_valid(freebuff_key):
        ensure_freebuff_gateway_api_key(config_dir, admin_username, admin_password)
    return admin_username, admin_password


def _compose_up(
    project_dir: Path | str,
    freebuff_admin: tuple[str, str],
) -> int:
    def up(services: tuple[str, ...], build: bool) -> int:
        args = ["docker", "compose", "up", "-d", "--remove-orphans"]
        args.append("--build" if build else "--no-build")
        args.extend(services)
        return subprocess.run(args, cwd=project_dir, check=False).returncode  # noqa: S603 - fixed argv, no shell

    # Start the proxy first: it never auto-probes its upstream catalog on
    # startup, so the admin refresh must run after the proxy container is
    # recreated and before the gateway discovers models from /v1/models.
    if up(("freebuff-proxy",), True):
        return 1
    _wait_for_freebuff(time.monotonic() + 120)
    refresh_freebuff_catalog(*freebuff_admin)
    return up(("gateway",), False)


def _build_gateway_image(project_dir: Path | str) -> int:
    result = subprocess.run(
        ["docker", "compose", "build", "gateway"],  # noqa: S607 - resolve CLI from PATH
        cwd=project_dir,
        check=False,
    )
    return result.returncode


def _local_deploy(project_dir: Path) -> int:
    home_dir = Path.home()
    config_dir = home_dir / ".config" / "model-fallback-gateway"
    ensure_local_files(project_dir, config_dir, home_dir)
    ensure_codex_credentials(config_dir, home_dir)
    ensure_freepi_credentials(config_dir, home_dir)
    remove_client_key(config_dir)
    ensure_docker_volumes()
    ensure_provider_api_keys(config_dir)
    freebuff_admin = _ensure_freebuff_access(project_dir, config_dir)
    build_status = _build_gateway_image(project_dir)
    if build_status:
        return build_status
    sync_engine_config(config_dir)
    return _compose_up(project_dir, freebuff_admin)


def main() -> int:
    project_dir = Path(__file__).resolve().parents[2]
    return _local_deploy(project_dir)


if __name__ == "__main__":
    sys.exit(main())
