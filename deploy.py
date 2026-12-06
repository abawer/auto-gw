#!/usr/bin/env python3
import getpass
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


PLACEHOLDER_PREFIX = "replace-with-"
PROVIDER_API_KEYS = (
    ("OPENCODE_API_KEY", "OpenCode API key (optional; press Enter for free-tier headless mode)"),
    ("GEMINI_API_KEY", "Gemini API key"),
    ("FREEBUFF_API_KEY", "Freebuff API key"),
)
OPTIONAL_PROVIDER_API_KEYS = {"OPENCODE_API_KEY"}
DATA_VOLUMES = (
    "freebuff-proxy-data",
    "g4f_har_cookies",
    "g4f_generated_media",
)
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
FREEBUFF_MODELS_URL = "http://127.0.0.1:8787/v1/models"
OPENCODE_MODELS_URL = "https://opencode.ai/inference/openai/v1/models"
FREEBUFF_BASE_URL = "http://127.0.0.1:8787"
FREEBUFF_GATEWAY_USERNAME = "fallback-gateway"


class InvalidProviderAPIKey(ValueError):
    pass


def _env_value(line, name):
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


def _configured_env_value(env_path, name):
    value = None
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            candidate = _env_value(line, name)
            if candidate is not None:
                value = candidate
    if value is None:
        return None
    if value.startswith(PLACEHOLDER_PREFIX):
        return None
    return value


def _set_env_value(lines, name, value):
    updated = []
    replaced = False
    for line in lines:
        stripped = line.strip()
        is_assignment = (
            stripped
            and not stripped.startswith("#")
            and stripped.split("=", 1)[0].strip() == name
        )
        if is_assignment:
            if not replaced:
                updated.append(f"{name}={value}")
                replaced = True
        else:
            updated.append(line)
    if not replaced:
        updated.append(f"{name}={value}")
    return updated


def _write_private_file(path, parent_dir, content):
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=parent_dir, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary_file:
            temporary_file.write(content)
        os.chmod(temporary_name, 0o600)
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _write_env_file(env_path, config_dir, lines):
    _write_private_file(env_path, config_dir, "\n".join(lines) + "\n")


def _ensure_directory(path, mode=0o700):
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"{path} must not be a symlink")
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"{path} must be a directory")
        return
    path.mkdir(parents=True, mode=mode)
    path.chmod(mode)


def ensure_local_files(project_dir, config_dir, home_dir):
    project_dir = Path(project_dir)
    config_dir = Path(config_dir)
    home_dir = Path(home_dir)
    config_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    config_dir.chmod(0o700)

    examples = (
        ("gateway.env.example", "gateway.env"),
        ("freebuff.env.example", "freebuff.env"),
        ("blacklist.json.example", "blacklist.json"),
    )
    for example_name, target_name in examples:
        target = config_dir / target_name
        if target.is_symlink():
            raise ValueError(f"{target} must not be a symlink")
        if target.exists():
            if not target.is_file():
                raise ValueError(f"{target} must be a regular file")
            target.chmod(0o600)
            continue
        example = project_dir / "config" / example_name
        if not example.is_file():
            raise FileNotFoundError(f"Required configuration template is missing: {example}")
        _write_private_file(
            target,
            config_dir,
            example.read_text(encoding="utf-8"),
        )

    _ensure_directory(
        home_dir / "gemini-web-to-openai-proxy" / "deploy" / "config"
    )
    _ensure_directory(
        home_dir / "gemini-web-to-openai-proxy" / "gwop-data"
    )




def ensure_provider_api_keys(config_dir, prompt=None, validator=None):
    config_dir = Path(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    config_dir.chmod(0o700)
    env_path = config_dir / "gateway.env"
    if env_path.is_symlink():
        raise ValueError(f"{env_path} must not be a symlink")

    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    if prompt is None:
        prompt = getpass.getpass
    if validator is None:
        validator = validate_provider_api_key

    changed = False
    for name, label in PROVIDER_API_KEYS:
        configured = next(
            (value for line in lines if (value := _env_value(line, name)) is not None),
            None,
        )
        if configured is not None and not configured.startswith(PLACEHOLDER_PREFIX):
            # Empty string means "explicitly unset" (used for optional keys like free-tier mode).
            if configured == "" and name in OPTIONAL_PROVIDER_API_KEYS:
                continue
            if configured != "":
                continue

        while True:
            value = prompt(f"{label} ({name}): ").strip()
            if not value:
                if name in OPTIONAL_PROVIDER_API_KEYS:
                    replacement = f"{name}="
                    updated_lines = []
                    replaced = False
                    for line in lines:
                        if _env_value(line, name) is not None or (
                            line.strip().split("=", 1)[0].strip() == name
                            and not line.strip().startswith("#")
                        ):
                            if not replaced:
                                updated_lines.append(replacement)
                                replaced = True
                        else:
                            updated_lines.append(line)
                    if not replaced:
                        updated_lines.append(replacement)
                    lines = updated_lines
                    changed = True
                    print(f"{name} not set; using free-tier headless OpenCode mode.")
                    break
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
            break

        replacement = f"{name}={value}"
        updated_lines = []
        replaced = False
        for line in lines:
            if _env_value(line, name) is not None or (
                line.strip().split("=", 1)[0].strip() == name
                and not line.strip().startswith("#")
            ):
                if not replaced:
                    updated_lines.append(replacement)
                    replaced = True
            else:
                updated_lines.append(line)
        if not replaced:
            updated_lines.append(replacement)
        lines = updated_lines
        changed = True

    if changed:
        _write_env_file(env_path, config_dir, lines)


def ensure_freebuff_admin_credentials(config_dir):
    config_dir = Path(config_dir)
    env_path = config_dir / "freebuff.env"
    if env_path.is_symlink():
        raise ValueError(f"{env_path} must not be a symlink")
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []

    username = None
    password = None
    for line in lines:
        candidate = _env_value(line, "ADMIN_USERNAME")
        if candidate is not None:
            username = candidate
        candidate = _env_value(line, "ADMIN_PASSWORD")
        if candidate is not None:
            password = candidate
    if not username or username.startswith(PLACEHOLDER_PREFIX):
        username = "admin"
    if not password or password.startswith(PLACEHOLDER_PREFIX):
        password = secrets.token_urlsafe(32)

    updated = _set_env_value(lines, "ADMIN_USERNAME", username)
    updated = _set_env_value(updated, "ADMIN_PASSWORD", password)
    if updated != lines:
        _write_env_file(env_path, config_dir, updated)
    elif env_path.exists():
        env_path.chmod(0o600)
    else:
        _write_env_file(env_path, config_dir, updated)
    return username, password


def _freebuff_json_request(path, method="GET", body=None, cookie=None):
    headers = {}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if cookie:
        headers["Cookie"] = cookie
    request = Request(
        FREEBUFF_BASE_URL + path,
        data=data,
        headers=headers,
        method=method,
    )
    try:
        with urlopen(request, timeout=10) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result, response.headers
    except HTTPError as error:
        raise RuntimeError(
            f"Freebuff {method} {path} returned HTTP {error.code}"
        ) from None


def ensure_freebuff_gateway_api_key(config_dir, username, password):
    login, headers = _freebuff_json_request(
        "/api/auth/login",
        method="POST",
        body={"username": username, "password": password},
    )
    if login.get("ok") is not True or login.get("user", {}).get("role") != "admin":
        raise RuntimeError("Unable to authenticate to Freebuff as its admin user")
    set_cookie = headers.get("Set-Cookie")
    if not set_cookie:
        raise RuntimeError("Freebuff admin login did not return a session cookie")
    cookie = set_cookie.split(";", 1)[0]

    users_response, _ = _freebuff_json_request("/api/users", cookie=cookie)
    users = users_response.get("data")
    if not isinstance(users, list):
        raise RuntimeError("Freebuff returned an invalid user list")
    gateway_user = next(
        (
            user for user in users
            if isinstance(user, dict)
            and user.get("username") == FREEBUFF_GATEWAY_USERNAME
        ),
        None,
    )
    if gateway_user is None:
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
        gateway_user = created.get("user")
    if not isinstance(gateway_user, dict) or gateway_user.get("role") != "user":
        raise RuntimeError("Freebuff gateway user is missing or is not a regular user")

    api_key = gateway_user.get("apiKey")
    if not isinstance(api_key, str) or not api_key:
        raise RuntimeError("Freebuff did not return an API key for the gateway user")

    env_path = Path(config_dir) / "gateway.env"
    if env_path.is_symlink():
        raise ValueError(f"{env_path} must not be a symlink")
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    _write_env_file(
        env_path,
        config_dir,
        _set_env_value(lines, "FREEBUFF_API_KEY", api_key),
    )


def validate_provider_api_key(name, value):
    if name == "OPENCODE_API_KEY":
        request = Request(
            OPENCODE_MODELS_URL,
            headers={"Authorization": f"Bearer {value}"},
        )
    elif name == "GEMINI_API_KEY":
        request = Request(GEMINI_MODELS_URL, headers={"x-goog-api-key": value})
    elif name == "FREEBUFF_API_KEY":
        request = Request(
            FREEBUFF_MODELS_URL,
            headers={"Authorization": f"Bearer {value}"},
        )
    else:
        raise ValueError(f"Unknown provider API key: {name}")

    try:
        with urlopen(request, timeout=10) as response:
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
        raise RuntimeError(f"Unable to reach the provider to validate {name}") from error

    if status not in {200, 429}:
        raise RuntimeError(
            f"Unable to validate {name}: provider returned HTTP {status}"
        )


def prepare_freebuff_for_key_setup(project_dir):
    result = subprocess.run(
        ["docker", "compose", "up", "-d", "freebuff-proxy"],
        cwd=project_dir,
        check=False,
    )
    if result.returncode:
        raise RuntimeError("Unable to start Freebuff to validate its API key")

    deadline = time.monotonic() + 180
    last_error = "service did not become ready"
    while time.monotonic() < deadline:
        try:
            with urlopen("http://127.0.0.1:8787/healthz", timeout=2) as response:
                if response.status == 200:
                    return
                last_error = f"HTTP {response.status}"
        except HTTPError as error:
            last_error = f"HTTP {error.code}"
        except URLError as error:
            last_error = str(error.reason)
        time.sleep(2)
    raise RuntimeError(f"Freebuff did not become ready: {last_error}")


def remove_client_key(config_dir):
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
    updated = [
        line for line in lines
        if _env_value(line, "FALLBACK_API_KEY") is None
    ]
    if updated != lines:
        _write_env_file(env_path, config_dir, updated)


def ensure_docker_volumes(run=None):
    if run is None:
        run = subprocess.run
    for volume_name in DATA_VOLUMES:
        inspected = run(
            ["docker", "volume", "inspect", volume_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if inspected.returncode == 0:
            continue
        created = run(
            ["docker", "volume", "create", volume_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if created.returncode != 0:
            raise RuntimeError(f"Unable to create Docker volume {volume_name}")


def remote_docker_target(environ=None):
    """Return (ssh_destination, port) when DOCKER_HOST targets a remote SSH host."""
    environ = os.environ if environ is None else environ
    docker_host = environ.get("DOCKER_HOST", "").strip()
    if not docker_host or docker_host.startswith("unix://"):
        return None
    parsed = urlsplit(docker_host)
    hostname = parsed.hostname or ""
    if hostname in {"", "127.0.0.1", "localhost", "::1"}:
        return None
    if parsed.scheme != "ssh":
        raise RuntimeError(
            "Remote non-SSH DOCKER_HOST is not supported; run deploy.py on the Docker host"
        )
    destination = f"{parsed.username}@{hostname}" if parsed.username else hostname
    port = str(parsed.port) if parsed.port else None
    return destination, port


def deploy_over_ssh(project_dir, destination, port=None):
    """Sync the project directory and run deploy.py directly on the remote Docker host."""
    ssh_base = ["ssh"]
    if port:
        ssh_base.extend(["-p", port])
    tar_process = subprocess.Popen(
        [
            "tar",
            "-cf",
            "-",
            "--exclude=.git",
            "--exclude=__pycache__",
            "--exclude=.pytest_cache",
            "-C",
            str(project_dir),
            ".",
        ],
        stdout=subprocess.PIPE,
    )
    try:
        sync_result = subprocess.run(
            [*ssh_base, destination, "mkdir -p ~/model-fallback-gateway && tar -xf - -C ~/model-fallback-gateway"],
            stdin=tar_process.stdout,
            check=False,
        )
        if tar_process.stdout:
            tar_process.stdout.close()
        tar_returncode = tar_process.wait()
    except Exception:
        tar_process.kill()
        tar_process.wait()
        raise
    if tar_returncode or sync_result.returncode:
        raise RuntimeError(f"Unable to sync project files to {destination}")

    ssh_run = ["ssh"]
    if sys.stdin.isatty():
        ssh_run.append("-t")
    if port:
        ssh_run.extend(["-p", port])
    ssh_run.extend([
        destination,
        "cd ~/model-fallback-gateway && env -u DOCKER_HOST python3 deploy.py",
    ])
    return subprocess.run(ssh_run, check=False).returncode


def _freebuff_key_is_valid(api_key):
    if not api_key:
        return False
    try:
        validate_provider_api_key("FREEBUFF_API_KEY", api_key)
    except InvalidProviderAPIKey:
        return False
    return True


def main():
    project_dir = Path(__file__).resolve().parent
    remote_target = remote_docker_target()
    if remote_target is not None:
        return deploy_over_ssh(project_dir, *remote_target)

    home_dir = Path.home()
    config_dir = home_dir / ".config" / "model-fallback-gateway"
    ensure_local_files(project_dir, config_dir, home_dir)
    remove_client_key(config_dir)
    ensure_docker_volumes()
    admin_username, admin_password = ensure_freebuff_admin_credentials(config_dir)
    prepare_freebuff_for_key_setup(project_dir)
    freebuff_key = _configured_env_value(config_dir / "gateway.env", "FREEBUFF_API_KEY")
    if not _freebuff_key_is_valid(freebuff_key):
        ensure_freebuff_gateway_api_key(
            config_dir,
            admin_username,
            admin_password,
        )
    ensure_provider_api_keys(config_dir)
    result = subprocess.run(
        ["docker", "compose", "up", "-d", "--build", "--remove-orphans"],
        cwd=project_dir,
        check=False,
    )
    if result.returncode:
        return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
