#!/usr/bin/env python3
import json
import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path


KEY_NAME = "FALLBACK_API_KEY"
PLACEHOLDER_PREFIX = "replace-with-"
PENDING_NAME = ".client-key-print-pending"
LEGACY_BRIDGE_ENV = "copilot-bridge.env"
BRIDGE_ENV = "opencode-bridge.env"


def _env_name(line):
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        return None
    return stripped.split("=", 1)[0].strip()


def _write_private(path, content):
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary_file:
            temporary_file.write(content)
        os.chmod(temporary_name, 0o600)
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _rename_env_variable(path, old_name, new_name):
    if not path.exists():
        return
    if path.is_symlink():
        raise ValueError(f"{path} must not be a symlink")
    lines = path.read_text(encoding="utf-8").splitlines()
    if not any(_env_name(line) == old_name for line in lines):
        return
    has_new_name = any(_env_name(line) == new_name for line in lines)
    updated = []
    for line in lines:
        name = _env_name(line)
        if name == old_name:
            if has_new_name:
                continue
            line = line.replace(old_name, new_name, 1)
        updated.append(line)
    _write_private(path, "\n".join(updated) + "\n")


def _remove_env_variable(path, name):
    if not path.exists():
        return
    if path.is_symlink():
        raise ValueError(f"{path} must not be a symlink")
    lines = path.read_text(encoding="utf-8").splitlines()
    updated = [line for line in lines if _env_name(line) != name]
    if updated != lines:
        _write_private(path, "\n".join(updated) + "\n")


def _migrate_bridge_env(config_dir):
    legacy_path = config_dir / LEGACY_BRIDGE_ENV
    current_path = config_dir / BRIDGE_ENV
    if current_path.is_symlink() or legacy_path.is_symlink():
        raise ValueError("Bridge env files must not be symlinks")

    _rename_env_variable(current_path, "COPILOT_BRIDGE_API_KEY", "OPENCODE_BRIDGE_API_KEY")
    current_lines = (
        current_path.read_text(encoding="utf-8").splitlines()
        if current_path.exists()
        else []
    )
    if current_path.exists():
        current_path.chmod(0o600)
    if not legacy_path.exists():
        return

    current_names = {name for line in current_lines if (name := _env_name(line))}
    merged_lines = list(current_lines)
    for line in legacy_path.read_text(encoding="utf-8").splitlines():
        name = _env_name(line)
        if name == "COPILOT_BRIDGE_API_KEY":
            name = "OPENCODE_BRIDGE_API_KEY"
            line = line.replace("COPILOT_BRIDGE_API_KEY", name, 1)
        if name and name in current_names:
            continue
        merged_lines.append(line)
        if name:
            current_names.add(name)
    _write_private(current_path, "\n".join(merged_lines) + "\n")


def migrate_legacy_config(config_dir):
    config_dir = Path(config_dir)
    gateway_env = config_dir / "gateway.env"
    _rename_env_variable(
        gateway_env,
        "COPILOT_BRIDGE_API_KEY",
        "OPENCODE_BRIDGE_API_KEY",
    )
    _rename_env_variable(
        gateway_env,
        "OPENCODE_BRIDGE_URL",
        "OPENCODE_AUTH_BRIDGE_URL",
    )
    _remove_env_variable(gateway_env, "COPILOT_BRIDGE_URL")
    _migrate_bridge_env(config_dir)

    blacklist_path = config_dir / "blacklist.json"
    if blacklist_path.exists():
        blacklist = json.loads(blacklist_path.read_text(encoding="utf-8"))
        if isinstance(blacklist, dict) and "providers" in blacklist:
            blacklist.pop("providers")
            _write_private(
                blacklist_path,
                json.dumps(blacklist, indent=2) + "\n",
            )


def remove_legacy_bridge_env(config_dir):
    legacy_path = Path(config_dir) / LEGACY_BRIDGE_ENV
    if legacy_path.is_symlink():
        raise ValueError(f"{legacy_path} must not be a symlink")
    if legacy_path.exists():
        legacy_path.unlink()


def _key_value(line):
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        return None
    name, value = stripped.split("=", 1)
    if name.strip() != KEY_NAME:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return value


def _configured_key(env_path):
    key = None
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            value = _key_value(line)
            if value is not None:
                key = value
    if key and not key.startswith(PLACEHOLDER_PREFIX):
        return key
    return None


def ensure_client_key(config_dir):
    config_dir = Path(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    config_dir.chmod(0o700)
    env_path = config_dir / "gateway.env"
    pending_path = config_dir / PENDING_NAME

    if env_path.is_symlink():
        raise ValueError(f"{env_path} must not be a symlink")

    existing_key = _configured_key(env_path)
    if existing_key:
        if env_path.exists():
            env_path.chmod(0o600)
        return

    key = secrets.token_urlsafe(48)
    lines = []
    if env_path.exists():
        lines = [
            line
            for line in env_path.read_text(encoding="utf-8").splitlines()
            if _key_value(line) is None
        ]
    lines.extend(["", f"{KEY_NAME}={key}"])

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".gateway.env.", dir=config_dir, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary_file:
            temporary_file.write("\n".join(lines) + "\n")
        os.chmod(temporary_name, 0o600)
        os.replace(temporary_name, env_path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)

    pending_path.touch(mode=0o600, exist_ok=True)
    pending_path.chmod(0o600)


def print_pending_client_key(config_dir, output=None):
    config_dir = Path(config_dir)
    pending_path = config_dir / PENDING_NAME
    if not pending_path.exists():
        return False

    if output is None:
        output = sys.stdout
    key = _configured_key(config_dir / "gateway.env")
    if not key:
        raise RuntimeError("The pending gateway client key is missing")

    print("Save this gateway client key; it is shown only once:", file=output)
    print(f"{KEY_NAME}={key}", file=output)
    pending_path.unlink()
    return True


def main():
    project_dir = Path(__file__).resolve().parent
    config_dir = Path.home() / ".config" / "model-fallback-gateway"
    migrate_legacy_config(config_dir)
    ensure_client_key(config_dir)
    result = subprocess.run(
        ["docker", "compose", "up", "-d", "--build", "--remove-orphans"],
        cwd=project_dir,
        check=False,
    )
    if result.returncode:
        return result.returncode
    print_pending_client_key(config_dir)
    remove_legacy_bridge_env(config_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
