from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path

DEFAULT_CODEX_COMMAND = "codex"
CODEX_HOME_ENV = "CODEX_HOME"
CODEX_LOGIN_STATUS_TIMEOUT_SECONDS = 10.0
CODEX_MODELS_CACHE_NAME = "models_cache.json"
CODEX_VISIBLE_MODEL_VISIBILITY = "list"


def codex_home(environ: Mapping[str, str]) -> Path:
    """Return the Codex home directory (`$CODEX_HOME` or `~/.codex`)."""
    configured = (environ.get(CODEX_HOME_ENV) or "").strip()
    return Path(configured).expanduser() if configured else Path.home() / ".codex"


def codex_signed_in(
    command: str = DEFAULT_CODEX_COMMAND,
    timeout: float = CODEX_LOGIN_STATUS_TIMEOUT_SECONDS,
) -> bool:
    """Return True when the Codex CLI reports an active sign-in."""
    try:
        completed = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [command, "login", "status"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


def _normalized_exclusions(exclusions: Iterable[object]) -> list[str]:
    return [
        exclusion.strip().lower()
        for exclusion in exclusions
        if isinstance(exclusion, str) and exclusion.strip()
    ]


def _is_blacklisted(model_id: str, exclusions: list[str]) -> bool:
    lowered = model_id.lower()
    return any(exclusion in lowered for exclusion in exclusions)


def _priority_key(entry: Mapping[str, object]) -> int:
    priority = entry.get("priority")
    return priority if isinstance(priority, int) else 10**9


def _visible_entries(value: object) -> list[Mapping[str, object]]:
    entries = value.get("models") if isinstance(value, dict) else None
    if not isinstance(entries, list):
        return []
    return [
        entry
        for entry in entries
        if isinstance(entry, dict)
        and entry.get("visibility") == CODEX_VISIBLE_MODEL_VISIBILITY
    ]


def filter_codex_models(
    entries: object, exclusions: Iterable[object] = ()
) -> list[str]:
    """Return visible Codex model slugs in priority order, blacklist-filtered."""
    lowered_exclusions = _normalized_exclusions(exclusions)
    selected = []
    seen = set()
    for entry in sorted(_visible_entries(entries), key=_priority_key):
        slug = entry.get("slug")
        if not isinstance(slug, str) or not slug.strip():
            continue
        slug = slug.strip()
        if slug in seen or _is_blacklisted(slug, lowered_exclusions):
            continue
        seen.add(slug)
        selected.append(slug)
    return selected


def discover_codex_models(home: Path, exclusions: Iterable[str] = ()) -> list[str]:
    """Read the Codex CLI model cache, raising RuntimeError on read failures."""
    cache_path = home / CODEX_MODELS_CACHE_NAME
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"Unable to read Codex model cache {cache_path}: {error}"
        ) from error
    return filter_codex_models(payload, exclusions)
