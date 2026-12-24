from __future__ import annotations

from datetime import datetime, timezone


def utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def provider_family(name: str | None) -> str:
    name = str(name or "unknown")
    for prefix in (
        "opencode",
        "codex",
        "kilo",
        "freepi",
        "freebuff",
        "zai",
    ):
        if name.startswith(f"{prefix}-"):
            return prefix
    return name
