from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def provider_family(name: str | None) -> str:
    name = str(name or "unknown")
    if name.startswith("opencode-"):
        return "opencode"
    if name.startswith("codex-"):
        return "codex"
    if name.startswith("kilo-"):
        return "kilo"
    if name.startswith("freepi-"):
        return "freepi"
    if name.startswith("freebuff-"):
        return "freebuff"
    return name


def _empty_counter() -> dict[str, int]:
    return {"total": 0, "succeeded": 0, "failed": 0}


class GatewayStats:
    def __init__(self, providers: Iterable[Any] | None = None) -> None:
        self._lock = threading.Lock()
        self._now = utc_now_iso
        self._started_at = self._now()
        self._last_used_at = None
        self._totals = _empty_counter()
        self._proxies = {}
        for provider in providers or []:
            name = getattr(provider, "name", None) or provider.get("name")
            model = getattr(provider, "model", None) or provider.get("model")
            self._entry(name, model)

    def record_attempt(self, provider: str, model: str | None) -> None:
        with self._lock:
            self._totals["total"] += 1
            entry = self._entry(provider, model)
            entry["requests"]["total"] += 1

    def record_success(self, provider: str, model: str | None) -> None:
        now = self._now()
        with self._lock:
            self._totals["succeeded"] += 1
            self._last_used_at = now
            entry = self._entry(provider, model)
            entry["requests"]["succeeded"] += 1
            entry["last_used_at"] = now

    def record_failure(self, provider: str, model: str | None) -> None:
        with self._lock:
            self._totals["failed"] += 1
            entry = self._entry(provider, model)
            entry["requests"]["failed"] += 1

    def record_rotated(self, provider: str, model: str | None) -> None:
        with self._lock:
            entry = self._entry(provider, model)
            entry["rotated"] = entry.get("rotated", 0) + 1

    def _entry(self, provider: str | None, model: str | None) -> dict[str, Any]:
        provider = provider_family(provider)
        model = str(model or "unknown")
        proxy = self._proxies.setdefault(provider, {})
        if model not in proxy:
            proxy[model] = {
                "model": model,
                "last_used_at": None,
                "requests": _empty_counter(),
                "rotated": 0,
            }
        return proxy[model]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            started_at = self._started_at
            last_used_at = self._last_used_at
            totals = dict(self._totals)
            proxies = {
                provider: [
                    {
                        "model": model["model"],
                        "last_used_at": model["last_used_at"],
                        "requests": dict(model["requests"]),
                        "rotated": model.get("rotated", 0),
                    }
                    for model in models.values()
                ]
                for provider, models in self._proxies.items()
            }
        return self._sorted_snapshot(started_at, last_used_at, totals, proxies)

    @staticmethod
    def _model_sort_key(item: Mapping[str, Any]) -> tuple[int, str, str]:
        # Most recent first; nulls last. Tie-break by model name for stability.
        last_used_at = item.get("last_used_at")
        return (0 if last_used_at else 1, last_used_at or "", item.get("model", ""))

    def _sorted_snapshot(
        self,
        started_at: str,
        last_used_at: str | None,
        totals: dict[str, int],
        proxies: dict[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        proxy_items = []
        for provider, models in proxies.items():
            models.sort(key=lambda item: item.get("model", ""))
            models.sort(key=lambda item: item.get("last_used_at") or "", reverse=True)
            models.sort(key=lambda item: 0 if item.get("last_used_at") else 1)
            most_recent = next(
                (m.get("last_used_at") for m in models if m.get("last_used_at")), None
            )
            proxy_items.append((provider, most_recent, models))

        proxy_items.sort(key=lambda item: item[0])
        proxy_items.sort(key=lambda item: item[1] or "", reverse=True)
        proxy_items.sort(key=lambda item: 0 if item[1] else 1)

        sorted_proxies = {
            provider: models for provider, _most_recent, models in proxy_items
        }
        return {
            "started_at": started_at,
            "last_used_at": last_used_at,
            "totals": totals,
            "proxies": sorted_proxies,
        }
