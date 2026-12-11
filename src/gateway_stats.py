import threading
from datetime import datetime, timezone


def utc_now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def provider_family(name):
    name = str(name or "unknown")
    if name.startswith("opencode-"):
        return "opencode"
    if name.startswith("kilo-"):
        return "kilo"
    return name


def _empty_counter():
    return {"total": 0, "succeeded": 0, "failed": 0}


class GatewayStats:
    def __init__(self, now=None, providers=None):
        self._lock = threading.Lock()
        self._now = utc_now_iso if now is None else now
        self._started_at = self._now()
        self._last_used_at = None
        self._totals = _empty_counter()
        self._proxies = {}
        for provider in providers or []:
            name = getattr(provider, "name", None) or provider.get("name")
            model = getattr(provider, "model", None) or provider.get("model")
            self._ensure_entry(name, model)

    def _ensure_entry(self, provider, model):
        self._entry(provider, model)

    def record_attempt(self, provider, model):
        with self._lock:
            self._totals["total"] += 1
            entry = self._entry(provider, model)
            entry["requests"]["total"] += 1

    def record_success(self, provider, model):
        now = self._now()
        with self._lock:
            self._totals["succeeded"] += 1
            self._last_used_at = now
            entry = self._entry(provider, model)
            entry["requests"]["succeeded"] += 1
            entry["last_used_at"] = now

    def record_failure(self, provider, model):
        with self._lock:
            self._totals["failed"] += 1
            entry = self._entry(provider, model)
            entry["requests"]["failed"] += 1

    def _entry(self, provider, model):
        provider = provider_family(provider)
        model = str(model or "unknown")
        proxy = self._proxies.setdefault(provider, {})
        if model not in proxy:
            proxy[model] = {
                "model": model,
                "last_used_at": None,
                "requests": _empty_counter(),
            }
        return proxy[model]

    def snapshot(self):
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
                    }
                    for model in models.values()
                ]
                for provider, models in self._proxies.items()
            }
        return self._sorted_snapshot(started_at, last_used_at, totals, proxies)

    @staticmethod
    def _model_sort_key(item):
        # Most recent first; nulls last. Tie-break by model name for stability.
        last_used_at = item.get("last_used_at")
        return (0 if last_used_at else 1, last_used_at or "", item.get("model", ""))

    def _sorted_snapshot(self, started_at, last_used_at, totals, proxies):
        proxy_items = []
        for provider, models in proxies.items():
            models.sort(key=lambda item: item.get("model", ""))
            models.sort(key=lambda item: item.get("last_used_at") or "", reverse=True)
            models.sort(key=lambda item: 0 if item.get("last_used_at") else 1)
            most_recent = next((m.get("last_used_at") for m in models if m.get("last_used_at")), None)
            proxy_items.append((provider, most_recent, models))

        proxy_items.sort(key=lambda item: item[0])
        proxy_items.sort(key=lambda item: item[1] or "", reverse=True)
        proxy_items.sort(key=lambda item: 0 if item[1] else 1)

        sorted_proxies = {provider: models for provider, _most_recent, models in proxy_items}
        return {
            "started_at": started_at,
            "last_used_at": last_used_at,
            "totals": totals,
            "proxies": sorted_proxies,
        }
