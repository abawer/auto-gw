# Server logs intentionally use print(..., flush=True) for container stdout.
# ruff: noqa: T201
from __future__ import annotations

import os
import threading
from http.server import ThreadingHTTPServer

from src.gateway.discovery import (
    DiscoveryScheduler,
    discovery_interval_seconds,
    run_discovery,
)
from src.gateway.gateway_handler import GatewayHandler
from src.gateway.provider_names import provider_family, utc_now_iso
from src.gateway.state_store import StateStore, get_store, init_store
from src.headless.runner import DEFAULT_HEADLESS_BUDGET_SECONDS
from src.providers.adapter import Provider, ProviderAdapter


class FallbackServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        providers: list[dict[str, object]],
        models: list[str] | None = None,
        *,
        store: StateStore | None = None,
        errors: dict[str, str] | None = None,
        attempted_families: list[str] | None = None,
        reconcile: bool = True,
        allow_empty: bool = False,
        environ: dict[str, str] | None = None,
    ) -> None:
        if not allow_empty:
            self._validate(providers, models)
        self.store = store or get_store()
        self.environ = os.environ if environ is None else environ
        self.started_at = utc_now_iso()
        self.providers_lock = threading.RLock()
        self.headless_budget_seconds = self._budget(None)
        self.adapters: dict[str, ProviderAdapter] = {}
        self.provider_by_family: dict[str, Provider] = {}
        self.config_by_key: dict[str, dict[str, object]] = {}
        self._discovery_scheduler: DiscoveryScheduler | None = None
        self._discovery_environ = self.environ
        if reconcile:
            self.store.reconcile(
                providers,
                errors=errors,
                attempted_families=attempted_families
                or [self._family(config) for config in providers],
            )
        if not providers:
            saved = self.store.saved_configs()
            providers = self._with_credentials(saved)
        self._build_adapters(providers)
        self.models = ["auto"] if models is None else models
        super().__init__(address, GatewayHandler)
        self.tool_bridge = self._build_tool_bridge()

    def _build_tool_bridge(self) -> object:
        if not any(adapter.headless for adapter in self.adapters.values()):
            return None
        port = self.server_address[1]
        endpoint = os.environ.get("MCP_BRIDGE_ENDPOINT") or (f"http://127.0.0.1:{port}")
        from src.gateway.tool_bridge import ToolBridgeRegistry

        registry = ToolBridgeRegistry(endpoint=endpoint)
        for adapter in self.adapters.values():
            adapter.tool_bridge = registry
        print(f"[gateway] MCP tool bridge listening via {endpoint}", flush=True)
        return registry

    def _family(self, config: dict[str, object]) -> str:
        return str(config.get("providerFamily") or provider_family(config.get("name")))

    def _api_key_for(self, family: str | None) -> str | None:
        environ = self.environ
        key = {
            "opencode": environ.get("OPENCODE_API_KEY"),
            "freebuff": environ.get("FREEBUFF_API_KEY"),
            "kilo": environ.get("KILO_API_KEY"),
            "zai": environ.get("ZAI_API_KEY"),
            "google-native": environ.get("GEMINI_API_KEY"),
        }.get(family or "")
        return (key or "").strip() or None

    def _with_credentials(
        self, configs: list[dict[str, object]]
    ) -> list[dict[str, object]]:
        """Rebuild configs for saved models, restoring credentials from env."""
        configured = []
        for config in configs:
            item = dict(config)
            family = self._family(item)
            api_key = self._api_key_for(family)
            if api_key:
                item["apiKey"] = api_key
            configured.append(item)
        return configured

    def _build_adapters(self, configs: list[dict[str, object]]) -> None:
        with self.providers_lock:
            live = {
                row["key"]: row
                for row in self.store.active_rows(
                    include_cooling=True, include_flagged=True
                )
            }
            for config in configs:
                family = self._family(config)
                provider = self.provider_by_family.get(family)
                if provider is None:
                    provider = Provider.from_config(config)
                    self.provider_by_family[family] = provider
                key = self.store.key_for(family, str(config.get("model") or ""))
                if key is None:
                    print(
                        f"[fallback] skipping adapter for {family}/"
                        f"{config.get('model')}: not mapped in state store",
                        flush=True,
                    )
                    continue
                adapter = ProviderAdapter(
                    config, provider=provider, store=self.store, key=key
                )
                row = live.get(key)
                if row is not None:
                    adapter.intentionally_rotated = bool(row["intentionally_rotated"])
                self.adapters[key] = adapter
                self.config_by_key[key] = dict(config)
            for key in list(self.adapters):
                if key not in live:
                    del self.adapters[key]

    @staticmethod
    def _validate(providers: list[dict[str, object]], models: list[str] | None) -> None:
        if not isinstance(providers, list) or not providers:
            raise ValueError("Provider list is required")
        if models is None:
            return
        if not isinstance(models, list) or not models:
            raise ValueError("At least one valid gateway model is required")
        if any(not isinstance(model, str) or not model for model in models):
            raise ValueError("At least one valid gateway model is required")

    @staticmethod
    def _budget(configured: str | float | None) -> float:
        if configured is not None:
            return float(configured)
        return float(
            os.environ.get(
                "OPENCODE_HEADLESS_BUDGET_SECONDS", DEFAULT_HEADLESS_BUDGET_SECONDS
            )
        )

    def provider_snapshot(self) -> list[ProviderAdapter]:
        """Candidates in fallback order: blended score first, then the queue.

        Ranking, not a sticky queue head, decides what is tried: a proven
        model and an untested one are compared on the same score. Position
        order (promote/demote/rotate) only breaks ties, so a successful model
        that loses on score is still reachable through ``/cooldown``.
        """
        with self.providers_lock:
            rows = self.store.queue_rows(include_cooling=True, include_flagged=True)
            snapshot = [
                self.adapters[row["key"]] for row in rows if row["key"] in self.adapters
            ]
            for row in rows:
                adapter = self.adapters.get(row["key"])
                if adapter is not None:
                    adapter.intentionally_rotated = bool(row["intentionally_rotated"])
            return snapshot

    def front_candidate(self) -> ProviderAdapter | None:
        rows = self.store.select_candidates(limit=1)
        if not rows:
            return None
        return self.adapters.get(rows[0]["key"])

    def select_candidate(
        self, *, exclude: set[str] | None = None
    ) -> ProviderAdapter | None:
        rows = self.store.select_candidates(exclude=sorted(exclude or ()), limit=1)
        if not rows:
            return None
        return self.adapters.get(rows[0]["key"])

    def record_outcome(
        self,
        adapter: ProviderAdapter,
        outcome: str,
        *,
        latency_ms: float | None = None,
    ) -> None:
        if adapter.key is None:
            return
        self.store.record_outcome(adapter.key, outcome, latency_ms=latency_ms)

    def promote_adapter(self, adapter: ProviderAdapter) -> None:
        """Record a success in the queue (scores already rank the next request)."""
        if adapter.key is None:
            return
        if self.store.promote(adapter.key):
            with self.providers_lock:
                names = [a.name for a in self.provider_snapshot()]
            print(
                f"[fallback] promoted provider to front: {names[0] if names else adapter.name} "
                f"(order: {names})",
                flush=True,
            )

    def promote_provider(self, index: int) -> None:
        """Move the provider at index to index 0 (in-place swap) under lock."""
        snapshot = self.provider_snapshot()
        if 0 <= index < len(snapshot):
            self.promote_adapter(snapshot[index])

    def demote_provider(self, adapter: ProviderAdapter) -> None:
        """Move a provider that just errored to the back of the queue."""
        if adapter.key is None:
            return
        if self.store.demote(adapter.key):
            with self.providers_lock:
                names = [a.name for a in self.provider_snapshot()]
            print(
                f"[fallback] demoted errored provider to back: {adapter.name} "
                f"(order: {names})",
                flush=True,
            )

    def refresh_adapters(
        self,
        configs: list[dict[str, object]],
        *,
        errors: dict[str, str] | None = None,
        attempted_families: list[str] | None = None,
    ) -> dict[str, object]:
        """Reconcile discovery results and rebuild the adapter registry."""
        with self.providers_lock:
            summary = self.store.reconcile(
                configs,
                errors=errors,
                attempted_families=attempted_families
                or [self._family(config) for config in configs],
            )
            self._build_adapters(configs)
        return summary

    def _refresh_flags(self) -> None:
        with self.providers_lock:
            for row in self.store.active_rows(
                include_cooling=True, include_flagged=True
            ):
                adapter = self.adapters.get(row["key"])
                if adapter is not None:
                    adapter.intentionally_rotated = bool(row["intentionally_rotated"])

    def rotate_front(
        self, scope: str = "model"
    ) -> tuple[ProviderAdapter | None, ProviderAdapter | None]:
        """Intentionally rotate away from the front candidate (see /cooldown)."""
        demoted_row, successor_row = self.store.rotate_front(scope)
        self._refresh_flags()
        if demoted_row is None:
            return None, None
        successor_key = (successor_row or {}).get("key")
        return (
            self.adapters.get(demoted_row["key"]),
            self.adapters.get(successor_key) if successor_key else None,
        )

    def start_discovery_scheduler(
        self,
        *,
        interval_seconds: float | None = None,
        environ: dict[str, str] | None = None,
    ) -> DiscoveryScheduler:
        if self._discovery_scheduler is not None:
            return self._discovery_scheduler
        environ = self.environ if environ is None else environ
        interval = (
            interval_seconds
            if interval_seconds is not None
            else discovery_interval_seconds(environ)
        )
        self._discovery_scheduler = DiscoveryScheduler(
            self.store,
            interval,
            environ=environ,
            refresh_callback=self.refresh_adapters,
        )
        self._discovery_scheduler.start()
        return self._discovery_scheduler

    def stop_discovery_scheduler(self) -> None:
        if self._discovery_scheduler is not None:
            self._discovery_scheduler.stop()
            self._discovery_scheduler = None

    def server_close(self) -> None:
        self.stop_discovery_scheduler()
        bridge = getattr(self, "tool_bridge", None)
        if bridge is not None:
            bridge.close()
        super().server_close()


def create_server_with_discovery(
    address: tuple[str, int],
    models: list[str],
    *,
    store: StateStore | None = None,
    environ: dict[str, str] | None = None,
) -> FallbackServer:
    """Run startup discovery, then build the server from reconciled configs."""
    environ = os.environ if environ is None else environ
    store = store or init_store(environ.get("GATEWAY_STATE_DB"))
    summary = run_discovery(store, environ=environ, reason="startup")
    configs = summary["configs"]
    if not configs:
        # Startup discovery degraded or empty: keep last-known-good adapter
        # configs persisted in the store rather than serving an empty chain.
        configs = store.saved_configs()
        configs = [
            {**config, "apiKey": _api_key(config.get("providerFamily"), environ)}
            if _api_key(config.get("providerFamily"), environ)
            else config
            for config in configs
        ]
    server = FallbackServer(
        address,
        configs,
        models,
        store=store,
        errors=summary["errors"],
        attempted_families=summary["attempted"],
        reconcile=False,
        environ=environ,
    )
    print(
        f"[gateway] discovery: providers={summary['providers']} "
        f"models={summary['models']} added={summary['added']} "
        f"removed={summary['removed']} errors={len(summary['errors'])}",
        flush=True,
    )
    return server


def _api_key(family: str | None, environ: dict[str, str]) -> str | None:
    key = {
        "opencode": environ.get("OPENCODE_API_KEY"),
        "freebuff": environ.get("FREEBUFF_API_KEY"),
        "kilo": environ.get("KILO_API_KEY"),
        "zai": environ.get("ZAI_API_KEY"),
        "google-native": environ.get("GEMINI_API_KEY"),
    }.get(family or "")
    return (key or "").strip() or None
