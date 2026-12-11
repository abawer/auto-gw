from __future__ import annotations

import os
import threading
from http.server import ThreadingHTTPServer
from typing import Any

from src.gateway.gateway_handler import GatewayHandler
from src.gateway.gateway_stats import GatewayStats, provider_family
from src.headless.opencode.runner import DEFAULT_HEADLESS_BUDGET_SECONDS
from src.providers.adapter import Provider, ProviderAdapter


class FallbackServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        providers: list[dict[str, Any]],
        models: list[str] | None = None,
    ) -> None:
        self._validate(providers, models)
        self.providers_lock = threading.Lock()
        self.headless_budget_seconds = self._budget(None)
        # Group model candidates by provider family so siblings share one
        # Provider (cooldowns, signature cache) instead of isolated state.
        by_family = {}
        self.providers = []
        for config in providers:
            family = config.get("providerFamily") or provider_family(config.get("name"))
            provider = by_family.setdefault(family, Provider.from_config(config))
            self.providers.append(ProviderAdapter(config, provider=provider))
        self.models = ["auto"] if models is None else models
        self.stats = GatewayStats(providers=self.providers)
        super().__init__(address, GatewayHandler)

    @staticmethod
    def _validate(providers: list[dict[str, Any]], models: list[str] | None) -> None:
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
        with self.providers_lock:
            return list(self.providers)

    def promote_provider(self, index: int) -> None:
        """Move a successful provider to index 0 (in-place swap) under lock."""
        if index <= 0:
            return
        with self.providers_lock:
            if index >= len(self.providers):
                return
            provider = self.providers.pop(index)
            self.providers.insert(0, provider)
            names = [p.name for p in self.providers]
        print(
            f"[fallback] promoted provider to front: {names[0]} (order: {names})",
            flush=True,
        )
