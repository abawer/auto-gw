from __future__ import annotations

import os
import threading
from http.server import ThreadingHTTPServer
from typing import Any

from src.gateway.gateway_handler import GatewayHandler
from src.gateway.gateway_stats import GatewayStats, provider_family
from src.gateway.tool_bridge import ToolBridgeRegistry
from src.headless.runner import DEFAULT_HEADLESS_BUDGET_SECONDS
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
        self.tool_bridge = self._build_tool_bridge()

    def _build_tool_bridge(self) -> ToolBridgeRegistry | None:
        if not any(adapter.headless for adapter in self.providers):
            return None
        port = self.server_address[1]
        endpoint = os.environ.get("MCP_BRIDGE_ENDPOINT") or (f"http://127.0.0.1:{port}")
        registry = ToolBridgeRegistry(endpoint=endpoint)
        for adapter in self.providers:
            adapter.tool_bridge = registry
        print(f"[gateway] MCP tool bridge listening via {endpoint}", flush=True)
        return registry

    def server_close(self) -> None:
        bridge = getattr(self, "tool_bridge", None)
        if bridge is not None:
            bridge.close()
        super().server_close()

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

    def front_candidate(self) -> ProviderAdapter | None:
        with self.providers_lock:
            return self.providers[0] if self.providers else None

    def _move_to_front_locked(self, adapter: ProviderAdapter) -> bool:
        """Move adapter to index 0; caller must hold providers_lock."""
        try:
            index = self.providers.index(adapter)
        except ValueError:
            return False
        if index == 0:
            return True
        self.providers.pop(index)
        self.providers.insert(0, adapter)
        return True

    def _clear_intentional_rotations_locked(self) -> None:
        """Rotation has landed once some other adapter succeeds."""
        for provider in self.providers:
            provider.intentionally_rotated = False

    def _flagged_to_back_locked(self) -> None:
        """Keep skipped rotation candidates behind the active ones."""
        active = [p for p in self.providers if not p.intentionally_rotated]
        flagged = [p for p in self.providers if p.intentionally_rotated]
        self.providers[:] = active + flagged

    def _promote_locked(self, adapter: ProviderAdapter) -> bool:
        """Promote adapter and clear rotation flags; caller holds the lock."""
        moved = self._move_to_front_locked(adapter)
        if moved:
            self._clear_intentional_rotations_locked()
        return moved

    def promote_adapter(self, adapter: ProviderAdapter) -> None:
        """Move a successful provider to index 0 by identity, under lock.

        Identity (not snapshot index) matters: demoting failed providers
        during a request reorders the list, so a snapshot index can point
        at the wrong adapter by the time the winner is promoted.
        """
        with self.providers_lock:
            try:
                index = self.providers.index(adapter)
            except ValueError:
                return
            self._promote_locked(adapter)
            names = [p.name for p in self.providers]
        if index > 0:
            print(
                f"[fallback] promoted provider to front: {names[0]} (order: {names})",
                flush=True,
            )

    def promote_provider(self, index: int) -> None:
        """Move the provider at index to index 0 (in-place swap) under lock."""
        if index <= 0:
            with self.providers_lock:
                self._clear_intentional_rotations_locked()
            return
        with self.providers_lock:
            if index >= len(self.providers):
                return
            adapter = self.providers[index]
            self._promote_locked(adapter)
            names = [p.name for p in self.providers]
        print(
            f"[fallback] promoted provider to front: {names[0]} (order: {names})",
            flush=True,
        )

    def demote_provider(self, adapter: ProviderAdapter) -> None:
        """Move a provider that just errored to the end of the queue.

        The gateway rotates on its own errors: the failing candidate stops
        being tried first, while the caller keeps walking the snapshot for
        a successor in the same request.
        """
        with self.providers_lock:
            try:
                index = self.providers.index(adapter)
            except ValueError:
                return
            if index == len(self.providers) - 1:
                return
            self.providers.pop(index)
            self.providers.append(adapter)
            # Rotation-skipped candidates must never end up at the front just
            # because every active candidate failed once.
            self._flagged_to_back_locked()
            names = [p.name for p in self.providers]
        print(
            f"[fallback] demoted errored provider to back: {adapter.name} "
            f"(order: {names})",
            flush=True,
        )

    def _rotation_successor_locked(
        self, current: ProviderAdapter, scope: str
    ) -> ProviderAdapter | None:
        for provider in self.providers[1:]:
            # Manual rotation overrides transient failure cooldowns: a
            # cooldown candidate is still the next queue entry, and skipping
            # it would make `next` a no-op exactly when everything is cooling.
            if provider.intentionally_rotated:
                continue
            if scope == "provider" and provider.family == current.family:
                continue
            return provider
        return None

    def _demote_to_back_locked(self, demoted: list[ProviderAdapter]) -> None:
        """Send rotated-away candidates behind every unvisited one.

        Keeping them at the front would make the next rotation bounce back to
        them as soon as an intervening success clears their rotation flag.
        Sending them to the back instead makes repeated `next` calls walk the
        whole queue: siblings of the same provider first, then the next
        provider's models.
        """
        remaining = [p for p in self.providers if p not in demoted]
        self.providers[:] = remaining + demoted

    def rotate_front(
        self, scope: str = "model"
    ) -> tuple[ProviderAdapter | None, ProviderAdapter | None]:
        """Intentionally rotate away from the front provider.

        Demotes the front candidate (its whole family for provider scope),
        promotes the next candidate in queue order to front *immediately* — so
        repeated rotations walk the list without waiting for a successful
        request — and flags the demoted adapters so forwarding will not
        revive them until a successor succeeds. Demoted candidates go to the
        back of the queue, so the next rotation advances instead of bouncing
        back once a request clears the flag.
        """
        with self.providers_lock:
            if not self.providers:
                return None, None
            current = self.providers[0]
            successor = self._rotation_successor_locked(current, scope)
            if successor is None:
                return None, None
            if scope == "provider":
                demoted = [p for p in self.providers if p.family == current.family]
            else:
                demoted = [current]
            # Only the candidate(s) demoted by this rotation stay skipped.
            # Earlier rotations are released so the fallback chain can still
            # use them when the new successor fails; otherwise repeated
            # `next` calls would strand every previously rotated model.
            self._clear_intentional_rotations_locked()
            for provider in demoted:
                provider.intentionally_rotated = True
            self._demote_to_back_locked(demoted)
            self._move_to_front_locked(successor)
            # Manual rotation overrides a failure cooldown: the promoted
            # successor must actually be attempted by the next request
            # instead of being skipped straight back to the queue behind it.
            successor.clear_cooldown()
        print(
            f"[fallback] rotated from {current.name} ({current.model}) "
            f"to {successor.name} ({successor.model}) [scope={scope}]",
            flush=True,
        )
        return current, successor
