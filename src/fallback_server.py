import os
import threading
from http.server import ThreadingHTTPServer

from .gateway_handler import GatewayHandler
from .headless_runner import DEFAULT_HEADLESS_BUDGET_SECONDS
from .provider_adapter import ProviderAdapter
from .thought_signatures import get_signature_cache


class FallbackServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, providers, models=None, signature_cache=None,
                 headless_budget_seconds=None):
        self._validate(providers, models)
        self.providers_lock = threading.Lock()
        cache = get_signature_cache() if signature_cache is None else signature_cache
        self.signature_cache = cache
        self.headless_budget_seconds = self._budget(headless_budget_seconds)
        self.providers = [ProviderAdapter(p, signature_cache=cache) for p in providers]
        self.models = ["auto"] if models is None else models
        super().__init__(address, GatewayHandler)

    @staticmethod
    def _validate(providers, models):
        if not isinstance(providers, list) or not providers:
            raise ValueError("Provider list is required")
        if models is None:
            return
        if not isinstance(models, list) or not models:
            raise ValueError("At least one valid gateway model is required")
        if any(not isinstance(model, str) or not model for model in models):
            raise ValueError("At least one valid gateway model is required")

    @staticmethod
    def _budget(configured):
        if configured is not None:
            return float(configured)
        return float(
            os.environ.get("OPENCODE_HEADLESS_BUDGET_SECONDS",
                           DEFAULT_HEADLESS_BUDGET_SECONDS)
        )

    def provider_snapshot(self):
        with self.providers_lock:
            return list(self.providers)

    def promote_provider(self, index):
        """Move a successful provider to index 0 (in-place swap) under lock."""
        if index <= 0:
            return
        with self.providers_lock:
            if index >= len(self.providers):
                return
            provider = self.providers.pop(index)
            self.providers.insert(0, provider)
            names = [p.name for p in self.providers]
        print(f"[fallback] promoted provider to front: {names[0]} (order: {names})", flush=True)
