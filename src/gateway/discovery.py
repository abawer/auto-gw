# Server logs intentionally use print(..., flush=True) for container stdout.
# ruff: noqa: T201
from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Mapping

from src.gateway.model_rank import ModelRanker
from src.gateway.state_store import StateStore
from src.ops.config import (
    BLACKLIST_PATH,
    configured_providers_with_status,
    read_blacklist,
)

DEFAULT_DISCOVERY_INTERVAL_MINUTES = 30.0

_RANKER = ModelRanker()


def _attach_capability_scores(
    configs: list[dict[str, object]], ranker: ModelRanker
) -> list[str]:
    """Stamp current capability scores onto configs.

    Returns the models the ranker returned data for. Models a feed does not
    cover are not stamped here, so the previous score survives (kept in the
    state store by ``reconcile``).
    """
    scored_models: list[str] = []
    for config in configs:
        model = config.get("model")
        if not isinstance(model, str) or not model:
            continue
        try:
            scored = ranker.score(model)
        except Exception as error:
            print(
                f"[discovery] cannot rank {model}: {error}",
                flush=True,
            )
            continue
        score = scored.get("capability_score")
        if isinstance(score, (int, float)):
            config["capabilityScore"] = float(score)
            source = scored.get("source")
            if isinstance(source, str) and source:
                config["capabilityScoreSource"] = source
            scored_models.append(model)
    return scored_models


def discovery_interval_seconds(environ: Mapping[str, str] | None = None) -> float:
    environ = os.environ if environ is None else environ
    raw = environ.get("DISCOVERY_INTERVAL_MINUTES", "").strip()
    if not raw:
        return DEFAULT_DISCOVERY_INTERVAL_MINUTES * 60
    try:
        minutes = float(raw)
    except ValueError as error:
        raise ValueError(
            "DISCOVERY_INTERVAL_MINUTES must be a number of minutes"
        ) from error
    if minutes <= 0:
        raise ValueError("DISCOVERY_INTERVAL_MINUTES must be greater than zero")
    return minutes * 60


def run_discovery(
    store: StateStore,
    *,
    environ: Mapping[str, str] | None = None,
    blacklist_path: str | None = None,
    reason: str = "manual",
    refresh_callback: Callable[..., object] | None = None,
    ranker: ModelRanker | None = None,
) -> dict[str, object]:
    """Run one catalog discovery pass and reconcile it into the store.

    A failed/notProbed family is recorded as an error and left untouched, so
    last-known-good models survive. On discovery-level failure (e.g. the
    blacklist cannot be read), nothing is reconciled. Blacklisted models are
    deleted from the store rather than left as ``unassigned`` rows in ``/stats``.
    """
    environ = os.environ if environ is None else environ
    path = blacklist_path or environ.get("BLACKLIST_PATH") or BLACKLIST_PATH
    started = time.monotonic()
    try:
        blacklist = read_blacklist(path)
    except Exception as error:
        print(f"[discovery:{reason}] cannot read blacklist {path}: {error}", flush=True)
        return {"ok": False, "reason": reason, "error": str(error), "configs": []}
    configs, errors, attempted = configured_providers_with_status(blacklist, environ)
    active_ranker = _RANKER if ranker is None else ranker
    try:
        ranked_models = _attach_capability_scores(configs, active_ranker)
        # Per-model data only: refresh score for the models the
        # ranker returned data for; every other model keeps its stored score.
        store.refresh_scores(configs, ranked_models)
    except Exception as error:
        print(f"[discovery:{reason}] model ranking unavailable: {error}", flush=True)
    summary = store.reconcile(
        configs,
        errors=errors,
        attempted_families=attempted,
    )
    summary["blacklisted_removed"] = store.remove_blacklisted(blacklist["models"])
    summary.update(
        {
            "ok": not errors,
            "reason": reason,
            "configs": configs,
            "errors": errors,
            "attempted": attempted,
            "duration_ms": round((time.monotonic() - started) * 1000, 1),
        }
    )
    for family, error in errors.items():
        print(f"[discovery:{reason}] {family} unavailable: {error}", flush=True)
    print(
        f"[discovery:{reason}] providers={summary['providers']} "
        f"models={summary['models']} added={summary['added']} "
        f"removed={summary['removed']} blacklisted={summary['blacklisted_removed']} "
        f"duration_ms={summary['duration_ms']}",
        flush=True,
    )
    if refresh_callback is not None:
        refresh_callback(configs, errors=errors, attempted_families=attempted)
    return summary


class DiscoveryScheduler(threading.Thread):
    """Periodic reconciliation; sleeps via Event (no busy-wait)."""

    def __init__(
        self,
        store: StateStore,
        interval_seconds: float,
        *,
        environ: Mapping[str, str] | None = None,
        blacklist_path: str | None = None,
        refresh_callback: Callable[..., object] | None = None,
        ranker: ModelRanker | None = None,
    ) -> None:
        super().__init__(daemon=True, name="gateway-discovery")
        self.store = store
        self.interval_seconds = interval_seconds
        self.environ = os.environ if environ is None else environ
        self.blacklist_path = blacklist_path
        self.refresh_callback = refresh_callback
        self.ranker = _RANKER if ranker is None else ranker
        self._stop_event = threading.Event()
        self._last_summary: dict[str, object] | None = None

    def stop(self) -> None:
        self._stop_event.set()

    def run_once(self) -> dict[str, object] | None:
        if self._stop_event.is_set():
            return None
        try:
            self._last_summary = run_discovery(
                self.store,
                environ=self.environ,
                blacklist_path=self.blacklist_path,
                reason="interval",
                refresh_callback=self.refresh_callback,
                ranker=self.ranker,
            )
            return self._last_summary
        except Exception:
            import traceback

            print(
                "[discovery:interval] run failed:\n" + traceback.format_exc(),
                flush=True,
            )
            return None

    def run(self) -> None:
        # Sleep between completions (not before the first tick): a slow or
        # overrunning discovery simply starts late, never twice concurrently.
        while not self._stop_event.wait(self.interval_seconds):
            if self._stop_event.is_set():
                return
            self.run_once()
