# Server logs intentionally use print(..., flush=True) for container stdout.
# ruff: noqa: T201
from __future__ import annotations

import os
import sys

from src.gateway.fallback_server import FallbackServer, create_server_with_discovery
from src.gateway.state_store import init_store
from src.ops.config import configured_models


def create_server() -> FallbackServer:
    environ = dict(os.environ)
    # The gateway is intentionally reachable from the trusted LAN.
    host = environ.get("GATEWAY_HOST") or environ.get("HOST", "0.0.0.0")  # noqa: S104
    port = int(environ.get("PORT", "8790"))
    models = configured_models(environ.get("GATEWAY_MODELS"))
    store = init_store(environ.get("GATEWAY_STATE_DB"))
    server = create_server_with_discovery(
        (host, port), models, store=store, environ=environ
    )
    server.start_discovery_scheduler(environ=environ)
    return server


def main(_argv: list[str] | None = None) -> int:
    server = create_server()
    host, port = server.server_address[:2]
    print(f"model fallback gateway listening on {host}:{port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
