import os
import sys

from src.gateway.fallback_server import FallbackServer
from src.ops.config import configured_models, configured_providers


def create_server() -> FallbackServer:
    environ = os.environ
    host = environ.get("GATEWAY_HOST") or environ.get("HOST", "0.0.0.0")
    port = int(environ.get("PORT", "8790"))
    models = configured_models(environ.get("GATEWAY_MODELS"))
    providers = configured_providers(environ=environ)
    return FallbackServer((host, port), providers, models)


def main(argv: list[str] | None = None) -> int:
    server = create_server()
    host, port = server.server_address[:2]
    print(f"model fallback gateway listening on {host}:{port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
