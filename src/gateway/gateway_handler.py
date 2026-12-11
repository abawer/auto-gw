from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler
from typing import Any
from urllib.parse import urlsplit

from src.gateway.forwarding import forward, read_request_body, send_json
from src.gateway.gateway_errors import GatewayRequestError


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/healthz":
            self._healthz()
            return
        if path == "/v1/models":
            self._models()
            return
        if path == "/stats":
            self._stats()
            return
        self._not_found()

    def _healthz(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def _models(self) -> None:
        send_json(
            self,
            200,
            {
                "object": "list",
                "data": [
                    {
                        "id": model,
                        "object": "model",
                        "created": 0,
                        "owned_by": "local-fallback",
                    }
                    for model in self.server.models
                ],
            },
        )

    def _stats(self) -> None:
        send_json(self, 200, self.server.stats.snapshot())

    def _cooldown(self) -> None:
        payload = self._read_payload()
        if payload is None:
            return
        scope = payload.get("scope", "provider")
        if scope not in ("provider", "model"):
            send_json(self, 400, {"error": {"message": "Invalid cooldown scope"}})
            return
        with self.server.providers_lock:
            if not self.server.providers:
                send_json(self, 400, {"error": {"message": "No providers configured"}})
                return
            current = self.server.providers[0]
            current.mark_cooldown(scope=scope)
            stats = getattr(self.server, "stats", None)
            if stats is not None:
                stats.record_rotated(current.name, current.model)
            next_adapter = next(
                (p for p in self.server.providers[1:] if not p.in_cooldown()),
                None,
            )
        send_json(
            self,
            200,
            {
                "cooled_down": {
                    "name": current.name,
                    "model": current.model,
                    "scope": scope,
                },
                "next": (
                    {"name": next_adapter.name, "model": next_adapter.model}
                    if next_adapter is not None
                    else None
                ),
            },
        )

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path == "/cooldown":
            self._cooldown()
            return
        if path != "/v1/chat/completions":
            self._not_found()
            return
        payload = self._read_payload()
        if payload is None or not self._model_enabled(payload):
            return
        self._forward(payload)

    def _read_payload(self) -> dict[str, Any] | None:
        try:
            payload = json.loads(read_request_body(self).decode("utf-8"))
        except GatewayRequestError as error:
            send_json(self, error.status, {"error": {"message": str(error)}})
            return None
        except (UnicodeDecodeError, json.JSONDecodeError):
            send_json(self, 400, {"error": {"message": "Invalid JSON"}})
            return None
        if not isinstance(payload, dict):
            send_json(self, 400, {"error": {"message": "Invalid JSON request"}})
            return None
        return payload

    def _model_enabled(self, payload: dict[str, Any]) -> bool:
        if payload.get("model") in self.server.models:
            return True
        send_json(
            self, 400, {"error": {"message": "Model is not enabled on this gateway"}}
        )
        return False

    def _forward(self, payload: dict[str, Any]) -> None:
        try:
            forward(self, self.server, payload)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as error:
            print(
                f"[gateway] upstream forwarding failed: {type(error).__name__}",
                flush=True,
            )
            if not self.wfile.closed:
                send_json(
                    self,
                    502,
                    {"error": {"message": "Fallback upstream request failed"}},
                )

    def _not_found(self) -> None:
        send_json(self, 404, {"error": {"message": "Not found"}})

    def log_message(self, fmt: str, *args: Any) -> None:
        print("[gateway] " + (fmt % args), flush=True)
