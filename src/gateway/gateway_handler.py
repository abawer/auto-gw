from __future__ import annotations

import json
import traceback
from http.server import BaseHTTPRequestHandler
from typing import Any
from urllib.parse import urlsplit

from src.gateway.anthropic_messages import serve_count_tokens, serve_messages
from src.gateway.anthropic_response import send_error as anthropic_error
from src.gateway.forwarding import forward, read_request_body, send_json
from src.gateway.gateway_errors import GatewayRequestError
from src.gateway.tool_bridge_handler import handle_bridge_call


def _openai_error(handler: Any, status: int, message: str) -> None:
    send_json(handler, status, {"error": {"message": message}})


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
        if path == "/candidate":
            self._candidate()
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

    def _candidate(self) -> None:
        front = self.server.front_candidate()
        if front is None:
            send_json(self, 404, {"error": {"message": "No providers configured"}})
            return
        send_json(
            self,
            200,
            {"name": front.name, "provider": front.family, "model": front.model},
        )

    def _cooldown(self) -> None:
        payload = self._read_payload()
        if payload is None:
            return
        scope = payload.get("scope", "model")
        if scope not in ("provider", "model"):
            send_json(self, 400, {"error": {"message": "Invalid cooldown scope"}})
            return
        if not self.server.provider_snapshot():
            send_json(self, 400, {"error": {"message": "No providers configured"}})
            return
        demoted, successor = self.server.rotate_front(scope)
        if demoted is not None:
            stats = getattr(self.server, "stats", None)
            if stats is not None:
                stats.record_rotated(demoted.name, demoted.model)
        send_json(
            self,
            200,
            {
                "cooled_down": (
                    {
                        "name": demoted.name,
                        "model": demoted.model,
                        "scope": scope,
                    }
                    if demoted is not None
                    else None
                ),
                "next": (
                    {"name": successor.name, "model": successor.model}
                    if successor is not None
                    else None
                ),
            },
        )

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path == "/cooldown":
            self._cooldown()
            return
        if path == "/v1/messages":
            self._anthropic(serve_messages)
            return
        if path == "/v1/messages/count_tokens":
            self._anthropic(serve_count_tokens)
            return
        if path == "/internal/bridge/call":
            self._bridge_call()
            return
        if path != "/v1/chat/completions":
            self._not_found()
            return
        payload = self._read_payload()
        if payload is None or not self._model_enabled(payload):
            return
        self._forward(payload)

    def _bridge_call(self) -> None:
        # Only the stdio MCP child inside this container may park calls; the
        # route must never be reachable through a reverse proxy or LAN.
        payload = self._read_payload()
        if payload is None:
            return
        status, result = handle_bridge_call(self.server, payload, self.client_address)
        send_json(self, status, result)

    def _anthropic(self, serve: Any) -> None:
        payload = self._read_payload(anthropic=True)
        if payload is None:
            return
        try:
            serve(self, self.server, payload)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _read_payload(self, anthropic: bool = False) -> dict[str, Any] | None:
        error = anthropic_error if anthropic else _openai_error
        try:
            payload = json.loads(read_request_body(self).decode("utf-8"))
        except GatewayRequestError as exc:
            error(self, exc.status, str(exc))
            return None
        except (UnicodeDecodeError, json.JSONDecodeError):
            error(self, 400, "Invalid JSON")
            return None
        if not isinstance(payload, dict):
            error(self, 400, "Invalid JSON request")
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
                f"[gateway] upstream forwarding failed: "
                f"{type(error).__name__}: {error}",
                flush=True,
            )
            print(traceback.format_exc().rstrip(), flush=True)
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
