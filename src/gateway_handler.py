import json
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlsplit

from .forwarding import forward, read_request_body, send_json
from .gateway_errors import GatewayRequestError


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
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

    def _healthz(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def _models(self):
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

    def _stats(self):
        send_json(self, 200, self.server.stats.snapshot())

    def do_POST(self):
        if urlsplit(self.path).path != "/v1/chat/completions":
            self._not_found()
            return
        payload = self._read_payload()
        if payload is None or not self._model_enabled(payload):
            return
        self._forward(payload)

    def _read_payload(self):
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

    def _model_enabled(self, payload):
        if payload.get("model") in self.server.models:
            return True
        send_json(
            self, 400, {"error": {"message": "Model is not enabled on this gateway"}}
        )
        return False

    def _forward(self, payload):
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

    def _not_found(self):
        send_json(self, 404, {"error": {"message": "Not found"}})

    def log_message(self, fmt, *args):
        print("[gateway] " + (fmt % args), flush=True)
