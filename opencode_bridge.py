#!/usr/bin/env python3
import hmac
import json
import os
import sqlite3
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MAX_BODY_BYTES = 20 * 1024 * 1024
BLACKLIST_PATH = "/config/blacklist.json"
RELAY_HEADERS = ("Content-Type", "Cache-Control", "Retry-After", "X-Request-Id")
OPENCODE_API_BASE_URL = "https://opencode.ai/inference/openai/v1"


def load_opencode_credential(database_path):
    uri = f"file:{Path(database_path).as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=1) as db:
        row = db.execute(
            "SELECT value FROM credential WHERE integration_id IN (?, ?) AND active = 1 "
            "ORDER BY CASE integration_id WHEN 'opencode-go' THEN 0 ELSE 1 END, time_updated DESC "
            "LIMIT 1",
            ("opencode-go", "opencode"),
        ).fetchone()
    if not row:
        return None
    value = json.loads(row[0])
    if not isinstance(value, dict):
        return None
    if value.get("type") == "oauth":
        token = value.get("access")
    elif value.get("type") in {"api", "key"}:
        token = value.get("key")
    else:
        return None
    return token if isinstance(token, str) and token else None


def load_excluded_models(path=BLACKLIST_PATH):
    with open(path, encoding="utf-8") as blacklist_file:
        blacklist = json.load(blacklist_file)
    if (
        not isinstance(blacklist, dict)
        or not isinstance(blacklist.get("models"), list)
        or any(not isinstance(model, str) or not model.strip() for model in blacklist["models"])
    ):
        raise ValueError("blacklist.json must contain a models array")
    return [model.strip().lower() for model in blacklist["models"]]


def upstream_request(url, payload, headers, timeout):
    request = Request(
        url,
        data=json.dumps(payload, separators=(",", ":")).encode(),
        headers=headers,
        method="POST",
    )
    return urlopen(request, timeout=timeout)


class BridgeServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address,
        handler,
        *,
        api_key,
        database_path,
        excluded_models=None,
        opencode_base_url=OPENCODE_API_BASE_URL,
    ):
        super().__init__(address, handler)
        self.api_key = api_key
        self.database_path = database_path
        self.excluded_models = [model.lower() for model in (excluded_models or [])]
        self.opencode_base_url = opencode_base_url.rstrip("/")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        if self.path == "/healthz":
            try:
                available = load_opencode_credential(self.server.database_path) is not None
            except (OSError, sqlite3.Error, ValueError):
                available = False
            status = 200 if available else 503
            self._send_json(status, {"status": "ok" if available else "unavailable"})
            return
        if not self._authorized():
            self._send_json(401, {"error": {"message": "Unauthorized"}})
            return
        self._send_json(404, {"error": {"message": "Not found"}})

    def do_POST(self):
        if not self._authorized():
            self._send_json(401, {"error": {"message": "Unauthorized"}})
            return
        if self.path != "/opencode/v1/chat/completions":
            self._send_json(404, {"error": {"message": "Not found"}})
            return
        try:
            length = int(self.headers.get("content-length", "0"))
        except ValueError:
            self._send_json(400, {"error": {"message": "Invalid request size"}})
            return
        if length <= 0 or length > MAX_BODY_BYTES:
            status = 413 if length > MAX_BODY_BYTES else 400
            self._send_json(status, {"error": {"message": "Invalid request size"}})
            return
        try:
            payload = json.loads(self.rfile.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": {"message": "Invalid JSON request"}})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"error": {"message": "Invalid JSON request"}})
            return

        model = payload.get("model")
        if not isinstance(model, str) or not model:
            self._send_json(400, {"error": {"message": "OpenCode model is required"}})
            return
        if any(excluded in model.lower() for excluded in self.server.excluded_models):
            self._send_json(404, {"error": {"message": "OpenCode model is excluded"}})
            return
        try:
            token = load_opencode_credential(self.server.database_path)
        except (OSError, sqlite3.Error, ValueError) as error:
            print(f"[opencode-bridge] credential lookup failed: {type(error).__name__}", flush=True)
            self._send_json(503, {"error": {"message": "OpenCode credential lookup failed"}})
            return
        if token is None:
            self._send_json(404, {"error": {"message": "No active OpenCode connection"}})
            return
        self._forward_opencode(payload, token)

    def _forward_opencode(self, payload, token):
        body = dict(payload)
        body.pop("store", None)
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "model-fallback-gateway/1.0",
            "x-opencode-session": self.headers.get("x-opencode-session") or str(uuid.uuid4()),
        }
        try:
            response = upstream_request(
                f"{self.server.opencode_base_url}/chat/completions",
                body,
                headers,
                180,
            )
        except HTTPError as error:
            self._relay(error)
            return
        except (URLError, TimeoutError, OSError):
            self._send_json(502, {"error": {"message": "OpenCode upstream request failed"}})
            return
        with response:
            self._relay(response)

    def _authorized(self):
        value = self.headers.get("authorization", "")
        token = value[7:] if value.startswith("Bearer ") else ""
        return bool(token) and hmac.compare_digest(token, self.server.api_key)

    def _send_json(self, status, value):
        body = json.dumps(value, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _relay(self, upstream):
        status = getattr(upstream, "status", None) or getattr(upstream, "code", 502)
        self.send_response(status)
        for header in RELAY_HEADERS:
            value = upstream.headers.get(header)
            if value:
                self.send_header(header, value)
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            while True:
                chunk = upstream.read(16 * 1024)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, fmt, *args):
        print(f"[opencode-bridge] {fmt % args}", flush=True)


def main():
    api_key = os.environ.get("OPENCODE_BRIDGE_API_KEY")
    database_path = os.environ.get(
        "OPENCODE_DB_PATH",
        str(Path.home() / ".local/share/opencode/opencode.db"),
    )
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8791"))
    excluded_models = load_excluded_models()
    if not api_key:
        raise SystemExit("OPENCODE_BRIDGE_API_KEY is required")
    if host not in {"127.0.0.1", "::1"}:
        raise SystemExit("OpenCode bridge must bind to loopback")
    server = BridgeServer(
        (host, port),
        Handler,
        api_key=api_key,
        database_path=database_path,
        excluded_models=excluded_models,
        opencode_base_url=os.environ.get("OPENCODE_API_BASE_URL", OPENCODE_API_BASE_URL),
    )
    print(f"OpenCode auth bridge listening on {host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
