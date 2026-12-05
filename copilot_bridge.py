#!/usr/bin/env python3
import hmac
import json
import os
import sqlite3
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

MAX_BODY_BYTES = 20 * 1024 * 1024
COPILOT_API_VERSION = "2026-08-01"
USER_AGENT = "opencode/2.4.5"
GATEWAY_USER_AGENT = "model-fallback-gateway/1.0"
OPENCODE_API_BASE_URL = "https://opencode.ai/inference/openai/v1"
BLACKLIST_PATH = "/config/blacklist.json"
RELAY_HEADERS = ("Content-Type", "Cache-Control", "Retry-After", "X-Request-Id")


def load_copilot_credential(database_path):
    uri = f"file:{Path(database_path).as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=1) as db:
        row = db.execute(
            "SELECT value FROM credential WHERE integration_id = ? AND active = 1 "
            "ORDER BY time_updated DESC LIMIT 1",
            ("github-copilot",),
        ).fetchone()
    if not row:
        return None
    value = json.loads(row[0])
    if not isinstance(value, dict) or value.get("type") != "oauth":
        return None
    token = value.get("refresh") or value.get("access")
    if not isinstance(token, str) or not token:
        return None
    metadata = value.get("metadata") or {}
    endpoint = metadata.get("apiEndpoint") if isinstance(metadata, dict) else None
    endpoint = endpoint or "https://api.githubcopilot.com"
    parsed = urlsplit(endpoint)
    if parsed.scheme != "https" and parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise ValueError("Copilot API endpoint must use HTTPS")
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Invalid Copilot API endpoint")
    return token, endpoint.rstrip("/")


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
        or not isinstance(blacklist.get("providers"), list)
        or not isinstance(blacklist.get("models"), list)
        or any(not isinstance(model, str) or not model.strip() for model in blacklist["models"])
    ):
        raise ValueError("blacklist.json must contain providers and models arrays")
    return [model.strip().lower() for model in blacklist["models"]]


def text_content(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(
        str(part.get("text", ""))
        for part in content
        if isinstance(part, dict) and part.get("type") == "text"
    )


def route_prompt(messages):
    if not isinstance(messages, list):
        return "", False
    prompt = ""
    has_image = False
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        prompt = text_content(content)
        if isinstance(content, list):
            has_image = any(
                isinstance(part, dict) and part.get("type") in {"image_url", "input_image"}
                for part in content
            )
        break
    return prompt, has_image


def upstream_request(url, payload, headers, timeout):
    request = Request(
        url,
        data=json.dumps(payload, separators=(",", ":")).encode(),
        headers=headers,
        method="POST",
    )
    return urlopen(request, timeout=timeout)


def chat_to_responses(payload, model):
    instructions = []
    items = []
    for message in payload.get("messages", []):
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if role in {"system", "developer"}:
            text = text_content(content)
            if text:
                instructions.append(text)
            continue
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id", ""),
                    "output": text_content(content),
                }
            )
            continue
        if role == "assistant":
            text = text_content(content)
            if text:
                items.append({"role": "assistant", "content": [{"type": "output_text", "text": text}]})
            for call in message.get("tool_calls", []):
                function = call.get("function", {})
                arguments = function.get("arguments", "{}")
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, separators=(",", ":"))
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.get("id", ""),
                        "name": function.get("name", ""),
                        "arguments": arguments,
                    }
                )
            continue

        parts = []
        if isinstance(content, str):
            if content:
                parts.append({"type": "input_text", "text": content})
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    parts.append({"type": "input_text", "text": part["text"]})
                elif part.get("type") == "image_url":
                    image = part.get("image_url")
                    url = image.get("url") if isinstance(image, dict) else image
                    if isinstance(url, str):
                        image_part = {"type": "input_image", "image_url": url}
                        if isinstance(image, dict) and image.get("detail"):
                            image_part["detail"] = image["detail"]
                        parts.append(image_part)
        if parts:
            items.append({"role": "user", "content": parts})

    result = {
        "model": model,
        "input": items,
        "stream": bool(payload.get("stream")),
    }
    if instructions:
        result["instructions"] = "\n\n".join(instructions)
    if isinstance(payload.get("tools"), list):
        result["tools"] = [
            {
                "type": "function",
                "name": tool["function"]["name"],
                **(
                    {"description": tool["function"]["description"]}
                    if tool["function"].get("description")
                    else {}
                ),
                **(
                    {"parameters": tool["function"]["parameters"]}
                    if "parameters" in tool["function"]
                    else {}
                ),
                **({"strict": tool["function"]["strict"]} if "strict" in tool["function"] else {}),
            }
            for tool in payload["tools"]
            if isinstance(tool, dict)
            and tool.get("type") == "function"
            and isinstance(tool.get("function"), dict)
            and isinstance(tool["function"].get("name"), str)
        ]
    for name in ("temperature", "top_p", "stop", "parallel_tool_calls", "metadata"):
        if name in payload:
            result[name] = payload[name]
    if "max_completion_tokens" in payload:
        result["max_output_tokens"] = payload["max_completion_tokens"]
    elif "max_tokens" in payload:
        result["max_output_tokens"] = payload["max_tokens"]
    if "tool_choice" in payload:
        choice = payload["tool_choice"]
        if isinstance(choice, dict) and choice.get("type") == "function":
            result["tool_choice"] = {
                "type": "function",
                "name": choice.get("function", {}).get("name", ""),
            }
        else:
            result["tool_choice"] = choice
    if "reasoning_effort" in payload:
        result["reasoning"] = {"effort": payload["reasoning_effort"]}
    return result


def responses_to_chat(response):
    text = []
    tool_calls = []
    for item in response.get("output", []):
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for part in item.get("content", []):
                if isinstance(part, dict) and part.get("type") in {"output_text", "refusal"}:
                    if isinstance(part.get("text"), str):
                        text.append(part["text"])
        elif item.get("type") == "function_call":
            tool_calls.append(
                {
                    "id": item.get("call_id") or item.get("id"),
                    "type": "function",
                    "function": {
                        "name": item.get("name", ""),
                        "arguments": item.get("arguments", "{}"),
                    },
                }
            )
    usage = response.get("usage")
    chat_usage = None
    if isinstance(usage, dict):
        prompt = usage.get("input_tokens", 0)
        completion = usage.get("output_tokens", 0)
        chat_usage = {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}
    message = {"role": "assistant", "content": "".join(text) or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    result = {
        "id": f"chatcmpl-{response.get('id', uuid.uuid4().hex)}",
        "object": "chat.completion",
        "created": response.get("created_at", int(time.time())),
        "model": response.get("model", ""),
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
    }
    if chat_usage:
        result["usage"] = chat_usage
    return result


def chat_stream_chunk(completion_id, created, model, delta, finish_reason=None, usage=None):
    chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        chunk["usage"] = usage
    return f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n".encode()


def response_events(stream):
    buffer = ""
    while True:
        chunk = stream.read(8192)
        if not chunk:
            break
        buffer += chunk.decode("utf-8", errors="replace")
        buffer = buffer.replace("\r\n", "\n")
        while "\n\n" in buffer:
            block, buffer = buffer.split("\n\n", 1)
            event = "message"
            data = []
            for line in block.splitlines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data.append(line[5:].lstrip())
            if data:
                yield event, "\n".join(data)
    if buffer.strip():
        event = "message"
        data = []
        for line in buffer.splitlines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].lstrip())
        if data:
            yield event, "\n".join(data)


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
                available = load_copilot_credential(self.server.database_path) is not None
            except Exception:
                available = False
            self._send_json(200 if available else 503, {"status": "ok" if available else "unavailable"})
            return
        if not self._authorized():
            self._send_json(401, {"error": {"message": "Unauthorized"}})
            return
        if self.path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": "auto", "object": "model", "created": 0, "owned_by": "github-copilot"}],
                },
            )
            return
        self._send_json(404, {"error": {"message": "Not found"}})

    def do_POST(self):
        if not self._authorized():
            self._send_json(401, {"error": {"message": "Unauthorized"}})
            return
        is_opencode = self.path == "/opencode/v1/chat/completions"
        if self.path != "/v1/chat/completions" and not is_opencode:
            self._send_json(404, {"error": {"message": "Not found"}})
            return
        try:
            length = int(self.headers.get("content-length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                status = 413 if length > MAX_BODY_BYTES else 400
                self._send_json(status, {"error": {"message": "Invalid request size"}})
                return
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                self._send_json(400, {"error": {"message": "Invalid JSON request"}})
                return
            if is_opencode:
                model = payload.get("model")
                if not isinstance(model, str) or not model:
                    self._send_json(400, {"error": {"message": "OpenCode model is required"}})
                    return
                if any(excluded in model.lower() for excluded in self.server.excluded_models):
                    self._send_json(404, {"error": {"message": "OpenCode model is excluded"}})
                    return
                opencode_token = load_opencode_credential(self.server.database_path)
                if opencode_token is None:
                    self._send_json(404, {"error": {"message": "No active OpenCode connection"}})
                    return
                self._forward_opencode(payload, opencode_token)
                return
            if payload.get("model") != "auto":
                self._send_json(400, {"error": {"message": "Model must be auto"}})
                return
            credential = load_copilot_credential(self.server.database_path)
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": {"message": "Invalid JSON request"}})
            return
        except Exception as error:
            provider = "OpenCode" if is_opencode else "Copilot"
            print(f"[copilot-bridge] {provider} credential lookup failed: {type(error).__name__}", flush=True)
            self._send_json(503, {"error": {"message": f"{provider} credential lookup failed"}})
            return

        if credential is None:
            self._send_json(404, {"error": {"message": "No active GitHub Copilot connection"}})
            return

        token, base_url = credential
        prompt, has_image = route_prompt(payload.get("messages"))
        common_headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "X-GitHub-Api-Version": COPILOT_API_VERSION,
        }
        try:
            auto_payload = {"prompt": prompt}
            if has_image:
                auto_payload["has_image"] = True
            with upstream_request(f"{base_url}/auto", auto_payload, common_headers, 10) as route_response:
                route = json.loads(route_response.read())
            session_token = route.get("session_token")
            model = (route.get("selected_model") or {}).get("id")
            if not isinstance(session_token, str) or not isinstance(model, str) or not model:
                self._send_json(502, {"error": {"message": "Copilot Auto returned an invalid route"}})
                return
            if any(excluded in model.lower() for excluded in self.server.excluded_models):
                self._send_json(404, {"error": {"message": "Copilot Auto selected an excluded model"}})
                return
            body = chat_to_responses(payload, model)
            body["store"] = False
            headers = dict(common_headers)
            headers.update(
                {
                    "Openai-Intent": "conversation-edits",
                    "X-Interaction-Type": "conversation-agent",
                    "X-Interaction-Id": str(uuid.uuid4()),
                    "x-initiator": self._initiator(payload.get("messages")),
                    "Copilot-Session-Token": session_token,
                }
            )
            if self.headers.get("accept"):
                headers["Accept"] = self.headers["accept"]
            response = upstream_request(f"{base_url}/responses", body, headers, 180)
        except HTTPError as error:
            self._relay(error)
            return
        except (URLError, TimeoutError, OSError):
            self._send_json(502, {"error": {"message": "Copilot upstream request failed"}})
            return
        except (ValueError, TypeError, json.JSONDecodeError):
            self._send_json(502, {"error": {"message": "Copilot Auto returned an invalid response"}})
            return

        with response:
            if payload.get("stream"):
                self._relay_responses_stream(response)
            else:
                try:
                    result = responses_to_chat(json.loads(response.read()))
                except (ValueError, TypeError, json.JSONDecodeError):
                    self._send_json(502, {"error": {"message": "Copilot returned an invalid response"}})
                    return
                self._send_json(200, result)

    def _forward_opencode(self, payload, token):
        body = dict(payload)
        body.pop("store", None)
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": GATEWAY_USER_AGENT,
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

    def _initiator(self, messages):
        if not isinstance(messages, list) or not messages:
            return "agent"
        last = messages[-1]
        previous = messages[-2] if len(messages) > 1 else None
        if not isinstance(last, dict) or last.get("role") != "user":
            return "agent"
        if isinstance(previous, dict) and previous.get("role") == "tool":
            return "agent"
        return "user"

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

    def _relay_responses_stream(self, upstream):
        self.send_response(getattr(upstream, "status", None) or getattr(upstream, "code", 200))
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        model = ""
        tool_indexes = {}
        tool_arguments = {}
        sent_role = False
        has_tool_calls = False

        def emit(delta, finish_reason=None, usage=None):
            self.wfile.write(chat_stream_chunk(completion_id, created, model, delta, finish_reason, usage))
            self.wfile.flush()

        try:
            for event_name, raw_data in response_events(upstream):
                if raw_data == "[DONE]":
                    continue
                try:
                    data = json.loads(raw_data)
                except json.JSONDecodeError:
                    continue
                response_data = data.get("response") if isinstance(data, dict) else None
                if isinstance(response_data, dict):
                    completion_id = f"chatcmpl-{response_data.get('id', completion_id)}"
                    created = response_data.get("created_at", created)
                    model = response_data.get("model", model)
                if not sent_role:
                    emit({"role": "assistant"})
                    sent_role = True

                if event_name == "response.output_text.delta":
                    text = data.get("delta")
                    if isinstance(text, str) and text:
                        emit({"content": text})
                elif event_name == "response.output_item.added":
                    item = data.get("item")
                    output_index = data.get("output_index")
                    if (
                        isinstance(item, dict)
                        and item.get("type") == "function_call"
                        and isinstance(output_index, int)
                    ):
                        index = tool_indexes.setdefault(output_index, len(tool_indexes))
                        tool_id = item.get("call_id") or item.get("id")
                        tool_arguments[output_index] = ""
                        has_tool_calls = True
                        emit(
                            {
                                "tool_calls": [
                                    {
                                        "index": index,
                                        "id": tool_id,
                                        "type": "function",
                                        "function": {"name": item.get("name", ""), "arguments": ""},
                                    }
                                ]
                            }
                        )
                elif event_name == "response.function_call_arguments.delta":
                    output_index = data.get("output_index")
                    delta = data.get("delta")
                    if isinstance(output_index, int) and isinstance(delta, str):
                        index = tool_indexes.setdefault(output_index, len(tool_indexes))
                        tool_arguments[output_index] = tool_arguments.get(output_index, "") + delta
                        has_tool_calls = True
                        emit(
                            {
                                "tool_calls": [
                                    {"index": index, "function": {"arguments": delta}}
                                ]
                            }
                        )
                elif event_name == "response.completed":
                    usage = response_data.get("usage") if isinstance(response_data, dict) else None
                    chat_usage = None
                    if isinstance(usage, dict):
                        prompt_tokens = usage.get("input_tokens", 0)
                        completion_tokens = usage.get("output_tokens", 0)
                        chat_usage = {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        }
                    emit({}, "tool_calls" if has_tool_calls else "stop", chat_usage)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                elif event_name in {"response.failed", "error"}:
                    error = data.get("response", data)
                    payload = {"error": error}
                    self.wfile.write(f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, fmt, *args):
        print(f"[copilot-bridge] {fmt % args}", flush=True)


def main():
    api_key = os.environ.get("COPILOT_BRIDGE_API_KEY")
    database_path = os.environ.get(
        "OPENCODE_DB_PATH",
        str(Path.home() / ".local/share/opencode/opencode.db"),
    )
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8791"))
    excluded_models = load_excluded_models()
    if not api_key:
        raise SystemExit("COPILOT_BRIDGE_API_KEY is required")
    if host not in {"127.0.0.1", "::1"}:
        raise SystemExit("Copilot bridge must bind to loopback")
    server = BridgeServer(
        (host, port),
        Handler,
        api_key=api_key,
        database_path=database_path,
        excluded_models=excluded_models,
    )
    print(f"Copilot auth bridge listening on {host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
