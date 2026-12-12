import io
import json
import queue
import threading
import time
import unittest
from unittest import mock

from src.headless.codex.appserver import (
    TOOL_CALL_METHOD,
    TRANSPORT_CLOSED,
    AppServer,
    AppServerClosed,
)


class FakeStdout:
    def __init__(self):
        self.lines = queue.Queue()
        self.closed = threading.Event()

    def push(self, message):
        self.lines.put(json.dumps(message) + "\n")

    def close_stream(self):
        self.closed.set()

    def close(self):
        self.close_stream()

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            if self.closed.is_set() and self.lines.empty():
                raise StopIteration
            try:
                return self.lines.get(timeout=0.01)
            except queue.Empty:
                continue


class FakeStdin:
    def __init__(self, process):
        self.process = process
        self.messages = []

    def write(self, text):
        message = json.loads(text)
        self.messages.append(message)
        self.process.responder(message)

    def flush(self):
        pass

    def close(self):
        pass


class FakeProcess:
    def __init__(self, responder=None):
        self.responder = responder or (lambda message: None)
        self.stdout = FakeStdout()
        self.stderr = io.StringIO()
        self.stdin = FakeStdin(self)
        self.returncode = None

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def terminate(self):
        self.stdout.close_stream()

    def kill(self):
        self.stdout.close_stream()

    def poll(self):
        return self.returncode


class AppServerTests(unittest.TestCase):
    def start_server(self, respond):
        process = FakeProcess()

        def responder(message):
            if message.get("method") == "initialize":
                process.stdout.push(
                    {"jsonrpc": "2.0", "id": message["id"], "result": {}}
                )
            elif respond is not None:
                respond(message)

        process.responder = responder
        patcher = mock.patch(
            "src.headless.codex.appserver.subprocess.Popen",
            return_value=process,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        server = AppServer("codex")
        server.start()
        self.addCleanup(server.close)
        return server, process

    def test_initialize_handshake_with_experimental_api(self):
        process = FakeProcess()

        def respond(message):
            if "id" in message:
                process.stdout.push(
                    {"jsonrpc": "2.0", "id": message["id"], "result": {}}
                )

        process.responder = respond
        with mock.patch(
            "src.headless.codex.appserver.subprocess.Popen",
            return_value=process,
        ) as popen:
            server = AppServer("codex")
            server.start()
            server.close()
        command = popen.call_args.args[0]
        self.assertEqual(command, ["codex", "app-server", "--listen", "stdio://"])
        writes = process.stdin.messages
        self.assertEqual(writes[0]["method"], "initialize")
        self.assertEqual(writes[0]["params"]["capabilities"], {"experimentalApi": True})
        self.assertEqual(
            writes[0]["params"]["clientInfo"]["name"], "model-fallback-gateway"
        )
        self.assertEqual(writes[1], {"jsonrpc": "2.0", "method": "initialized"})

    def test_initialize_failure_is_transport_error(self):
        process = FakeProcess()
        process.responder = lambda message: process.stdout.push(
            {
                "jsonrpc": "2.0",
                "id": message["id"],
                "error": {"code": -1, "message": "nope"},
            }
        )
        with mock.patch(
            "src.headless.codex.appserver.subprocess.Popen",
            return_value=process,
        ):
            server = AppServer("codex")
            with self.assertRaises(Exception):
                server.start()

    def test_out_of_order_responses_are_matched_by_id(self):
        server, process = self.start_server(lambda message: None)
        results = {}

        def call(name):
            results[name] = server.request(name, {}, timeout=2)

        threads = [threading.Thread(target=call, args=(name,)) for name in "ab"]
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + 2
        while len(process.stdin.messages) < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        first, second = process.stdin.messages[2], process.stdin.messages[3]
        process.stdout.push({"jsonrpc": "2.0", "id": second["id"], "result": 2})
        process.stdout.push({"jsonrpc": "2.0", "id": first["id"], "result": 1})
        for thread in threads:
            thread.join(timeout=2)
        self.assertEqual(results[first["method"]], 1)
        self.assertEqual(results[second["method"]], 2)

    def test_notifications_route_to_thread_queue(self):
        server, process = self.start_server(lambda message: None)
        process.stdout.push(
            {
                "jsonrpc": "2.0",
                "method": "item/completed",
                "params": {"threadId": "thread-1", "item": {"type": "agentMessage"}},
            }
        )
        event = server.events("thread-1").get(timeout=2)
        self.assertEqual(event["method"], "item/completed")

    def test_tool_call_request_is_parked_not_blocking(self):
        server, process = self.start_server(lambda message: None)
        process.stdout.push(
            {
                "jsonrpc": "2.0",
                "id": 42,
                "method": TOOL_CALL_METHOD,
                "params": {"threadId": "thread-1", "callId": "c1", "tool": "run"},
            }
        )
        event = server.events("thread-1").get(timeout=2)
        self.assertEqual(event["method"], TOOL_CALL_METHOD)
        self.assertEqual(event["id"], 42)
        self.assertFalse(any("error" in write for write in process.stdin.messages))

    def test_unknown_server_request_gets_error_response(self):
        server, process = self.start_server(lambda message: None)
        process.stdout.push(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "approval/request",
                "params": {"threadId": "thread-1"},
            }
        )
        deadline = time.monotonic() + 2
        replies = []
        while time.monotonic() < deadline:
            replies = [w for w in process.stdin.messages if w.get("id") == 7]
            if replies:
                break
            time.sleep(0.01)
        self.assertEqual(replies[0]["error"]["code"], -32601)

    def test_stdout_eof_fails_pending_and_wakes_threads(self):
        server, process = self.start_server(lambda message: None)
        failure = {}

        def call():
            try:
                server.request("slow/method", {}, timeout=2)
            except AppServerClosed as error:
                failure["error"] = error

        thread = threading.Thread(target=call)
        thread.start()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and "slow/method" not in [
            write.get("method") for write in process.stdin.messages
        ]:
            time.sleep(0.01)
        process.stdout.close_stream()
        thread.join(timeout=2)
        self.assertIn("error", failure)
        event = server.events("thread-1").get(timeout=2)
        self.assertEqual(event["method"], TRANSPORT_CLOSED)


if __name__ == "__main__":
    unittest.main()
