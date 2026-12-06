import json
import time
import unittest
from unittest import mock

from src.provider_adapter import ProviderAdapter
from tests.gateway_support import fake_popen


class ProviderAdapterTests(unittest.TestCase):
    def test_headless_opencode_adapter_uses_cli_and_returns_openai_response(self):
        payload = {
            "model": "auto",
            "messages": [{"role": "user", "content": "Reply with exactly: pong"}],
        }
        adapter = ProviderAdapter({
            "name": "opencode-big-pickle",
            "model": "big-pickle",
            "opencodeHeadless": True,
            "opencodeCommand": "opencode",
            "retryStatuses": [429, 502, 503],
            "retryOnNetworkError": True,
        })

        process = fake_popen(
            stdout='{"type":"text","part":{"type":"text","text":"pong"}}\n'
        )
        with mock.patch(
            "src.provider_adapter.subprocess.Popen",
            return_value=process,
        ) as popen:
            result = adapter.execute(
                payload,
                {"Accept": "application/json"},
                time.monotonic() + 10,
                session_id="s1",
                session_key="hdr:s1",
            )

        self.assertEqual(result["kind"], "success")
        self.assertEqual(result["status"], 200)
        body = json.loads(result["body"])
        self.assertEqual(body["choices"][0]["message"]["content"], "pong")
        self.assertEqual(body["model"], "big-pickle")
        command = popen.call_args.args[0]
        self.assertEqual(
            command[:5],
            ["opencode", "run", "--format", "json", "--model"],
        )
        self.assertEqual(command[5], "opencode/big-pickle")
        self.assertIn("--print-logs", command)
        self.assertIn("USER:", command[-1])
        self.assertIn("pong", command[-1])

    def test_headless_opencode_adapter_streams_sse_when_requested(self):
        payload = {
            "model": "auto",
            "stream": True,
            "messages": [{"role": "user", "content": "Reply with exactly: pong"}],
        }
        adapter = ProviderAdapter({
            "name": "opencode-big-pickle",
            "model": "big-pickle",
            "opencodeHeadless": True,
            "opencodeCommand": "opencode",
        })
        process = fake_popen(
            stdout='{"type":"text","part":{"type":"text","text":"pong"}}\n'
        )
        with mock.patch("src.provider_adapter.subprocess.Popen", return_value=process):
            result = adapter.execute(
                payload,
                {},
                time.monotonic() + 10,
                session_id="s1",
                session_key="hdr:s1",
            )
        self.assertEqual(result["status"], 200)
        self.assertIn("text/event-stream", result["headers"]["Content-Type"])
        body = result["body"].decode()
        self.assertIn(
            '"delta":{"role":"assistant","content":"pong"}',
            body,
        )
        self.assertIn('"finish_reason":"stop"', body)
        self.assertTrue(body.rstrip().endswith("data: [DONE]"))

    def test_headless_opencode_adapter_retries_on_cli_failure(self):
        payload = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
        adapter = ProviderAdapter({
            "name": "opencode-big-pickle",
            "model": "big-pickle",
            "opencodeHeadless": True,
            "opencodeCommand": "opencode",
            "retryStatuses": [429, 502, 503],
            "retryOnNetworkError": True,
        })
        process = fake_popen(
            returncode=1,
            stdout='{"type":"error","error":{"message":"rate limit"}}\n',
        )
        with mock.patch("src.provider_adapter.subprocess.Popen", return_value=process):
            result = adapter.execute(
                payload,
                {},
                time.monotonic() + 10,
                session_id="s1",
                session_key="hdr:s1",
            )
        self.assertEqual(result["kind"], "retry")
        self.assertEqual(result["status"], 429)

    def test_headless_adapter_marks_and_clears_cooldown(self):
        adapter = ProviderAdapter({
            "name": "opencode",
            "model": "m1",
            "opencodeHeadless": True,
            "headlessCooldownSeconds": 60,
        })

        self.assertFalse(adapter.in_cooldown())
        adapter.mark_cooldown()
        self.assertTrue(adapter.in_cooldown())
        adapter.clear_cooldown()
        self.assertFalse(adapter.in_cooldown())

    def test_ignores_network_cooldown_for_http_providers(self):
        adapter = ProviderAdapter({
            "name": "http",
            "baseUrl": "http://127.0.0.1:1/v1",
            "model": "m1",
            "headlessCooldownSeconds": 60,
        })

        adapter.mark_cooldown()

        self.assertFalse(adapter.in_cooldown())


if __name__ == "__main__":
    unittest.main()
