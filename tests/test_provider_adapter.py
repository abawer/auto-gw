import json
import time
import unittest
from unittest import mock

from src.headless.codex.bridge import BridgeError, Decision
from src.providers.adapter import Provider, ProviderAdapter, cooldown_scope
from tests.gateway_support import fake_popen


class ProviderAdapterTests(unittest.TestCase):
    def test_headless_opencode_adapter_uses_cli_and_returns_openai_response(self):
        payload = {
            "model": "auto",
            "messages": [{"role": "user", "content": "Reply with exactly: pong"}],
        }
        adapter = ProviderAdapter(
            {
                "name": "opencode-big-pickle",
                "model": "big-pickle",
                "opencodeHeadless": True,
                "opencodeCommand": "opencode",
                "retryStatuses": [429, 502, 503],
                "retryOnNetworkError": True,
            }
        )

        process = fake_popen(
            stdout='{"type":"text","part":{"type":"text","text":"pong"}}\n'
        )
        with mock.patch(
            "src.providers.adapter.subprocess.Popen",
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
        adapter = ProviderAdapter(
            {
                "name": "opencode-big-pickle",
                "model": "big-pickle",
                "opencodeHeadless": True,
                "opencodeCommand": "opencode",
            }
        )
        process = fake_popen(
            stdout='{"type":"text","part":{"type":"text","text":"pong"}}\n'
        )
        with mock.patch("src.providers.adapter.subprocess.Popen", return_value=process):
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
        adapter = ProviderAdapter(
            {
                "name": "opencode-big-pickle",
                "model": "big-pickle",
                "opencodeHeadless": True,
                "opencodeCommand": "opencode",
                "retryStatuses": [429, 502, 503],
                "retryOnNetworkError": True,
            }
        )
        process = fake_popen(
            returncode=1,
            stdout='{"type":"error","error":{"message":"rate limit"}}\n',
        )
        with mock.patch("src.providers.adapter.subprocess.Popen", return_value=process):
            result = adapter.execute(
                payload,
                {},
                time.monotonic() + 10,
                session_id="s1",
                session_key="hdr:s1",
            )
        self.assertEqual(result["kind"], "retry")
        self.assertEqual(result["status"], 429)

    def test_headless_codex_adapter_uses_cli_and_returns_openai_response(self):
        payload = {
            "model": "auto",
            "messages": [{"role": "user", "content": "Reply with exactly: pong"}],
        }
        adapter = ProviderAdapter(
            {
                "name": "codex-gpt-6-luna",
                "model": "gpt-6-luna",
                "codexHeadless": True,
                "codexCommand": "codex",
                "retryStatuses": [429, 502, 503],
                "retryOnNetworkError": True,
            }
        )

        stdout = "\n".join(
            [
                '{"type":"thread.started","thread_id":"abc"}',
                '{"type":"turn.started"}',
                '{"type":"item.completed","item":{"type":"agent_message","text":"pong"}}',
                '{"type":"turn.completed","usage":{}}',
            ]
        )
        process = fake_popen(stdout=stdout + "\n")
        with mock.patch(
            "src.providers.adapter.subprocess.Popen",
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
        self.assertEqual(body["model"], "gpt-6-luna")
        command = popen.call_args.args[0]
        self.assertEqual(
            command[:5],
            ["codex", "exec", "--json", "--skip-git-repo-check", "--model"],
        )
        self.assertEqual(command[5], "gpt-6-luna")
        self.assertIn("USER:", command[-1])
        self.assertIn("pong", command[-1])
        self.assertTrue(adapter.headless)

    def test_headless_codex_adapter_retries_on_turn_failure(self):
        payload = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
        adapter = ProviderAdapter(
            {
                "name": "codex-gpt-6-luna",
                "model": "gpt-6-luna",
                "codexHeadless": True,
                "codexCommand": "codex",
                "retryStatuses": [429, 502, 503],
                "retryOnNetworkError": True,
            }
        )
        process = fake_popen(
            returncode=1,
            stdout='{"type":"turn.failed","error":{"message":"usage limit reached"}}\n',
        )
        with mock.patch("src.providers.adapter.subprocess.Popen", return_value=process):
            result = adapter.execute(
                payload,
                {},
                time.monotonic() + 10,
                session_id="s1",
                session_key="hdr:s1",
            )
        self.assertEqual(result["kind"], "retry")
        self.assertEqual(result["status"], 429)

    def _bridge_adapter(self):
        return ProviderAdapter(
            {
                "name": "codex-gpt-6-luna",
                "model": "gpt-6-luna",
                "codexHeadless": True,
                "codexBridge": True,
                "codexCommand": "codex",
                "retryStatuses": [429, 502, 503],
                "retryOnNetworkError": True,
            }
        )

    def _tools_payload(self):
        return {
            "model": "auto",
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "run", "parameters": {"type": "object"}},
                }
            ],
            "messages": [{"role": "user", "content": "run hostname"}],
        }

    def test_codex_bridge_shapes_tool_calls_response(self):
        decision = Decision(
            kind="tool_calls",
            tool_calls=(
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "run", "arguments": '{"cmd":"hostname"}'},
                },
            ),
        )
        with mock.patch(
            "src.providers.adapter.run_bridge_turn", return_value=decision
        ) as bridge:
            result = self._bridge_adapter().execute(
                self._tools_payload(),
                {},
                time.monotonic() + 10,
                session_id="s1",
                session_key="hdr:s1",
            )
        self.assertEqual(result["kind"], "success")
        body = json.loads(result["body"])
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(bridge.call_args.args[0], "codex")
        self.assertEqual(bridge.call_args.args[1], "gpt-6-luna")
        self.assertEqual(bridge.call_args.kwargs["max_corrective_retries"], 3)

    def test_codex_bridge_shapes_final_answer(self):
        decision = Decision(kind="final", text="host is nuc")
        with mock.patch("src.providers.adapter.run_bridge_turn", return_value=decision):
            result = self._bridge_adapter().execute(
                self._tools_payload(),
                {},
                time.monotonic() + 10,
                session_id="s1",
                session_key="hdr:s1",
            )
        body = json.loads(result["body"])
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], "host is nuc")

    def test_codex_bridge_failure_is_retryable(self):
        with mock.patch(
            "src.providers.adapter.run_bridge_turn",
            side_effect=BridgeError("usage limit reached"),
        ):
            result = self._bridge_adapter().execute(
                self._tools_payload(),
                {},
                time.monotonic() + 10,
                session_id="s1",
                session_key="hdr:s1",
            )
        self.assertEqual(result["kind"], "retry")
        self.assertEqual(result["status"], 429)

    def test_codex_bridge_not_used_without_tools(self):
        payload = {
            "model": "auto",
            "messages": [{"role": "user", "content": "pong"}],
        }
        process = fake_popen(
            stdout='{"type":"item.completed","item":{"type":"agent_message","text":"pong"}}\n'
        )
        with (
            mock.patch("src.providers.adapter.run_bridge_turn") as bridge,
            mock.patch("src.providers.adapter.subprocess.Popen", return_value=process),
        ):
            result = self._bridge_adapter().execute(
                payload,
                {},
                time.monotonic() + 10,
                session_id="s1",
                session_key="hdr:s1",
            )
        bridge.assert_not_called()
        self.assertEqual(result["kind"], "success")

    def test_http_adapter_is_not_headless(self):
        adapter = ProviderAdapter(
            {"name": "http", "baseUrl": "http://127.0.0.1:1/v1", "model": "m1"}
        )
        self.assertFalse(adapter.headless)

    def test_headless_adapter_marks_and_clears_cooldown(self):
        adapter = ProviderAdapter(
            {
                "name": "opencode",
                "model": "m1",
                "opencodeHeadless": True,
                "headlessCooldownSeconds": 60,
            }
        )

        self.assertFalse(adapter.in_cooldown())
        adapter.mark_cooldown()
        self.assertTrue(adapter.in_cooldown())
        adapter.clear_cooldown()
        self.assertFalse(adapter.in_cooldown())

    def test_http_providers_also_honor_cooldown(self):
        adapter = ProviderAdapter(
            {
                "name": "http",
                "baseUrl": "http://127.0.0.1:1/v1",
                "model": "m1",
                "providerCooldownSeconds": 60,
            }
        )

        adapter.mark_cooldown()

        self.assertTrue(adapter.in_cooldown())
        adapter.clear_cooldown()
        self.assertFalse(adapter.in_cooldown())

    def test_cooldown_scope_classification(self):
        self.assertEqual(cooldown_scope(429), "provider")
        self.assertEqual(cooldown_scope(403, b'{"error":"quota exceeded"}'), "provider")
        self.assertEqual(cooldown_scope(400, b"usage limit reached"), "provider")
        self.assertEqual(cooldown_scope(401), "provider")
        self.assertEqual(cooldown_scope(402), "provider")
        self.assertEqual(cooldown_scope(404), "model")
        self.assertEqual(cooldown_scope(400, b"bad model id"), "model")
        self.assertIsNone(cooldown_scope(502))
        self.assertIsNone(cooldown_scope(503))
        self.assertEqual(cooldown_scope(502, headless=True), "provider")

    def test_sibling_models_share_provider_cooldown_but_not_model_cooldown(self):
        provider = Provider.from_config(
            {
                "name": "kilo-a",
                "providerFamily": "kilo",
                "providerCooldownSeconds": 60,
            }
        )
        first = ProviderAdapter(
            {"name": "kilo-a", "model": "m1", "baseUrl": "http://127.0.0.1:1/v1"},
            provider=provider,
        )
        sibling = ProviderAdapter(
            {"name": "kilo-b", "model": "m2", "baseUrl": "http://127.0.0.1:1/v1"},
            provider=provider,
        )
        self.assertIs(first.provider, sibling.provider)
        self.assertEqual(first.family, "kilo")

        first.mark_cooldown("model")
        self.assertTrue(first.in_cooldown())
        self.assertFalse(sibling.in_cooldown())

        first.clear_cooldown()
        first.mark_cooldown("provider")
        self.assertTrue(first.in_cooldown())
        self.assertTrue(sibling.in_cooldown())


if __name__ == "__main__":
    unittest.main()
