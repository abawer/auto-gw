import json
import time
import unittest
from unittest import mock

from src.gateway.tool_bridge import BridgeDecision, ToolBridgeError
from src.headless.freepi.runner import DEFAULT_EXTENSION
from src.providers.adapter import Provider, ProviderAdapter, cooldown_scope
from tests.gateway_support import capture_prompt_stdin, fake_popen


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
        prompts = []
        with (
            mock.patch(
                "src.providers.adapter.subprocess.Popen",
                return_value=process,
            ) as popen,
            mock.patch(
                "src.providers.adapter.prompt_stdin",
                new=capture_prompt_stdin(prompts),
            ),
        ):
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
        self.assertIn("USER:", prompts[0])
        self.assertIn("pong", prompts[0])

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
        prompts = []
        with (
            mock.patch(
                "src.providers.adapter.subprocess.Popen",
                return_value=process,
            ) as popen,
            mock.patch(
                "src.providers.adapter.prompt_stdin",
                new=capture_prompt_stdin(prompts),
            ),
        ):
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
        self.assertIn("USER:", prompts[0])
        self.assertIn("pong", prompts[0])
        self.assertTrue(adapter.headless)

    def test_headless_freepi_adapter_passes_extension_and_agent_dir(self):
        payload = {
            "model": "auto",
            "messages": [{"role": "user", "content": "Reply with exactly: pong"}],
        }
        adapter = ProviderAdapter(
            {
                "name": "freepi-free-pi-particle",
                "model": "particle",
                "freepiHeadless": True,
                "freepiCommand": "pi",
                "freepiAgentDir": "/tmp/freepi-agent",
                "freepiProvider": "free-pi",
                "retryStatuses": [429, 502, 503],
                "retryOnNetworkError": True,
            }
        )
        stdout = "\n".join(
            [
                '{"type":"message_end","message":{"role":"assistant",'
                '"content":[{"type":"text","text":"pong"}],"stopReason":"stop"}}',
                '{"type":"agent_end"}',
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
        self.assertEqual(body["model"], "particle")
        command = popen.call_args.args[0]
        self.assertEqual(
            command[:8],
            [
                "pi",
                "--print",
                "--mode",
                "json",
                "--no-session",
                "--agent-dir",
                "/tmp/freepi-agent",
                "--provider",
            ],
        )
        self.assertEqual(command[command.index("--provider") + 1], "free-pi")
        self.assertEqual(command[command.index("--model") + 1], "particle")
        self.assertEqual(
            command[command.index("--extension") + 1],
            str(DEFAULT_EXTENSION),
        )
        env = popen.call_args.kwargs["env"]
        self.assertEqual(env["PI_CODING_AGENT_DIR"], "/tmp/freepi-agent")

    def test_headless_freepi_adapter_retries_on_cli_failure(self):
        payload = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
        adapter = ProviderAdapter(
            {
                "name": "freepi-free-pi-particle",
                "model": "particle",
                "freepiHeadless": True,
                "freepiCommand": "pi",
                "freepiAgentDir": "/tmp/freepi-agent",
                "freepiProvider": "free-pi",
                "retryStatuses": [429, 502, 503],
                "retryOnNetworkError": True,
            }
        )
        process = fake_popen(stdout="", stderr="boom", returncode=1)
        with mock.patch(
            "src.providers.adapter.subprocess.Popen",
            return_value=process,
        ):
            result = adapter.execute(
                payload,
                {"Accept": "application/json"},
                time.monotonic() + 10,
                session_id="s1",
                session_key="hdr:s1",
            )
        self.assertEqual(result["kind"], "retry")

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
        adapter.tool_bridge = mock.Mock()
        return adapter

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

    def test_mcp_bridge_shapes_tool_calls_response(self):
        adapter = self._bridge_adapter()
        adapter.tool_bridge.turn.return_value = BridgeDecision(
            None,
            (
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "run", "arguments": '{"cmd":"hostname"}'},
                },
            ),
        )
        result = adapter.execute(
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
        turn = adapter.tool_bridge.turn.call_args
        self.assertEqual(turn.kwargs["cli"], "codex")
        self.assertEqual(turn.kwargs["model"], "gpt-6-luna")
        self.assertEqual(turn.kwargs["max_corrective_retries"], 3)

    def test_mcp_bridge_shapes_final_answer(self):
        adapter = self._bridge_adapter()
        adapter.tool_bridge.turn.return_value = BridgeDecision("host is nuc")
        result = adapter.execute(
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

    def test_mcp_bridge_failure_is_retryable(self):
        adapter = self._bridge_adapter()
        adapter.tool_bridge.turn.side_effect = ToolBridgeError("usage limit reached")
        result = adapter.execute(
            self._tools_payload(),
            {},
            time.monotonic() + 10,
            session_id="s1",
            session_key="hdr:s1",
        )
        self.assertEqual(result["kind"], "retry")
        self.assertEqual(result["status"], 429)

    def test_mcp_bridge_not_used_without_tools(self):
        payload = {
            "model": "auto",
            "messages": [{"role": "user", "content": "pong"}],
        }
        process = fake_popen(
            stdout='{"type":"item.completed","item":{"type":"agent_message","text":"pong"}}\n'
        )
        adapter = self._bridge_adapter()
        with mock.patch("src.providers.adapter.subprocess.Popen", return_value=process):
            result = adapter.execute(
                payload,
                {},
                time.monotonic() + 10,
                session_id="s1",
                session_key="hdr:s1",
            )
        adapter.tool_bridge.turn.assert_not_called()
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
        self.assertEqual(cooldown_scope(409), "model")
        self.assertEqual(cooldown_scope(428), "model")
        self.assertEqual(cooldown_scope(422), "model")
        self.assertEqual(cooldown_scope(422, b"unprocessable entity"), "model")
        self.assertIsNone(cooldown_scope(502))
        self.assertEqual(cooldown_scope(503), "model")
        self.assertEqual(cooldown_scope(503, headless=True), "model")
        self.assertEqual(cooldown_scope(503, b'{"error":"quota exceeded"}'), "provider")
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
