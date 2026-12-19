import subprocess
import time
import unittest
from unittest import mock

from src.headless.prompt import prompt_stdin
from src.providers.adapter import ProviderAdapter
from tests.gateway_support import capture_prompt_stdin, fake_popen

# Linux MAX_ARG_STRLEN: a single argv element may not exceed 32 pages.
MAX_ARG_STRLEN = 131072


class PromptStdinTests(unittest.TestCase):
    def test_prompt_stdin_is_readable_from_the_start(self):
        handle = prompt_stdin("USER:\nhi")
        try:
            self.assertEqual(handle.read(), "USER:\nhi")
        finally:
            handle.close()

    def test_large_tool_history_stays_out_of_argv(self):
        """A tool result bigger than MAX_ARG_STRLEN must not reach argv.

        Regression: the flattened history was passed as the CLI's last
        argument, so once a tool result was large enough, spawn failed with
        E2BIG ("Argument list too long") on every headless provider.
        """
        big_tool_result = "line of a read file\n" * 20000
        payload = {
            "model": "auto",
            "messages": [
                {"role": "user", "content": "read the file"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": big_tool_result},
            ],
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
        prompts: list[str] = []
        with (
            mock.patch(
                "src.providers.adapter.subprocess.Popen", return_value=process
            ) as popen,
            mock.patch(
                "src.providers.adapter.prompt_stdin",
                new=capture_prompt_stdin(prompts),
            ),
        ):
            adapter.execute(
                payload,
                {},
                time.monotonic() + 10,
                session_id="s1",
                session_key="hdr:s1",
            )

        command = popen.call_args.args[0]
        self.assertLess(max(len(arg.encode()) for arg in command), MAX_ARG_STRLEN)
        self.assertIsNot(popen.call_args.kwargs["stdin"], subprocess.DEVNULL)
        self.assertIn("line of a read file", prompts[0])


if __name__ == "__main__":
    unittest.main()
