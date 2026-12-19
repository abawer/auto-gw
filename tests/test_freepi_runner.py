import unittest

from src.headless.freepi.runner import (
    DEFAULT_EXTENSION,
    build_command,
    parse_json_output,
)


class FreePiRunnerTests(unittest.TestCase):
    def test_default_extension_points_at_vendored_registration(self) -> None:
        self.assertEqual(DEFAULT_EXTENSION.name, "register-provider.js")
        self.assertTrue(DEFAULT_EXTENSION.is_file())

    def test_build_command_includes_extension_when_provided(self) -> None:
        command = build_command(
            "pi",
            "particle",
            agent_dir="/tmp/freepi-agent",
            provider="free-pi",
            extension="/tmp/register-provider.js",
        )
        self.assertEqual(
            command[command.index("--extension") + 1], "/tmp/register-provider.js"
        )

    def test_build_command_uses_json_print_mode(self) -> None:
        # The prompt is not an argv element: `pi --print` reads it from stdin
        # so long tool histories stay under MAX_ARG_STRLEN.
        self.assertEqual(
            build_command(
                "pi",
                "deepseek-v4.1-flash",
                agent_dir="/tmp/freepi-agent",
                provider="free-pi",
                no_builtin_tools=True,
            ),
            [
                "pi",
                "--print",
                "--mode",
                "json",
                "--no-session",
                "--agent-dir",
                "/tmp/freepi-agent",
                "--provider",
                "free-pi",
                "--model",
                "deepseek-v4.1-flash",
                "--no-builtin-tools",
            ],
        )

    def test_parse_json_output_reads_assistant_message_end(self) -> None:
        stdout = "\n".join(
            [
                '{"type":"session","id":"s1"}',
                '{"type":"message_end","message":{"role":"user","content":"hi"}}',
                (
                    '{"type":"message_end","message":{"role":"assistant",'
                    '"content":[{"type":"text","text":"OK"}],'
                    '"stopReason":"stop"}}'
                ),
                '{"type":"agent_end"}',
            ]
        )
        self.assertEqual(parse_json_output(stdout), ("OK", None))

    def test_parse_json_output_reports_assistant_error(self) -> None:
        stdout = (
            '{"type":"message_end","message":{"role":"assistant","content":[],'
            '"stopReason":"error","errorMessage":"quota exceeded"}}'
        )
        self.assertEqual(parse_json_output(stdout), (None, "quota exceeded"))


if __name__ == "__main__":
    unittest.main()
