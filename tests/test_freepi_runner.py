import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from src.headless.freepi.runner import (
    DEFAULT_EXTENSION,
    build_command,
    parse_json_output,
    reset_freepi_sessions,
)
from urllib.error import URLError


class FreePiRunnerTests(unittest.TestCase):
    def test_default_extension_points_at_vendored_registration(self) -> None:
        assert DEFAULT_EXTENSION.name == "register-provider.js"
        assert DEFAULT_EXTENSION.is_file()

    def test_build_command_includes_extension_when_provided(self) -> None:
        command = build_command(
            "pi",
            "particle",
            agent_dir="/fixture/freepi-agent",
            provider="free-pi",
            extension="/fixture/register-provider.js",
        )
        assert (
            command[command.index("--extension") + 1] == "/fixture/register-provider.js"
        )

    def test_build_command_uses_json_print_mode(self) -> None:
        # The prompt is not an argv element: `pi --print` reads it from stdin
        # so long tool histories stay under MAX_ARG_STRLEN.
        assert build_command(
            "pi",
            "deepseek-v4.1-flash",
            agent_dir="/fixture/freepi-agent",
            provider="free-pi",
            no_builtin_tools=True,
        ) == [
            "pi",
            "--print",
            "--mode",
            "json",
            "--no-session",
            "--agent-dir",
            "/fixture/freepi-agent",
            "--provider",
            "free-pi",
            "--model",
            "deepseek-v4.1-flash",
            "--no-builtin-tools",
        ]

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
        assert parse_json_output(stdout) == ("OK", None)

    def test_parse_json_output_reports_assistant_error(self) -> None:
        stdout = (
            '{"type":"message_end","message":{"role":"assistant","content":[],'
            '"stopReason":"error","errorMessage":"quota exceeded"}}'
        )
        assert parse_json_output(stdout) == (None, "quota exceeded")

    def test_reset_freepi_sessions_returns_false_without_agent_dir(self) -> None:
        assert reset_freepi_sessions(None) is False

    def test_reset_freepi_sessions_returns_false_without_credentials(self) -> None:
        with TemporaryDirectory() as directory:
            assert reset_freepi_sessions(Path(directory)) is False

    def test_reset_freepi_sessions_ignores_network_failure(self) -> None:
        with TemporaryDirectory() as directory:
            Path(directory, "credentials.json").write_text(
                json.dumps({"token": "test-token"}), encoding="utf-8"
            )
            with mock.patch(
                "src.headless.freepi.runner.urlopen",
                side_effect=URLError("network error"),
            ):
                assert reset_freepi_sessions(Path(directory)) is False

    def test_reset_freepi_sessions_calls_session_reset_endpoint(self) -> None:
        with TemporaryDirectory() as directory:
            Path(directory, "credentials.json").write_text(
                json.dumps({"token": "test-token"}), encoding="utf-8"
            )
            response = mock.MagicMock()
            response.read.return_value = b'{"released": true}'
            cm = mock.MagicMock()
            cm.__enter__.return_value = response
            cm.__exit__.return_value = False
            with mock.patch(
                "src.headless.freepi.runner.urlopen", return_value=cm
            ) as urlopen_mock:
                assert reset_freepi_sessions(Path(directory)) is True
            request = urlopen_mock.call_args.args[0]
            assert request.full_url.endswith("/session/reset")
            assert request.get_header("Authorization") == "Bearer test-token"

    def test_reset_freepi_sessions_uses_base_url(self) -> None:
        with TemporaryDirectory() as directory:
            Path(directory, "credentials.json").write_text(
                json.dumps({"token": "test-token"}), encoding="utf-8"
            )
            response = mock.MagicMock()
            response.read.return_value = b'{"released": true}'
            cm = mock.MagicMock()
            cm.__enter__.return_value = response
            cm.__exit__.return_value = False
            with mock.patch(
                "src.headless.freepi.runner.urlopen", return_value=cm
            ) as urlopen_mock:
                assert reset_freepi_sessions(
                    Path(directory), base_url="https://api.example.com"
                ) is True
            assert urlopen_mock.call_args.args[0].full_url == (
                "https://api.example.com/session/reset"
            )


if __name__ == "__main__":
    unittest.main()
