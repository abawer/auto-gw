import unittest

from src.headless.codex.runner import build_command, parse_json_output

SUCCESS_STREAM = "\n".join(
    [
        '{"type":"thread.started","thread_id":"abc"}',
        '{"type":"turn.started"}',
        '{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"working on it","phase":"commentary"}}',
        '{"type":"item.completed","item":{"id":"item_1","type":"command_execution","command":"ls"}}',
        '{"type":"item.completed","item":{"id":"item_2","type":"agent_message","text":"pong","phase":"final_answer"}}',
        '{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":2}}',
    ]
)


class CodexRunnerTests(unittest.TestCase):
    def test_builds_exec_command_with_json_and_git_check_skipped(self):
        command = build_command("codex", "gpt-6-luna", "USER:\nhi")
        self.assertEqual(
            command,
            [
                "codex",
                "exec",
                "--json",
                "--skip-git-repo-check",
                "--model",
                "gpt-6-luna",
                "USER:\nhi",
            ],
        )

    def test_parses_final_agent_message_text(self):
        self.assertEqual(parse_json_output(SUCCESS_STREAM), ("pong", None))

    def test_parses_turn_failed_error(self):
        stdout = "\n".join(
            [
                '{"type":"thread.started","thread_id":"abc"}',
                '{"type":"turn.started"}',
                '{"type":"turn.failed","error":{"message":"usage limit reached"}}',
            ]
        )
        self.assertEqual(parse_json_output(stdout), (None, "usage limit reached"))

    def test_parses_error_event(self):
        stdout = '{"type":"error","error":{"message":"stream disconnected"}}'
        self.assertEqual(
            parse_json_output(stdout),
            (None, "stream disconnected"),
        )

    def test_ignores_junk_lines_and_empty_output(self):
        self.assertEqual(parse_json_output("not json\nplain text"), (None, None))
        self.assertEqual(parse_json_output(""), (None, None))
        self.assertEqual(parse_json_output(None), (None, None))


if __name__ == "__main__":
    unittest.main()
