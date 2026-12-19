import unittest

from src.headless.opencode.runner import build_command


class OpenCodeRunnerTests(unittest.TestCase):
    def test_builds_run_command_with_lowercase_log_level(self):
        # 2.4+ rejects an upper-case level and prints help instead of running.
        self.assertEqual(
            build_command("opencode", "big-pickle"),
            [
                "opencode",
                "run",
                "--format",
                "json",
                "--model",
                "opencode/big-pickle",
                "--print-logs",
                "--log-level",
                "error",
            ],
        )

    def test_prompt_is_not_an_argv_element(self):
        # argv caps out at 128 KiB per element (MAX_ARG_STRLEN); the prompt
        # travels on stdin instead.
        self.assertNotIn("USER:\nhi", build_command("opencode", "big-pickle"))


if __name__ == "__main__":
    unittest.main()
