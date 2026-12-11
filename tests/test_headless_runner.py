import unittest

from src.headless_runner import (
    classify_headless_error,
    extract_fatal_opencode_stderr_error,
    parse_opencode_json_output,
    render_prompt_for_headless,
)


class HeadlessRunnerTests(unittest.TestCase):
    def test_renders_string_and_multimodal_message_content(self):
        prompt = render_prompt_for_headless(
            {
                "messages": [
                    {"role": "system", "content": "be brief"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "hello"},
                            {"type": "image", "url": "ignored"},
                            "world",
                        ],
                    },
                    {"role": "assistant", "content": None},
                ]
            }
        )

        self.assertEqual(
            prompt,
            "SYSTEM:\nbe brief\n\nUSER:\nhello\nworld",
        )

    def test_renders_empty_prompt_for_missing_messages(self):
        self.assertEqual(render_prompt_for_headless({}), "")

    def test_parses_text_and_error_events(self):
        stdout = "\n".join(
            [
                "not json",
                '{"type":"text","part":{"type":"text","text":"pong"}}',
                '{"type":"error","error":{"message":"rate limit"}}',
            ]
        )

        self.assertEqual(
            parse_opencode_json_output(stdout),
            ("pong", "rate limit"),
        )

    def test_classifies_headless_errors(self):
        cases = (
            ("Free usage limit reached", 429),
            ("Unauthorized", 401),
            ("model is unavailable", 404),
            ("something exploded", 502),
        )
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(classify_headless_error(message), expected)

    def test_extracts_only_fatal_stderr_errors(self):
        fatal = (
            'level=ERROR run=1 message="stream error" small=false agent=build '
            'error.error="AI_APICallError: Free usage limit reached."'
        )
        self.assertIn(
            "Free usage limit reached", extract_fatal_opencode_stderr_error(fatal)
        )
        self.assertIsNone(extract_fatal_opencode_stderr_error("level=INFO message=ok"))
        self.assertIsNone(
            extract_fatal_opencode_stderr_error(
                'level=ERROR small=true agent=title error.error="AI_APICallError: quota"'
            )
        )
        self.assertIsNone(
            extract_fatal_opencode_stderr_error(
                'level=ERROR message="unrelated failure"'
            )
        )


if __name__ == "__main__":
    unittest.main()
