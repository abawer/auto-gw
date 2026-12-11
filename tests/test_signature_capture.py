import json
import unittest
from unittest import mock

from src.gateway.signature_capture import GoogleSignatureCapture


class SignatureCaptureTests(unittest.TestCase):
    def test_captures_json_tool_call_signatures_across_feeds(self):
        capture = GoogleSignatureCapture({"Content-Type": "application/json"})
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "extra_content": {
                                        "google": {"thought_signature": "sig_json"}
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        ).encode("utf-8")

        capture.feed(body[:20])
        capture.feed(body[20:])

        self.assertEqual(capture.finalize(), {"call_1": "sig_json"})

    def test_captures_sse_signatures_split_mid_line(self):
        capture = GoogleSignatureCapture({"Content-Type": "text/event-stream"})
        first = (
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":['
            b'{"index":0,"id":"call_sse","type":"function"}]}}]}\n\n'
        )
        second = (
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":['
            b'{"index":0,"extra_content":{"google":{"thought_signature":"sig_sse"}}}]}}]}\n\n'
        )
        split = len(first) // 2

        capture.feed(first[:split])
        capture.feed(first[split:] + second)

        self.assertEqual(capture.finalize(), {"call_sse": "sig_sse"})

    def test_disables_capture_for_compressed_or_oversized_bodies(self):
        compressed = GoogleSignatureCapture(
            {
                "Content-Type": "application/json",
                "Content-Encoding": "gzip",
            }
        )
        compressed.feed(b"{}")
        self.assertTrue(compressed.disabled)
        self.assertEqual(compressed.finalize(), {})

        with mock.patch("src.gateway.signature_capture.MAX_SIGNATURE_CAPTURE_BYTES", 4):
            oversized = GoogleSignatureCapture({"Content-Type": "application/json"})
            oversized.feed(b"12345")
        self.assertTrue(oversized.disabled)
        self.assertEqual(oversized.finalize(), {})

    def test_ignores_malformed_events_without_signatures(self):
        capture = GoogleSignatureCapture({"Content-Type": "text/event-stream"})

        capture.feed(b"not-json\n\ndata: {broken\n\ndata: [DONE]\n\n")

        self.assertEqual(capture.finalize(), {})


if __name__ == "__main__":
    unittest.main()
