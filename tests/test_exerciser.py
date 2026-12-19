import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from src.gateway.fallback_server import FallbackServer
from tests.exerciser import (
    FAIL,
    FILE_NAME,
    FINAL_TEXT,
    PASS,
    SKIP,
    START_TEXT,
    Case,
    HttpClient,
    Sandbox,
    ToolError,
    _local_stub,
    drive_openai,
    main,
    report,
    resolve_base_url,
    run_matrix,
    run_tool,
)
from tests.gateway_support import UpstreamHandler


class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = Sandbox()

    def test_create_edit_and_read_a_file(self):
        written, error = run_tool(
            self.sandbox, "create_file", {"path": FILE_NAME, "content": START_TEXT}
        )
        self.assertFalse(error)
        self.assertIn("wrote", written)
        edited, error = run_tool(
            self.sandbox,
            "edit_file",
            {"path": FILE_NAME, "old_text": START_TEXT, "new_text": FINAL_TEXT},
        )
        self.assertFalse(error)
        self.assertIn("replaced", edited)
        self.assertEqual(self.sandbox.content(), FINAL_TEXT)
        read, _ = run_tool(self.sandbox, "read_file", {"path": FILE_NAME})
        self.assertEqual(read, FINAL_TEXT)

    def test_absolute_path_is_confined_to_the_sandbox(self):
        target = self.sandbox.resolve("/tmp/escape.txt")
        self.assertEqual(target, (self.sandbox.root / "tmp/escape.txt").resolve())

    def test_a_file_written_at_an_absolute_path_is_tracked_inside_the_sandbox(self):
        for tool, args in (
            ("create_file", {"path": "/tmp/elsewhere/note.txt", "content": START_TEXT}),
            (
                "edit_file",
                {
                    "path": "/tmp/elsewhere/note.txt",
                    "old_text": START_TEXT,
                    "new_text": FINAL_TEXT,
                },
            ),
        ):
            result, error = run_tool(self.sandbox, tool, args)
            self.assertFalse(error, result)
        self.assertEqual(self.sandbox.content(), FINAL_TEXT)
        self.assertTrue(
            str(self.sandbox.written[-1]).startswith(str(self.sandbox.root))
        )

    def test_shell_runs_inside_the_sandbox(self):
        run_tool(
            self.sandbox, "create_file", {"path": FILE_NAME, "content": FINAL_TEXT}
        )
        output, error = run_tool(self.sandbox, "run_shell", {"command": "cat note.txt"})
        self.assertFalse(error)
        self.assertEqual(output, FINAL_TEXT)
        home, _ = run_tool(self.sandbox, "run_shell", {"command": "echo $HOME"})
        self.assertEqual(home, str(self.sandbox.root))

    def test_shell_cannot_write_outside_the_sandbox(self):
        marker = Path(tempfile.mkdtemp()) / "gw-escape-marker"
        output, error = run_tool(
            self.sandbox, "run_shell", {"command": f"touch {marker}"}
        )
        self.assertTrue(error, output)
        self.assertFalse(marker.exists())

    def test_shell_refuses_network_and_privilege_tools(self):
        output, error = run_tool(
            self.sandbox, "run_shell", {"command": "curl -s http://example.com"}
        )
        self.assertTrue(error)
        self.assertIn("refused by policy", output)

    def test_shell_maps_absolute_paths_into_the_sandbox(self):
        run_tool(
            self.sandbox,
            "create_file",
            {"path": "/tmp/elsewhere/note.txt", "content": FINAL_TEXT},
        )
        output, error = run_tool(
            self.sandbox, "run_shell", {"command": "cat /tmp/elsewhere/note.txt"}
        )
        self.assertFalse(error)
        self.assertEqual(output, FINAL_TEXT)

    def test_parent_traversal_is_refused(self):
        with self.assertRaises(ToolError):
            self.sandbox.resolve("../../etc/passwd")

    def test_unknown_tool_reports_an_error(self):
        result, error = run_tool(self.sandbox, "bash", {"command": "rm -rf /"})
        self.assertTrue(error)
        self.assertIn("unknown tool", result)

    def test_edit_of_a_missing_file_reports_an_error(self):
        result, error = run_tool(
            self.sandbox,
            "edit_file",
            {"path": "nope.txt", "old_text": "a", "new_text": "b"},
        )
        self.assertTrue(error)
        self.assertIn("no such file", result)

    def test_bad_arguments_report_an_error(self):
        result, error = run_tool(self.sandbox, "create_file", {"content": "x"})
        self.assertTrue(error)
        self.assertIn("error:", result)


def _stack(responder):
    """Start an upstream stub and a gateway in front of it."""
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    upstream.responder = responder
    upstream.calls = []
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{upstream.server_port}/v1"
    gateway = FallbackServer(
        ("127.0.0.1", 0),
        [
            {"name": "stub-a", "baseUrl": base, "model": "stub-model-a"},
            {"name": "stub-b", "baseUrl": base, "model": "stub-model-b"},
        ],
        ["auto"],
    )
    threading.Thread(target=gateway.serve_forever, daemon=True).start()
    return upstream, gateway, f"http://127.0.0.1:{gateway.server_port}"


class BaseUrlResolutionTests(unittest.TestCase):
    def test_explicit_url_wins(self):
        self.assertEqual(
            resolve_base_url("http://explicit:9000"), "http://explicit:9000"
        )

    def test_env_var_is_used_when_no_flag(self):
        with mock.patch.dict("os.environ", {"GW_MATRIX_BASE_URL": "http://env:8791"}):
            self.assertEqual(resolve_base_url(None), "http://env:8791")

    def test_cli_url_is_used_when_nothing_is_configured(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with mock.patch(
                "tests.exerciser.gateway_url_from_cli", return_value="http://gw:8790"
            ):
                self.assertEqual(resolve_base_url(None), "http://gw:8790")

    def test_localhost_is_the_last_resort(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with mock.patch("tests.exerciser.gateway_url_from_cli", return_value=None):
                self.assertEqual(resolve_base_url(None), "http://127.0.0.1:8790")

    def test_cli_output_is_parsed_from_stdout(self):
        completed = mock.Mock(
            returncode=0, stdout="noise\nhttp://host:8790\n", stderr=""
        )
        with mock.patch("tests.exerciser.subprocess.run", return_value=completed):
            from tests.exerciser import gateway_url_from_cli

            self.assertEqual(gateway_url_from_cli(), "http://host:8790")


class EarlyAbortTests(unittest.TestCase):
    def test_an_unreachable_gateway_aborts_before_any_case(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            exit_code = main(["--base-url", "http://127.0.0.1:1", "--budget", "5"])
        self.assertEqual(exit_code, 2)
        self.assertIn("aborting", output.getvalue())
        self.assertNotIn("surface", output.getvalue())


class MatrixSelfCheckTests(unittest.TestCase):
    def test_local_self_check_passes_and_skips_refusing_providers(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = main(
                ["--local", "--budget", "20", "--surfaces", "openai,anthropic"]
            )
        text = output.getvalue()
        self.assertEqual(exit_code, 0, text)
        self.assertIn(PASS, text)
        self.assertIn(SKIP, text)
        self.assertIn("429 / no capacity", text)
        self.assertIn("passed", text)

    def test_a_model_that_never_calls_tools_fails(self):
        def no_tools(_payload):
            body = {
                "id": "stub",
                "object": "chat.completion",
                "model": "stub-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "all done"},
                    }
                ],
            }
            return {
                "status": 200,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps(body).encode(),
            }

        upstream, gateway, url = _stack(no_tools)
        try:
            cases = run_matrix(
                HttpClient(url, 20), ["openai", "anthropic"], 20, rounds=2, settle=0.05
            )
            self.assertTrue(cases)
            self.assertTrue(all(case.status == FAIL for case in cases))
            self.assertIn("no file created", cases[0].detail)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(report(cases), 1)
            self.assertIn(f"failed {len(cases)}", output.getvalue())
        finally:
            gateway.shutdown()
            gateway.server_close()
            upstream.shutdown()
            upstream.server_close()

    def test_main_runs_the_url_path_end_to_end(self):
        upstream, gateway, url = _stack(_local_stub())
        try:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = main(["--base-url", url, "--budget", "20"])
            text = output.getvalue()
            self.assertEqual(exit_code, 0, text)
            self.assertIn("passed", text)
            self.assertIn(PASS, text)
        finally:
            gateway.shutdown()
            gateway.server_close()
            upstream.shutdown()
            upstream.server_close()

    def test_both_surfaces_are_driven_against_one_stub(self):
        upstream, gateway, url = _stack(_local_stub())
        try:
            client = HttpClient(url, 20)
            sandbox = Sandbox()
            case = drive_openai(client, sandbox, 20)
            self.assertEqual(case.status, PASS)
            self.assertEqual(sandbox.content(), FINAL_TEXT)
        finally:
            gateway.shutdown()
            gateway.server_close()
            upstream.shutdown()
            upstream.server_close()


class ReportedCaseTests(unittest.TestCase):
    def test_report_keeps_skip_out_of_the_pass_count(self):
        cases = [
            Case(surface="openai", intended="a", status=PASS),
            Case(
                surface="openai",
                intended="b",
                served="c",
                status=SKIP,
                reason="fell back to c (429 / no capacity on b)",
            ),
        ]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(report(cases), 0)
        self.assertIn("passed 1 · failed 0 · skipped 1", output.getvalue())


@unittest.skipUnless(
    os.environ.get("GW_MATRIX_BASE_URL"),
    "set GW_MATRIX_BASE_URL to exercise a live gateway",
)
class LiveMatrixTests(unittest.TestCase):
    def test_live_matrix_covers_configured_providers(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = main(
                [
                    "--base-url",
                    os.environ["GW_MATRIX_BASE_URL"],
                    "--budget",
                    os.environ.get("GW_MATRIX_BUDGET", "240"),
                    "--rounds",
                    os.environ.get("GW_MATRIX_ROUNDS", "8"),
                ]
            )
        text = output.getvalue()
        self.assertIn("passed", text)
        self.assertNotEqual(exit_code, 2, text)
        self.assertEqual(exit_code, 0, text)


if __name__ == "__main__":
    unittest.main()
