import contextlib
import io
import json
import shutil
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import pytest

from src.gateway.fallback_server import FallbackServer
from src.gateway.state_store import StateStore
from tests.exerciser import (
    FAIL,
    FILE_NAME,
    FINAL_TEXT,
    PASSED,
    SKIP,
    START_TEXT,
    Case,
    HttpClient,
    Sandbox,
    ToolError,
    _judge,
    _local_stub,
    drive_anthropic,
    drive_openai,
    main,
    report,
    resolve_base_url,
    run_coverage,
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
        assert not error
        assert "wrote" in written
        edited, error = run_tool(
            self.sandbox,
            "edit_file",
            {"path": FILE_NAME, "old_text": START_TEXT, "new_text": FINAL_TEXT},
        )
        assert not error
        assert "replaced" in edited
        assert self.sandbox.content() == FINAL_TEXT
        read, _ = run_tool(self.sandbox, "read_file", {"path": FILE_NAME})
        assert read == FINAL_TEXT

    def test_absolute_path_is_confined_to_the_sandbox(self):
        target = self.sandbox.resolve("/fixture/escape.txt")
        assert target == (self.sandbox.root / "fixture/escape.txt").resolve()

    def test_a_file_written_at_an_absolute_path_is_tracked_inside_the_sandbox(self):
        for tool, args in (
            (
                "create_file",
                {"path": "/fixture/elsewhere/note.txt", "content": START_TEXT},
            ),
            (
                "edit_file",
                {
                    "path": "/fixture/elsewhere/note.txt",
                    "old_text": START_TEXT,
                    "new_text": FINAL_TEXT,
                },
            ),
        ):
            result, error = run_tool(self.sandbox, tool, args)
            assert not error, result
        assert self.sandbox.content() == FINAL_TEXT
        assert str(self.sandbox.written[-1]).startswith(str(self.sandbox.root))

    def test_shell_runs_inside_the_sandbox(self):
        run_tool(
            self.sandbox, "create_file", {"path": FILE_NAME, "content": FINAL_TEXT}
        )
        output, error = run_tool(self.sandbox, "run_shell", {"command": "cat note.txt"})
        assert not error
        assert output == FINAL_TEXT
        home, _ = run_tool(self.sandbox, "run_shell", {"command": "echo $HOME"})
        assert home == str(self.sandbox.root)

    def test_shell_cannot_write_outside_the_sandbox(self):
        marker = Path(tempfile.mkdtemp()) / "gw-escape-marker"
        output, error = run_tool(
            self.sandbox, "run_shell", {"command": f"touch {marker}"}
        )
        assert error, output
        assert not marker.exists()

    def test_shell_refuses_network_and_privilege_tools(self):
        output, error = run_tool(
            self.sandbox, "run_shell", {"command": "curl -s http://example.com"}
        )
        assert error
        assert "refused by policy" in output

    def test_shell_maps_absolute_paths_into_the_sandbox(self):
        run_tool(
            self.sandbox,
            "create_file",
            {"path": "/fixture/elsewhere/note.txt", "content": FINAL_TEXT},
        )
        output, error = run_tool(
            self.sandbox, "run_shell", {"command": "cat /fixture/elsewhere/note.txt"}
        )
        assert not error
        assert output == FINAL_TEXT

    def test_parent_traversal_is_refused(self):
        with pytest.raises(ToolError):
            self.sandbox.resolve("../../etc/passwd")

    def test_unknown_tool_reports_an_error(self):
        result, error = run_tool(self.sandbox, "bash", {"command": "rm -rf /"})
        assert error
        assert "unknown tool" in result

    def test_edit_of_a_missing_file_reports_an_error(self):
        result, error = run_tool(
            self.sandbox,
            "edit_file",
            {"path": "nope.txt", "old_text": "a", "new_text": "b"},
        )
        assert error
        assert "no such file" in result

    def test_bad_arguments_report_an_error(self):
        result, error = run_tool(self.sandbox, "create_file", {"content": "x"})
        assert error
        assert "error:" in result


def _stack(responder):
    """Start an upstream stub and a gateway in front of it."""
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    upstream.responder = responder
    upstream.calls = []
    threading.Thread(
        target=lambda: upstream.serve_forever(poll_interval=0.05), daemon=True
    ).start()
    base = f"http://127.0.0.1:{upstream.server_port}/v1"
    store = StateStore()
    gateway = FallbackServer(
        ("127.0.0.1", 0),
        [
            {"name": "stub-a", "baseUrl": base, "model": "stub-model-a"},
            {"name": "stub-b", "baseUrl": base, "model": "stub-model-b"},
        ],
        ["auto"],
        store=store,
    )
    threading.Thread(
        target=lambda: gateway.serve_forever(poll_interval=0.05), daemon=True
    ).start()
    return upstream, gateway, f"http://127.0.0.1:{gateway.server_port}"


class BaseUrlResolutionTests(unittest.TestCase):
    def test_explicit_url_wins(self):
        assert resolve_base_url("http://explicit:9000") == "http://explicit:9000"

    def test_docker_host_is_used_when_nothing_is_configured(self):
        with (
            mock.patch.dict("os.environ", {}, clear=True),
            mock.patch(
                "tests.exerciser.gateway_url_from_management",
                return_value="http://gw:8790",
            ),
        ):
            assert resolve_base_url(None) == "http://gw:8790"

    def test_localhost_is_the_last_resort(self):
        with (
            mock.patch.dict("os.environ", {}, clear=True),
            mock.patch(
                "tests.exerciser.gateway_url_from_management", return_value=None
            ),
        ):
            assert resolve_base_url(None) == "http://127.0.0.1:8790"

    def test_management_docker_host_drives_the_url(self):
        with mock.patch.dict("os.environ", {"DOCKER_TEST_HOST": "stack-host"}):
            from tests.exerciser import gateway_url_from_management

            assert gateway_url_from_management() == "http://stack-host:8790"


class EarlyAbortTests(unittest.TestCase):
    def test_an_unreachable_gateway_aborts_before_any_case(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            exit_code = main(["--base-url", "http://127.0.0.1:1", "--timeout", "5"])
        assert exit_code == 2
        assert "aborting" in output.getvalue()
        assert "surface" not in output.getvalue()


class CoverageSelfCheckTests(unittest.TestCase):
    def test_self_check_passes_and_skips_refusing_providers(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = main(["--self-check", "--timeout", "20"])
        text = output.getvalue()
        assert exit_code == 0, text
        assert "PASS" in text
        assert SKIP in text
        assert "429 / no capacity" in text
        assert "passed" in text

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
            cases = run_coverage(
                HttpClient(url, 20), ["openai", "anthropic"], 20, rounds=2, settle=0.05
            )
            assert cases
            # Serving follows the blended score, so a model that keeps
            # answering 200 is tried first even between rounds; the walk then
            # reports a fallen-back candidate as SKIP (never a pass).
            assert all(case.status in (FAIL, SKIP) for case in cases)
            assert any(case.status == FAIL for case in cases)
            assert "no file created" in cases[0].detail
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                assert report(cases) == 1
            failed = [case for case in cases if case.status == FAIL]
            assert f"failed {len(failed)}" in output.getvalue()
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
                exit_code = main(["--base-url", url, "--timeout", "20"])
            text = output.getvalue()
            assert exit_code == 0, text
            assert "passed" in text
            assert "PASS" in text
        finally:
            gateway.shutdown()
            gateway.server_close()
            upstream.shutdown()
            upstream.server_close()

    def test_both_clients_are_driven_against_one_stub(self):
        upstream, gateway, url = _stack(_local_stub())
        try:
            client = HttpClient(url, 20)
            for drive in (drive_openai, drive_anthropic):
                sandbox = Sandbox()
                try:
                    case = drive(client, sandbox, 20)
                    assert case.status == PASSED
                    assert sandbox.content() == FINAL_TEXT
                finally:
                    shutil.rmtree(sandbox.root, ignore_errors=True)
        finally:
            gateway.shutdown()
            gateway.server_close()
            upstream.shutdown()
            upstream.server_close()

    def test_read_front_candidate_does_not_rotate(self):
        upstream, gateway, url = _stack(_local_stub())
        try:
            client = HttpClient(url, 20)
            candidate_a = client.get("/candidate")
            candidate_b = client.get("/candidate")
            assert candidate_a.get("model") == "stub-model-a"
            assert candidate_b.get("model") == "stub-model-a"
            assert candidate_a == candidate_b
        finally:
            gateway.shutdown()
            gateway.server_close()
            upstream.shutdown()
            upstream.server_close()

    def test_model_filter_only_exercises_the_requested_candidate(self):
        upstream, gateway, url = _stack(_local_stub())
        try:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = main(
                    ["--base-url", url, "--timeout", "20", "--model", "stub-model-b"]
                )
            text = output.getvalue()
            assert exit_code == 0, text
            assert "stub-b / stub-model-b" in text
            assert "stub-a / stub-model-a" not in text
        finally:
            gateway.shutdown()
            gateway.server_close()
            upstream.shutdown()
            upstream.server_close()

    def test_unknown_model_filter_aborts_before_running(self):
        upstream, gateway, url = _stack(_local_stub())
        try:
            output = io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                exit_code = main(
                    ["--base-url", url, "--timeout", "20", "--model", "nope"]
                )
            assert exit_code == 2
            assert "no configured provider/model matches" in output.getvalue()
        finally:
            gateway.shutdown()
            gateway.server_close()
            upstream.shutdown()
            upstream.server_close()


class ReportedCaseTests(unittest.TestCase):
    def test_report_keeps_skip_out_of_the_pass_count(self):
        cases = [
            Case(client="openai", intended="a", status=PASSED),
            Case(
                client="openai",
                intended="b",
                served="c",
                status=SKIP,
                reason="fell back to c (429 / no capacity on b)",
            ),
        ]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            assert report(cases) == 0
        assert "passed 1 · failed 0 · skipped 1" in output.getvalue()

    def test_judge_accepts_character_spaced_shell_output(self):
        sandbox = Sandbox()
        try:
            run_tool(sandbox, "create_file", {"path": FILE_NAME, "content": FINAL_TEXT})
            case = Case(
                client="openai",
                intended="model",
                status=FAIL,
                shell_output="4 note.txt\n0000000 b   e   t   a\n0000004",
            )
            assert _judge(case, sandbox).status == PASSED
        finally:
            shutil.rmtree(sandbox.root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
