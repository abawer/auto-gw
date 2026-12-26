import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError, URLError

from src.ops import management


@contextlib.contextmanager
def captured(run=None, stdin_text=""):
    stdout = io.StringIO()
    with contextlib.ExitStack() as stack:
        stack.enter_context(contextlib.redirect_stdout(stdout))
        stack.enter_context(mock.patch("sys.stdin", io.StringIO(stdin_text)))
        if run is not None:
            stack.enter_context(mock.patch("src.ops.management._run", run))
        yield stdout


class CliTests(unittest.TestCase):
    def test_parser_prog_name_matches_invoked_executable(self):
        with mock.patch("sys.argv", ["./cli"]):
            assert management.build_parser().prog == "cli"
        with mock.patch("sys.argv", ["/x/src/ops/management.py"]):
            assert management.build_parser().prog == "management"
        with mock.patch("sys.argv", []):
            assert management.build_parser().prog == "cli"

    def test_main_delegates_management_command(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0))
        with captured(run=run):
            rc = management.main(["logs"])
        assert rc == 0
        run.assert_called_once()

    def test_deploy_aborts_when_living_setup_exists_and_user_declines(self):
        run = mock.Mock(
            return_value=mock.Mock(returncode=0, stdout="abc123\n", stderr="")
        )

        with (
            captured(run=run, stdin_text="n\n") as stdout,
            mock.patch("src.ops.deploy.main", return_value=0) as deploy_main,
        ):
            rc = management.main(["deploy"])

        assert rc == 1
        deploy_main.assert_not_called()
        assert "living setup already exists" in stdout.getvalue()
        assert "Aborted." in stdout.getvalue()

    def test_deploy_proceeds_when_living_setup_exists_and_user_confirms(self):
        run = mock.Mock(
            return_value=mock.Mock(returncode=0, stdout="abc123\n", stderr="")
        )

        with (
            captured(run=run, stdin_text="Y\n") as stdout,
            mock.patch("src.ops.deploy.main", return_value=0) as deploy_main,
        ):
            rc = management.main(["deploy"])

        assert rc == 0
        deploy_main.assert_called_once_with()
        assert "living setup already exists" in stdout.getvalue()

    def test_deploy_proceeds_without_prompt_when_no_living_setup(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0, stdout="", stderr=""))

        with (
            captured(run=run, stdin_text="") as stdout,
            mock.patch("src.ops.deploy.main", return_value=0) as deploy_main,
        ):
            rc = management.main(["deploy"])

        assert rc == 0
        deploy_main.assert_called_once_with()
        assert "living setup already exists" not in stdout.getvalue()

    def test_deploy_warns_and_asks_when_existing_setup_cannot_be_determined(self):
        run = mock.Mock(
            return_value=mock.Mock(returncode=1, stdout="", stderr="docker missing")
        )

        with (
            captured(run=run, stdin_text="n\n") as stdout,
            mock.patch("src.ops.deploy.main", return_value=0) as deploy_main,
        ):
            rc = management.main(["deploy"])

        assert rc == 1
        deploy_main.assert_not_called()
        assert "Aborted." in stdout.getvalue()

    def test_logs_defaults_to_main_gateway_container(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0))

        with captured(run=run):
            rc = management.main(["logs"])

        assert rc == 0
        cmd = run.call_args.args[0]
        assert cmd[:2] == ["docker", "logs"]
        assert "model-fallback-gateway" in cmd
        assert "-f" not in cmd

    def test_logs_follows_main_gateway_container(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0))

        with captured(run=run):
            rc = management.main(["logs", "-f"])

        assert rc == 0
        cmd = run.call_args.args[0]
        assert cmd == ["docker", "logs", "-f", "model-fallback-gateway"]

    def test_logs_all_services_uses_compose(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0))

        with captured(run=run):
            rc = management.main(["logs", "-a"])

        assert rc == 0
        cmd = run.call_args.args[0]
        assert cmd[:3] == ["docker", "compose", "logs"]
        assert "-f" not in cmd

    def test_logs_all_services_follow_variants(self):
        for argv in (["logs", "-a", "-f"], ["logs", "-af"], ["logs", "-fa"]):
            with self.subTest(argv=argv):
                run = mock.Mock(return_value=mock.Mock(returncode=0))
                with captured(run=run):
                    rc = management.main(argv)
                assert rc == 0
                cmd = run.call_args.args[0]
                assert cmd[:4] == ["docker", "compose", "logs", "-f"]

    def test_check_reports_healthy_setup(self):
        ps_json = (
            '[{"Service":"gateway","Name":"model-fallback-gateway","State":"running","Health":"healthy"},'
            '{"Service":"freebuff-proxy","Name":"freebuff-proxy","State":"running","Health":""}]'
        )
        run = mock.Mock(return_value=mock.Mock(returncode=0, stdout=ps_json, stderr=""))

        with (
            captured(run=run) as stdout,
            mock.patch("src.ops.management._http_status", return_value=(200, None)),
            mock.patch("src.ops.management.urlopen") as urlopen,
        ):
            response = mock.MagicMock()
            response.__enter__.return_value.read.return_value = (
                b'{"data":[{"id":"auto"}]}'
            )
            urlopen.return_value = response
            rc = management.main(["check"])

        out = stdout.getvalue()
        assert rc == 0, out
        assert "all checks passed" in out

    def test_check_fails_when_service_missing(self):
        ps_json = "[]"
        run = mock.Mock(return_value=mock.Mock(returncode=0, stdout=ps_json, stderr=""))

        with (
            captured(run=run) as stdout,
            mock.patch(
                "src.ops.management._http_status",
                return_value=(None, "connection refused"),
            ),
        ):
            rc = management.main(["check"])

        out = stdout.getvalue()
        assert rc == 1
        assert "FAIL" in out

    def test_stats_prints_flat_proxy_models_with_score(self):
        payload = {
            "started_at": "2026-01-01T00:00:00Z",
            "last_used_at": "2026-01-01T00:03:00Z",
            "totals": {"total": 2, "succeeded": 2, "failed": 0},
            "proxies": [
                {
                    "provider": "kilo",
                    "model": "stealth/tinsel-alpha",
                    "score": 2,
                    "last_used_at": "2026-01-01T00:02:00Z",
                    "requests": {"total": 1, "succeeded": 1, "failed": 0},
                },
                {
                    "provider": "opencode",
                    "model": "big-pickle",
                    "score": 1,
                    "last_used_at": "2026-01-01T00:03:00Z",
                    "requests": {"total": 1, "succeeded": 1, "failed": 0},
                },
            ],
        }
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(payload).encode()
        with (
            captured() as stdout,
            mock.patch("src.ops.management._http_status", return_value=(200, None)),
            mock.patch("src.ops.management.urlopen", return_value=response),
        ):
            rc = management.main(["stats"])

        out = stdout.getvalue()
        assert rc == 0, out
        assert "MODEL" in out
        assert "PROVIDER" in out
        assert "LAST USED" in out
        assert "stealth/tinsel-alpha" in out
        assert "big-pickle" in out
        assert "2.00" in out
        assert "1.00" in out
        assert "score=1 provider=opencode big-pickle" not in out
        assert "score=2 provider=kilo stealth/tinsel-alpha" not in out
        # Rows keep the payload's score-descending order.
        assert out.index("stealth/tinsel-alpha") < out.index("big-pickle")
        # The line under the header is a dash separator.
        lines = out.splitlines()
        header_index = next(
            i for i, line in enumerate(lines) if line.startswith("MODEL")
        )
        separator = lines[header_index + 1]
        assert separator
        assert "-" in separator
        assert set(separator) <= {"-", " "}

    def test_stats_prints_estimated_score_and_error_reason(self):
        payload = {
            "started_at": "2026-01-01T00:00:00Z",
            "last_used_at": "2026-01-01T00:03:00Z",
            "totals": {"total": 1, "succeeded": 0, "failed": 1},
            "proxies": [
                {
                    "key": "k1",
                    "name": "model-a",
                    "model": "model-a",
                    "provider": "opencode",
                    "score": 66.0,
                    "score_source": "spec_prior",
                    "last_used_at": "2026-01-01T00:03:00Z",
                    "last_error_at": "2026-01-01T00:02:45Z",
                    "last_error": "HTTP 429 quota exceeded",
                    "requests": {"total": 1, "succeeded": 0, "failed": 1},
                },
                {
                    "key": "k2",
                    "name": "model-b",
                    "model": "model-b",
                    "provider": "kilo",
                    "score": 80.0,
                    "score_source": "fuzzy:model-b",
                    "requests": {"total": 0, "succeeded": 0, "failed": 0},
                },
                {
                    "key": "k3",
                    "name": "model-c",
                    "model": "model-c",
                    "provider": "kilo",
                    "score": 90.0,
                    "score_source": "exact_bench",
                    "requests": {"total": 0, "succeeded": 0, "failed": 0},
                },
            ],
        }
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(payload).encode()
        with (
            captured() as stdout,
            mock.patch("src.ops.management._http_status", return_value=(200, None)),
            mock.patch("src.ops.management.urlopen", return_value=response),
        ):
            rc = management.main(["stats"])

        out = stdout.getvalue()
        assert rc == 0, out
        assert "ERROR REASON" in out
        assert "~66.00" in out
        assert "~80.00" in out
        assert "90.00" in out
        assert "HTTP 429 quota exceeded" in out
        assert "2026-01-01T00:02:45Z" in out

    def test_stats_prints_wrapped_current_model_name(self):
        payload = {
            "started_at": "2026-01-01T00:00:00Z",
            "last_used_at": "2026-01-01T00:03:00Z",
            "totals": {"total": 1, "succeeded": 1, "failed": 0},
            "proxies": [
                {
                    "key": "k1",
                    "name": "**model-b**",
                    "model": "model-b",
                    "provider": "opencode",
                    "score": 52.5,
                    "last_used_at": "2026-01-01T00:03:00Z",
                    "requests": {"total": 1, "succeeded": 1, "failed": 0},
                },
            ],
        }
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(payload).encode()
        with (
            captured() as stdout,
            mock.patch("src.ops.management._http_status", return_value=(200, None)),
            mock.patch("src.ops.management.urlopen", return_value=response),
        ):
            rc = management.main(["stats"])

        out = stdout.getvalue()
        assert rc == 0, out
        # The table shows the asterisk-wrapped name, not the raw model id.
        assert "**model-b**" in out
        assert "**model-b**  opencode" in out

    def test_stats_prints_current_provider_and_model(self):
        payload = {
            "started_at": "2026-01-01T00:00:00Z",
            "last_used_at": None,
            "current": {"provider": "freebuff", "model": "Solar-Pro-4", "key": "k1"},
            "totals": {"total": 0, "succeeded": 0, "failed": 0, "rotated": 0},
            "proxies": [],
        }
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(payload).encode()
        with (
            captured() as stdout,
            mock.patch("src.ops.management._http_status", return_value=(200, None)),
            mock.patch("src.ops.management.urlopen", return_value=response),
        ):
            rc = management.main(["stats"])

        out = stdout.getvalue()
        assert rc == 0, out
        assert "current: freebuff/Solar-Pro-4" in out
        assert "totals: requests=0 rotated=0" in out

    def test_stats_prints_sorted_proxy_models(self):
        payload = {
            "started_at": "2026-01-01T00:00:00Z",
            "last_used_at": "2026-01-01T00:03:00Z",
            "totals": {"total": 2, "succeeded": 2, "failed": 0},
            "proxies": {
                "opencode": [
                    {
                        "model": "big-pickle",
                        "last_used_at": "2026-01-01T00:03:00Z",
                        "requests": {"total": 1, "succeeded": 1, "failed": 0},
                    },
                ],
                "kilo": [
                    {
                        "model": "stealth/tinsel-alpha",
                        "last_used_at": "2026-01-01T00:02:00Z",
                        "requests": {"total": 1, "succeeded": 1, "failed": 0},
                    },
                ],
            },
        }
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(payload).encode()
        with (
            captured() as stdout,
            mock.patch("src.ops.management._http_status", return_value=(200, None)),
            mock.patch("src.ops.management.urlopen", return_value=response),
        ):
            rc = management.main(["stats"])

        out = stdout.getvalue()
        assert rc == 0, out
        assert "MODEL" in out
        assert "PROVIDER" in out
        assert "big-pickle" in out
        assert "stealth/tinsel-alpha" in out
        assert "opencode" in out
        assert "kilo" in out
        # The grouped payload is flattened into one table; with no scores the
        # input order is preserved.
        assert out.index("big-pickle") < out.index("stealth/tinsel-alpha")
        assert "totals: requests=2 rotated=0" in out
        assert "LAST ERROR" in out
        # No current candidate in the payload -> no current line.
        assert "current:" not in out

    def test_next_cools_down_current_and_shows_next_model(self):
        payload = {
            "cooled_down": {
                "name": "opencode-big-pickle",
                "model": "big-pickle",
                "scope": "model",
            },
            "next": {"name": "opencode-second", "model": "second"},
        }
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(payload).encode()
        with (
            captured() as stdout,
            mock.patch(
                "src.ops.management.urlopen", return_value=response
            ) as urlopen_mock,
        ):
            rc = management.main(["next"])

        out = stdout.getvalue()
        assert rc == 0, out
        assert "Rotated opencode-big-pickle (big-pickle) [scope=model]" in out
        assert "opencode-second" in out
        # Default scope is model rotation, not provider-family rotation.
        req = urlopen_mock.call_args.args[0]
        assert json.loads(req.data.decode("utf-8")) == {"scope": "model"}

    def test_next_supports_model_scope_and_reports_http_failure(self):
        payload = {
            "cooled_down": {
                "name": "opencode-big-pickle",
                "model": "big-pickle",
                "scope": "model",
            },
            "next": None,
        }
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(payload).encode()
        with (
            captured() as stdout,
            mock.patch(
                "src.ops.management.urlopen", return_value=response
            ) as urlopen_mock,
        ):
            rc = management.main(["next", "--scope", "model"])
        assert rc == 0
        assert "[scope=model]" in stdout.getvalue()
        assert "Next available: (none)" in stdout.getvalue()
        req = urlopen_mock.call_args.args[0]
        assert json.loads(req.data.decode("utf-8")) == {"scope": "model"}

        err = HTTPError(
            "http://localhost:8790/cooldown",
            400,
            "Bad Request",
            None,
            io.BytesIO(b"bad scope"),
        )
        with (
            captured() as stdout,
            mock.patch("src.ops.management.urlopen", side_effect=err),
        ):
            rc = management.main(["next"])
        assert rc == 1
        assert "FAIL  next:" in stdout.getvalue()

    def test_purge_aborts_without_changes_on_decline(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            config_dir = home / ".config" / "model-fallback-gateway"
            config_dir.mkdir(parents=True)
            env = config_dir / "gateway.env"
            env.write_text("SECRET=1\n")

            run = mock.Mock(return_value=mock.Mock(returncode=0))

            with (
                mock.patch("src.ops.management.Path.home", return_value=home),
                captured(run=run, stdin_text="n\n") as stdout,
            ):
                rc = management.main(["purge"])

            assert rc == 1
            run.assert_not_called()
            assert env.exists()
            assert "Aborted." in stdout.getvalue()

    def test_purge_removes_services_and_install_configs_on_confirm(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            config_dir = home / ".config" / "model-fallback-gateway"
            config_dir.mkdir(parents=True)
            (config_dir / "gateway.env").write_text("SECRET=1\n")
            (config_dir / "freebuff.env").write_text("PW=1\n")
            (config_dir / "blacklist.json").write_text('{"models":[]}\n')
            (config_dir / ".client-key-print-pending").write_text("pending\n")
            # should NOT be removed (not an install config target)
            keep = config_dir / "notes.txt"
            keep.write_text("keep me\n")

            run = mock.Mock(return_value=mock.Mock(returncode=0))

            with (
                mock.patch("src.ops.management.Path.home", return_value=home),
                captured(run=run, stdin_text="yes\n") as stdout,
            ):
                rc = management.main(["purge"])

            assert rc == 0
            commands = [call.args[0] for call in run.call_args_list]
            assert commands == [
                ["docker", "compose", "down", "--remove-orphans"],
                ["docker", "volume", "rm", "gateway-db"],
            ]
            assert commands[0][:3] == ["docker", "compose", "down"]
            assert (
                "remove Docker volume gateway-db (gateway state)" in stdout.getvalue()
            )
            assert "removed Docker volume gateway-db" in stdout.getvalue()
            assert not (config_dir / "gateway.env").exists()
            assert not (config_dir / "freebuff.env").exists()
            assert not (config_dir / "blacklist.json").exists()
            assert not (config_dir / ".client-key-print-pending").exists()
            assert keep.exists()
            assert "Purge complete." in stdout.getvalue()

    def test_purge_reports_volume_removal_failure(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            config_dir = home / ".config" / "model-fallback-gateway"
            config_dir.mkdir(parents=True)
            env = config_dir / "gateway.env"
            env.write_text("SECRET=1\n")
            run = mock.Mock(
                side_effect=[
                    mock.Mock(returncode=0),  # docker compose down
                    mock.Mock(returncode=1, stderr="Error: no such volume"),
                ]
            )
            with (
                mock.patch("src.ops.management.Path.home", return_value=home),
                captured(run=run, stdin_text="yes\n") as stdout,
            ):
                rc = management.main(["purge"])
            assert rc == 0
            assert "removed Docker volume gateway-db" in stdout.getvalue()
            assert not env.exists()

    def test_logs_passes_tail_option(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0))
        with captured(run=run):
            rc = management.main(["logs", "-f", "--tail", "25"])
        assert rc == 0
        assert run.call_args.args[0] == [
            "docker",
            "logs",
            "-f",
            "--tail",
            "25",
            "model-fallback-gateway",
        ]
        run_all = mock.Mock(return_value=mock.Mock(returncode=0))
        with captured(run=run_all):
            management.main(["logs", "-a", "--tail", "5"])
        assert run_all.call_args.args[0] == ["docker", "compose", "logs", "--tail", "5"]

    def test_main_logs_runs_subprocess_by_default(self):
        with (
            mock.patch(
                "src.ops.management.subprocess.run",
                return_value=mock.Mock(returncode=0),
            ) as run,
            captured(),
        ):
            rc = management.main(["logs"])
        assert rc == 0
        assert run.call_args.args[0][:2] == ["docker", "logs"]

    def test_deploy_aborts_on_eof_confirmation(self):
        run = mock.Mock(
            return_value=mock.Mock(returncode=0, stdout="abc123\n", stderr="")
        )
        with (
            captured(run=run, stdin_text="") as stdout,
            mock.patch("src.ops.deploy.main", return_value=0) as deploy_main,
        ):
            rc = management.main(["deploy"])
        assert rc == 1
        deploy_main.assert_not_called()
        assert "Aborted." in stdout.getvalue()

    def test_http_status_reports_status_and_errors(self):
        ok = mock.MagicMock(status=204)
        ok.__enter__.return_value = ok
        with mock.patch("src.ops.management.urlopen", return_value=ok):
            assert management._http_status("http://x.test") == (204, None)
        http_error = HTTPError("http://x.test", 404, "not found", None, None)
        with mock.patch("src.ops.management.urlopen", side_effect=http_error):
            assert management._http_status("http://x.test") == (404, None)
        with mock.patch(
            "src.ops.management.urlopen", side_effect=URLError("connection refused")
        ):
            status, err = management._http_status("http://x.test")
        assert status is None
        assert err == "connection refused"

    def test_parse_compose_ps_variants(self):
        parse = management._parse_compose_ps
        assert parse("  ") == []
        assert parse('[{"Service":"a"}]') == [{"Service": "a"}]
        assert parse('{"Service":"a"}') == [{"Service": "a"}]
        assert parse('{"Service":"a"}\n\nnot json\n{"Service":"b"}') == [
            {"Service": "a"},
            {"Service": "b"},
        ]
        assert parse("123") == []

    def test_check_reports_failures_across_sections(self):
        ps_json = json.dumps(
            [
                {
                    "Service": "",
                    "Name": "model-fallback-gateway",
                    "State": "running",
                    "Health": "healthy",
                },
                {
                    "Service": "freebuff-proxy",
                    "Name": "freebuff-proxy",
                    "State": "exited",
                    "Health": "unhealthy",
                },
                {
                    "Service": "extra-svc",
                    "Name": "extra",
                    "State": "exited",
                    "Health": "",
                },
            ]
        )
        run = mock.Mock(return_value=mock.Mock(returncode=0, stdout=ps_json, stderr=""))
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = b'{"data":[{"id":"other"}]}'
        statuses = [
            (200, None),
            (404, None),
            (200, None),
        ]
        with (
            captured(run=run) as stdout,
            mock.patch("src.ops.management._http_status", side_effect=statuses),
            mock.patch("src.ops.management.urlopen", return_value=response),
        ):
            rc = management.main(["check"])
        out = stdout.getvalue()
        assert rc == 1
        assert "FAIL  freebuff-proxy" in out
        assert "gemini-web" not in out
        assert "FAIL  extra-svc" in out
        assert "auto not advertised" in out
        assert "one or more checks failed" in out

    def test_check_fails_when_gateway_models_read_fails(self):
        ps_json = json.dumps(
            [
                {"Service": service, "Name": service, "State": "running", "Health": ""}
                for service in ("gateway", "freebuff-proxy")
            ]
        )
        run = mock.Mock(return_value=mock.Mock(returncode=0, stdout=ps_json, stderr=""))
        with (
            captured(run=run) as stdout,
            mock.patch("src.ops.management._http_status", return_value=(200, None)),
            mock.patch("src.ops.management.urlopen", side_effect=OSError("boom")),
        ):
            rc = management.main(["check"])
        assert rc == 1
        assert "auto not advertised at" in stdout.getvalue()
        assert "(boom)" in stdout.getvalue()

    def test_check_reports_failure_when_models_endpoint_is_unreachable(self):
        ps_json = json.dumps(
            [
                {"Service": service, "Name": service, "State": "running", "Health": ""}
                for service in ("gateway", "freebuff-proxy")
            ]
        )
        run = mock.Mock(return_value=mock.Mock(returncode=0, stdout=ps_json, stderr=""))

        def status(url, *_args, **_kwargs):
            if url.endswith("/v1/models"):
                return None, "connection refused"
            return 200, None

        with (
            captured(run=run) as stdout,
            mock.patch("src.ops.management._http_status", side_effect=status),
        ):
            rc = management.main(["check"])
        assert rc == 1
        assert "FAIL  gateway-models" in stdout.getvalue()
        assert "one or more checks failed" in stdout.getvalue()

    def test_check_fails_when_compose_query_fails(self):
        run = mock.Mock(
            return_value=mock.Mock(returncode=1, stdout="", stderr="docker missing")
        )
        with (
            captured(run=run) as stdout,
            mock.patch(
                "src.ops.management._http_status",
                return_value=(None, "connection refused"),
            ),
        ):
            rc = management.main(["check"])
        assert rc == 1
        assert "unable to query docker compose: docker missing" in stdout.getvalue()

    def test_stats_reports_fetch_failures(self):
        with self.subTest("connection error"):
            with (
                captured() as stdout,
                mock.patch("src.ops.management.time.sleep"),
                mock.patch(
                    "src.ops.management._http_status",
                    return_value=(None, "connection refused"),
                ),
            ):
                rc = management.main(["stats"])
            assert rc == 1
            assert "(connection refused)" in stdout.getvalue()
        with self.subTest("http error"):
            with (
                captured() as stdout,
                mock.patch("src.ops.management._http_status", return_value=(503, None)),
            ):
                rc = management.main(["stats"])
            assert rc == 1
            assert "(HTTP 503)" in stdout.getvalue()
        with self.subTest("read error"):
            with (
                captured() as stdout,
                mock.patch("src.ops.management._http_status", return_value=(200, None)),
                mock.patch("src.ops.management.urlopen", side_effect=OSError("boom")),
            ):
                rc = management.main(["stats"])
            assert rc == 1
            assert "(boom)" in stdout.getvalue()

    def test_stats_retries_startup_connection_refused(self):
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = (
            b'{"totals":{},"proxies":{}}'
        )
        with (
            captured() as stdout,
            mock.patch("src.ops.management.time.sleep") as sleep,
            mock.patch(
                "src.ops.management._http_status",
                side_effect=[(None, "connection refused"), (200, None)],
            ),
            mock.patch("src.ops.management.urlopen", return_value=response),
        ):
            rc = management.main(["stats"])
        assert rc == 0
        assert "== gateway stats" in stdout.getvalue()
        sleep.assert_called_once_with(management.STATS_STARTUP_RETRY_SECONDS)

    def test_stats_prints_empty_proxies(self):
        for payload, expected in (
            ({"totals": {}, "proxies": {}}, "proxies: (none)"),
            ({"totals": {}, "proxies": {"empty": []}}, "(no models)"),
        ):
            with self.subTest(expected=expected):
                response = mock.MagicMock()
                response.__enter__.return_value.read.return_value = json.dumps(
                    payload
                ).encode()
                with (
                    captured() as stdout,
                    mock.patch(
                        "src.ops.management._http_status", return_value=(200, None)
                    ),
                    mock.patch("src.ops.management.urlopen", return_value=response),
                ):
                    rc = management.main(["stats"])
                assert rc == 0
                assert expected in stdout.getvalue()

    def test_purge_reports_compose_down_failure(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            config_dir = home / ".config" / "model-fallback-gateway"
            config_dir.mkdir(parents=True)
            env = config_dir / "gateway.env"
            env.write_text("SECRET=1\n")
            run = mock.Mock(return_value=mock.Mock(returncode=1))
            with (
                mock.patch("src.ops.management.Path.home", return_value=home),
                mock.patch("sys.stderr", io.StringIO()) as stderr,
                captured(run=run, stdin_text="yes\n") as stdout,
            ):
                rc = management.main(["purge"])
            assert rc == 1
            assert "docker compose down failed." in stderr.getvalue()
            assert "Purge incomplete." in stdout.getvalue()
            assert not env.exists()

    def test_purge_without_targets_aborts_on_decline(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            run = mock.Mock(return_value=mock.Mock(returncode=0))
            with (
                mock.patch("src.ops.management.Path.home", return_value=home),
                captured(run=run, stdin_text="n\n") as stdout,
            ):
                rc = management.main(["purge"])
            assert rc == 1
            run.assert_not_called()
            assert "no install-folder configs to delete" in stdout.getvalue()

    def test_purge_delete_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            config_dir = home / ".config" / "model-fallback-gateway"
            config_dir.mkdir(parents=True)
            env = config_dir / "gateway.env"
            env.write_text("SECRET=1\n")
            run = mock.Mock(return_value=mock.Mock(returncode=0))
            with (
                mock.patch("src.ops.management.Path.home", return_value=home),
                mock.patch("sys.stderr", io.StringIO()) as stderr,
                mock.patch("pathlib.Path.unlink", side_effect=OSError("denied")),
                captured(run=run, stdin_text="yes\n") as stdout,
            ):
                rc = management.main(["purge"])
            assert rc == 1
            assert "failed to delete" in stderr.getvalue()
            assert "Purge incomplete." in stdout.getvalue()
            assert env.exists()

    def test_delete_purge_targets_skips_paths_outside_config_dir(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            config_dir = home / ".config" / "model-fallback-gateway"
            config_dir.mkdir(parents=True)
            outside = home / "outside.env"
            outside.write_text("SECRET=1\n")
            with mock.patch("sys.stderr", io.StringIO()) as stderr:
                deleted, ok = management._delete_purge_targets(config_dir, [outside])
            assert deleted == []
            assert not ok
            assert "skipping non-install path" in stderr.getvalue()
            assert outside.exists()

    def test_purge_skips_symlinked_config_targets(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            config_dir = home / ".config" / "model-fallback-gateway"
            config_dir.mkdir(parents=True)
            outside = home / "outside.env"
            outside.write_text("SECRET=1\n")
            link = config_dir / "gateway.env"
            link.symlink_to(outside)
            run = mock.Mock(return_value=mock.Mock(returncode=0))
            with (
                mock.patch("src.ops.management.Path.home", return_value=home),
                captured(run=run, stdin_text="n\n") as stdout,
            ):
                rc = management.main(["purge"])
            assert rc == 1
            assert "no install-folder configs to delete" in stdout.getvalue()
            assert link.is_symlink()
            assert outside.read_text() == "SECRET=1\n"


if __name__ == "__main__":
    unittest.main()
