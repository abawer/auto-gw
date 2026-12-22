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
            self.assertEqual(management.build_parser().prog, "cli")
        with mock.patch("sys.argv", ["/x/src/ops/management.py"]):
            self.assertEqual(management.build_parser().prog, "management")
        with mock.patch("sys.argv", []):
            self.assertEqual(management.build_parser().prog, "cli")

    def test_main_delegates_management_command(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0))
        with captured(run=run):
            rc = management.main(["logs"])
        self.assertEqual(rc, 0)
        run.assert_called_once()

    def test_deploy_aborts_when_living_setup_exists_and_user_declines(self):
        run = mock.Mock(
            return_value=mock.Mock(returncode=0, stdout="abc123\n", stderr="")
        )

        with captured(run=run, stdin_text="n\n") as stdout:
            with mock.patch("src.ops.deploy.main", return_value=0) as deploy_main:
                rc = management.main(["deploy"])

        self.assertEqual(rc, 1)
        deploy_main.assert_not_called()
        self.assertIn("living setup already exists", stdout.getvalue())
        self.assertIn("Aborted.", stdout.getvalue())

    def test_deploy_proceeds_when_living_setup_exists_and_user_confirms(self):
        run = mock.Mock(
            return_value=mock.Mock(returncode=0, stdout="abc123\n", stderr="")
        )

        with captured(run=run, stdin_text="Y\n") as stdout:
            with mock.patch("src.ops.deploy.main", return_value=0) as deploy_main:
                rc = management.main(["deploy"])

        self.assertEqual(rc, 0)
        deploy_main.assert_called_once_with()
        self.assertIn("living setup already exists", stdout.getvalue())

    def test_deploy_proceeds_without_prompt_when_no_living_setup(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0, stdout="", stderr=""))

        with captured(run=run, stdin_text="") as stdout:
            with mock.patch("src.ops.deploy.main", return_value=0) as deploy_main:
                rc = management.main(["deploy"])

        self.assertEqual(rc, 0)
        deploy_main.assert_called_once_with()
        self.assertNotIn("living setup already exists", stdout.getvalue())

    def test_deploy_warns_and_asks_when_existing_setup_cannot_be_determined(self):
        run = mock.Mock(
            return_value=mock.Mock(returncode=1, stdout="", stderr="docker missing")
        )

        with captured(run=run, stdin_text="n\n") as stdout:
            with mock.patch("src.ops.deploy.main", return_value=0) as deploy_main:
                rc = management.main(["deploy"])

        self.assertEqual(rc, 1)
        deploy_main.assert_not_called()
        self.assertIn("Aborted.", stdout.getvalue())

    def test_logs_defaults_to_main_gateway_container(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0))

        with captured(run=run):
            rc = management.main(["logs"])

        self.assertEqual(rc, 0)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[:2], ["docker", "logs"])
        self.assertIn("model-fallback-gateway", cmd)
        self.assertNotIn("-f", cmd)

    def test_logs_follows_main_gateway_container(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0))

        with captured(run=run):
            rc = management.main(["logs", "-f"])

        self.assertEqual(rc, 0)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd, ["docker", "logs", "-f", "model-fallback-gateway"])

    def test_logs_all_services_uses_compose(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0))

        with captured(run=run):
            rc = management.main(["logs", "-a"])

        self.assertEqual(rc, 0)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[:3], ["docker", "compose", "logs"])
        self.assertNotIn("-f", cmd)

    def test_logs_all_services_follow_variants(self):
        for argv in (["logs", "-a", "-f"], ["logs", "-af"], ["logs", "-fa"]):
            with self.subTest(argv=argv):
                run = mock.Mock(return_value=mock.Mock(returncode=0))
                with captured(run=run):
                    rc = management.main(argv)
                self.assertEqual(rc, 0)
                cmd = run.call_args.args[0]
                self.assertEqual(cmd[:4], ["docker", "compose", "logs", "-f"])

    def test_check_reports_healthy_setup(self):
        ps_json = (
            '[{"Service":"gateway","Name":"model-fallback-gateway","State":"running","Health":"healthy"},'
            '{"Service":"freebuff-proxy","Name":"freebuff-proxy","State":"running","Health":""}]'
        )
        run = mock.Mock(return_value=mock.Mock(returncode=0, stdout=ps_json, stderr=""))

        with captured(run=run) as stdout:
            with mock.patch(
                "src.ops.management._http_status", return_value=(200, None)
            ):
                with mock.patch("src.ops.management.urlopen") as urlopen:
                    response = mock.MagicMock()
                    response.__enter__.return_value.read.return_value = (
                        b'{"data":[{"id":"auto"}]}'
                    )
                    urlopen.return_value = response
                    rc = management.main(["check"])

        out = stdout.getvalue()
        self.assertEqual(rc, 0, out)
        self.assertIn("all checks passed", out)

    def test_check_fails_when_service_missing(self):
        ps_json = "[]"
        run = mock.Mock(return_value=mock.Mock(returncode=0, stdout=ps_json, stderr=""))

        with captured(run=run) as stdout:
            with mock.patch(
                "src.ops.management._http_status",
                return_value=(None, "connection refused"),
            ):
                rc = management.main(["check"])

        out = stdout.getvalue()
        self.assertEqual(rc, 1)
        self.assertIn("FAIL", out)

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
        with captured() as stdout:
            with mock.patch(
                "src.ops.management._http_status", return_value=(200, None)
            ):
                with mock.patch("src.ops.management.urlopen", return_value=response):
                    rc = management.main(["stats"])

        out = stdout.getvalue()
        self.assertEqual(rc, 0, out)
        self.assertIn("[opencode]", out)
        self.assertIn("big-pickle", out)
        self.assertIn("rotated=0", out)
        self.assertLess(out.index("[opencode]"), out.index("[kilo]"))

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
        with captured() as stdout:
            with mock.patch(
                "src.ops.management.urlopen", return_value=response
            ) as urlopen_mock:
                rc = management.main(["next"])

        out = stdout.getvalue()
        self.assertEqual(rc, 0, out)
        self.assertIn("Rotated opencode-big-pickle (big-pickle) [scope=model]", out)
        self.assertIn("opencode-second", out)
        # Default scope is model rotation, not provider-family rotation.
        req = urlopen_mock.call_args.args[0]
        self.assertEqual(json.loads(req.data.decode("utf-8")), {"scope": "model"})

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
        with captured() as stdout:
            with mock.patch(
                "src.ops.management.urlopen", return_value=response
            ) as urlopen_mock:
                rc = management.main(["next", "--scope", "model"])
        self.assertEqual(rc, 0)
        self.assertIn("[scope=model]", stdout.getvalue())
        self.assertIn("Next available: (none)", stdout.getvalue())
        req = urlopen_mock.call_args.args[0]
        self.assertEqual(json.loads(req.data.decode("utf-8")), {"scope": "model"})

        err = HTTPError(
            "http://localhost:8790/cooldown",
            400,
            "Bad Request",
            None,
            io.BytesIO(b"bad scope"),
        )
        with captured() as stdout:
            with mock.patch("src.ops.management.urlopen", side_effect=err):
                rc = management.main(["next"])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL  next:", stdout.getvalue())

    def test_purge_aborts_without_changes_on_decline(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            config_dir = home / ".config" / "model-fallback-gateway"
            config_dir.mkdir(parents=True)
            env = config_dir / "gateway.env"
            env.write_text("SECRET=1\n")

            run = mock.Mock(return_value=mock.Mock(returncode=0))

            with mock.patch("src.ops.management.Path.home", return_value=home):
                with captured(run=run, stdin_text="n\n") as stdout:
                    rc = management.main(["purge"])

            self.assertEqual(rc, 1)
            run.assert_not_called()
            self.assertTrue(env.exists())
            self.assertIn("Aborted.", stdout.getvalue())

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

            with mock.patch("src.ops.management.Path.home", return_value=home):
                with captured(run=run, stdin_text="yes\n") as stdout:
                    rc = management.main(["purge"])

            self.assertEqual(rc, 0)
            run.assert_called_once()
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[:3], ["docker", "compose", "down"])
            self.assertFalse((config_dir / "gateway.env").exists())
            self.assertFalse((config_dir / "freebuff.env").exists())
            self.assertFalse((config_dir / "blacklist.json").exists())
            self.assertFalse((config_dir / ".client-key-print-pending").exists())
            self.assertTrue(keep.exists())
            self.assertIn("Purge complete.", stdout.getvalue())

    def test_logs_passes_tail_option(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0))
        with captured(run=run):
            rc = management.main(["logs", "-f", "--tail", "25"])
        self.assertEqual(rc, 0)
        self.assertEqual(
            run.call_args.args[0],
            ["docker", "logs", "-f", "--tail", "25", "model-fallback-gateway"],
        )
        run_all = mock.Mock(return_value=mock.Mock(returncode=0))
        with captured(run=run_all):
            management.main(["logs", "-a", "--tail", "5"])
        self.assertEqual(
            run_all.call_args.args[0],
            ["docker", "compose", "logs", "--tail", "5"],
        )

    def test_main_logs_runs_subprocess_by_default(self):
        with mock.patch(
            "src.ops.management.subprocess.run",
            return_value=mock.Mock(returncode=0),
        ) as run:
            with captured():
                rc = management.main(["logs"])
        self.assertEqual(rc, 0)
        self.assertEqual(run.call_args.args[0][:2], ["docker", "logs"])

    def test_deploy_aborts_on_eof_confirmation(self):
        run = mock.Mock(
            return_value=mock.Mock(returncode=0, stdout="abc123\n", stderr="")
        )
        with captured(run=run, stdin_text="") as stdout:
            with mock.patch("src.ops.deploy.main", return_value=0) as deploy_main:
                rc = management.main(["deploy"])
        self.assertEqual(rc, 1)
        deploy_main.assert_not_called()
        self.assertIn("Aborted.", stdout.getvalue())

    def test_http_status_reports_status_and_errors(self):
        ok = mock.MagicMock(status=204)
        ok.__enter__.return_value = ok
        with mock.patch("src.ops.management.urlopen", return_value=ok):
            self.assertEqual(management._http_status("http://x.test"), (204, None))
        http_error = HTTPError("http://x.test", 404, "not found", None, None)
        with mock.patch("src.ops.management.urlopen", side_effect=http_error):
            self.assertEqual(management._http_status("http://x.test"), (404, None))
        with mock.patch(
            "src.ops.management.urlopen", side_effect=URLError("connection refused")
        ):
            status, err = management._http_status("http://x.test")
        self.assertIsNone(status)
        self.assertEqual(err, "connection refused")

    def test_parse_compose_ps_variants(self):
        parse = management._parse_compose_ps
        self.assertEqual(parse("  "), [])
        self.assertEqual(parse('[{"Service":"a"}]'), [{"Service": "a"}])
        self.assertEqual(parse('{"Service":"a"}'), [{"Service": "a"}])
        self.assertEqual(
            parse('{"Service":"a"}\n\nnot json\n{"Service":"b"}'),
            [{"Service": "a"}, {"Service": "b"}],
        )
        self.assertEqual(parse("123"), [])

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
        with captured(run=run) as stdout:
            with mock.patch("src.ops.management._http_status", side_effect=statuses):
                with mock.patch("src.ops.management.urlopen", return_value=response):
                    rc = management.main(["check"])
        out = stdout.getvalue()
        self.assertEqual(rc, 1)
        self.assertIn("FAIL  freebuff-proxy", out)
        self.assertNotIn("gemini-web", out)
        self.assertIn("FAIL  extra-svc", out)
        self.assertIn("auto not advertised", out)
        self.assertIn("one or more checks failed", out)

    def test_check_fails_when_gateway_models_read_fails(self):
        ps_json = json.dumps(
            [
                {"Service": service, "Name": service, "State": "running", "Health": ""}
                for service in ("gateway", "freebuff-proxy")
            ]
        )
        run = mock.Mock(return_value=mock.Mock(returncode=0, stdout=ps_json, stderr=""))
        with captured(run=run) as stdout:
            with mock.patch(
                "src.ops.management._http_status", return_value=(200, None)
            ):
                with mock.patch(
                    "src.ops.management.urlopen", side_effect=OSError("boom")
                ):
                    rc = management.main(["check"])
        self.assertEqual(rc, 1)
        self.assertIn("auto not advertised at", stdout.getvalue())
        self.assertIn("(boom)", stdout.getvalue())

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

        with captured(run=run) as stdout:
            with mock.patch("src.ops.management._http_status", side_effect=status):
                rc = management.main(["check"])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL  gateway-models", stdout.getvalue())
        self.assertIn("one or more checks failed", stdout.getvalue())

    def test_check_fails_when_compose_query_fails(self):
        run = mock.Mock(
            return_value=mock.Mock(returncode=1, stdout="", stderr="docker missing")
        )
        with captured(run=run) as stdout:
            with mock.patch(
                "src.ops.management._http_status",
                return_value=(None, "connection refused"),
            ):
                rc = management.main(["check"])
        self.assertEqual(rc, 1)
        self.assertIn(
            "unable to query docker compose: docker missing", stdout.getvalue()
        )

    def test_stats_reports_fetch_failures(self):
        with self.subTest("connection error"):
            with captured() as stdout:
                with (
                    mock.patch("src.ops.management.time.sleep"),
                    mock.patch(
                        "src.ops.management._http_status",
                        return_value=(None, "connection refused"),
                    ),
                ):
                    rc = management.main(["stats"])
            self.assertEqual(rc, 1)
            self.assertIn("(connection refused)", stdout.getvalue())
        with self.subTest("http error"):
            with captured() as stdout:
                with mock.patch(
                    "src.ops.management._http_status", return_value=(503, None)
                ):
                    rc = management.main(["stats"])
            self.assertEqual(rc, 1)
            self.assertIn("(HTTP 503)", stdout.getvalue())
        with self.subTest("read error"):
            with captured() as stdout:
                with mock.patch(
                    "src.ops.management._http_status", return_value=(200, None)
                ):
                    with mock.patch(
                        "src.ops.management.urlopen", side_effect=OSError("boom")
                    ):
                        rc = management.main(["stats"])
            self.assertEqual(rc, 1)
            self.assertIn("(boom)", stdout.getvalue())

    def test_stats_retries_startup_connection_refused(self):
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = (
            b'{"totals":{},"proxies":{}}'
        )
        with captured() as stdout:
            with (
                mock.patch("src.ops.management.time.sleep") as sleep,
                mock.patch(
                    "src.ops.management._http_status",
                    side_effect=[(None, "connection refused"), (200, None)],
                ),
                mock.patch("src.ops.management.urlopen", return_value=response),
            ):
                rc = management.main(["stats"])
        self.assertEqual(rc, 0)
        self.assertIn("== gateway stats", stdout.getvalue())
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
                with captured() as stdout:
                    with mock.patch(
                        "src.ops.management._http_status", return_value=(200, None)
                    ):
                        with mock.patch(
                            "src.ops.management.urlopen", return_value=response
                        ):
                            rc = management.main(["stats"])
                self.assertEqual(rc, 0)
                self.assertIn(expected, stdout.getvalue())

    def test_purge_reports_compose_down_failure(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            config_dir = home / ".config" / "model-fallback-gateway"
            config_dir.mkdir(parents=True)
            env = config_dir / "gateway.env"
            env.write_text("SECRET=1\n")
            run = mock.Mock(return_value=mock.Mock(returncode=1))
            with mock.patch("src.ops.management.Path.home", return_value=home):
                with mock.patch("sys.stderr", io.StringIO()) as stderr:
                    with captured(run=run, stdin_text="yes\n") as stdout:
                        rc = management.main(["purge"])
            self.assertEqual(rc, 1)
            self.assertIn("docker compose down failed.", stderr.getvalue())
            self.assertIn("Purge incomplete.", stdout.getvalue())
            self.assertFalse(env.exists())

    def test_purge_without_targets_aborts_on_decline(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            run = mock.Mock(return_value=mock.Mock(returncode=0))
            with mock.patch("src.ops.management.Path.home", return_value=home):
                with captured(run=run, stdin_text="n\n") as stdout:
                    rc = management.main(["purge"])
            self.assertEqual(rc, 1)
            run.assert_not_called()
            self.assertIn("no install-folder configs to delete", stdout.getvalue())

    def test_purge_delete_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            config_dir = home / ".config" / "model-fallback-gateway"
            config_dir.mkdir(parents=True)
            env = config_dir / "gateway.env"
            env.write_text("SECRET=1\n")
            run = mock.Mock(return_value=mock.Mock(returncode=0))
            with mock.patch("src.ops.management.Path.home", return_value=home):
                with mock.patch("sys.stderr", io.StringIO()) as stderr:
                    with mock.patch(
                        "pathlib.Path.unlink", side_effect=OSError("denied")
                    ):
                        with captured(run=run, stdin_text="yes\n") as stdout:
                            rc = management.main(["purge"])
            self.assertEqual(rc, 1)
            self.assertIn("failed to delete", stderr.getvalue())
            self.assertIn("Purge incomplete.", stdout.getvalue())
            self.assertTrue(env.exists())

    def test_delete_purge_targets_skips_paths_outside_config_dir(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            config_dir = home / ".config" / "model-fallback-gateway"
            config_dir.mkdir(parents=True)
            outside = home / "outside.env"
            outside.write_text("SECRET=1\n")
            with mock.patch("sys.stderr", io.StringIO()) as stderr:
                deleted, ok = management._delete_purge_targets(config_dir, [outside])
            self.assertEqual(deleted, [])
            self.assertFalse(ok)
            self.assertIn("skipping non-install path", stderr.getvalue())
            self.assertTrue(outside.exists())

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
            with mock.patch("src.ops.management.Path.home", return_value=home):
                with captured(run=run, stdin_text="n\n") as stdout:
                    rc = management.main(["purge"])
            self.assertEqual(rc, 1)
            self.assertIn("no install-folder configs to delete", stdout.getvalue())
            self.assertTrue(link.is_symlink())
            self.assertEqual(outside.read_text(), "SECRET=1\n")


if __name__ == "__main__":
    unittest.main()
