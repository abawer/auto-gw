import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import management


@contextlib.contextmanager
def captured(run=None, stdin_text=""):
    stdout = io.StringIO()
    with contextlib.ExitStack() as stack:
        stack.enter_context(contextlib.redirect_stdout(stdout))
        stack.enter_context(mock.patch("sys.stdin", io.StringIO(stdin_text)))
        if run is not None:
            stack.enter_context(mock.patch("src.management._run", run))
        yield stdout


class CliTests(unittest.TestCase):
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
            with mock.patch("src.deploy.main", return_value=0) as deploy_main:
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
            with mock.patch("src.deploy.main", return_value=0) as deploy_main:
                rc = management.main(["deploy"])

        self.assertEqual(rc, 0)
        deploy_main.assert_called_once_with()
        self.assertIn("living setup already exists", stdout.getvalue())

    def test_deploy_proceeds_without_prompt_when_no_living_setup(self):
        run = mock.Mock(return_value=mock.Mock(returncode=0, stdout="", stderr=""))

        with captured(run=run, stdin_text="") as stdout:
            with mock.patch("src.deploy.main", return_value=0) as deploy_main:
                rc = management.main(["deploy"])

        self.assertEqual(rc, 0)
        deploy_main.assert_called_once_with()
        self.assertNotIn("living setup already exists", stdout.getvalue())

    def test_deploy_warns_and_asks_when_existing_setup_cannot_be_determined(self):
        run = mock.Mock(
            return_value=mock.Mock(returncode=1, stdout="", stderr="docker missing")
        )

        with captured(run=run, stdin_text="n\n") as stdout:
            with mock.patch("src.deploy.main", return_value=0) as deploy_main:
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
            '{"Service":"freebuff-proxy","Name":"freebuff-proxy","State":"running","Health":""},'
            '{"Service":"g4f","Name":"gpt4free","State":"running","Health":""},'
            '{"Service":"gemini-web","Name":"gemini-web","State":"running","Health":""}]'
        )
        run = mock.Mock(return_value=mock.Mock(returncode=0, stdout=ps_json, stderr=""))

        with captured(run=run) as stdout:
            with mock.patch("src.management._http_status", return_value=(200, None)):
                with mock.patch("src.management.urlopen") as urlopen:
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
                "src.management._http_status", return_value=(None, "connection refused")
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
            with mock.patch("src.management._http_status", return_value=(200, None)):
                with mock.patch("src.management.urlopen", return_value=response):
                    rc = management.main(["stats"])

        out = stdout.getvalue()
        self.assertEqual(rc, 0, out)
        self.assertIn("[opencode]", out)
        self.assertIn("big-pickle", out)
        self.assertLess(out.index("[opencode]"), out.index("[kilo]"))

    def test_purge_aborts_without_changes_on_decline(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            config_dir = home / ".config" / "model-fallback-gateway"
            config_dir.mkdir(parents=True)
            env = config_dir / "gateway.env"
            env.write_text("SECRET=1\n")

            run = mock.Mock(return_value=mock.Mock(returncode=0))

            with mock.patch("src.management.Path.home", return_value=home):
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

            with mock.patch("src.management.Path.home", return_value=home):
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


if __name__ == "__main__":
    unittest.main()
