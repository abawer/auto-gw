import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.error import HTTPError

import deploy
from deploy import (
    InvalidProviderAPIKey,
    ensure_bridge_key,
    ensure_client_key,
    ensure_docker_volumes,
    ensure_local_files,
    ensure_provider_api_keys,
    print_pending_client_key,
)


class DeployTests(unittest.TestCase):
    def test_creates_only_missing_persistent_docker_volumes(self):
        calls = []

        def run(args, **_kwargs):
            calls.append(args)
            if args[2] == "inspect":
                return subprocess.CompletedProcess(args, 0 if args[3] == "freebuff-proxy-data" else 1)
            return subprocess.CompletedProcess(args, 0)

        ensure_docker_volumes(run)

        self.assertEqual(
            calls,
            [
                ["docker", "volume", "inspect", "freebuff-proxy-data"],
                ["docker", "volume", "inspect", "g4f_har_cookies"],
                ["docker", "volume", "create", "g4f_har_cookies"],
                ["docker", "volume", "inspect", "g4f_generated_media"],
                ["docker", "volume", "create", "g4f_generated_media"],
            ],
        )

    def test_bootstraps_missing_compose_files_without_overwriting_existing_ones(self):
        project_dir = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_dir = root / ".config" / "model-fallback-gateway"
            home_dir = root / "home"

            ensure_local_files(project_dir, config_dir, home_dir)

            for name in (
                "gateway.env",
                "opencode-bridge.env",
                "freebuff.env",
                "blacklist.json",
            ):
                path = config_dir / name
                self.assertTrue(path.is_file())
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)

            freebuff_env = (config_dir / "freebuff.env").read_text()
            self.assertIn("ADMIN_USERNAME=admin", freebuff_env)
            self.assertIn("ADMIN_PASSWORD=", freebuff_env)
            self.assertTrue(
                (home_dir / "gemini-web-to-openai-proxy/deploy/config").is_dir()
            )
            self.assertTrue((home_dir / "gemini-web-to-openai-proxy/gwop-data").is_dir())
            self.assertTrue((home_dir / ".local/share/opencode").is_dir())
            self.assertEqual(
                (home_dir / "gemini-web-to-openai-proxy/gwop-data").stat().st_mode
                & 0o777,
                0o700,
            )

            (config_dir / "freebuff.env").write_text("CUSTOM=value\n")
            ensure_local_files(project_dir, config_dir, home_dir)
            self.assertEqual(
                (config_dir / "freebuff.env").read_text(),
                "CUSTOM=value\n",
            )

    def test_generates_and_persists_one_bridge_key_for_both_services(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)

            ensure_bridge_key(config_dir)

            gateway_key = _read_named_key(
                config_dir / "gateway.env", "OPENCODE_BRIDGE_API_KEY"
            )
            bridge_key = _read_named_key(
                config_dir / "opencode-bridge.env", "OPENCODE_BRIDGE_API_KEY"
            )
            self.assertEqual(gateway_key, bridge_key)
            self.assertGreaterEqual(len(gateway_key), 64)
            self.assertEqual(
                (config_dir / "opencode-bridge.env").stat().st_mode & 0o777,
                0o600,
            )

            ensure_bridge_key(config_dir)
            self.assertEqual(
                _read_named_key(
                    config_dir / "gateway.env", "OPENCODE_BRIDGE_API_KEY"
                ),
                gateway_key,
            )

    def test_rejects_conflicting_bridge_keys(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            (config_dir / "gateway.env").write_text(
                "OPENCODE_BRIDGE_API_KEY=gateway-key\n"
            )
            (config_dir / "opencode-bridge.env").write_text(
                "OPENCODE_BRIDGE_API_KEY=bridge-key\n"
            )

            with self.assertRaisesRegex(ValueError, "differs between"):
                ensure_bridge_key(config_dir)

    def test_prompts_for_missing_provider_api_keys_and_preserves_existing_values(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            env_path = config_dir / "gateway.env"
            env_path.write_text(
                "GEMINI_API_KEY=existing-gemini-key\n"
                "FREEBUFF_API_KEY=replace-with-freebuff-key\n"
                "OTHER_SETTING=value\n"
            )
            prompted = []

            def prompt(message):
                prompted.append(message)
                return "new-freebuff-key"

            ensure_provider_api_keys(config_dir, prompt, lambda *_args: None)

            self.assertEqual(prompted, ["Freebuff API key (FREEBUFF_API_KEY): "])
            self.assertIn("GEMINI_API_KEY=existing-gemini-key", env_path.read_text())
            self.assertIn("FREEBUFF_API_KEY=new-freebuff-key", env_path.read_text())
            self.assertEqual(env_path.stat().st_mode & 0o777, 0o600)

    def test_reprompts_when_a_provider_rejects_the_api_key(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            values = iter(["bad-gemini-key", "valid-gemini-key", "freebuff-key"])
            validations = []

            def validate(name, value):
                validations.append((name, value))
                if value == "bad-gemini-key":
                    raise InvalidProviderAPIKey

            ensure_provider_api_keys(
                config_dir,
                lambda _message: next(values),
                validate,
            )

            env_text = (config_dir / "gateway.env").read_text()
            self.assertIn("GEMINI_API_KEY=valid-gemini-key", env_text)
            self.assertIn("FREEBUFF_API_KEY=freebuff-key", env_text)
            self.assertEqual(
                validations,
                [
                    ("GEMINI_API_KEY", "bad-gemini-key"),
                    ("GEMINI_API_KEY", "valid-gemini-key"),
                    ("FREEBUFF_API_KEY", "freebuff-key"),
                ],
            )

    def test_validates_provider_keys_without_putting_them_in_request_urls(self):
        response = contextlib.nullcontext(SimpleNamespace(status=200))
        cases = (
            (
                "GEMINI_API_KEY",
                "https://generativelanguage.googleapis.com/v1beta/models",
                "x-goog-api-key",
            ),
            (
                "FREEBUFF_API_KEY",
                "http://127.0.0.1:8787/v1/models",
                "Authorization",
            ),
        )
        for name, endpoint, header in cases:
            with self.subTest(name=name):
                with mock.patch("deploy.urlopen", return_value=response) as open_url:
                    deploy.validate_provider_api_key(name, "test-secret")

                request = open_url.call_args.args[0]
                self.assertEqual(request.full_url, endpoint)
                self.assertNotIn("test-secret", request.full_url)
                request_headers = {
                    key.lower(): value for key, value in request.header_items()
                }
                self.assertEqual(
                    request_headers[header.lower()],
                    "Bearer test-secret"
                    if name == "FREEBUFF_API_KEY"
                    else "test-secret",
                )

    def test_classifies_provider_authorization_failure_as_invalid_key(self):
        error = HTTPError("https://provider.test/models", 403, "forbidden", None, None)
        with mock.patch("deploy.urlopen", side_effect=error):
            with self.assertRaises(InvalidProviderAPIKey):
                deploy.validate_provider_api_key("GEMINI_API_KEY", "bad-key")

    def test_requires_provider_api_keys(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY is required"):
                ensure_provider_api_keys(
                    temporary_directory,
                    lambda _message: "",
                )

    def test_generates_a_key_once_and_prints_after_success(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            env_path = config_dir / "gateway.env"

            ensure_client_key(config_dir)
            first_key = next(
                line.split("=", 1)[1]
                for line in env_path.read_text().splitlines()
                if line.startswith("FALLBACK_API_KEY=")
            )
            self.assertGreaterEqual(len(first_key), 64)
            self.assertTrue((config_dir / ".client-key-print-pending").exists())

            output = io.StringIO()
            self.assertTrue(print_pending_client_key(config_dir, output))
            self.assertIn(f"FALLBACK_API_KEY={first_key}", output.getvalue())
            self.assertFalse((config_dir / ".client-key-print-pending").exists())
            self.assertFalse(print_pending_client_key(config_dir, io.StringIO()))

            ensure_client_key(config_dir)
            self.assertEqual(
                _read_key(env_path),
                first_key,
            )

    def test_preserves_a_configured_key(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            env_path = config_dir / "gateway.env"
            env_path.write_text("OTHER_SETTING=value\nFALLBACK_API_KEY=existing-key\n")

            ensure_client_key(config_dir)

            self.assertEqual(_read_key(env_path), "existing-key")
            self.assertFalse((config_dir / ".client-key-print-pending").exists())

    def test_replaces_the_example_placeholder(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            env_path = config_dir / "gateway.env"
            env_path.write_text(
                "OTHER_SETTING=value\n"
                "FALLBACK_API_KEY=replace-with-client-key\n"
            )

            ensure_client_key(config_dir)

            lines = env_path.read_text().splitlines()
            self.assertIn("OTHER_SETTING=value", lines)
            self.assertEqual(
                sum(line.startswith("FALLBACK_API_KEY=") for line in lines), 1
            )
            self.assertNotIn("replace-with-client-key", env_path.read_text())
            self.assertTrue((config_dir / ".client-key-print-pending").exists())

    def test_main_prints_a_new_key_only_after_compose_succeeds(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            home = Path(temporary_directory)
            config_dir = home / ".config" / "model-fallback-gateway"
            output = io.StringIO()

            with mock.patch("deploy.Path.home", return_value=home):
                with mock.patch("deploy.ensure_docker_volumes"):
                    with mock.patch("deploy.prepare_freebuff_for_key_setup"):
                        with mock.patch(
                            "deploy.validate_provider_api_key"
                        ):
                            with mock.patch(
                                "deploy.getpass.getpass",
                                side_effect=["test-gemini-key", "test-freebuff-key"],
                            ) as prompt:
                                with mock.patch(
                                    "deploy.subprocess.run",
                                    return_value=subprocess.CompletedProcess([], 1),
                                ):
                                    with contextlib.redirect_stdout(output):
                                        self.assertEqual(deploy.main(), 1)

                            self.assertEqual(output.getvalue(), "")
                            self.assertTrue(
                                (config_dir / ".client-key-print-pending").exists()
                            )

                            with mock.patch(
                                "deploy.subprocess.run",
                                return_value=subprocess.CompletedProcess([], 0),
                            ):
                                with contextlib.redirect_stdout(output):
                                    self.assertEqual(deploy.main(), 0)

                            self.assertEqual(prompt.call_count, 2)

            self.assertIn("FALLBACK_API_KEY=", output.getvalue())
            self.assertFalse((config_dir / ".client-key-print-pending").exists())
            self.assertIn(
                "GEMINI_API_KEY=test-gemini-key",
                (config_dir / "gateway.env").read_text(),
            )

def _read_key(env_path):
    return next(
        line.split("=", 1)[1]
        for line in env_path.read_text().splitlines()
        if line.startswith("FALLBACK_API_KEY=")
    )


def _read_named_key(env_path, name):
    return next(
        line.split("=", 1)[1]
        for line in env_path.read_text().splitlines()
        if line.startswith(f"{name}=")
    )


if __name__ == "__main__":
    unittest.main()
