import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import deploy
from deploy import (
    ensure_bridge_key,
    ensure_client_key,
    ensure_provider_api_keys,
    print_pending_client_key,
)


class DeployTests(unittest.TestCase):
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

            ensure_provider_api_keys(config_dir, prompt)

            self.assertEqual(prompted, ["Freebuff API key (FREEBUFF_API_KEY): "])
            self.assertIn("GEMINI_API_KEY=existing-gemini-key", env_path.read_text())
            self.assertIn("FREEBUFF_API_KEY=new-freebuff-key", env_path.read_text())
            self.assertEqual(env_path.stat().st_mode & 0o777, 0o600)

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
                self.assertTrue((config_dir / ".client-key-print-pending").exists())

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
