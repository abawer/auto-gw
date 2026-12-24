import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.error import HTTPError

import src
from src.ops.deploy import (
    InvalidProviderAPIKey,
    _managed_codex_config,
    ensure_codex_credentials,
    ensure_docker_volumes,
    ensure_freebuff_admin_credentials,
    ensure_freebuff_gateway_api_key,
    ensure_local_files,
    ensure_provider_api_keys,
    remove_client_key,
)


class JSONResponse:
    def __init__(self, value, headers=None):
        self.payload = value
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


class DeployTests(unittest.TestCase):
    def test_creates_only_missing_persistent_docker_volumes(self):
        calls = []

        def run(args, **_kwargs):
            calls.append(args)
            if args[2] == "inspect":
                return subprocess.CompletedProcess(
                    args,
                    0 if args[3] == "freebuff-proxy-data" else 1,
                )
            return subprocess.CompletedProcess(args, 0)

        with mock.patch("src.ops.deploy.subprocess.run", side_effect=run):
            ensure_docker_volumes()

        self.assertEqual(
            calls,
            [
                ["docker", "volume", "inspect", "freebuff-proxy-data"],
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
                "freebuff.env",
                "blacklist.json",
            ):
                path = config_dir / name
                self.assertTrue(path.is_file())
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)

            freebuff_env = (config_dir / "freebuff.env").read_text()
            self.assertIn("ADMIN_USERNAME=admin", freebuff_env)
            self.assertIn("ADMIN_PASSWORD=", freebuff_env)
            # The Gemini web proxy was sunset: deploy no longer creates its
            # per-user config/data directories.
            self.assertFalse((home_dir / "gemini-web-to-openai-proxy").exists())

            (config_dir / "freebuff.env").write_text("CUSTOM=value\n")
            ensure_local_files(project_dir, config_dir, home_dir)
            self.assertEqual(
                (config_dir / "freebuff.env").read_text(),
                "CUSTOM=value\n",
            )

    def test_copies_codex_credentials_copy_if_missing(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_dir = root / ".config" / "model-fallback-gateway"
            home_dir = root / "home"
            source = home_dir / ".codex"
            source.mkdir(parents=True)
            (source / "auth.json").write_text('{"token":"secret"}')
            (source / "config.toml").write_text('model = "gpt-5.6-luna"')
            (source / "models_cache.json").write_text('{"models":[]}')

            ensure_codex_credentials(config_dir, home_dir)

            target = config_dir / "codex-home"
            self.assertTrue((target / "auth.json").is_file())
            self.assertEqual((target / "auth.json").read_text(), '{"token":"secret"}')
            self.assertEqual((target / "auth.json").stat().st_mode & 0o777, 0o600)
            self.assertEqual(target.stat().st_mode & 0o777, 0o700)
            # Re-running does not clobber a container-refreshed auth.json.
            (target / "auth.json").write_text('{"token":"refreshed"}')
            (source / "auth.json").write_text('{"token":"stale"}')
            ensure_codex_credentials(config_dir, home_dir)
            self.assertEqual(
                (target / "auth.json").read_text(), '{"token":"refreshed"}'
            )

            # models_cache.json is refreshed when the source is newer.
            (source / "models_cache.json").write_text('{"models":["new"]}')
            # bump mtime
            import os

            os.utime(source / "models_cache.json", None)
            ensure_codex_credentials(config_dir, home_dir)
            self.assertEqual(
                (target / "models_cache.json").read_text(), '{"models":["new"]}'
            )

    def test_codex_config_pins_the_version_and_drops_mcp_servers(self):
        source = (
            '# my settings\nmodel = "gpt-5.6-luna"\n'
            "\n"
            '[mcp_servers.gwbridge]\ncommand = "node"\n'
            "\n"
            "[tui]\n"
            "check_for_update_on_startup = true\n"
        )
        managed = _managed_codex_config(source)
        lines = managed.splitlines()
        # The opt-out must be the first top-level assignment: Codex ignores a
        # nested copy, so a pre-existing top-level one is replaced.
        self.assertEqual(lines[0], "check_for_update_on_startup = false")
        self.assertNotIn("mcp_servers", managed)
        # A nested assignment is inert and left untouched.
        self.assertIn("check_for_update_on_startup = true", managed)
        self.assertEqual(managed.count("check_for_update_on_startup = false"), 1)

    def test_codex_config_replaces_a_top_level_update_check(self):
        managed = _managed_codex_config(
            'check_for_update_on_startup = true\nmodel = "gpt-5.6-luna"\n'
        )
        self.assertEqual(managed.count("check_for_update_on_startup = false"), 1)
        self.assertNotIn("= true", managed)
        self.assertIn('model = "gpt-5.6-luna"', managed)

    def test_codex_config_survives_empty_input(self):
        self.assertEqual(
            _managed_codex_config(""), "check_for_update_on_startup = false\n"
        )

    def test_persists_freebuff_admin_credentials_and_reuses_them(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            env_path = config_dir / "freebuff.env"
            env_path.write_text("ADMIN_USERNAME=admin\nADMIN_PASSWORD=\n")

            username, password = ensure_freebuff_admin_credentials(config_dir)

            self.assertEqual(username, "admin")
            self.assertTrue(password)
            self.assertIn(f"ADMIN_PASSWORD={password}", env_path.read_text())
            self.assertEqual(env_path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(
                ensure_freebuff_admin_credentials(config_dir),
                (username, password),
            )

    def test_creates_dedicated_freebuff_user_and_stores_its_api_key(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            (config_dir / "gateway.env").write_text("OTHER_SETTING=value\n")
            responses = [
                JSONResponse(
                    {"ok": True, "user": {"username": "admin", "role": "admin"}},
                    {"Set-Cookie": "fb_session=session-token; Path=/"},
                ),
                JSONResponse({"data": []}),
                JSONResponse(
                    {
                        "ok": True,
                        "user": {
                            "username": "fallback-gateway",
                            "role": "user",
                            "apiKey": "sk-fb-test-key",
                        },
                    }
                ),
            ]
            requests = []

            def open_url(request, timeout):
                requests.append(request)
                self.assertEqual(timeout, 10)
                return responses.pop(0)

            with mock.patch.dict("src.ops.deploy.os.environ", {"DOCKER_HOST": ""}):
                with mock.patch("src.ops.deploy.urlopen", side_effect=open_url):
                    ensure_freebuff_gateway_api_key(config_dir, "admin", "admin-secret")

            self.assertEqual(
                [request.full_url for request in requests],
                [
                    "http://127.0.0.1:8787/api/auth/login",
                    "http://127.0.0.1:8787/api/users",
                    "http://127.0.0.1:8787/api/users",
                ],
            )
            login_body = json.loads(requests[0].data)
            self.assertEqual(
                login_body,
                {"username": "admin", "password": "admin-secret"},
            )
            self.assertEqual(
                requests[1].get_header("Cookie"), "fb_session=session-token"
            )
            self.assertEqual(
                requests[2].get_header("Cookie"), "fb_session=session-token"
            )
            created_user = json.loads(requests[2].data)
            self.assertEqual(created_user["username"], "fallback-gateway")
            self.assertEqual(created_user["role"], "user")
            env_path = config_dir / "gateway.env"
            self.assertIn("FREEBUFF_API_KEY=sk-fb-test-key", env_path.read_text())
            self.assertEqual(env_path.stat().st_mode & 0o777, 0o600)

    def test_refreshes_freebuff_catalog(self):
        responses = [
            JSONResponse(
                {"ok": True, "user": {"username": "admin", "role": "admin"}},
                {"Set-Cookie": "fb_session=session-token; Path=/"},
            ),
            JSONResponse({"ok": True, "results": []}),
        ]
        requests = []

        def open_url(request, timeout):
            requests.append(request)
            return responses.pop(0)

        with mock.patch.dict("src.ops.deploy.os.environ", {"DOCKER_HOST": ""}):
            with mock.patch("src.ops.deploy.urlopen", side_effect=open_url):
                self.assertTrue(
                    src.ops.deploy.refresh_freebuff_catalog("admin", "admin-secret")
                )

        self.assertEqual(
            [request.full_url for request in requests],
            [
                "http://127.0.0.1:8787/api/auth/login",
                "http://127.0.0.1:8787/api/accounts/refresh",
            ],
        )
        self.assertEqual(requests[1].get_method(), "POST")
        self.assertEqual(requests[1].get_header("Cookie"), "fb_session=session-token")
        self.assertEqual(requests[1].data, b"{}")

    def test_reuses_existing_freebuff_gateway_user_key(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            responses = [
                JSONResponse(
                    {"ok": True, "user": {"username": "admin", "role": "admin"}},
                    {"Set-Cookie": "fb_session=session-token; Path=/"},
                ),
                JSONResponse(
                    {
                        "data": [
                            {
                                "username": "fallback-gateway",
                                "role": "user",
                                "apiKey": "sk-fb-existing-key",
                            }
                        ],
                    }
                ),
            ]
            requests = []

            def open_url(request, timeout):
                requests.append(request)
                return responses.pop(0)

            with mock.patch.dict("src.ops.deploy.os.environ", {"DOCKER_HOST": ""}):
                with mock.patch("src.ops.deploy.urlopen", side_effect=open_url):
                    ensure_freebuff_gateway_api_key(config_dir, "admin", "admin-secret")

            self.assertEqual(len(requests), 2)
            self.assertIn(
                "FREEBUFF_API_KEY=sk-fb-existing-key",
                (config_dir / "gateway.env").read_text(),
            )

    def test_prompts_for_opencode_and_gemini_but_not_freebuff(self):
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
                return "new-opencode-key"

            with mock.patch("src.ops.deploy.getpass.getpass", side_effect=prompt):
                with mock.patch(
                    "src.ops.deploy.validate_provider_api_key",
                    side_effect=lambda *_args: None,
                ):
                    ensure_provider_api_keys(config_dir)

            self.assertEqual(
                prompted,
                [
                    "OpenCode API key (optional; press Enter for free-tier headless mode) (OPENCODE_API_KEY): ",
                    "Z.AI API key (optional; press Enter to skip) (ZAI_API_KEY): ",
                ],
            )
            env_text = env_path.read_text()
            self.assertIn("GEMINI_API_KEY=existing-gemini-key", env_text)
            self.assertIn("FREEBUFF_API_KEY=replace-with-freebuff-key", env_text)
            self.assertEqual(env_path.stat().st_mode & 0o777, 0o600)

    def test_reprompts_when_a_provider_rejects_the_api_key(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            values = iter(
                [
                    "bad-opencode-key",
                    "valid-opencode-key",
                    "bad-gemini-key",
                    "valid-gemini-key",
                    "bad-zai-key",
                    "valid-zai-key",
                ]
            )
            validations = []

            def validate(name, value):
                validations.append((name, value))
                if value in {
                    "bad-opencode-key",
                    "bad-gemini-key",
                    "bad-zai-key",
                }:
                    raise InvalidProviderAPIKey

            with mock.patch(
                "src.ops.deploy.getpass.getpass",
                side_effect=lambda _message: next(values),
            ):
                with mock.patch(
                    "src.ops.deploy.validate_provider_api_key", side_effect=validate
                ):
                    ensure_provider_api_keys(config_dir)

            env_text = (config_dir / "gateway.env").read_text()
            self.assertIn("OPENCODE_API_KEY=valid-opencode-key", env_text)
            self.assertIn("GEMINI_API_KEY=valid-gemini-key", env_text)
            self.assertIn("ZAI_API_KEY=valid-zai-key", env_text)
            self.assertNotIn("FREEBUFF_API_KEY", env_text)
            self.assertEqual(
                validations,
                [
                    ("OPENCODE_API_KEY", "bad-opencode-key"),
                    ("OPENCODE_API_KEY", "valid-opencode-key"),
                    ("GEMINI_API_KEY", "bad-gemini-key"),
                    ("GEMINI_API_KEY", "valid-gemini-key"),
                    ("ZAI_API_KEY", "bad-zai-key"),
                    ("ZAI_API_KEY", "valid-zai-key"),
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
            (
                "ZAI_API_KEY",
                "https://api.z.ai/api/paas/v4/models",
                "Authorization",
            ),
        )
        with mock.patch.dict("src.ops.deploy.os.environ", {"DOCKER_HOST": ""}):
            for name, endpoint, header in cases:
                with self.subTest(name=name):
                    with mock.patch(
                        "src.ops.deploy.urlopen", return_value=response
                    ) as open_url:
                        src.ops.deploy.validate_provider_api_key(name, "test-secret")

                    request = open_url.call_args.args[0]
                    self.assertEqual(request.full_url, endpoint)
                    self.assertNotIn("test-secret", request.full_url)
                    request_headers = {
                        key.lower(): value for key, value in request.header_items()
                    }
                    self.assertEqual(
                        request_headers[header.lower()],
                        "Bearer test-secret"
                        if header == "Authorization"
                        else "test-secret",
                    )

    def test_classifies_provider_authorization_failure_as_invalid_key(self):
        error = HTTPError("https://provider.test/models", 403, "forbidden", None, None)
        with mock.patch("src.ops.deploy.urlopen", side_effect=error):
            with self.assertRaises(InvalidProviderAPIKey):
                src.ops.deploy.validate_provider_api_key("GEMINI_API_KEY", "bad-key")

    def test_opencode_and_gemini_keys_are_optional(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            prompts = []
            with mock.patch(
                "src.ops.deploy.getpass.getpass",
                side_effect=lambda message: prompts.append(message) or "",
            ):
                with mock.patch(
                    "src.ops.deploy.validate_provider_api_key",
                    side_effect=lambda *_args: None,
                ):
                    ensure_provider_api_keys(config_dir)
            env_text = (config_dir / "gateway.env").read_text()
            self.assertIn("OPENCODE_API_KEY=", env_text)
            self.assertIn("GEMINI_API_KEY=", env_text)
            self.assertIn("ZAI_API_KEY=", env_text)
            self.assertNotIn("FREEBUFF_API_KEY", env_text)
            self.assertEqual(len(prompts), 3)
            self.assertIn("Z.AI API key", prompts[2])

    def test_blank_opencode_key_selects_headless_mode(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            values = iter(["", "gemini-key", "zai-key"])
            with mock.patch(
                "src.ops.deploy.getpass.getpass",
                side_effect=lambda _message: next(values),
            ):
                with mock.patch(
                    "src.ops.deploy.validate_provider_api_key",
                    side_effect=lambda *_args: None,
                ):
                    ensure_provider_api_keys(config_dir)
            env_text = (config_dir / "gateway.env").read_text()
            self.assertIn("OPENCODE_API_KEY=", env_text)
            self.assertIn("GEMINI_API_KEY=gemini-key", env_text)
            self.assertIn("ZAI_API_KEY=zai-key", env_text)
            self.assertNotIn("FREEBUFF_API_KEY", env_text)

    def test_removes_existing_gateway_client_key(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            env_path = config_dir / "gateway.env"
            env_path.write_text(
                "OTHER_SETTING=value\n"
                "FALLBACK_API_KEY=old-client-secret\n"
                "GEMINI_API_KEY=provider-key\n"
            )
            (config_dir / ".client-key-print-pending").touch()

            remove_client_key(config_dir)

            lines = env_path.read_text().splitlines()
            self.assertEqual(
                lines, ["OTHER_SETTING=value", "GEMINI_API_KEY=provider-key"]
            )
            self.assertFalse((config_dir / ".client-key-print-pending").exists())

    def test_main_keeps_existing_freebuff_key_and_prompts_for_others(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            home = Path(temporary_directory)
            config_dir = home / ".config" / "model-fallback-gateway"
            config_dir.mkdir(parents=True)
            (config_dir / "gateway.env").write_text(
                "FREEBUFF_API_KEY=test-freebuff-key\n"
            )
            output = io.StringIO()
            refresh = mock.Mock()
            provision = mock.Mock()

            with (
                mock.patch.dict(
                    "src.ops.deploy.os.environ", {"DOCKER_HOST": ""}, clear=False
                ),
                mock.patch("src.ops.deploy.Path.home", return_value=home),
                mock.patch("src.ops.deploy._wait_for_freebuff"),
                mock.patch("src.ops.deploy.refresh_freebuff_catalog", refresh),
            ):
                with mock.patch("src.ops.deploy.ensure_docker_volumes"):
                    with mock.patch("src.ops.deploy.prepare_freebuff_for_key_setup"):
                        with mock.patch(
                            "src.ops.deploy.ensure_freebuff_gateway_api_key",
                            provision,
                        ):
                            with mock.patch("src.ops.deploy.validate_provider_api_key"):

                                def fake_prompt(message):
                                    if "OpenCode" in message:
                                        return "test-opencode-key"
                                    if "Gemini" in message:
                                        return "test-gemini-key"
                                    if "Z.AI" in message:
                                        return "test-zai-key"
                                    raise AssertionError(
                                        f"unexpected prompt: {message}"
                                    )

                                with mock.patch(
                                    "src.ops.deploy.getpass.getpass",
                                    side_effect=fake_prompt,
                                ) as prompt:
                                    with mock.patch(
                                        "src.ops.deploy.subprocess.run",
                                        return_value=subprocess.CompletedProcess([], 1),
                                    ):
                                        with contextlib.redirect_stdout(output):
                                            self.assertEqual(src.ops.deploy.main(), 1)

                                    self.assertEqual(output.getvalue(), "")
                                    self.assertNotIn(
                                        "FALLBACK_API_KEY=",
                                        (config_dir / "gateway.env").read_text(),
                                    )

                                    with mock.patch(
                                        "src.ops.deploy.subprocess.run",
                                        return_value=subprocess.CompletedProcess([], 0),
                                    ):
                                        with contextlib.redirect_stdout(output):
                                            self.assertEqual(src.ops.deploy.main(), 0)

                                    # OpenCode/Gemini/Z.AI are prompted for;
                                    # the existing Freebuff key is reused.
                                    self.assertEqual(prompt.call_count, 3)
                                    self.assertEqual(refresh.call_count, 1)
                                    provision.assert_not_called()

            self.assertEqual(output.getvalue(), "")
            gateway_env = (config_dir / "gateway.env").read_text()
            self.assertIn(
                "OPENCODE_API_KEY=test-opencode-key",
                gateway_env,
            )
            self.assertIn(
                "GEMINI_API_KEY=test-gemini-key",
                gateway_env,
            )
            self.assertNotIn(
                "FALLBACK_API_KEY=",
                gateway_env,
            )
            self.assertIn(
                "FREEBUFF_API_KEY=test-freebuff-key",
                gateway_env,
            )

    def test_regenerates_rejected_freebuff_key_on_deploy(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            home = Path(temporary_directory)
            config_dir = home / ".config" / "model-fallback-gateway"
            config_dir.mkdir(parents=True)
            (config_dir / "gateway.env").write_text(
                "GEMINI_API_KEY=test-gemini-key\nFREEBUFF_API_KEY=stale-freebuff-key\n"
            )
            reprovisioned = []

            def validate(name, value):
                if name == "FREEBUFF_API_KEY" and value == "stale-freebuff-key":
                    raise InvalidProviderAPIKey

            def reprovision(directory, *_args):
                reprovisioned.append(directory)
                env_path = directory / "gateway.env"
                src.ops.deploy._write_env_file(
                    env_path,
                    directory,
                    src.ops.deploy._set_env_value(
                        env_path.read_text().splitlines(),
                        "FREEBUFF_API_KEY",
                        "fresh-freebuff-key",
                    ),
                )

            with mock.patch.dict(
                "src.ops.deploy.os.environ", {"DOCKER_HOST": ""}, clear=False
            ):
                with mock.patch("src.ops.deploy.Path.home", return_value=home):
                    with mock.patch("src.ops.deploy.ensure_docker_volumes"):
                        with (
                            mock.patch("src.ops.deploy.prepare_freebuff_for_key_setup"),
                            mock.patch("src.ops.deploy._wait_for_freebuff"),
                            mock.patch(
                                "src.ops.deploy.refresh_freebuff_catalog"
                            ) as refresh,
                        ):
                            with mock.patch(
                                "src.ops.deploy.validate_provider_api_key",
                                side_effect=validate,
                            ):
                                with mock.patch(
                                    "src.ops.deploy.ensure_freebuff_gateway_api_key",
                                    side_effect=reprovision,
                                ):
                                    with mock.patch(
                                        "src.ops.deploy.getpass.getpass",
                                        side_effect=[
                                            "test-opencode-key",
                                            "test-zai-key",
                                        ],
                                    ):
                                        with mock.patch(
                                            "src.ops.deploy.subprocess.run",
                                            return_value=subprocess.CompletedProcess(
                                                [], 0
                                            ),
                                        ):
                                            self.assertEqual(src.ops.deploy.main(), 0)

            self.assertEqual(refresh.call_count, 1)
            self.assertEqual(reprovisioned, [config_dir])
            self.assertIn(
                "FREEBUFF_API_KEY=fresh-freebuff-key",
                (config_dir / "gateway.env").read_text(),
            )

    def test_ensure_freebuff_access_provisions_missing_key(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            (config_dir / "gateway.env").write_text("GEMINI_API_KEY=test-gemini-key\n")
            with (
                mock.patch(
                    "src.ops.deploy.ensure_freebuff_admin_credentials",
                    return_value=("admin", "pass"),
                ) as admin_creds,
                mock.patch("src.ops.deploy.prepare_freebuff_for_key_setup") as prepare,
                mock.patch(
                    "src.ops.deploy.ensure_freebuff_gateway_api_key"
                ) as provision,
            ):
                result = src.ops.deploy._ensure_freebuff_access(
                    Path("/project"), config_dir
                )
            self.assertEqual(result, ("admin", "pass"))
            admin_creds.assert_called_once_with(config_dir)
            prepare.assert_called_once_with(Path("/project"))
            provision.assert_called_once_with(config_dir, "admin", "pass")

    def test_compose_up_starts_freebuff_proxy_and_refreshes_catalog(self):
        events = []

        def run(args, **_kwargs):
            events.append(("compose", tuple(args)))
            return subprocess.CompletedProcess(args, 0)

        def refresh(username, password):
            events.append(("refresh", username, password))
            return True

        with (
            mock.patch("src.ops.deploy.subprocess.run", side_effect=run),
            mock.patch("src.ops.deploy._wait_for_freebuff"),
            mock.patch("src.ops.deploy.refresh_freebuff_catalog", side_effect=refresh),
        ):
            self.assertEqual(
                src.ops.deploy._compose_up("/project", ("admin", "admin-secret")), 0
            )

        self.assertEqual(
            [event[0] for event in events], ["compose", "refresh", "compose"]
        )
        self.assertIn("freebuff-proxy", events[0][1])
        self.assertIn("--build", events[0][1])
        self.assertEqual(events[1], ("refresh", "admin", "admin-secret"))
        self.assertIn("gateway", events[2][1])
        self.assertIn("--no-build", events[2][1])
        self.assertNotIn("freebuff-proxy", events[2][1])

    def test_engine_host_and_locality_follow_docker_host(self):
        cases = (
            ("", "127.0.0.1", True),
            ("unix:///var/run/docker.sock", "127.0.0.1", True),
            ("ssh://127.0.0.1", "127.0.0.1", True),
            ("ssh://amit@192.168.1.241:2222", "192.168.1.241", False),
            ("tcp://192.168.1.241:2375", "192.168.1.241", False),
        )
        for docker_host, host, local in cases:
            with self.subTest(docker_host=docker_host):
                with mock.patch.dict(
                    os.environ, {"DOCKER_HOST": docker_host}, clear=False
                ):
                    self.assertEqual(src.ops.deploy.engine_host(), host)
                    self.assertEqual(src.ops.deploy.engine_is_local(), local)

    def test_engine_service_urls_use_the_docker_host(self):
        with mock.patch.dict(
            os.environ, {"DOCKER_HOST": "ssh://amit@192.168.1.241"}, clear=False
        ):
            response = contextlib.nullcontext(SimpleNamespace(status=200))
            with mock.patch(
                "src.ops.deploy.urlopen", return_value=response
            ) as open_url:
                src.ops.deploy.validate_provider_api_key(
                    "FREEBUFF_API_KEY", "test-secret"
                )
            request = open_url.call_args.args[0]
            self.assertEqual(request.full_url, "http://192.168.1.241:8787/v1/models")

    def test_sync_engine_config_skips_local_engine(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            (config_dir / "blacklist.json").write_text('{"models":[]}')
            with mock.patch.dict("src.ops.deploy.os.environ", {"DOCKER_HOST": ""}):
                with mock.patch("src.ops.deploy.subprocess.run") as run:
                    src.ops.deploy.sync_engine_config(config_dir)
            run.assert_not_called()

    def test_sync_engine_config_installs_bind_mounts_on_remote_engine(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_dir = Path(temporary_directory)
            (config_dir / "blacklist.json").write_text('{"models":[]}')
            (config_dir / "gateway.env").write_text("GEMINI_API_KEY=secret\n")
            codex_home = config_dir / "codex-home"
            codex_home.mkdir()
            (codex_home / "auth.json").write_text('{"token":"secret"}')
            (config_dir / "freepi-agent").mkdir()

            with mock.patch.dict(
                "src.ops.deploy.os.environ",
                {"DOCKER_HOST": "ssh://amit@192.168.1.241"},
            ):
                with mock.patch(
                    "src.ops.deploy.subprocess.run",
                    return_value=subprocess.CompletedProcess([], 0, stdout=b"tar"),
                ) as run:
                    src.ops.deploy.sync_engine_config(config_dir)

            commands = [call.args[0] for call in run.call_args_list]
            # Directories copy if missing so container-refreshed tokens win;
            # blacklist.json is refreshed. gateway.env stays client-side.
            self.assertEqual(len(commands), 4)
            self.assertIn("--skip-old-files", commands[1][-1])
            self.assertNotIn("--skip-old-files", commands[3][-1])
            self.assertIn("codex-home", commands[0])
            self.assertNotIn("gateway.env", commands[0])
            self.assertNotIn("freepi-agent", commands[0])
            for command in (commands[1], commands[3]):
                self.assertEqual(command[:2], ["docker", "run"])
                self.assertIn("model-fallback-gateway:local", command)
            self.assertNotIn("ssh", " ".join(commands[1] + commands[3]))
            self.assertEqual(commands[2][-1], "blacklist.json")

    def test_dockerfile_cmd_runs_the_current_serve_module(self):
        dockerfile = (Path(__file__).resolve().parent.parent / "Dockerfile").read_text()
        self.assertIn('"src.gateway.serve"', dockerfile)
        self.assertNotIn('"src.serve"', dockerfile)


def _read_named_key(env_path, name):
    return next(
        line.split("=", 1)[1]
        for line in env_path.read_text().splitlines()
        if line.startswith(f"{name}=")
    )


if __name__ == "__main__":
    unittest.main()
