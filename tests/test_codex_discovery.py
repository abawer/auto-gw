import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from src.providers.codex import (
    codex_home,
    codex_signed_in,
    discover_codex_models,
    filter_codex_models,
)

CACHE_PAYLOAD = {
    "fetched_at": "2026-12-12T00:00:00Z",
    "models": [
        {"slug": "gpt-5.6-luna", "visibility": "list", "priority": 4},
        {"slug": "codex-auto-review", "visibility": "hide", "priority": 5},
        {"slug": "gpt-6-luna", "visibility": "list", "priority": 2},
        {"slug": "gpt-5.6-terra", "visibility": "hide", "priority": 3},
    ],
}


class CodexDiscoveryTests(unittest.TestCase):
    def test_signed_in_when_login_status_exits_zero(self):
        completed = mock.Mock(returncode=0)
        with mock.patch(
            "src.providers.codex.subprocess.run", return_value=completed
        ) as run:
            self.assertTrue(codex_signed_in("/usr/local/bin/codex"))
        command = run.call_args.args[0]
        self.assertEqual(command, ["/usr/local/bin/codex", "login", "status"])
        self.assertEqual(run.call_args.kwargs["stdin"], subprocess.DEVNULL)

    def test_not_signed_in_when_login_status_fails(self):
        completed = mock.Mock(returncode=1)
        with mock.patch("src.providers.codex.subprocess.run", return_value=completed):
            self.assertFalse(codex_signed_in("codex"))

    def test_not_signed_in_when_cli_missing(self):
        with mock.patch(
            "src.providers.codex.subprocess.run",
            side_effect=FileNotFoundError("no codex"),
        ):
            self.assertFalse(codex_signed_in("codex"))

    def test_codex_home_prefers_env_override(self):
        self.assertEqual(
            codex_home({"CODEX_HOME": "/srv/codex-home"}),
            Path("/srv/codex-home"),
        )
        self.assertEqual(
            codex_home({}),
            Path.home() / ".codex",
        )
        self.assertEqual(
            codex_home({"CODEX_HOME": "  "}),
            Path.home() / ".codex",
        )

    def test_filters_visible_models_in_priority_order(self):
        self.assertEqual(
            filter_codex_models(CACHE_PAYLOAD),
            ["gpt-6-luna", "gpt-5.6-luna"],
        )

    def test_blacklist_filters_case_insensitive_substrings(self):
        self.assertEqual(
            filter_codex_models(CACHE_PAYLOAD, ["Luna"]),
            [],
        )
        self.assertEqual(
            filter_codex_models(CACHE_PAYLOAD, ["gpt-6"]),
            ["gpt-5.6-luna"],
        )

    def test_tolerates_malformed_cache_payloads(self):
        self.assertEqual(filter_codex_models(None), [])
        self.assertEqual(filter_codex_models({"models": "nope"}), [])
        self.assertEqual(
            filter_codex_models(
                {"models": [{"visibility": "list"}, "junk", {"slug": 3}]}
            ),
            [],
        )

    def test_discovers_models_from_cache_file(self):
        with TemporaryDirectory() as directory:
            home = Path(directory)
            (home / "models_cache.json").write_text(
                json.dumps(CACHE_PAYLOAD), encoding="utf-8"
            )
            self.assertEqual(
                discover_codex_models(home, ["terra"]),
                ["gpt-6-luna", "gpt-5.6-luna"],
            )

    def test_missing_cache_raises_runtime_error(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "model cache"):
                discover_codex_models(Path(directory))

    def test_invalid_cache_json_raises_runtime_error(self):
        with TemporaryDirectory() as directory:
            home = Path(directory)
            (home / "models_cache.json").write_text("not json", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "model cache"):
                discover_codex_models(home)


if __name__ == "__main__":
    unittest.main()
