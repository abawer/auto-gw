import os
import unittest
from unittest import mock

from src.gateway import serve


class ServeTests(unittest.TestCase):
    def test_create_server_uses_environment_settings(self):
        summary = {
            "configs": [
                {"name": "p1", "baseUrl": "http://127.0.0.1:1/v1", "model": "m1"}
            ],
            "errors": {},
            "attempted": ["opencode"],
            "providers": 1,
            "models": 1,
            "added": 1,
            "removed": 0,
        }
        with (
            mock.patch.dict(
                os.environ,
                {
                    "PORT": "0",
                    "GATEWAY_HOST": "127.0.0.1",
                    "GATEWAY_MODELS": "auto,extra",
                    "GATEWAY_STATE_DB": ":memory:",
                },
            ),
            mock.patch(
                "src.gateway.fallback_server.run_discovery",
                return_value=summary,
            ),
        ):
            server = serve.create_server()
        try:
            assert server.server_address[0] == "127.0.0.1"
            assert server.models == ["auto", "extra"]
            assert server._discovery_scheduler is not None
        finally:
            server.server_close()

    def test_main_runs_the_configured_server(self):
        fake_server = mock.Mock(server_address=("127.0.0.1", 8790))

        with mock.patch("src.gateway.serve.create_server", return_value=fake_server):
            assert serve.main() == 0

        fake_server.serve_forever.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
