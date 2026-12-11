import os
import unittest
from unittest import mock

from src.gateway import serve


class ServeTests(unittest.TestCase):
    def test_create_server_uses_environment_settings(self):
        with mock.patch.dict(
            os.environ,
            {
                "PORT": "0",
                "GATEWAY_HOST": "127.0.0.1",
                "GATEWAY_MODELS": "auto,extra",
            },
        ):
            with mock.patch(
                "src.gateway.serve.configured_providers",
                return_value=[
                    {"name": "p1", "baseUrl": "http://127.0.0.1:1/v1", "model": "m1"}
                ],
            ):
                server = serve.create_server()
        try:
            self.assertEqual(server.server_address[0], "127.0.0.1")
            self.assertEqual(server.models, ["auto", "extra"])
        finally:
            server.server_close()

    def test_main_runs_the_configured_server(self):
        fake_server = mock.Mock(server_address=("127.0.0.1", 8790))

        with mock.patch("src.gateway.serve.create_server", return_value=fake_server):
            self.assertEqual(serve.main(), 0)

        fake_server.serve_forever.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
