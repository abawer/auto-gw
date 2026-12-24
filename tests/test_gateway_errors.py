import unittest

from src.gateway.gateway_errors import GatewayRequestError


class GatewayRequestErrorTests(unittest.TestCase):
    def test_carries_status_and_message(self):
        error = GatewayRequestError(413, "Request too large")

        assert error.status == 413
        assert str(error) == "Request too large"

    def test_is_an_exception(self):
        assert issubclass(GatewayRequestError, Exception)


if __name__ == "__main__":
    unittest.main()
