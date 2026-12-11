class GatewayRequestError(Exception):
    """Request rejected before any provider is contacted."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
