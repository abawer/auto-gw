from __future__ import annotations

LOOPBACK_PREFIXES = ("127.", "::1")
MAX_VISIBLE_TEXT = 2000


def is_loopback(address: str) -> bool:
    """True when the peer is the local host (MCP child, not a LAN client)."""
    return any(
        address == prefix or address.startswith(prefix) for prefix in LOOPBACK_PREFIXES
    )


def handle_bridge_call(
    server: object, payload: dict[str, object], client_address: object
) -> tuple[int, dict[str, object]]:
    """Serve one blocking MCP tools/call painted as a loopback JSON request."""
    peer = client_address[0] if client_address else ""
    registry = getattr(server, "tool_bridge", None)
    if not is_loopback(peer) or registry is None:
        return 403, _error("bridge endpoint is unavailable")
    result = registry.answer(
        payload.get("session"),
        payload.get("token"),
        payload.get("name"),
        payload.get("arguments"),
        peer=peer,
    )
    return 200, result


def _error(text: str) -> dict[str, object]:
    return {
        "content": [{"type": "text", "text": text[:MAX_VISIBLE_TEXT]}],
        "isError": True,
    }
