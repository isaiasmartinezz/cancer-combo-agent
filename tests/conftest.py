import socket

import pytest


@pytest.fixture(autouse=True)
def _block_network(request, monkeypatch):
    """Tests run offline. A test that needs the internet must be marked `network`."""
    if request.node.get_closest_marker("network"):
        return

    def blocked(*args, **kwargs):
        raise RuntimeError("network access is blocked in tests")

    # Windows builds an asyncio loop with a localhost socketpair. That is not a network call.
    connect = socket.socket.connect

    def connect_loopback_only(self, address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) and address else None
        if host in ("127.0.0.1", "::1", "localhost"):
            return connect(self, address, *args, **kwargs)
        raise RuntimeError("network access is blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", connect_loopback_only)
    monkeypatch.setattr(socket, "create_connection", blocked)
