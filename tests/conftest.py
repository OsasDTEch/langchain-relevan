"""Shared test setup. Unit tests must never touch the network."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Live tests run only when asked for with -m integration."""
    if "integration" in (config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(reason="live test: run with  pytest -m integration")
    for item in items:
        if item.get_closest_marker("integration"):
            item.add_marker(skip)


_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def _is_loopback(address: Any) -> bool:
    host = address[0] if isinstance(address, tuple) and address else address
    return isinstance(host, str) and host in _LOOPBACK


@pytest.fixture(autouse=True)
def _no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any unit test that tries to reach a non-local host.

    Loopback stays allowed: on Windows, asyncio's event loop connects a socket
    to 127.0.0.1 to build its internal self-pipe.
    """
    if request.node.get_closest_marker("integration"):
        return

    real_connect = socket.socket.connect
    real_create_connection = socket.create_connection

    def guarded_connect(self: socket.socket, address: Any) -> Any:
        if _is_loopback(address):
            return real_connect(self, address)
        raise RuntimeError(f"Network access is not allowed in unit tests: {address!r}")

    def guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
        if _is_loopback(address):
            return real_create_connection(address, *args, **kwargs)
        raise RuntimeError(f"Network access is not allowed in unit tests: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)


@pytest.fixture
def recorded_search() -> Any:
    """Real Relevan response for 'turquoise velvet chair' on wands-bench, size 3.

    Recorded 30 Nov 2026 with relevan SDK 0.2.1, parsed by the SDK's own model.
    """
    from relevan._generated.models.search_result import SearchResult

    data = json.loads((FIXTURES / "search_wands_turquoise_velvet_chair.json").read_text("utf-8"))
    return SearchResult.from_dict(data)
