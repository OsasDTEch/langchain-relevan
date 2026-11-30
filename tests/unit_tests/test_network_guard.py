"""The unit-test network guard: blocks outside hosts, allows loopback."""

from __future__ import annotations

import socket

import pytest

from langchain_relevan import RelevanRetriever


def test_guard_blocks_outside_host() -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="not allowed"):
            s.connect(("203.0.113.1", 443))
    finally:
        s.close()


def test_guard_allows_loopback() -> None:
    # Same pattern Windows asyncio uses for its self-pipe.
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        client.connect(server.getsockname())
    finally:
        client.close()
        server.close()


def test_real_client_cannot_reach_relevan() -> None:
    retriever = RelevanRetriever(index="x", api_key="fake", org_id="o")
    with pytest.raises(Exception):
        retriever.invoke("q")
