"""close / aclose / context managers. Fake clients only, no network."""

from __future__ import annotations

from typing import Any

import pytest

from langchain_relevan import RelevanRetriever


class Closable:
    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


class AsyncClosable:
    def __init__(self) -> None:
        self.closed = 0

    async def aclose(self) -> None:
        self.closed += 1


def test_built_client_is_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    import relevan

    made = Closable()
    monkeypatch.setattr(relevan, "Client", lambda **kw: made)
    r = RelevanRetriever(index="x", api_key="k")
    r._get_client()
    r.close()
    r.close()  # second close is a no-op
    assert made.closed == 1
    assert r.client is None


def test_passed_in_client_is_left_open() -> None:
    mine = Closable()
    r = RelevanRetriever(index="x", client=mine)
    r.close()
    assert mine.closed == 0
    assert r.client is mine


def test_context_manager_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    import relevan

    made = Closable()
    monkeypatch.setattr(relevan, "Client", lambda **kw: made)
    with RelevanRetriever(index="x", api_key="k") as r:
        r._get_client()
    assert made.closed == 1


def test_never_used_retriever_closes_cleanly() -> None:
    with RelevanRetriever(index="x", api_key="k"):
        pass


async def test_async_context_manager_closes_both(monkeypatch: pytest.MonkeyPatch) -> None:
    import relevan

    sync_made, async_made = Closable(), AsyncClosable()
    monkeypatch.setattr(relevan, "Client", lambda **kw: sync_made)
    monkeypatch.setattr(relevan, "AsyncClient", lambda **kw: async_made)
    async with RelevanRetriever(index="x", api_key="k") as r:
        r._get_client()
        r._get_async_client()
    assert sync_made.closed == 1
    assert async_made.closed == 1


async def test_passed_in_async_client_is_left_open() -> None:
    mine: Any = AsyncClosable()
    r = RelevanRetriever(index="x", async_client=mine)
    await r.aclose()
    assert mine.closed == 0
