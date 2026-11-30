"""Unit tests for RelevanRetriever. Fake clients only, no network."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.documents import Document

from langchain_relevan import RelevanRetriever
from langchain_relevan import retrievers as mod


# ---------- fakes ----------


class FakeSearch:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def search(self, org_id: str, index_name: str, **kwargs: Any) -> Any:
        self.calls.append({"org_id": org_id, "index_name": index_name, **kwargs})
        return self.result


class FakeOrgs:
    def __init__(self, ids: list[str]) -> None:
        self.ids = ids
        self.calls = 0

    def list(self) -> list[Any]:
        self.calls += 1
        return [SimpleNamespace(id=i, slug=i) for i in self.ids]


class FakeClient:
    def __init__(self, result: Any, org_ids: list[str] | None = None) -> None:
        self.search = FakeSearch(result)
        self.organizations = FakeOrgs(org_ids if org_ids is not None else ["org-1"])


class FakeAsyncSearch(FakeSearch):
    async def search(self, org_id: str, index_name: str, **kwargs: Any) -> Any:  # type: ignore[override]
        return super().search(org_id, index_name, **kwargs)


class FakeAsyncOrgs(FakeOrgs):
    async def list(self) -> list[Any]:  # type: ignore[override]
        return super().list()


class FakeAsyncClient:
    def __init__(self, result: Any, org_ids: list[str] | None = None) -> None:
        self.search = FakeAsyncSearch(result)
        self.organizations = FakeAsyncOrgs(org_ids if org_ids is not None else ["org-1"])


def make(result: Any, **kwargs: Any) -> tuple[RelevanRetriever, FakeClient]:
    client = FakeClient(result)
    return RelevanRetriever(index="wands-bench", client=client, **kwargs), client


# ---------- basic shape ----------


def test_returns_one_document_per_hit_in_order(recorded_search: Any) -> None:
    retriever, _ = make(recorded_search)
    docs = retriever.invoke("turquoise velvet chair")
    assert all(isinstance(d, Document) for d in docs)
    assert [d.id for d in docs] == ["p284", "p1604", "p29651"]
    assert [d.metadata["position"] for d in docs] == [0, 1, 2]


def test_metadata_has_everything_feedback_needs(recorded_search: Any) -> None:
    retriever, _ = make(recorded_search)
    doc = retriever.invoke("turquoise velvet chair")[1]
    md = doc.metadata
    assert md["id"] == "p1604"
    assert md["position"] == 1
    assert md["query_id"] == "Root=1-6b0dd7e1-6e1d940e05e14b6679a89e1c"
    assert md["session_id"] == "81a5dcc2-4ea0-47b7-a4bd-20f70dd90e5f"
    assert md["index"] == "wands-bench"
    assert md["org_id"] == "org-1"
    assert md["explanation"].startswith("Matched:")
    assert "turquoise" in md["matched_terms"]
    assert md["matched_fields"][0] == "features"
    assert md["score"] == pytest.approx(23.897701)


def test_all_hits_share_the_query_id(recorded_search: Any) -> None:
    retriever, _ = make(recorded_search)
    docs = retriever.invoke("q")
    assert len({d.metadata["query_id"] for d in docs}) == 1


def test_title_and_raw_fields_in_metadata(recorded_search: Any) -> None:
    retriever, _ = make(recorded_search)
    doc = retriever.invoke("q")[1]
    assert doc.metadata["title"] == "lenka 27 '' wide velvet wingback chair"
    assert set(doc.metadata["fields"]) == {
        "name", "category", "features", "description", "product_class"
    }


# ---------- page_content ----------


def test_page_content_puts_title_field_first(recorded_search: Any) -> None:
    retriever, _ = make(recorded_search)
    content = retriever.invoke("q")[0].page_content
    lines = content.split("\n")
    assert lines[0].startswith("name: adjustable 360 degree swivel velvet desk chair")
    assert {line.split(":", 1)[0] for line in lines} == {
        "name", "category", "features", "description", "product_class"
    }


def test_content_fields_limits_and_orders_page_content(recorded_search: Any) -> None:
    retriever, _ = make(recorded_search, content_fields=["description", "name", "not_a_field"])
    content = retriever.invoke("q")[2].page_content
    lines = content.split("\n")
    assert len(lines) == 2
    assert lines[0].startswith("description: this is n't your typical office chair")
    assert lines[1].startswith("name: everly quinn ally velvet office chair")


# ---------- request ----------


def test_k_is_sent_as_size(recorded_search: Any) -> None:
    retriever, client = make(recorded_search, k=7)
    retriever.invoke("turquoise velvet chair")
    call = client.search.calls[0]
    assert call["size"] == 7
    assert call["query"] == "turquoise velvet chair"
    assert call["index_name"] == "wands-bench"
    assert "filters" not in call


@pytest.mark.parametrize("bad_k", [0, -1, 101])
def test_k_out_of_range_is_rejected(bad_k: int) -> None:
    with pytest.raises(ValueError):
        RelevanRetriever(index="x", k=bad_k, client=object())


def test_dict_filters_become_sdk_models(recorded_search: Any) -> None:
    from relevan._generated.models.search_filter_type_0 import SearchFilterType0
    from relevan._generated.models.search_filter_type_1 import SearchFilterType1
    from relevan._generated.models.search_range_filter import SearchRangeFilter

    retriever, client = make(
        recorded_search,
        filters=[
            {"field": "product_class", "value": "Office Chairs"},
            {"field": "category", "values": ["a", "b"]},
            {"field": "price", "gte": 10, "lte": 100},
        ],
    )
    retriever.invoke("q")
    sent = client.search.calls[0]["filters"]
    assert isinstance(sent[0], SearchFilterType0) and sent[0].value == "Office Chairs"
    assert isinstance(sent[1], SearchFilterType1) and sent[1].values == ["a", "b"]
    assert isinstance(sent[2], SearchRangeFilter) and sent[2].gte == 10 and sent[2].lte == 100


def test_sdk_filter_objects_pass_through(recorded_search: Any) -> None:
    from relevan._generated.models.search_filter_type_0 import SearchFilterType0

    f = SearchFilterType0(field="product_class", value="Office Chairs")
    retriever, client = make(recorded_search, filters=[f])
    retriever.invoke("q")
    assert client.search.calls[0]["filters"] == [f]


@pytest.mark.parametrize(
    "bad", [{"value": "x"}, {"field": "x"}],
)
def test_bad_dict_filter_raises(recorded_search: Any, bad: dict[str, Any]) -> None:
    retriever, _ = make(recorded_search, filters=[bad])
    with pytest.raises(ValueError):
        retriever.invoke("q")


# ---------- org id ----------


def test_org_id_resolved_once_and_cached(recorded_search: Any) -> None:
    retriever, client = make(recorded_search)
    retriever.invoke("a")
    retriever.invoke("b")
    assert client.organizations.calls == 1
    assert [c["org_id"] for c in client.search.calls] == ["org-1", "org-1"]


def test_explicit_org_id_skips_lookup(recorded_search: Any) -> None:
    retriever, client = make(recorded_search, org_id="postweek")
    retriever.invoke("a")
    assert client.organizations.calls == 0
    assert client.search.calls[0]["org_id"] == "postweek"


def test_no_orgs_raises_clear_error(recorded_search: Any) -> None:
    client = FakeClient(recorded_search, org_ids=[])
    retriever = RelevanRetriever(index="x", client=client)
    with pytest.raises(ValueError, match="no organizations"):
        retriever.invoke("q")


# ---------- empty + async ----------


def test_empty_results_return_empty_list(recorded_search: Any) -> None:
    recorded_search.results = []
    retriever, _ = make(recorded_search)
    assert retriever.invoke("nothing matches this") == []


async def test_async_matches_sync(recorded_search: Any) -> None:
    sync_docs = make(recorded_search)[0].invoke("q")
    aclient = FakeAsyncClient(recorded_search)
    retriever = RelevanRetriever(index="wands-bench", async_client=aclient)
    async_docs = await retriever.ainvoke("q")
    assert [d.id for d in async_docs] == [d.id for d in sync_docs]
    assert [d.page_content for d in async_docs] == [d.page_content for d in sync_docs]
    assert aclient.search.calls[0]["size"] == 4


async def test_async_org_id_cached(recorded_search: Any) -> None:
    aclient = FakeAsyncClient(recorded_search)
    retriever = RelevanRetriever(index="wands-bench", async_client=aclient)
    await retriever.ainvoke("a")
    await retriever.ainvoke("b")
    assert aclient.organizations.calls == 1


# ---------- default client wiring ----------


def test_default_client_sends_integration_header_and_key(
    recorded_search: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake_client(**kwargs: Any) -> FakeClient:
        seen.update(kwargs)
        return FakeClient(recorded_search)

    import relevan

    monkeypatch.setattr(relevan, "Client", fake_client)
    retriever = RelevanRetriever(index="wands-bench", api_key="test-key")
    retriever.invoke("q")
    assert seen["integration"] == mod.INTEGRATION == "langchain-relevan/0.1.0"
    assert seen["api_key"] == "test-key"


def test_api_key_hidden_from_repr_and_dump() -> None:
    retriever = RelevanRetriever(index="x", api_key="super-secret-value", client=object())
    assert "super-secret-value" not in repr(retriever)
    assert "super-secret-value" not in str(retriever.model_dump())
