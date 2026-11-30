"""Live tests against api.relevan.dev.

Run only on purpose:
    pytest -m integration

Needs RELEVAN_API_KEY. Index defaults to "wands-bench"; override with
RELEVAN_TEST_INDEX. All feedback is sent with source="eval".
About 10 requests in total (free tier allows 60 per minute).
"""

from __future__ import annotations

import os
import warnings

import pytest
from langchain_core.documents import Document

from langchain_relevan import RelevanRetriever

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not os.environ.get("RELEVAN_API_KEY"), reason="RELEVAN_API_KEY not set"),
    pytest.mark.filterwarnings("ignore::relevan.RelevanBetaWarning"),
]

INDEX = os.environ.get("RELEVAN_TEST_INDEX", "wands-bench")
QUERY = "turquoise velvet chair"


@pytest.fixture(scope="module")
def retriever():
    with RelevanRetriever(index=INDEX, k=3) as r:
        yield r


@pytest.fixture(scope="module")
def docs(retriever: RelevanRetriever) -> list[Document]:
    return retriever.invoke(QUERY)


def test_search_returns_documents_with_content(docs: list[Document]) -> None:
    assert 1 <= len(docs) <= 3
    for pos, d in enumerate(docs):
        assert d.page_content.strip()
        assert d.id == d.metadata["id"]
        assert d.metadata["position"] == pos
        assert d.metadata["index"] == INDEX
        assert d.metadata["fields"]


def test_all_docs_share_one_query_id(docs: list[Document]) -> None:
    qids = {d.metadata["query_id"] for d in docs}
    assert len(qids) == 1 and next(iter(qids))


def test_explanations_present(docs: list[Document]) -> None:
    assert all(d.metadata["explanation"] for d in docs)


def test_k_is_respected(retriever: RelevanRetriever) -> None:
    with RelevanRetriever(index=INDEX, k=1, org_id=retriever._get_org_id()) as r:
        assert len(r.invoke(QUERY)) == 1


def test_filter_narrows_results(retriever: RelevanRetriever) -> None:
    client = retriever._get_client()
    org = retriever._get_org_id()
    values = client.search.filter_values(org, INDEX, size=1)
    fields = values.fields.additional_properties
    candidates = [(name, fv.values[0].value) for name, fv in fields.items() if fv.values]
    if not candidates:
        pytest.skip(f"index {INDEX} has no filterable text fields")
    field, value = candidates[0]
    with RelevanRetriever(
        index=INDEX, k=5, org_id=org, filters=[{"field": field, "value": value}]
    ) as r:
        hits = r.invoke("chair")
    for d in hits:
        assert d.metadata["fields"].get(field) == value, (field, value, d.id)


async def test_async_search_matches_sync(docs: list[Document]) -> None:
    async with RelevanRetriever(index=INDEX, k=3) as r:
        adocs = await r.ainvoke(QUERY)
    assert {d.id for d in adocs} == {d.id for d in docs}


def test_click_feedback_accepted(retriever: RelevanRetriever, docs: list[Document]) -> None:
    resp = retriever.send_click(docs[0], source="eval")
    assert "accepted" in resp.message.lower()


def test_conversion_feedback_accepted(retriever: RelevanRetriever, docs: list[Document]) -> None:
    resp = retriever.send_conversion(docs[0], "integration-test", source="eval")
    assert "accepted" in resp.message.lower()


def test_judgment_feedback_accepted(retriever: RelevanRetriever, docs: list[Document]) -> None:
    resp = retriever.send_judgment(docs[0], 1, source="eval",
                                   description="langchain-relevan integration test")
    assert "accepted" in resp.message.lower()


def test_search_judgment_accepted(retriever: RelevanRetriever, docs: list[Document]) -> None:
    grades = [2 if "turquoise" in d.page_content.lower() else 0 for d in docs]
    resp = retriever.send_search_judgment(docs, grades, source="eval")
    assert "accepted" in resp.message.lower()
