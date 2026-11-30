"""Unit tests for the feedback helpers. Fake clients only, no network."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
from langchain_core.documents import Document

from langchain_relevan import RelevanRetriever
from langchain_relevan import feedback as fb

QID = "Root=1-6b0dd7e1-6e1d940e05e14b6679a89e1c"
SID = "81a5dcc2-4ea0-47b7-a4bd-20f70dd90e5f"


# ---------- fakes ----------


class FakeBeta:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def send_feedback(self, org_id: str, index_name: str, **kwargs: Any) -> str:
        self.calls.append({"org_id": org_id, "index_name": index_name, **kwargs})
        return "ok"


class FakeAsyncBeta(FakeBeta):
    async def send_feedback(self, org_id: str, index_name: str, **kwargs: Any) -> str:  # type: ignore[override]
        return super().send_feedback(org_id, index_name, **kwargs)


class FakeSearch:
    def __init__(self, result: Any) -> None:
        self.result = result

    def search(self, *args: Any, **kwargs: Any) -> Any:
        return self.result


class FakeClient:
    def __init__(self, result: Any) -> None:
        self.search = FakeSearch(result)
        self.beta = FakeBeta()
        self.organizations = type("O", (), {"list": lambda self: [type("Org", (), {"id": "org-1"})()]})()


@pytest.fixture
def setup(recorded_search: Any) -> tuple[RelevanRetriever, FakeClient, list[Document]]:
    client = FakeClient(recorded_search)
    retriever = RelevanRetriever(index="wands-bench", client=client)
    docs = retriever.invoke("turquoise velvet chair")
    return retriever, client, docs


def assert_sdk_accepts(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Check kwargs match the real SDK signature and build a valid request body."""
    from relevan.resources.beta import Beta, _feedback_request
    from relevan._generated.types import UNSET

    sig = inspect.signature(Beta.send_feedback)
    bound = sig.bind(None, "org-1", "wands-bench", **kwargs)  # raises on unknown kwarg
    args = {name: bound.arguments.get(name, UNSET) for name in list(sig.parameters)[3:]}
    return _feedback_request(**args).to_dict()


# ---------- click ----------


def test_click_sends_ids_from_metadata(setup: Any) -> None:
    retriever, client, docs = setup
    assert retriever.send_click(docs[1]) == "ok"
    call = client.beta.calls[0]
    assert call == {
        "org_id": "org-1", "index_name": "wands-bench", "action_name": "click",
        "query_id": QID, "session_id": SID, "object_id": "p1604", "position": 1,
    }


def test_click_payload_is_valid_for_the_sdk(setup: Any) -> None:
    _, _, docs = setup
    _, _, kwargs = fb.click_kwargs(docs[1], source="eval")
    body = assert_sdk_accepts(kwargs)
    assert body["actionName"] == "click"
    assert body["queryId"] == QID
    assert body["objectId"] == "p1604"
    assert body["position"] == 1
    assert body["source"] == "eval"


# ---------- judgment ----------


@pytest.mark.parametrize("grade", [0, 1, 2])
def test_judgment_sends_grade(setup: Any, grade: int) -> None:
    retriever, client, docs = setup
    retriever.send_judgment(docs[0], grade, description="wanted turquoise, got pink")
    call = client.beta.calls[0]
    assert call["action_name"] == "llm_judgment"
    assert call["object_id"] == "p284"
    assert call["position"] == 0
    assert call["grade"] == grade
    assert call["description"] == "wanted turquoise, got pink"
    assert_sdk_accepts({k: v for k, v in call.items() if k not in ("org_id", "index_name")})


@pytest.mark.parametrize("bad", [3, -1, 1.5, "2", True, None])
def test_judgment_rejects_bad_grade(setup: Any, bad: Any) -> None:
    retriever, client, docs = setup
    with pytest.raises(ValueError, match="grade"):
        retriever.send_judgment(docs[0], bad)
    assert client.beta.calls == []


def test_description_over_limit_rejected(setup: Any) -> None:
    retriever, _, docs = setup
    with pytest.raises(ValueError, match="2000"):
        retriever.send_judgment(docs[0], 1, description="x" * 2001)


def test_bad_source_rejected(setup: Any) -> None:
    retriever, _, docs = setup
    with pytest.raises(ValueError, match="source"):
        retriever.send_click(docs[0], source="staging")  # type: ignore[arg-type]


# ---------- conversion ----------


def test_conversion_sends_label(setup: Any) -> None:
    retriever, client, docs = setup
    retriever.send_conversion(docs[2], "purchase")
    call = client.beta.calls[0]
    assert call["action_name"] == "conversion"
    assert call["label"] == "purchase"
    assert call["object_id"] == "p29651"
    assert_sdk_accepts({k: v for k, v in call.items() if k not in ("org_id", "index_name")})


def test_conversion_needs_label(setup: Any) -> None:
    retriever, _, docs = setup
    with pytest.raises(ValueError, match="label"):
        retriever.send_conversion(docs[0], "")


# ---------- search judgment ----------


def test_search_judgment_with_list_of_grades(setup: Any) -> None:
    retriever, client, docs = setup
    retriever.send_search_judgment(docs, [0, 2, 2], grade=1, source="eval")
    call = client.beta.calls[0]
    assert call["action_name"] == "search_judgment"
    assert call["query_id"] == QID
    assert call["grade"] == 1
    assert call["source"] == "eval"
    assert call["results"] == [
        {"object_id": "p284", "grade": 0, "position": 0},
        {"object_id": "p1604", "grade": 2, "position": 1},
        {"object_id": "p29651", "grade": 2, "position": 2},
    ]
    body = assert_sdk_accepts({k: v for k, v in call.items() if k not in ("org_id", "index_name")})
    assert body["results"][1] == {"objectId": "p1604", "grade": 2, "position": 1}


def test_search_judgment_with_dict_grades_only_some_docs(setup: Any) -> None:
    retriever, client, docs = setup
    retriever.send_search_judgment(docs, {"p29651": 2})
    assert client.beta.calls[0]["results"] == [
        {"object_id": "p29651", "grade": 2, "position": 2}
    ]
    assert "grade" not in client.beta.calls[0]


def test_search_judgment_wrong_grade_count(setup: Any) -> None:
    retriever, _, docs = setup
    with pytest.raises(ValueError, match="3 docs"):
        retriever.send_search_judgment(docs, [1, 2])


def test_search_judgment_unknown_id(setup: Any) -> None:
    retriever, _, docs = setup
    with pytest.raises(ValueError, match="not in docs"):
        retriever.send_search_judgment(docs, {"p999": 1})


def test_search_judgment_rejects_mixed_searches(setup: Any) -> None:
    retriever, _, docs = setup
    other = Document(page_content="x", metadata={**docs[0].metadata, "query_id": "other"})
    with pytest.raises(ValueError, match="same search"):
        retriever.send_search_judgment([docs[0], other], [1, 1])


def test_search_judgment_empty(setup: Any) -> None:
    retriever, _, _ = setup
    with pytest.raises(ValueError, match="empty"):
        retriever.send_search_judgment([], [])


# ---------- doc checks ----------


def test_plain_document_gives_clear_error(setup: Any) -> None:
    retriever, client, _ = setup
    with pytest.raises(ValueError, match="RelevanRetriever"):
        retriever.send_click(Document(page_content="not from relevan"))
    assert client.beta.calls == []


def test_org_and_index_come_from_the_doc(setup: Any) -> None:
    retriever, client, docs = setup
    moved = Document(
        page_content="x",
        metadata={**docs[0].metadata, "index": "store-test", "org_id": "postweek"},
    )
    retriever.send_click(moved)
    assert client.beta.calls[0]["org_id"] == "postweek"
    assert client.beta.calls[0]["index_name"] == "store-test"


# ---------- async ----------


async def test_async_feedback_methods(setup: Any) -> None:
    _, _, docs = setup
    aclient = type("A", (), {})()
    aclient.beta = FakeAsyncBeta()
    retriever = RelevanRetriever(index="wands-bench", async_client=aclient)
    await retriever.asend_click(docs[0])
    await retriever.asend_judgment(docs[1], 2)
    await retriever.asend_conversion(docs[2], "purchase")
    await retriever.asend_search_judgment(docs, [0, 2, 2])
    actions = [c["action_name"] for c in aclient.beta.calls]
    assert actions == ["click", "llm_judgment", "conversion", "search_judgment"]
