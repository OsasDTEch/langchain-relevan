"""Build Relevan feedback calls from LangChain Documents.

Pure functions: they read the metadata RelevanRetriever puts on each
Document and return the keyword arguments for the SDK's
``client.beta.send_feedback``. No network here, so they are easy to test.

Relevan's rules (relevan SDK 0.2.1, ``beta.send_feedback``):
- ``click`` and ``llm_judgment`` need an ``object_id``.
- ``search_judgment`` grades a whole search; the API accepts one per
  ``query_id`` and answers a second one with 409.
- Grades are 0 (not useful), 1 (a little useful), 2 (very useful).
- ``description`` is at most 2000 characters; ``results`` at most 100.
"""

from __future__ import annotations

from typing import Any, Iterable, Literal, Mapping, Optional, Sequence, Union

from langchain_core.documents import Document

Source = Literal["production", "eval"]
VALID_GRADES = (0, 1, 2)
MAX_DESCRIPTION = 2000
MAX_JUDGED_RESULTS = 100
_REQUIRED = ("id", "query_id", "position", "index", "org_id")


def _meta(doc: Document) -> Mapping[str, Any]:
    missing = [key for key in _REQUIRED if doc.metadata.get(key) is None]
    if missing:
        raise ValueError(
            f"Document is missing Relevan metadata {missing}. "
            "Pass Documents returned by RelevanRetriever."
        )
    return doc.metadata


def _check_grade(grade: Any) -> int:
    if isinstance(grade, bool) or grade not in VALID_GRADES:
        raise ValueError(f"grade must be 0, 1 or 2, got {grade!r}")
    return int(grade)


def _common(md: Mapping[str, Any], source: Optional[Source],
            description: Optional[str]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"query_id": md["query_id"]}
    if md.get("session_id"):
        kwargs["session_id"] = md["session_id"]
    if source is not None:
        if source not in ("production", "eval"):
            raise ValueError(f"source must be 'production' or 'eval', got {source!r}")
        kwargs["source"] = source
    if description is not None:
        if len(description) > MAX_DESCRIPTION:
            raise ValueError(f"description is over {MAX_DESCRIPTION} characters")
        kwargs["description"] = description
    return kwargs


def _target(md: Mapping[str, Any]) -> tuple[str, str]:
    return md["org_id"], md["index"]


def click_kwargs(doc: Document, *, source: Optional[Source] = None) -> tuple[str, str, dict[str, Any]]:
    """A user or agent opened this result."""
    md = _meta(doc)
    kwargs = _common(md, source, None)
    kwargs.update(action_name="click", object_id=md["id"], position=md["position"])
    return (*_target(md), kwargs)


def judgment_kwargs(
    doc: Document, grade: int, *, source: Optional[Source] = None,
    description: Optional[str] = None,
) -> tuple[str, str, dict[str, Any]]:
    """Grade one result (``llm_judgment``)."""
    md = _meta(doc)
    kwargs = _common(md, source, description)
    kwargs.update(
        action_name="llm_judgment", object_id=md["id"],
        position=md["position"], grade=_check_grade(grade),
    )
    return (*_target(md), kwargs)


def conversion_kwargs(
    doc: Document, label: str, *, source: Optional[Source] = None,
) -> tuple[str, str, dict[str, Any]]:
    """A closing event on this result, for example ``"purchase"``."""
    if not label:
        raise ValueError("label is required for a conversion, for example 'purchase'")
    md = _meta(doc)
    kwargs = _common(md, source, None)
    kwargs.update(action_name="conversion", object_id=md["id"],
                  position=md["position"], label=label)
    return (*_target(md), kwargs)


def search_judgment_kwargs(
    docs: Sequence[Document],
    grades: Union[Sequence[int], Mapping[str, int]],
    *,
    grade: Optional[int] = None,
    source: Optional[Source] = None,
    description: Optional[str] = None,
) -> tuple[str, str, dict[str, Any]]:
    """Grade a whole search (``search_judgment``). Send once per query.

    ``grades`` is either one grade per doc, in order, or a dict of doc id to
    grade (docs left out are not graded). ``grade`` optionally grades the
    search as a whole.
    """
    if not docs:
        raise ValueError("docs is empty")
    metas = [_meta(d) for d in docs]
    query_ids = {md["query_id"] for md in metas}
    if len(query_ids) != 1:
        raise ValueError("All docs in a search_judgment must come from the same search (query_id)")
    targets = {_target(md) for md in metas}
    if len(targets) != 1:
        raise ValueError("All docs in a search_judgment must come from the same index")

    pairs: Iterable[tuple[Mapping[str, Any], int]]
    if isinstance(grades, Mapping):
        known = {md["id"] for md in metas}
        unknown = set(grades) - known
        if unknown:
            raise ValueError(f"grades has ids not in docs: {sorted(unknown)}")
        pairs = [(md, grades[md["id"]]) for md in metas if md["id"] in grades]
    else:
        if len(grades) != len(docs):
            raise ValueError(f"got {len(grades)} grades for {len(docs)} docs")
        pairs = list(zip(metas, grades))

    results = [
        {"object_id": md["id"], "grade": _check_grade(g), "position": md["position"]}
        for md, g in pairs
    ]
    if not results:
        raise ValueError("No results to grade")
    if len(results) > MAX_JUDGED_RESULTS:
        raise ValueError(f"At most {MAX_JUDGED_RESULTS} graded results per search_judgment")

    kwargs = _common(metas[0], source, description)
    kwargs.update(action_name="search_judgment", results=results)
    if grade is not None:
        kwargs["grade"] = _check_grade(grade)
    return (*targets.pop(), kwargs)
