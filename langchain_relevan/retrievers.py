"""Relevan retriever for LangChain.

Relevan search returns each hit's full document, so this retriever builds
``page_content`` straight from the hit with no second fetch (verified with a
real call on 30 Nov 2026, relevan SDK 0.2.1).

Every Document carries ``query_id``, ``position``, ``id`` and ``explanation``
in its metadata, which is what Relevan's feedback endpoint needs.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Union

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field, PrivateAttr, SecretStr, field_validator

from langchain_relevan import feedback as fb
from langchain_relevan.feedback import Source

INTEGRATION = "langchain-relevan/0.1.0"
MAX_K = 100  # Relevan's max `size` per search.


def _to_sdk_filter(f: Any) -> Any:
    """Turn a plain dict into the SDK's filter model. SDK objects pass through.

    Accepted dict shapes:
      {"field": "category", "value": "Office Chairs"}          exact match
      {"field": "category", "values": ["a", "b"]}               any of
      {"field": "price", "gte": 10, "lte": 100}                 range
    """
    if not isinstance(f, dict):
        return f
    from relevan._generated.models.search_filter_type_0 import SearchFilterType0
    from relevan._generated.models.search_filter_type_1 import SearchFilterType1
    from relevan._generated.models.search_range_filter import SearchRangeFilter

    if "field" not in f:
        raise ValueError(f"Filter needs a 'field' key: {f!r}")
    if "gte" in f or "lte" in f:
        return SearchRangeFilter.from_dict(f)
    if "values" in f:
        return SearchFilterType1.from_dict(f)
    if "value" in f:
        return SearchFilterType0.from_dict(f)
    raise ValueError(f"Filter needs 'value', 'values', or 'gte'/'lte': {f!r}")


class RelevanRetriever(BaseRetriever):
    """Retrieve documents from a Relevan index.

    Example:
        .. code-block:: python

            from langchain_relevan import RelevanRetriever

            retriever = RelevanRetriever(index="products", k=5)
            docs = retriever.invoke("turquoise velvet chair")
            docs[0].metadata["explanation"]

    The API key is read from the ``RELEVAN_API_KEY`` environment variable
    unless ``api_key`` is given.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: str
    """Name of the Relevan index to search."""
    k: int = 4
    """Number of documents to return (1 to 100)."""
    filters: Optional[list[Any]] = None
    """Filters, ANDed together. Plain dicts or the SDK's filter models."""
    org_id: Optional[str] = None
    """Organization id or slug. Looked up once and cached when not given."""
    content_fields: Optional[list[str]] = None
    """Document fields to put in ``page_content``, in order. Default: the
    index's title field first, then every other field."""
    api_key: Optional[SecretStr] = Field(default=None, repr=False)
    """Relevan API key. Defaults to the ``RELEVAN_API_KEY`` environment variable."""
    client: Any = Field(default=None, exclude=True, repr=False)
    """A ready ``relevan.Client``. Built on first use when not given."""
    async_client: Any = Field(default=None, exclude=True, repr=False)
    """A ready ``relevan.AsyncClient``. Built on first use when not given."""

    _resolved_org_id: Optional[str] = PrivateAttr(default=None)
    _owns_client: bool = PrivateAttr(default=False)
    _owns_async_client: bool = PrivateAttr(default=False)

    @field_validator("k")
    @classmethod
    def _check_k(cls, v: int) -> int:
        if not 1 <= v <= MAX_K:
            raise ValueError(f"k must be between 1 and {MAX_K}, got {v}")
        return v

    # ---------- clients ----------

    def _key(self) -> Optional[str]:
        return self.api_key.get_secret_value() if self.api_key else None

    def _get_client(self) -> Any:
        if self.client is None:
            from relevan import Client

            self.client = Client(api_key=self._key(), integration=INTEGRATION)
            self._owns_client = True
        return self.client

    def _get_async_client(self) -> Any:
        if self.async_client is None:
            from relevan import AsyncClient

            self.async_client = AsyncClient(api_key=self._key(), integration=INTEGRATION)
            self._owns_async_client = True
        return self.async_client

    # ---------- cleanup ----------
    #
    # Only clients this retriever built are closed. A client you passed in
    # stays yours to close.

    def close(self) -> None:
        """Close the HTTP connection of the sync client this retriever built."""
        if self._owns_client and self.client is not None:
            self.client.close()
            self.client = None
            self._owns_client = False

    async def aclose(self) -> None:
        """Close every client this retriever built, sync and async."""
        if self._owns_async_client and self.async_client is not None:
            await self.async_client.aclose()
            self.async_client = None
            self._owns_async_client = False
        self.close()

    def __enter__(self) -> "RelevanRetriever":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    async def __aenter__(self) -> "RelevanRetriever":
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    # ---------- org id ----------

    def _org_from_list(self, orgs: list[Any]) -> str:
        if not orgs:
            raise ValueError("This Relevan API key has no organizations.")
        return orgs[0].id

    def _get_org_id(self) -> str:
        if self.org_id:
            return self.org_id
        if self._resolved_org_id is None:
            self._resolved_org_id = self._org_from_list(
                self._get_client().organizations.list()
            )
        return self._resolved_org_id

    async def _aget_org_id(self) -> str:
        if self.org_id:
            return self.org_id
        if self._resolved_org_id is None:
            orgs = await self._get_async_client().organizations.list()
            self._resolved_org_id = self._org_from_list(orgs)
        return self._resolved_org_id

    # ---------- search ----------

    def _search_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"size": self.k}
        if self.filters:
            kwargs["filters"] = [_to_sdk_filter(f) for f in self.filters]
        return kwargs

    def _page_content(self, fields: dict[str, Any], title_field: Optional[str]) -> str:
        if self.content_fields is not None:
            keys = [f for f in self.content_fields if f in fields]
        else:
            keys = list(fields)
            if title_field and title_field in fields:
                keys.remove(title_field)
                keys.insert(0, title_field)
        return "\n".join(f"{key}: {fields[key]}" for key in keys)

    def _to_documents(self, result: Any, org_id: str) -> list[Document]:
        ctx = result.search_context
        title_field = getattr(ctx, "title_field", None)
        docs: list[Document] = []
        for position, hit in enumerate(result.results):
            fields = hit.document.to_dict()
            metadata: dict[str, Any] = {
                "id": hit.id,
                "score": hit.score,
                "position": position,
                "explanation": hit.explanation,
                "matched_fields": list(hit.matched_fields),
                "matched_terms": list(hit.matched_terms),
                "query_id": ctx.query_id,
                "session_id": ctx.session_id,
                "index": self.index,
                "org_id": org_id,
                "fields": fields,
            }
            if title_field and title_field in fields:
                metadata["title"] = fields[title_field]
            docs.append(
                Document(
                    id=hit.id,
                    page_content=self._page_content(fields, title_field),
                    metadata=metadata,
                )
            )
        return docs

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        org_id = self._get_org_id()
        result = self._get_client().search.search(
            org_id, self.index, query=query, **self._search_kwargs()
        )
        return self._to_documents(result, org_id)

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        org_id = await self._aget_org_id()
        result = await self._get_async_client().search.search(
            org_id, self.index, query=query, **self._search_kwargs()
        )
        return self._to_documents(result, org_id)

    # ---------- feedback (Relevan beta endpoint) ----------
    #
    # Each call goes to client.beta.send_feedback, which emits a
    # relevan.RelevanBetaWarning: the endpoint's contract may change.
    # org_id and index are read from the Document, so docs from any
    # RelevanRetriever can be sent through this one's client.

    def send_click(self, doc: Document, *, source: Optional[Source] = None) -> Any:
        """Report that a user or agent opened this result."""
        org, index, kwargs = fb.click_kwargs(doc, source=source)
        return self._get_client().beta.send_feedback(org, index, **kwargs)

    def send_judgment(
        self, doc: Document, grade: int, *, source: Optional[Source] = None,
        description: Optional[str] = None,
    ) -> Any:
        """Grade one result: 0 not useful, 1 a little useful, 2 very useful."""
        org, index, kwargs = fb.judgment_kwargs(
            doc, grade, source=source, description=description
        )
        return self._get_client().beta.send_feedback(org, index, **kwargs)

    def send_conversion(
        self, doc: Document, label: str, *, source: Optional[Source] = None
    ) -> Any:
        """Report a closing event on this result, for example ``"purchase"``."""
        org, index, kwargs = fb.conversion_kwargs(doc, label, source=source)
        return self._get_client().beta.send_feedback(org, index, **kwargs)

    def send_search_judgment(
        self, docs: Sequence[Document], grades: Union[Sequence[int], Mapping[str, int]],
        *, grade: Optional[int] = None, source: Optional[Source] = None,
        description: Optional[str] = None,
    ) -> Any:
        """Grade a whole search. Relevan accepts one per query; a second gets 409."""
        org, index, kwargs = fb.search_judgment_kwargs(
            docs, grades, grade=grade, source=source, description=description
        )
        return self._get_client().beta.send_feedback(org, index, **kwargs)

    async def asend_click(self, doc: Document, *, source: Optional[Source] = None) -> Any:
        org, index, kwargs = fb.click_kwargs(doc, source=source)
        return await self._get_async_client().beta.send_feedback(org, index, **kwargs)

    async def asend_judgment(
        self, doc: Document, grade: int, *, source: Optional[Source] = None,
        description: Optional[str] = None,
    ) -> Any:
        org, index, kwargs = fb.judgment_kwargs(
            doc, grade, source=source, description=description
        )
        return await self._get_async_client().beta.send_feedback(org, index, **kwargs)

    async def asend_conversion(
        self, doc: Document, label: str, *, source: Optional[Source] = None
    ) -> Any:
        org, index, kwargs = fb.conversion_kwargs(doc, label, source=source)
        return await self._get_async_client().beta.send_feedback(org, index, **kwargs)

    async def asend_search_judgment(
        self, docs: Sequence[Document], grades: Union[Sequence[int], Mapping[str, int]],
        *, grade: Optional[int] = None, source: Optional[Source] = None,
        description: Optional[str] = None,
    ) -> Any:
        org, index, kwargs = fb.search_judgment_kwargs(
            docs, grades, grade=grade, source=source, description=description
        )
        return await self._get_async_client().beta.send_feedback(org, index, **kwargs)
