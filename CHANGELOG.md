# Changelog

## 0.1.0

First release.

- `RelevanRetriever`, a LangChain retriever over Relevan search. Documents
  come back with Relevan's score, explanation, matched fields and terms, and
  the ids feedback needs (`query_id`, `session_id`).
- Feedback methods on the retriever: `send_click`, `send_judgment`,
  `send_conversion`, `send_search_judgment`, each with an async twin
  (`asend_*`), backed by Relevan's beta feedback endpoint.
- Search filters: exact match, any-of and range, passed as plain dicts.
- Sync and async clients, context-manager cleanup, `k` up to 100.
- Unit tests run with no network; live tests behind `pytest -m integration`.
