# Using langchain-relevan

A short guide to searching a Relevan index from LangChain and sending
feedback on the results.

## Install

```bash
pip install -U langchain-relevan
```

Set your API key before use. Get one from the Relevan console:

```bash
export RELEVAN_API_KEY="..."          # macOS / Linux
$env:RELEVAN_API_KEY = "..."          # Windows PowerShell
```

You can also pass `api_key=` to the retriever instead of using the
environment variable.

## Quick start

```python
from langchain_relevan import RelevanRetriever

retriever = RelevanRetriever(index="products", k=5)

docs = retriever.invoke("turquoise velvet chair")

for doc in docs:
    print(doc.metadata["title"], doc.metadata["score"])
    print(doc.metadata["explanation"])   # why Relevan matched it
```

`index` is the Relevan index to search. `k` is the number of results
(1 to 100). Each result is a LangChain `Document` whose `page_content` is
the document's fields, title first, and whose metadata carries Relevan's
score, explanation, matched fields and terms, plus the ids needed for
feedback (`query_id`, `session_id`, `id`, `position`).

Filters are passed as plain dicts and ANDed together:

```python
retriever = RelevanRetriever(
    index="products",
    filters=[
        {"field": "category", "value": "Accent Chairs"},       # exact match
        {"field": "color", "values": ["blue", "turquoise"]},  # any of
        {"field": "price", "gte": 100, "lte": 400},           # range
    ],
)
```

The retriever is a normal LangChain runnable, so it composes with `|`.
A minimal chain that just shows the retrieved context:

```python
from langchain_core.runnables import RunnableLambda

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

chain = retriever | RunnableLambda(format_docs)
print(chain.invoke("turquoise velvet chair"))
```

To add an LLM step, put any LangChain chat model after a prompt that uses
the formatted context, as in the README's chain example.

## Feedback

Feedback is the part that teaches Relevan. Every method takes Documents
that came out of a `RelevanRetriever`, so the ids are already there.

```python
docs = retriever.invoke("turquoise velvet chair")

retriever.send_click(docs[1])                     # a user opened this result
retriever.send_judgment(docs[0], 2)               # grade one result: 0, 1 or 2
retriever.send_conversion(docs[1], "purchase")    # a closing event
retriever.send_search_judgment(docs, [2, 1, 0])   # grade the whole search
```

Grades are 0 (not useful), 1 (a little useful), 2 (very useful).
`send_judgment` and `send_search_judgment` accept a `description`
(up to 2000 characters) explaining what was wanted.

Things to know:

- Relevan accepts one `send_search_judgment` per search; a second for the
  same `query_id` returns 409.
- Pass `source="eval"` for test suites and benchmarks so Relevan can tell
  that traffic apart from real users. Default is production.
- Feedback goes to Relevan's beta endpoint and the SDK raises a
  `RelevanBetaWarning` on each call. To silence it:

```python
import warnings
from relevan import RelevanBetaWarning

warnings.filterwarnings("ignore", category=RelevanBetaWarning)
```

## Async

Every search and feedback method has an async twin. Use `ainvoke` for
search and `asend_*` for feedback, and close the client with `aclose()` or
an `async with` block:

```python
async with RelevanRetriever(index="products", k=5) as retriever:
    docs = await retriever.ainvoke("turquoise velvet chair")
    await retriever.asend_click(docs[0])
    await retriever.asend_search_judgment(docs, [2, 1, 0], source="eval")
```

## More

- Full parameter reference and chain examples: see the README.
- End-to-end example with grading: `examples/wands_feedback_loop.py`.
- Notebook walkthrough with NDCG measurement: `examples/feedback_demo.ipynb`.
