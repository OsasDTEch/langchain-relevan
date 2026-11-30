"""Day 2 step 1 check: send real feedback to Relevan through the retriever.

3 requests: 1 search, 1 llm_judgment, 1 search_judgment. All feedback is
sent with source="eval" so it is marked as test traffic, not production.
Grades are automatic: 2 if the result mentions "turquoise", else 0.
Never prints the API key.
"""
import sys
import warnings

from langchain_relevan import RelevanRetriever

INDEX = sys.argv[1] if len(sys.argv) > 1 else "wands-bench"
QUERY = "turquoise velvet chair"

warnings.simplefilter("always")  # show the SDK's beta warning once per call

with RelevanRetriever(index=INDEX, k=3) as retriever:
    docs = retriever.invoke(QUERY)
    print(f"search ok: {len(docs)} docs, query_id={docs[0].metadata['query_id']}")

    grades = [2 if "turquoise" in d.page_content.lower() else 0 for d in docs]
    for d, g in zip(docs, grades):
        print(f"  [{d.metadata['position']}] {d.id} grade={g}  {d.metadata.get('title', '')[:60]}")

    print("\nsending llm_judgment for the top result...")
    r1 = retriever.send_judgment(
        docs[0], grades[0], source="eval",
        description="langchain-relevan test: grade 2 if the result mentions turquoise",
    )
    print(f"llm_judgment response: {r1}")

    print("\nsending search_judgment for the whole search...")
    r2 = retriever.send_search_judgment(docs, grades, source="eval")
    print(f"search_judgment response: {r2}")

    print("\nDONE: both feedback calls returned without an error.")
