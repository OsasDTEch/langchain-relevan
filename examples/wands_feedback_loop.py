"""langchain-relevan example: search, read, grade, send feedback.

Runs a few product queries on a Relevan index built from the WANDS dataset
(Wayfair ANnotation DataSet), shows what came back and why it matched,
grades each result with a simple rule, and sends one search_judgment per
query back to Relevan so its learning loop gets the signal.

    python examples/wands_feedback_loop.py              # sends feedback
    python examples/wands_feedback_loop.py --dry-run    # search only

Needs RELEVAN_API_KEY. Index defaults to "wands-bench"; change it with
--index. Feedback is sent with source="eval" so Relevan treats it as test
traffic. Requests: 1 per query, plus 1 per query for feedback.
"""

from __future__ import annotations

import argparse
import re
import warnings

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from langchain_relevan import RelevanRetriever

QUERIES = [
    "turquoise velvet chair",
    "outdoor teak dining table",
    "kids bunk bed with storage",
]


def grade(query: str, doc: Document) -> int:
    """Toy grader: how many query words appear in the result.

    2 = every word, 1 = more than half, 0 = half or fewer. In a real app this
    is where an LLM judge or a user click would go.
    """
    words = [w for w in re.findall(r"[a-z]+", query.lower()) if len(w) > 2]
    text = doc.page_content.lower()
    hits = sum(w in text for w in words)
    if hits == len(words):
        return 2
    return 1 if hits > len(words) / 2 else 0


def format_docs(docs: list[Document]) -> str:
    """What you would hand to an LLM as context."""
    return "\n\n".join(
        f"[{d.metadata['position']}] {d.metadata.get('title', d.id)}" for d in docs
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="wands-bench")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true", help="search only, send no feedback")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", message=".*beta endpoint.*")

    with RelevanRetriever(index=args.index, k=args.k) as retriever:
        # The retriever is a normal LangChain Runnable, so it composes with |.
        context_chain = retriever | RunnableLambda(format_docs)

        for query in QUERIES:
            print(f"\n=== {query}")
            docs = retriever.invoke(query)
            if not docs:
                print("  no results")
                continue

            grades = [grade(query, d) for d in docs]
            for d, g in zip(docs, grades):
                print(f"  [{d.metadata['position']}] grade={g}  {d.metadata.get('title', d.id)[:70]}")
                print(f"       why: {d.metadata['explanation'][:110]}")

            avg = sum(grades) / len(grades)
            print(f"  average grade: {avg:.2f} of 2")

            if args.dry_run:
                continue
            resp = retriever.send_search_judgment(
                docs, grades, source="eval",
                description="langchain-relevan example: graded by query word coverage",
            )
            print(f"  feedback: {resp.message}")

        print("\n=== the same retriever inside a LangChain chain")
        print(context_chain.invoke(QUERIES[0]))


if __name__ == "__main__":
    main()
