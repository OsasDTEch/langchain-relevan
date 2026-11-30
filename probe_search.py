"""Day 1 step 1: one real Relevan search, raw response printed.

Answers the open question: does search return document fields, or IDs only?
Never prints the API key.
"""
import json
import sys

from relevan import Client

INDEX_HINT = sys.argv[1] if len(sys.argv) > 1 else "wands"
QUERY = "turquoise velvet chair"

client = Client(integration="langchain-relevan-probe/0.0.1")

orgs = client.organizations.list()
print(f"orgs found: {len(orgs)}")
org = orgs[0]
print(f"using org: id={org.id} slug={org.slug}")

indexes = client.indexes.list(org.id)
names = [i.index_name for i in indexes]
print(f"indexes: {names}")

matches = [n for n in names if INDEX_HINT.lower() in n.lower()]
if not matches:
    sys.exit(f"No index name contains '{INDEX_HINT}'. Rerun with the exact name as an argument.")
index_name = matches[0]
print(f"searching index: {index_name}  query: {QUERY!r}  size: 3")

result = client.search.search(org.id, index_name, query=QUERY, size=3)

print("\n===== RAW RESPONSE (to_dict) =====")
print(json.dumps(result.to_dict(), indent=2, default=str))

print("\n===== QUICK ANSWER =====")
print(f"hits returned: {len(result.results)}")
print(f"query_id: {result.search_context.query_id}")
print(f"title_field: {result.search_context.title_field}")
for pos, hit in enumerate(result.results):
    doc = hit.document.to_dict()
    print(f"[{pos}] id={hit.id} score={hit.score} document_keys={sorted(doc.keys())}")
print(f"rate limit: {client.search.last_rate_limit}")
