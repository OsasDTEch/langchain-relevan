# examples/data

Query and relevance data for the `feedback_demo.ipynb` notebook, taken
from the [relevan-wands-bench](https://github.com/OsasDTEch/relevan-wands-bench)
benchmark of a Relevan index built on the
[WANDS dataset](https://github.com/wayfair/WANDS) (Wayfair Annotation
DataSet).

- `subset.json` - the 50 benchmark queries (`query_id`, `query`) and the
  ids of the labelled product corpus.
- `qrels.json` - human relevance grades per query and product
  (2 = Exact, 1 = Partial, 0 = Irrelevant).

WANDS is © Wayfair and released under the MIT License
(https://github.com/wayfair/WANDS/blob/main/LICENSE). The dataset paper is
"WANDS: Dataset for Product Search Relevance Assessment" (ECIR 2022).
The 50 queries and their labels are a subset of WANDS, chosen by the
relevan-wands-bench project.
