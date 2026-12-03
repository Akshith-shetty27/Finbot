# FinBot retrieval evaluation

Generated 2026-12-03T13:14:01+00:00 by `scripts/evaluate.py`. All numbers are measured, not set by hand.

- Test queries: **40** (labels in `eval/queries.jsonl`; 1.6 relevant passages per query on average, 2 queries with none)
- Index: 12,004 passages, `BAAI/bge-small-en-v1.5`; reranker sees the top 20 FAISS hits
- Machine: Darwin arm64, Python 3.11.15

## All queries

| Configuration | P@1 | P@3 | P@5 | max_possible_P@5 | Hit@5 | MRR@5 | unjudged_in_top_k | n |
|---|---|---|---|---|---|---|---|---|
| FAISS only | 0.825 | 0.383 | 0.270 | 0.290 | 0.900 | 0.850 | 0.00 | 40 |
| FAISS + ms-marco-MiniLM-L-12-v2 | 0.950 | 0.417 | 0.275 | 0.290 | 0.950 | 0.950 | 0.00 | 40 |
| FAISS + ms-marco-TinyBERT-L-2-v2 | 0.825 | 0.392 | 0.270 | 0.290 | 0.950 | 0.870 | 0.00 | 40 |

## Queries with a date filter

| Configuration | P@1 | P@3 | P@5 | max_possible_P@5 | Hit@5 | MRR@5 | unjudged_in_top_k | n |
|---|---|---|---|---|---|---|---|---|
| FAISS only | 0.850 | 0.383 | 0.250 | 0.270 | 0.950 | 0.887 | 0.00 | 20 |
| FAISS + ms-marco-MiniLM-L-12-v2 | 1.000 | 0.433 | 0.260 | 0.270 | 1.000 | 1.000 | 0.00 | 20 |
| FAISS + ms-marco-TinyBERT-L-2-v2 | 0.900 | 0.417 | 0.260 | 0.270 | 1.000 | 0.950 | 0.00 | 20 |

## Queries without a date filter

| Configuration | P@1 | P@3 | P@5 | max_possible_P@5 | Hit@5 | MRR@5 | unjudged_in_top_k | n |
|---|---|---|---|---|---|---|---|---|
| FAISS only | 0.800 | 0.383 | 0.290 | 0.310 | 0.850 | 0.812 | 0.00 | 20 |
| FAISS + ms-marco-MiniLM-L-12-v2 | 0.900 | 0.400 | 0.290 | 0.310 | 0.900 | 0.900 | 0.00 | 20 |
| FAISS + ms-marco-TinyBERT-L-2-v2 | 0.750 | 0.367 | 0.280 | 0.310 | 0.900 | 0.789 | 0.00 | 20 |

## How to read this

- **P@5** (precision at 5): of the 5 passages shown to the LLM, the share the judge marked relevant, averaged over queries.
- **max_possible_P@5**: the P@5 a perfect ranker would get. Most test questions have only one or two relevant passages in the whole index, which caps P@5; compare P@5 with this ceiling, not with 1.0.
- **P@1**: share of queries whose top passage is relevant.
- **Hit@5**: share of queries with at least one relevant passage in the top 5.
- **MRR@5**: 1 / rank of the first relevant passage in the top 5 (0 if none), averaged.
- **unjudged_in_top_k**: retrieved passages that were never labelled (counted as not relevant, so precision can only be under-stated).
- Labels come from an LLM judge (on Groq) over a pooled candidate set (see `scripts/make_eval_set.py`), not from human analysts.
