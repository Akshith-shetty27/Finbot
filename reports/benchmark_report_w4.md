# FinBot retrieval benchmark

Generated 2026-12-03T12:19:10+00:00 by `scripts/benchmark.py`. All numbers are measured, not set by hand.

- Timed function: `FinBotRetriever.retrieve` (what the Streamlit app calls); excludes LLM generation and the browser
- Index: 12,004 passages · embeddings `BAAI/bge-small-en-v1.5` · reranker `ms-marco-MiniLM-L-12-v2` over the top 20 · k = 5
- 40 unique queries; mixed stream = 300 queries with Zipf s = 1.0
- Concurrency: 4 worker(s) · Darwin arm64 (arm), Python 3.11.15

| Scenario | Queries | p50 ms | p95 ms | mean ms | Queries/min | Cache hit rate |
|---|---|---|---|---|---|---|
| No cache | 40 | 1,154 | 1,357 | 1,153 | 204 | 0% |
| Warm cache (repeats) | 40 | 0.005 | 0.016 | 0.006 | > 100,000 | 100% |
| Mixed stream (Zipf) | 300 | 0.006 | 1,183 | 177 | 1,324 | 84% |

Where the time goes without the cache (mean ms per query): embed 42.8, search 9.1, rerank 1101.3. `embed` is the local BGE query embedding; `search` is FAISS; `rerank` is the local cross-encoder.
