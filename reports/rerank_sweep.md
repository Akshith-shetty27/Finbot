# Reranker sweep: precision vs latency

`scripts/sweep_rerank.py`, 40 labelled queries, reranker `ms-marco-MiniLM-L-12-v2`, k = 5. Latency is uncached retrieval with the query embedding already cached (search + rerank). Measured on the same laptop as the benchmark. Unlabelled passages count as not relevant, so a non-zero last column means P@k is a lower bound.

| fetch_k | max tokens | P@1 | P@5 | Hit@5 | p50 ms | p95 ms | unlabelled in top 5 |
|---|---|---|---|---|---|---|---|
| 10 | 256 | 0.925 | 0.270 | 0.925 | 195 | 203 | 0.23 |
| 20 | 256 | 0.950 | 0.275 | 0.950 | 389 | 395 | 0.00 |
| 30 | 256 | 0.950 | 0.275 | 0.950 | 582 | 587 | 0.15 |
| 10 | 384 | 0.925 | 0.280 | 0.925 | 300 | 333 | 0.30 |
| 20 | 384 | 0.950 | 0.285 | 0.950 | 660 | 807 | 0.15 |
| 30 | 384 | 0.950 | 0.285 | 0.950 | 988 | 1113 | 0.00 |
