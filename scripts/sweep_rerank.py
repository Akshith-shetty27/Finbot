"""Precision vs latency for different reranker settings.

    python scripts/sweep_rerank.py

The benchmark showed the cross-encoder is ~98% of uncached retrieval time.
Its cost grows with (candidates reranked) x (tokens per candidate), so this
sweeps fetch_k (how many FAISS hits are reranked) and the reranker's token
limit, and reports precision and latency for each setting on the labelled
query set. Writes reports/rerank_sweep.md. Local only, no API calls.
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finbot.config import get_settings  # noqa: E402
from finbot.evalset import QUERIES_FILE, load_queries  # noqa: E402
from finbot.metrics import hit_at_k, mean, percentile, precision_at_k  # noqa: E402
from finbot.pipeline import build_retriever  # noqa: E402
from finbot.rerank import make_reranker  # noqa: E402

FETCH_KS = [10, 20, 30]
MAX_LENGTHS = [256, 384]
MODEL = "ms-marco-MiniLM-L-12-v2"


def main() -> None:
    settings = get_settings()
    queries = load_queries(settings.eval_dir / QUERIES_FILE)
    retriever = build_retriever(settings, reranker_model="none")
    k = settings.top_k

    # Embeddings are cached once so the sweep times only search + rerank changes.
    for q in queries:
        retriever.retrieve(q.question, k=k, start=q.start_date, end=q.end_date, rerank=False)

    rows = []
    for max_length in MAX_LENGTHS:
        retriever.reranker = make_reranker(replace(settings, rerank_max_length=max_length), MODEL)
        for fetch_k in FETCH_KS:
            retriever.fetch_k = fetch_k
            retriever.result_cache.clear()
            lat, p1, p5, hit, unj = [], [], [], [], []
            for q in queries:
                t = time.perf_counter()
                res = retriever.retrieve(q.question, k=k, start=q.start_date, end=q.end_date)
                lat.append((time.perf_counter() - t) * 1000)
                got = [rp.passage.passage_id for rp in res.passages]
                p1.append(precision_at_k(got, q.relevant, 1))
                p5.append(precision_at_k(got, q.relevant, k))
                hit.append(hit_at_k(got, q.relevant, k))
                unj.append(sum(1 for pid in got if pid not in q.judged))
            row = (fetch_k, max_length, mean(p1), mean(p5), mean(hit), percentile(lat, 50), percentile(lat, 95), mean(unj))
            rows.append(row)
            print("fetch_k=%d max_len=%d  P@1 %.3f  P@5 %.3f  Hit@5 %.3f  p50 %.0f ms  p95 %.0f ms  unjudged/query %.2f" % row, flush=True)

    lines = [
        "# Reranker sweep: precision vs latency",
        "",
        f"`scripts/sweep_rerank.py`, {len(queries)} labelled queries, reranker `{MODEL}`, k = {k}. "
        "Latency is uncached retrieval with the query embedding already cached (search + rerank). "
        "Measured on the same laptop as the benchmark. Unlabelled passages count as not relevant, so a non-zero last column means P@k is a lower bound.",
        "",
        "| fetch_k | max tokens | P@1 | P@5 | Hit@5 | p50 ms | p95 ms | unlabelled in top 5 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += [f"| {r[0]} | {r[1]} | {r[2]:.3f} | {r[3]:.3f} | {r[4]:.3f} | {r[5]:.0f} | {r[6]:.0f} | {r[7]:.2f} |" for r in rows]
    (settings.reports_dir / "rerank_sweep.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {settings.reports_dir / 'rerank_sweep.md'}")


if __name__ == "__main__":
    main()
