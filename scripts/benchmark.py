"""Benchmark retrieval latency (p50/p95) and throughput (queries per minute).

    python scripts/benchmark.py                 # sequential, like one Streamlit user
    python scripts/benchmark.py --workers 4     # 4 concurrent callers

This times `FinBotRetriever.retrieve`, the exact function the Streamlit app
calls (embed query -> FAISS date-filtered search -> rerank -> cache). It does
not include LLM answer generation or browser rendering. The queries are the
questions in eval/queries.jsonl, with their date windows.

Scenarios:
  1. no_cache     every call embeds the query, searches and reranks.
  2. cache_warm   the same queries again after one warm-up pass: all cache hits.
  3. mixed        a realistic stream: N queries drawn from the set with a Zipf
                  (power-law) popularity, so popular questions repeat, starting
                  from an empty cache.

Throughput = completed queries / wall-clock minutes.
Everything here runs locally (no API calls), so results depend on the CPU.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finbot.config import get_settings  # noqa: E402
from finbot.evalset import QUERIES_FILE, EvalQuery, load_queries  # noqa: E402
from finbot.metrics import mean, percentile  # noqa: E402
from finbot.pipeline import build_retriever  # noqa: E402
from finbot.retriever import FinBotRetriever  # noqa: E402


def run(retriever: FinBotRetriever, stream: list[EvalQuery], k: int, use_cache: bool, workers: int) -> dict:
    def one(q: EvalQuery) -> dict:
        t = time.perf_counter()
        r = retriever.retrieve(q.question, k=k, start=q.start_date, end=q.end_date, use_cache=use_cache)
        wall = (time.perf_counter() - t) * 1000
        return {"ms": wall, "hit": r.cache_hit, **{f"stage_{s}": r.timings_ms[s] for s in ("embed", "search", "rerank") if s in r.timings_ms}}

    t0 = time.perf_counter()
    if workers <= 1:
        samples = [one(q) for q in stream]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            samples = list(ex.map(one, stream))
    elapsed = time.perf_counter() - t0

    lat = [s["ms"] for s in samples]
    misses = [s for s in samples if not s["hit"]]
    stages = {
        stage: round(mean(s[f"stage_{stage}"] for s in misses if f"stage_{stage}" in s), 1)
        for stage in ("embed", "search", "rerank")
        if any(f"stage_{stage}" in s for s in misses)
    }
    return {
        "queries": len(samples),
        "wall_seconds": round(elapsed, 2),
        "queries_per_minute": round(len(samples) / elapsed * 60, 1),
        "p50_ms": round(percentile(lat, 50), 3),
        "p95_ms": round(percentile(lat, 95), 3),
        "mean_ms": round(mean(lat), 3),
        "cache_hit_rate": round(sum(s["hit"] for s in samples) / len(samples), 3),
        "mean_stage_ms_on_misses": stages,
    }


def zipf_stream(queries: list[EvalQuery], n: int, s: float, seed: int) -> list[EvalQuery]:
    rng = random.Random(seed)
    order = queries[:]
    rng.shuffle(order)  # which questions are "popular" is random
    weights = [1 / (rank**s) for rank in range(1, len(order) + 1)]
    return rng.choices(order, weights=weights, k=n)


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=settings.top_k)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--mixed-queries", type=int, default=300)
    parser.add_argument("--zipf-s", type=float, default=1.0)
    args = parser.parse_args()

    queries = load_queries(settings.eval_dir / QUERIES_FILE)
    retriever = build_retriever(settings)

    # Warm-up: load ONNX sessions, open the HTTP connection pool. Not measured.
    for q in queries[:3]:
        retriever.retrieve(q.question, k=args.k, use_cache=False)

    results = {}
    print("1/3 no cache ...", flush=True)
    retriever.clear_caches()
    results["no_cache"] = run(retriever, queries, args.k, use_cache=False, workers=args.workers)

    print("2/3 warm cache ...", flush=True)
    retriever.clear_caches()
    run(retriever, queries, args.k, use_cache=True, workers=1)  # fill the cache
    results["cache_warm"] = run(retriever, queries, args.k, use_cache=True, workers=args.workers)

    print("3/3 mixed stream ...", flush=True)
    retriever.clear_caches()
    stream = zipf_stream(queries, args.mixed_queries, args.zipf_s, settings.seed)
    results["mixed"] = run(retriever, stream, args.k, use_cache=True, workers=args.workers)

    for name, r in results.items():
        print(f"{name}: {r}")

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "workers": args.workers,
        "k": args.k,
        "fetch_k": settings.fetch_k,
        "unique_queries": len(queries),
        "mixed_stream": {"queries": args.mixed_queries, "zipf_s": args.zipf_s},
        "index_passages": len(retriever.store),
        "embedding_model": settings.embedding_model,
        "reranker": retriever.reranker.name if retriever.reranker else None,
        "machine": f"{platform.system()} {platform.machine()} ({platform.processor() or 'cpu'}), Python {platform.python_version()}",
        "results": results,
    }
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.workers == 1 else f"_w{args.workers}"
    (settings.reports_dir / f"benchmark_report{suffix}.json").write_text(json.dumps(report, indent=2))
    (settings.reports_dir / f"benchmark_report{suffix}.md").write_text(render_markdown(report))
    print(f"Wrote {settings.reports_dir / f'benchmark_report{suffix}.md'}")


def render_markdown(r: dict) -> str:
    lines = [
        "# FinBot retrieval benchmark",
        "",
        f"Generated {r['created_at']} by `scripts/benchmark.py`. All numbers are measured, not set by hand.",
        "",
        f"- Timed function: `FinBotRetriever.retrieve` (what the Streamlit app calls); excludes LLM generation and the browser",
        f"- Index: {r['index_passages']:,} passages · embeddings `{r['embedding_model']}` · reranker `{r['reranker']}` over the top {r['fetch_k']} · k = {r['k']}",
        f"- {r['unique_queries']} unique queries; mixed stream = {r['mixed_stream']['queries']} queries with Zipf s = {r['mixed_stream']['zipf_s']}",
        f"- Concurrency: {r['workers']} worker(s) · {r['machine']}",
        "",
        "| Scenario | Queries | p50 ms | p95 ms | mean ms | Queries/min | Cache hit rate |",
        "|---|---|---|---|---|---|---|",
    ]
    names = {"no_cache": "No cache", "cache_warm": "Warm cache (repeats)", "mixed": "Mixed stream (Zipf)"}
    def ms(v: float) -> str:  # cache hits take microseconds; keep them readable
        return f"{v:,.0f}" if v >= 10 else f"{v:.3f}"

    def qpm(v: float) -> str:  # an all-hits run is bounded by Python overhead, not by FinBot
        return f"{v:,.0f}" if v < 100_000 else "> 100,000"

    for key, res in r["results"].items():
        lines.append(
            f"| {names[key]} | {res['queries']} | {ms(res['p50_ms'])} | {ms(res['p95_ms'])} | {ms(res['mean_ms'])} | {qpm(res['queries_per_minute'])} | {res['cache_hit_rate']:.0%} |"
        )
    stages = r["results"]["no_cache"]["mean_stage_ms_on_misses"]
    lines += [
        "",
        "Where the time goes without the cache (mean ms per query): "
        + ", ".join(f"{s} {v}" for s, v in stages.items())
        + ". `embed` is the local BGE query embedding; `search` is FAISS; `rerank` is the local cross-encoder.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
