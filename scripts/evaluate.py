"""Measure retrieval precision on the labelled query set.

    python scripts/evaluate.py

Runs every query through each retrieval configuration (FAISS only, and FAISS
+ each reranker), honouring the query's date window, and writes
reports/eval_report.md and reports/eval_report.json.

Runs fully locally (embeddings and rerankers); no API calls, no cost.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finbot.config import get_settings  # noqa: E402
from finbot.evalset import QUERIES_FILE, EvalQuery, load_queries  # noqa: E402
from finbot.metrics import hit_at_k, mean, precision_at_k, reciprocal_rank  # noqa: E402
from finbot.pipeline import build_retriever  # noqa: E402
from finbot.rerank import make_reranker  # noqa: E402

DEFAULT_RERANKERS = "ms-marco-MiniLM-L-12-v2,ms-marco-TinyBERT-L-2-v2"


def score_run(queries: list[EvalQuery], runs: dict[str, list[str]], k: int) -> dict:
    rows = []
    for q in queries:
        got = runs[q.qid]
        rows.append(
            {
                "P@1": precision_at_k(got, q.relevant, 1),
                "P@3": precision_at_k(got, q.relevant, 3),
                f"P@{k}": precision_at_k(got, q.relevant, k),
                f"Hit@{k}": hit_at_k(got, q.relevant, k),
                f"MRR@{k}": reciprocal_rank(got, q.relevant, k),
                "unjudged_in_top_k": sum(1 for pid in got[:k] if pid not in q.judged),
                # Best P@k any system could reach: a query with 1 relevant
                # passage can score at most 1/k. Shown so P@k is not misread.
                f"max_possible_P@{k}": min(len(q.relevant), k) / k,
            }
        )
    return {name: round(mean(r[name] for r in rows), 4) for name in rows[0]} | {"n": len(rows)}


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=settings.top_k)
    parser.add_argument("--rerankers", default=DEFAULT_RERANKERS, help="comma-separated FlashRank models")
    args = parser.parse_args()
    k = args.k

    queries = load_queries(settings.eval_dir / QUERIES_FILE)
    retriever = build_retriever(settings, reranker_model="none")  # rerankers swapped in below
    configs: list[tuple[str, object]] = [("FAISS only", None)]
    configs += [(f"FAISS + {name}", make_reranker(settings, name)) for name in args.rerankers.split(",") if name]

    results = {}
    for label, reranker in configs:
        retriever.reranker = reranker
        retriever.result_cache.clear()  # different reranker -> different results; embeddings stay cached
        runs = {
            q.qid: [
                rp.passage.passage_id
                for rp in retriever.retrieve(q.question, k=k, start=q.start_date, end=q.end_date, rerank=reranker is not None).passages
            ]
            for q in queries
        }
        filtered = [q for q in queries if q.date_filtered]
        unfiltered = [q for q in queries if not q.date_filtered]
        results[label] = {
            "all": score_run(queries, runs, k),
            "date_filtered": score_run(filtered, runs, k) if filtered else None,
            "no_date_filter": score_run(unfiltered, runs, k) if unfiltered else None,
        }
        print(f"{label}: {results[label]['all']}")

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "k": k,
        "n_queries": len(queries),
        "avg_relevant_per_query": round(mean(len(q.relevant) for q in queries), 2),
        "queries_with_no_relevant": sum(1 for q in queries if not q.relevant),
        "index_passages": len(retriever.store),
        "embedding_model": settings.embedding_model,
        "fetch_k": settings.fetch_k,
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "results": results,
    }
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / "eval_report.json").write_text(json.dumps(report, indent=2))
    (settings.reports_dir / "eval_report.md").write_text(render_markdown(report))
    print(f"Wrote {settings.reports_dir / 'eval_report.md'}")


def render_markdown(r: dict) -> str:
    k = r["k"]
    cols = ["P@1", "P@3", f"P@{k}", f"max_possible_P@{k}", f"Hit@{k}", f"MRR@{k}", "unjudged_in_top_k"]
    lines = [
        "# FinBot retrieval evaluation",
        "",
        f"Generated {r['created_at']} by `scripts/evaluate.py`. All numbers are measured, not set by hand.",
        "",
        f"- Test queries: **{r['n_queries']}** (labels in `eval/queries.jsonl`; "
        f"{r['avg_relevant_per_query']} relevant passages per query on average, "
        f"{r['queries_with_no_relevant']} queries with none)",
        f"- Index: {r['index_passages']:,} passages, `{r['embedding_model']}`; reranker sees the top {r['fetch_k']} FAISS hits",
        f"- Machine: {r['machine']}",
        "",
    ]
    for subset, title in [("all", "All queries"), ("date_filtered", "Queries with a date filter"), ("no_date_filter", "Queries without a date filter")]:
        lines += [f"## {title}", "", "| Configuration | " + " | ".join(cols) + " | n |", "|---" * (len(cols) + 2) + "|"]
        for label, res in r["results"].items():
            m = res[subset]
            if m:
                lines.append(f"| {label} | " + " | ".join(f"{m[c]:.3f}" if c != "unjudged_in_top_k" else f"{m[c]:.2f}" for c in cols) + f" | {m['n']} |")
        lines.append("")
    lines += [
        "## How to read this",
        "",
        f"- **P@{k}** (precision at {k}): of the {k} passages shown to the LLM, the share the judge marked relevant, averaged over queries.",
        f"- **max_possible_P@{k}**: the P@{k} a perfect ranker would get. Most test questions have only one or two relevant passages in the whole index, which caps P@{k}; compare P@{k} with this ceiling, not with 1.0.",
        "- **P@1**: share of queries whose top passage is relevant.",
        f"- **Hit@{k}**: share of queries with at least one relevant passage in the top {k}.",
        f"- **MRR@{k}**: 1 / rank of the first relevant passage in the top {k} (0 if none), averaged.",
        "- **unjudged_in_top_k**: retrieved passages that were never labelled (counted as not relevant, so precision can only be under-stated).",
        "- Labels come from an LLM judge (on Groq) over a pooled candidate set (see `scripts/make_eval_set.py`), not from human analysts.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
