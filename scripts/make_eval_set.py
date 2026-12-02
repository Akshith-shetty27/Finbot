"""Create the labelled test-query set used to measure retrieval precision.

    python scripts/make_eval_set.py --n-queries 80           # prints the cost estimate only
    python scripts/make_eval_set.py --n-queries 80 --yes     # runs it (calls OpenAI)

How the labels are made (TREC-style pooling with an LLM judge):

1. Seed articles: pick N indexed articles, balanced across tickers (seeded).
2. Questions: an LLM reads each seed article and writes one question an
   analyst might ask that the article answers. Half the queries get a date
   window of +/- WINDOW_DAYS around the seed article's date; the rest search
   all dates. This tests retrieval both with and without the date filter.
3. Candidate pool: for every query, the union of
     - FAISS top-20 (no rerank),
     - top-10 after each reranker,
     - BM25 keyword top-20 (an independent system, so the pool is not only
       what our own retriever already likes),
   all inside the query's date window.
4. Judging: an LLM judge labels every (question, passage) pair relevant or
   not, with a one-line reason, using the rubric in JUDGE_PROMPT.

Known limits (stated in the README): the questions and labels come from an
LLM, not human analysts, and a passage outside the pool is never judged (we
count it as not relevant, which can only lower precision). The reasons are
saved next to each label so a person can audit them.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from finbot.config import get_settings  # noqa: E402
from finbot.evalset import LABELS_MANIFEST_FILE, QUERIES_FILE, EvalQuery, Judgement, save_queries  # noqa: E402
from finbot.pipeline import build_retriever  # noqa: E402
from finbot.rerank import make_reranker  # noqa: E402
from finbot.schema import Passage  # noqa: E402

WINDOW_DAYS = 30
DENSE_POOL = 20
RERANK_POOL = 10
BM25_POOL = 20
POOL_RERANKERS = ["ms-marco-MiniLM-L-12-v2", "ms-marco-TinyBERT-L-2-v2"]

QUESTION_PROMPT = """You write test questions for a financial-news search engine.
Below is a news article. Write ONE question that a financial analyst might ask
and that this article answers with specific facts.

Rules:
- Name the company (or ticker) and the topic, so the question makes sense on its own.
- Do not mention "the article", "the report" or "the passage".
- Do not copy the headline word for word; phrase it the way an analyst would ask.
- No yes/no questions.

Title: {title}
Source: {source} | Date: {date}

{text}"""

JUDGE_PROMPT = """You are labelling search results for a financial-news search engine.

Question: {question}

Passage (from "{title}", {source}, {date}):
\"\"\"{text}\"\"\"

Is this passage RELEVANT to the question?
RELEVANT means the passage contains specific information that directly answers
the question or supplies a key fact needed to answer it.
NOT RELEVANT: the passage only mentions the same company or industry, is about
a different event, period or metric, or is generic boilerplate.
Judge only the passage text above."""


class GeneratedQuestion(BaseModel):
    question: str = Field(description="the analyst question")


class RelevanceLabel(BaseModel):
    reason: str = Field(description="one short sentence explaining the decision")
    relevant: bool


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def pick_seed_articles(passages: list[Passage], n: int, seed: int) -> list[list[Passage]]:
    """Return n articles (as their passage lists), round-robin across tickers."""
    rng = random.Random(seed)
    by_article: dict[str, list[Passage]] = defaultdict(list)
    for p in passages:
        by_article[p.article_id].append(p)
    by_ticker: dict[str, list[str]] = defaultdict(list)
    for aid, ps in by_article.items():
        by_ticker[ps[0].ticker].append(aid)
    queues = []
    for t in sorted(by_ticker):
        ids = sorted(by_ticker[t])
        rng.shuffle(ids)
        queues.append(ids)
    chosen: list[str] = []
    while len(chosen) < n and any(queues):
        for q in queues:
            if q and len(chosen) < n:
                chosen.append(q.pop())
    return [sorted(by_article[aid], key=lambda p: p.chunk_index) for aid in chosen]


def estimate_cost(n_queries: int) -> str:
    # gpt-4o-mini list price when written: $0.15 / 1M input, $0.60 / 1M output tokens.
    pool = 45
    gen_in, gen_out = n_queries * 900, n_queries * 40
    judge_in, judge_out = n_queries * pool * 450, n_queries * pool * 40
    usd = (gen_in + judge_in) / 1e6 * 0.15 + (gen_out + judge_out) / 1e6 * 0.60
    return f"~{n_queries * (pool + 1):,} chat calls, ~{(gen_in + judge_in) / 1e6:.1f}M input tokens, about ${usd:.2f} on gpt-4o-mini"


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-queries", type=int, default=80)
    parser.add_argument("--workers", type=int, default=8, help="parallel judge calls")
    parser.add_argument("--yes", action="store_true", help="actually call OpenAI (costs money)")
    args = parser.parse_args()

    print(f"Plan: {args.n_queries} queries; {estimate_cost(args.n_queries)}.")
    if not args.yes:
        print("Re-run with --yes to spend that.")
        return

    from finbot.chain import make_chat_model

    retriever = build_retriever(settings, reranker_model="none")
    store = retriever.store
    rerankers = [make_reranker(settings, name) for name in POOL_RERANKERS]
    llm = make_chat_model(settings.judge_model)
    question_llm = llm.with_structured_output(GeneratedQuestion)
    judge_llm = llm.with_structured_output(RelevanceLabel)

    print("Building BM25 over all passages ...")
    bm25 = BM25Okapi([tokenize(p.embedding_text()) for p in store.passages])

    seeds = pick_seed_articles(store.passages, args.n_queries, settings.seed)
    queries: list[EvalQuery] = []
    for i, article in enumerate(seeds):
        head = article[0]
        text = "\n".join(p.text for p in article[:2])[:3500]
        q = question_llm.invoke(
            QUESTION_PROMPT.format(title=head.title, source=head.source, date=head.date, text=text)
        ).question.strip()
        start = end = None
        if i % 2 == 0:  # every other query is date-filtered
            d = date.fromisoformat(head.date)
            start, end = (d - timedelta(days=WINDOW_DAYS)).isoformat(), (d + timedelta(days=WINDOW_DAYS)).isoformat()
        queries.append(EvalQuery(f"q{i + 1:03d}", q, start, end, head.article_id, head.title))
        print(f"  {queries[-1].qid} [{start or 'all'}..{end or 'all'}] {q}")

    # ---- candidate pools ----
    pools: dict[str, list[str]] = {}
    for q in queries:
        s, e = q.start_date, q.end_date
        pool: list[str] = []
        dense = retriever.retrieve(q.question, k=max(DENSE_POOL, settings.fetch_k), start=s, end=e, rerank=False)
        pool += [rp.passage.passage_id for rp in dense.passages[:DENSE_POOL]]
        candidates = [rp.passage for rp in dense.passages[: settings.fetch_k]]
        for rr in rerankers:
            scores = rr.score(q.question, candidates)
            order = np.argsort(scores)[::-1][:RERANK_POOL]
            pool += [candidates[j].passage_id for j in order]
        lo, hi = store.id_range(s, e)
        bm = bm25.get_scores(tokenize(q.question))[lo:hi]
        pool += [store.passages[lo + j].passage_id for j in np.argsort(bm)[::-1][:BM25_POOL]]
        pools[q.qid] = list(dict.fromkeys(pool))  # de-duplicate, keep order

    # ---- judging ----
    jobs = [(q, pid) for q in queries for pid in pools[q.qid]]
    print(f"Judging {len(jobs):,} (query, passage) pairs ...")

    def judge(job: tuple[EvalQuery, str]) -> tuple[str, Judgement]:
        q, pid = job
        p = store.get(pid)
        label = judge_llm.invoke(
            JUDGE_PROMPT.format(question=q.question, title=p.title, source=p.source, date=p.date, text=p.text)
        )
        return q.qid, Judgement(pid, bool(label.relevant), label.reason)

    by_qid = {q.qid: q for q in queries}
    with ThreadPoolExecutor(max_workers=args.workers) as pool_exec:
        for n, (qid, j) in enumerate(pool_exec.map(judge, jobs), start=1):
            by_qid[qid].judgements.append(j)
            if n % 200 == 0:
                print(f"  judged {n:,}/{len(jobs):,}", flush=True)

    out = settings.eval_dir / QUERIES_FILE
    save_queries(queries, out)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_queries": len(queries),
        "question_and_judge_model": settings.judge_model,
        "embedding_model": settings.embedding_model,
        "index_passages": len(store),
        "index_built_at": store.manifest.get("built_at"),
        "window_days": WINDOW_DAYS,
        "pool": {"dense_top": DENSE_POOL, "rerank_top": RERANK_POOL, "rerankers": POOL_RERANKERS, "bm25_top": BM25_POOL},
        "judged_pairs": len(jobs),
        "relevant_pairs": sum(len(q.relevant) for q in queries),
        "queries_with_no_relevant": sum(1 for q in queries if not q.relevant),
    }
    (settings.eval_dir / LABELS_MANIFEST_FILE).write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
