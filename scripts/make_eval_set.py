"""Create the labelled test-query set used to measure retrieval precision.

    python scripts/make_eval_set.py --n-queries 60          # prints the plan only
    python scripts/make_eval_set.py --n-queries 60 --yes    # runs it (calls Groq)

How the labels are made (TREC-style pooling with an LLM judge):

1. Seed articles: pick N indexed articles, balanced across tickers (seeded).
2. Questions: an LLM reads each seed article and writes one question an
   analyst might ask that the article answers. Every other query gets a date
   window of +/- WINDOW_DAYS around the seed article's date; the rest search
   all dates. This tests retrieval with and without the date filter.
3. Candidate pool, all inside the query's date window, built with the
   current retrieval settings (re-running after a settings change only
   labels the new candidates; old labels are kept): the top POOL_DEPTH
   passages of every configuration that evaluate.py scores (FAISS alone and
   FAISS + each reranker), plus BM25 keyword search's top POOL_DEPTH. BM25 is
   an independent system, so the pool is not only what our own retriever
   already likes. Because every configuration's top POOL_DEPTH is in the
   pool, precision@k for k <= POOL_DEPTH is computed with no unlabelled
   passages.
4. Judging: an LLM judge labels each (question, passage) pair relevant or not
   with a one-line reason, BATCH passages per call (fewer calls and tokens,
   which matters on Groq's rate-limited free tier).

Progress is saved after every call in eval/work/, so if a rate limit or
network error stops the run, re-running the same command resumes it.

Known limits (stated in the README): questions and labels come from an LLM,
not human analysts. Each label keeps the judge's reason so a person can audit
it.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from langchain_core.output_parsers import StrOutputParser  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from finbot.config import get_settings  # noqa: E402
from finbot.evalset import LABELS_MANIFEST_FILE, QUERIES_FILE, EvalQuery, Judgement, save_queries  # noqa: E402
from finbot.pipeline import build_retriever  # noqa: E402
from finbot.rerank import make_reranker  # noqa: E402
from finbot.schema import Passage  # noqa: E402

WINDOW_DAYS = 30
POOL_DEPTH = 5
POOL_RERANKERS = ["ms-marco-MiniLM-L-12-v2", "ms-marco-TinyBERT-L-2-v2"]

QUESTION_PROMPT = """You write test questions for a financial-news search engine.
Below is a news article. Write ONE question that a financial analyst might ask
and that this article answers with specific facts.

Rules:
- Name the company (or ticker) and the topic, so the question makes sense on its own.
- Do not mention "the article", "the report" or "the passage".
- Do not copy the headline word for word; phrase it the way an analyst would ask.
- No yes/no questions.
- Reply with the question only, on one line.

Title: {title}
Source: {source} | Date: {date}

{text}"""

JUDGE_PROMPT = """You are labelling search results for a financial-news search engine.

Question: {question}

For EACH numbered passage below, decide whether it is RELEVANT to the question.
RELEVANT: the passage contains specific information that directly answers the
question or supplies a key fact needed to answer it.
NOT RELEVANT: it only mentions the same company or industry, is about a
different event, period or metric, or is generic boilerplate.
Judge each passage on its own text only. Return one label per passage number.

{passages}"""


class PassageLabel(BaseModel):
    number: int = Field(description="the passage number in brackets")
    reason: str = Field(description="one short sentence explaining the decision")
    relevant: bool


class BatchLabels(BaseModel):
    labels: list[PassageLabel]


class RateLimiter:
    """Keeps us under requests-per-minute AND tokens-per-minute limits.

    Groq's free tier allows 8K tokens/minute, so a request-only limiter would
    still hit 429 errors. Before each call we estimate its tokens and wait
    until the last 60 seconds of traffic plus this call fit in the budget.
    """

    def __init__(self, rpm: float, tpm: int):
        self.rpm, self.tpm = rpm, tpm
        self._log: list[tuple[float, int]] = []  # (start time, estimated tokens)
        self._lock = threading.Lock()

    def wait(self, tokens: int) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                self._log = [(t, n) for t, n in self._log if now - t < 60]
                used = sum(n for _, n in self._log)
                if len(self._log) < self.rpm and (used + tokens <= self.tpm or not self._log):
                    self._log.append((now, tokens))
                    return
                sleep_for = 60 - (now - self._log[0][0]) + 0.1
            time.sleep(max(0.2, sleep_for))


def estimate_tokens(prompt: str, output: int) -> int:
    # ~3.5 characters per token for English, plus the expected output and hidden reasoning.
    return int(len(prompt) / 3.5) + output


def invoke_with_retry(runnable, prompt: str, attempts: int = 3):
    """Retry malformed generations (Groq 400 'tool_use_failed' / bad JSON).

    Rate-limit retries are handled inside the Groq client (max_retries)."""
    for attempt in range(1, attempts + 1):
        try:
            return runnable.invoke(prompt)
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(2 * attempt)


def clean_question(text: str) -> str:
    line = next((ln for ln in text.strip().splitlines() if ln.strip()), "")
    return line.strip().strip('"').removeprefix("Question:").strip()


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


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, rows: list[dict], lock: threading.Lock) -> None:
    with lock, open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-queries", type=int, default=40)
    parser.add_argument("--batch", type=int, default=8, help="passages judged per LLM call")
    parser.add_argument("--rpm", type=float, default=25, help="max LLM requests per minute")
    parser.add_argument("--tpm", type=int, default=7000, help="max tokens per minute (Groq free tier: 8000)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--yes", action="store_true", help="actually call Groq")
    args = parser.parse_args()

    work = settings.eval_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    questions_file, labels_file = work / "questions.jsonl", work / "judgements.jsonl"
    lock = threading.Lock()

    # Upper-bound plan: pool is at most (configs + BM25) x depth passages per query.
    max_pool = (len(POOL_RERANKERS) + 2) * POOL_DEPTH
    calls = args.n_queries * (1 + -(-max_pool // args.batch))
    tokens = args.n_queries * (700 + max_pool * 330 + -(-max_pool // args.batch) * 450)
    print(
        f"Plan: {args.n_queries} queries, judge model {settings.judge_model}; at most {calls} Groq calls "
        f"and ~{tokens / 1000:.0f}K tokens (less if pools overlap; resumed work is not repeated)."
    )
    if not args.yes:
        print("Re-run with --yes to run it.")
        return

    from finbot.chain import make_chat_model

    llm = make_chat_model(settings.judge_model, settings.reasoning_effort)
    # Questions come back as plain text. Labels use Groq's JSON-schema mode:
    # gpt-oss sometimes skips the tool call that the default (function
    # calling) mode requires, which Groq rejects with "tool_use_failed".
    question_llm = llm | StrOutputParser()
    judge_llm = llm.with_structured_output(BatchLabels, method="json_schema")
    limiter = RateLimiter(args.rpm, args.tpm)

    retriever = build_retriever(settings, reranker_model="none")
    store = retriever.store
    rerankers = [make_reranker(settings, name) for name in POOL_RERANKERS]

    # ---- 1. questions (resumable) ----
    seeds = pick_seed_articles(store.passages, args.n_queries, settings.seed)
    done_q = {r["qid"]: r for r in read_jsonl(questions_file)}
    for i, article in enumerate(seeds):
        qid = f"q{i + 1:03d}"
        if qid in done_q:
            continue
        head = article[0]
        text = "\n".join(p.text for p in article[:2])[:2400]
        prompt = QUESTION_PROMPT.format(title=head.title, source=head.source, date=head.date, text=text)
        limiter.wait(estimate_tokens(prompt, 400))
        question = clean_question(invoke_with_retry(question_llm, prompt))
        start = end = None
        if i % 2 == 0:  # every other query is date-filtered
            d = date.fromisoformat(head.date)
            start, end = (d - timedelta(days=WINDOW_DAYS)).isoformat(), (d + timedelta(days=WINDOW_DAYS)).isoformat()
        row = {"qid": qid, "question": question, "start": start, "end": end,
               "seed_article_id": head.article_id, "seed_title": head.title}
        append_jsonl(questions_file, [row], lock)
        done_q[qid] = row
        print(f"  {qid} [{start or 'all'}..{end or 'all'}] {question}", flush=True)
    queries = [EvalQuery(**done_q[f"q{i + 1:03d}"]) for i in range(len(seeds))]

    # ---- 2. candidate pools (local, deterministic) ----
    print("Building BM25 and candidate pools ...", flush=True)
    bm25 = BM25Okapi([tokenize(p.embedding_text()) for p in store.passages])
    pools: dict[str, list[str]] = {}
    for q in queries:
        s, e = q.start_date, q.end_date
        dense = retriever.retrieve(q.question, k=settings.fetch_k, start=s, end=e, rerank=False).passages
        pool = [rp.passage.passage_id for rp in dense[:POOL_DEPTH]]
        candidates = [rp.passage for rp in dense]
        for rr in rerankers:
            scores = rr.score(q.question, candidates)
            pool += [candidates[j].passage_id for j in np.argsort(scores)[::-1][:POOL_DEPTH]]
        lo, hi = store.id_range(s, e)
        bm = bm25.get_scores(tokenize(q.question))[lo:hi]
        pool += [store.passages[lo + j].passage_id for j in np.argsort(bm)[::-1][:POOL_DEPTH]]
        pools[q.qid] = list(dict.fromkeys(pool))  # de-duplicate, keep order

    # ---- 3. judging (resumable, batched, rate-limited) ----
    done_pairs = {(r["qid"], r["passage_id"]) for r in read_jsonl(labels_file)}
    jobs = []
    for q in queries:
        todo = [pid for pid in pools[q.qid] if (q.qid, pid) not in done_pairs]
        jobs += [(q, todo[i : i + args.batch]) for i in range(0, len(todo), args.batch)]
    total_pairs = sum(len(p) for p in pools.values())
    print(f"Judging: {total_pairs} pairs in pools, {len(done_pairs)} already labelled, {len(jobs)} calls to make", flush=True)

    def judge(job: tuple[EvalQuery, list[str]]) -> int:
        q, pids = job
        block = "\n\n".join(
            f"[{n}] {store.get(pid).title} — {store.get(pid).source}, {store.get(pid).date}\n{store.get(pid).text}"
            for n, pid in enumerate(pids, start=1)
        )
        prompt = JUDGE_PROMPT.format(question=q.question, passages=block)
        limiter.wait(estimate_tokens(prompt, 300 + 60 * len(pids)))
        try:
            out = invoke_with_retry(judge_llm, prompt)
        except Exception as exc:  # rate limit after retries, malformed tool call, ...
            print(f"  ! {q.qid}: {type(exc).__name__}: {str(exc)[:160]} (will retry on next run)", flush=True)
            return 0
        rows = [
            {"qid": q.qid, "passage_id": pids[lab.number - 1], "relevant": bool(lab.relevant), "reason": lab.reason}
            for lab in out.labels
            if 1 <= lab.number <= len(pids)
        ]
        rows = list({r["passage_id"]: r for r in rows}.values())  # one label per passage
        append_jsonl(labels_file, rows, lock)
        return len(rows)

    labelled = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for n, got in enumerate(ex.map(judge, jobs), start=1):
            labelled += got
            if n % 10 == 0:
                print(f"  {n}/{len(jobs)} calls, {labelled} new labels", flush=True)

    # ---- 4. assemble ----
    by_qid = {q.qid: q for q in queries}
    for r in read_jsonl(labels_file):
        # Keep every label ever made for the query, not only the current pool:
        # pools from earlier settings (e.g. another fetch_k or reranker token
        # limit) stay labelled, so those configurations can still be scored.
        if r["qid"] in by_qid:
            by_qid[r["qid"]].judgements.append(Judgement(r["passage_id"], r["relevant"], r["reason"]))
    for q in queries:  # keep the last label if a pair was labelled twice
        q.judgements = list({j.passage_id: j for j in q.judgements}.values())
    missing = sum(1 for q in queries for pid in pools[q.qid] if pid not in q.judged)
    if missing:
        print(f"{missing} pairs still unlabelled. Re-run the same command to finish (progress is saved).")
        return

    save_queries(queries, settings.eval_dir / QUERIES_FILE)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_queries": len(queries),
        "question_and_judge_model": f"{settings.judge_model} (Groq)",
        "embedding_model": settings.embedding_model,
        "index_passages": len(store),
        "index_built_at": store.manifest.get("built_at"),
        "window_days": WINDOW_DAYS,
        "pool": {"depth": POOL_DEPTH, "configs": ["FAISS only"] + [f"FAISS + {r}" for r in POOL_RERANKERS], "plus": "BM25"},
        "pool_retrieval_settings": {"fetch_k": settings.fetch_k, "rerank_max_length": settings.rerank_max_length},
        "judge_batch": args.batch,
        "judged_pairs": sum(len(q.judgements) for q in queries),
        "relevant_pairs": sum(len(q.relevant) for q in queries),
        "queries_with_no_relevant": sum(1 for q in queries if not q.relevant),
    }
    (settings.eval_dir / LABELS_MANIFEST_FILE).write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(f"Wrote {settings.eval_dir / QUERIES_FILE}")


if __name__ == "__main__":
    main()
