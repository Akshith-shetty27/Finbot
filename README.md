# FinBot — Financial Research Assistant

Ask questions about financial news and get short answers in which every claim
is cited to a dated article. Analysts can narrow the search to a date range
and read every retrieved passage.

- **Retrieval:** local BGE embeddings → FAISS with exact date-range filtering
  → cross-encoder reranking → LRU caching
- **Answers:** LangChain chain on Groq (`openai/gpt-oss-120b`) with inline
  `[n]` citations, refusing when the passages do not support an answer
- **UI:** Streamlit with a date filter, clickable citations and the
  retrieved passages
- **Evaluation:** a labelled test-query set, precision@k, and a latency and
  throughput benchmark, with every reported number produced by a script in
  this repo

## Measured results

Everything below comes from scripts in this repo, run on an Apple-silicon
MacBook (CPU only). Full reports are in [`reports/`](reports/).

**Index:** 12,004 passages from 2,476 articles across 12 tickers and 10
publishers, dated 2010-03-16 to 2023-12-16. Embedding took 14.7 minutes
locally.

**Retrieval quality** (40 test queries, half of them date-filtered, labelled
by an LLM judge: [`reports/eval_report.md`](reports/eval_report.md))

| Configuration | P@1 | P@5 (max possible 0.29) | Hit@5 | MRR@5 |
|---|---|---|---|---|
| FAISS only | 0.825 | 0.270 | 0.900 | 0.850 |
| FAISS + TinyBERT reranker | 0.825 | 0.270 | 0.950 | 0.870 |
| **FAISS + MiniLM-L-12 reranker (default)** | **0.950** | **0.275** | **0.950** | **0.950** |

- **P@5 has a ceiling of 0.29, not 1.0.** Most test questions ask for one
  specific fact, and only one passage in the whole index contains it, so
  even a perfect ranker scores 1/5 on that query.
- **Reranking helps most at the top:** the relevant passage is ranked first
  for 95% of queries, against 82.5% without reranking.

**Latency and throughput** of `retrieve()`, the function the Streamlit app
calls ([`reports/benchmark_report.md`](reports/benchmark_report.md)). LLM
generation on Groq is not included; it adds about 0.6–0.8 s.

| Scenario (1 worker) | p50 | p95 | Queries/min | Cache hits |
|---|---|---|---|---|
| No cache | 411 ms | 420 ms | 146 | 0% |
| Repeated queries (warm cache) | 0.004 ms | 0.006 ms | > 100,000 | 100% |
| Mixed stream, 300 queries with Zipf popularity | 0.004 ms | 414 ms | 1,139 | 87% |

Without the cache, each query spends 12 ms on the embedding, 0.3 ms on the
FAISS search and 400 ms on the cross-encoder. With 4 concurrent workers,
throughput rises to 204 queries/min, but p50 grows to 1.15 s because the
workers share the CPU
([`reports/benchmark_report_w4.md`](reports/benchmark_report_w4.md)).

**Reranker tuning** ([`reports/rerank_sweep.md`](reports/rerank_sweep.md)):
the cross-encoder dominates latency, so the number of candidates it reranks
and its token limit were swept.

| Candidates reranked | Token limit | P@1 | p50 |
|---|---|---|---|
| 30 | 384 | 0.950 | 988 ms |
| **20** | **256** | **0.950** | **389 ms** |
| 10 | 256 | 0.925 | 195 ms |

The default is 20 candidates at 256 tokens. It is 2.5× faster than the
first setting with the same P@1. Going down to 10 candidates halves latency
again but loses some top-1 accuracy.

**How the labels were made, and their limits:**
- For each query, the candidates were the top 5 from every evaluated
  configuration plus BM25's top 5. An LLM (`gpt-oss-120b` on Groq) judged
  each one, giving a reason; there are 386 judged pairs, 64 of them
  relevant.
- The judge's reasons are in `eval/queries.jsonl`. A manual spot-check of
  12 labels found all 12 correct.
- The labels are not human analyst judgements.
- 40 queries is a small sample: P@1 has a standard error of about ±0.03.

## Demo

```bash
streamlit run app.py
```

Ask *"What did analysts expect for American Airlines' second-quarter 2023
earnings?"* twice:

- **All dates:** FinBot refuses. The only figure it finds is the company's
  own forecast, and it will not present that as an analyst estimate.
- **Dates set to June–July 2023:** it answers with the Zacks consensus of
  $1.46 per share, cited.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion ["Ingestion (python -m finbot.ingest)"]
        A[FNSPID CSV slice<br/>80 MB] --> B[clean + de-duplicate<br/>infer publisher]
        B --> C[ticker-balanced<br/>selection]
        C --> D[split into passages<br/>1,200 chars, 150 overlap]
        D --> E[sort by date]
        E --> F[BGE-small embeddings<br/>local, FastEmbed]
        F --> G[(FAISS IndexFlatIP<br/>+ passages.jsonl)]
    end
    subgraph Query ["Query (Streamlit app)"]
        Q[question +<br/>date range] --> RC{result<br/>cache}
        RC -- hit --> OUT
        RC -- miss --> QE[embed query<br/>embedding cache]
        QE --> S[FAISS search inside<br/>date id-range]
        G -.-> S
        S --> R[cross-encoder rerank<br/>top 20 → top 5]
        R --> OUT[top-k passages]
        OUT --> L[LangChain prompt →<br/>Groq gpt-oss-120b]
        L --> ANS["answer with [n] citations<br/>or refusal"]
    end
```

In plain words:

1. **Ingestion:** articles are cleaned, split into ~250-token passages and
   sorted by date. Each passage gets a "title | source | date" header and is
   embedded locally.
2. **Search:**
   - Because ids follow date order, a date range is one contiguous id range.
     FAISS searches only inside it, so a narrow range still returns the best
     k passages.
   - A cross-encoder then rereads the top 20 together with the question and
     keeps the best 5.
   - Repeated questions are served from a cache.
3. **Answer:** the 5 passages are numbered and sent to the LLM with strict
   rules: cite every fact as `[n]`, use only the passages, or reply with a
   fixed refusal sentence.
   - An empty date range is refused without calling the LLM.

See [DESIGN_NOTES.md](DESIGN_NOTES.md) for every decision and its trade-offs.

## Project layout

```
finbot/
  config.py      all settings (env-overridable)
  data.py        load FNSPID CSV, clean, de-duplicate, infer publisher, balanced selection
  chunking.py    LangChain RecursiveCharacterTextSplitter -> Passage objects
  embeddings.py  local BGE embeddings behind LangChain's Embeddings interface
  store.py       FAISS index with exact date-range pre-filtering; save/load
  rerank.py      FlashRank cross-encoder reranker
  cache.py       thread-safe LRU cache with hit/miss stats
  retriever.py   embed -> search -> rerank -> cache, with per-stage timings
  chain.py       LangChain RAG chain on Groq, citation parsing, refusals
  ingest.py      CLI that builds the index
  metrics.py     precision@k, hit@k, MRR, percentiles
  evalset.py     labelled query type + load/save
app.py           Streamlit UI
scripts/
  download_data.py   fetch the 80 MB dataset slice
  check_groq.py      verify key, list models, show rate limits
  make_eval_set.py   generate test questions + LLM-judge relevance labels
  evaluate.py        precision@k report  -> reports/eval_report.md
  benchmark.py       latency/throughput  -> reports/benchmark_report.md
eval/queries.jsonl   the labelled test queries (with the judge's reasons)
reports/             measured results
tests/               pytest suite (no network, fake models)
```

## Setup

Requires Python 3.11+ and a free Groq API key (https://console.groq.com/keys).

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your key after GROQ_API_KEY= in .env (never in .env.example)
python scripts/check_groq.py
```

## Reproduce everything

```bash
python scripts/download_data.py          # 80 MB slice of FNSPID
python -m finbot.ingest --dry-run        # counts: articles, passages, tokens
python -m finbot.ingest                  # embeds locally (~15 min on a laptop CPU), writes index/
python scripts/make_eval_set.py --yes    # Groq: 40 questions + relevance labels (resumable)
python scripts/evaluate.py               # -> reports/eval_report.md
python scripts/benchmark.py              # -> reports/benchmark_report.md
streamlit run app.py
pytest
```

The labelled set `eval/queries.jsonl` is committed, so `evaluate.py` and
`benchmark.py` can be re-run without calling Groq again. Rebuilding the
index with the same data slice and settings gives the same passage ids.

Models (FastEmbed's BGE, FlashRank rerankers) download into `models/` on first
use (~105 MB total). `data/raw/`, `index/` and `models/` are git-ignored.

## Data and licence

News data: **FNSPID** — Dong, Fan & Peng (2024), *FNSPID: A Comprehensive
Financial News Dataset in Time Series*, arXiv:2402.06698
(huggingface.co/datasets/Zihan1004/FNSPID), licensed **CC BY-NC 4.0**. Only
non-commercial use is permitted. The article texts belong to their
original publishers.
