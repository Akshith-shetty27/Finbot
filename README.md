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

<!-- RESULTS -->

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
        S --> R[cross-encoder rerank<br/>top 30 → top 5]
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
   - A cross-encoder then rereads the top 30 together with the question and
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
