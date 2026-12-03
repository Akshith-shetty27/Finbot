# FinBot design notes

Every significant decision, why it was made, and what was traded away.
Written to be read before an interview: each entry is a likely question.

## 1. Dataset: FNSPID, an 80 MB slice

- **Choice:** FNSPID (Dong, Fan & Peng, 2024; Hugging Face `Zihan1004/FNSPID`),
  file `Stock_news/nasdaq_exteral_data.csv`. It has a date, title, URL and
  full article text for Nasdaq.com news.
- **Licence:** CC BY-NC 4.0, so non-commercial use with attribution is
  allowed. A portfolio project qualifies. Other candidates were rejected:
  the Kaggle "US Financial News" mirror states no licence, and Reuters-21578
  is from 1987, has one source and allows research use only.
- **Slice:** the full file is 23 GB. We download only the first 80 MB with an
  HTTP `Range` request. The slice ends mid-row, so the loader drops the last
  row (`read_fnspid_csv`). The SHA-256 is in `data/README.md` for
  reproducibility.
- **Source column:** `Publisher` is empty for these rows, so the publisher is
  inferred from signatures in the text, such as the `(Reuters) -` dateline,
  "Zacks Rank" and "The Motley Fool" (`finbot/data.py`, `SOURCE_PATTERNS`).
  Unknown articles are labelled `Nasdaq.com`. A bare mention of "Zacks" is
  deliberately not enough, because other publishers quote Zacks ratings.
- **Bias fix:** the file is sorted by ticker and the slice is dominated by
  American Airlines (AAL, about 56% of articles). `select_articles` shuffles
  each ticker's articles with a fixed seed and takes them round-robin across
  tickers, until the passage budget is reached.

## 2. Cleaning

- Removes the Nasdaq disclaimer that ends every article and the Reuters
  reporter contact blocks `((...))`. Both appear thousands of times; in the
  index they would make unrelated passages look alike.
- De-duplicates by URL (one story filed under several tickers) and by
  (title, day) (syndicated copies under new URLs).
- Drops articles under 80 words (mostly stubs).

## 3. Chunking: 1,200 characters, 150 overlap

- LangChain's `RecursiveCharacterTextSplitter` breaks on paragraphs, then
  lines, then sentences, then words, so passages rarely end mid-sentence.
- About 1,200 characters (~250 tokens) holds one or two paragraphs. That is
  enough for a fact and its context, and small enough that 5 passages fit
  easily in the LLM prompt.
- **Contextual header:** the text that is embedded and reranked is
  `title + source + date + chunk`. A chunk from the middle of an article
  often never names the company; the header gives it that context.
- **12K passages is a cap, not a property of the data.**
  `FINBOT_MAX_PASSAGES=12000` stops adding articles once the budget is
  reached. The result is 12,004 passages from 2,476 articles (the last
  article added pushes it slightly over).
- Passage ids are `<sha1(url)[:12]>-<chunk#>`. They stay the same across
  rebuilds, so eval labels remain valid.

## 4. Embeddings: local BGE-small (not an API)

- The project began on OpenAI and was switched to Groq for the LLM. Groq has
  no embeddings endpoint, so embeddings run locally: `BAAI/bge-small-en-v1.5`
  (384 dimensions, 67 MB ONNX) through FastEmbed. FastEmbed uses ONNX
  Runtime, so there is no PyTorch.
- **Benefits:** ingestion is free, and a query embedding takes milliseconds
  instead of a network round trip. That is the main reason latency is low.
- **Cost:** building the index takes CPU time (about 15 minutes for 12K
  passages on this laptop). The retrieval quality of a small model is below
  the large API models; the eval measures how much that matters.
- **Query instruction:** BGE was trained with
  `"Represent this sentence for searching relevant passages: "` in front of
  queries (not passages). `LocalEmbeddings.embed_query` adds it.
- It is wrapped in LangChain's `Embeddings` interface, so the store,
  retriever and tests do not care which model is used. The tests use
  LangChain's `DeterministicFakeEmbedding`.

## 5. Vector index: exact FAISS with date-sorted ids

- `IndexFlatIP` on L2-normalised vectors, so the score equals cosine
  similarity. The search is exact (brute force). At 12K x 384 floats (18 MB)
  it takes about a millisecond. IVF or HNSW would add tuning work and lose
  recall for no gain at this size; they would be the next step at around
  1M passages.
- **Date filtering, the key design point:** passages are inserted sorted by
  date, so FAISS id i is the i-th passage in date order. Any date range is
  then one contiguous id range, found with two binary searches (`id_range`).
  `faiss.IDSelectorRange(lo, hi)` restricts the search to that range
  *during* the search.
- **Why not post-filter?** The usual approach is "fetch top-N, drop results
  outside the dates". It returns fewer than k results (or none) when the
  range is narrow, because the best matches overall can all fall outside it.
  Pre-filtering always returns the best k inside the range.
- LangChain's FAISS wrapper lives in `langchain-community`, which is being
  sunset and only post-filters. Using `faiss` directly was simpler and gave
  exact range filtering. LangChain is still used for the splitter, the
  embedding interface, the prompt and the chain, and ChatGroq.

## 6. Reranking: a FlashRank cross-encoder

- FAISS is a *bi-encoder*: query and passage are embedded separately. A
  *cross-encoder* reads (query, passage) together and judges relevance much
  better, but is too slow to run on 12K passages. Two stages: FAISS takes
  the top `fetch_k=20`, the cross-encoder reorders them, and the top `k=5`
  are kept.
- FlashRank runs MS MARCO cross-encoders on ONNX on the CPU, with no API
  cost. Two models were compared on the labelled queries:
  - `ms-marco-MiniLM-L-12-v2` raised P@1 from 0.825 (FAISS only) to 0.95.
  - `ms-marco-TinyBERT-L-2-v2` was much faster, but its P@1 stayed at 0.825.
  MiniLM is the default.
- **Tuning, measured not guessed:** the benchmark showed reranking was 98%
  of uncached latency (about 1 s at 30 candidates x 384 tokens). The cost
  scales with candidates x tokens, so `scripts/sweep_rerank.py` swept both:
  - 20 candidates at 256 tokens keeps P@1 = 0.95 at 389 ms p50, which is
    2.5x faster. This is the default.
  - 10 candidates reaches 195 ms, but P@1 falls to 0.925.
  - The choice is a precision/latency trade-off, with numbers on both sides.
- Ties in the rerank score are broken by the dense score.

## 7. Caching: two LRU layers

- **Result cache**, keyed on (normalised query, start, end, k, rerank):
  a repeat question skips everything.
- **Query-embedding cache**, keyed on the normalised query: the same question
  with a different date range skips the embedding step.
- Normalisation means lower-casing and collapsing whitespace, so
  "AAL  earnings" and "aal earnings" share an entry.
- A small hand-written `LRUCache` (thread-safe, counts hits and misses)
  instead of `functools.lru_cache`, because it must be (a) shared across
  Streamlit sessions and benchmark threads, (b) bypassable for the no-cache
  benchmark, and (c) able to report hit rates.
- In Streamlit, `st.cache_resource` keeps one retriever per server process,
  so the cache is shared between users.
- **Not cached:** LLM answers. The answer depends on the model and prompt,
  and the retrieval cache already removes most of the latency that can be
  removed locally.

## 8. Answer chain and refusals

- LCEL chain: `ChatPromptTemplate | ChatGroq | StrOutputParser`.
- Passages are numbered `[1]..[k]` with title, source and date. The model must
  end every factual sentence with its passage number(s).
- After generation, citation numbers that point at no passage (for example
  `[9]` when k=5) are removed, and the remaining ones are mapped to
  (title, source, date, URL). In the UI they become links.
- **Three refusal layers:**
  1. No passages in the date range: refuse without calling the LLM (free,
     instant, no chance of a hallucination).
  2. The prompt requires an exact refusal sentence when the passages do not
     contain the answer. It is detected with `is_refusal`.
  3. An answer with no citations is shown with a warning ("uncited").
- `temperature=0` for repeatability.
- **LLM:** `openai/gpt-oss-120b` on Groq with `reasoning_effort=low`.
  Llama 3.3 70B was the first choice, but the user's Groq key no longer
  offers it (`scripts/check_groq.py` lists the available models).

## 9. Evaluation: pooled LLM-judge labels

- No labelled financial-news QA set exists for this corpus, so it is built:
  1. Pick 40 seed articles, balanced across tickers.
  2. The LLM writes one analyst question per article. Half the queries get a
     ±30-day date window, the other half search all dates.
  3. **Pooling (TREC method):** for each query, the candidates are the top-5
     of every evaluated configuration (FAISS alone, + MiniLM, + TinyBERT)
     plus BM25's top-5. BM25 is an independent keyword system, so the pool
     is not only what our own retriever likes.
  4. The LLM judge labels every pooled (question, passage) pair with a
     reason. The rubric is "contains specific information that answers the
     question or a key fact needed", and naming the same company is not
     enough.
- Because every configuration's top 5 is in the pool, **P@k for k ≤ 5 has no
  unlabelled passages**. The report prints `unjudged_in_top_k` to prove it.
- **Metrics:** P@1, P@3, P@5, Hit@5 and MRR@5, split into date-filtered vs
  not.
- **Honest limits:**
  - The questions and labels come from an LLM, not analysts. The reasons are
    saved in `eval/queries.jsonl` for auditing.
  - Each question was written from one article, but other articles can be
    relevant too. Pooling handles that, and relevance is judged per passage,
    not "is it the seed article".
  - 40 queries is a small sample: the standard error of P@5 is about ±0.05.
- **Groq free tier:** 1,000 requests a day and 8,000 tokens a minute per
  model. The labeller judges 8 passages per call, paces itself with a
  token-aware rate limiter and saves after every call, so it can be resumed.

## 10. Benchmark

- It times `FinBotRetriever.retrieve`, the exact function the Streamlit app
  calls. LLM generation is excluded: that is Groq's latency, not ours, and
  it is reported separately in the UI.
- **Scenarios:**
  - no cache
  - warm cache (all repeats)
  - a mixed stream: 300 queries drawn with Zipf popularity (s=1), so popular
    questions repeat, as with real users
- Reports p50/p95/mean latency, queries per minute and cache hit rate, plus
  a per-stage breakdown (embed, search, rerank).
- **This is not a browser load test.** "Throughput through the Streamlit
  interface" here means throughput of the retrieval path that the
  interface uses.

## 11. Testing

- 30+ pytest tests, with no network and no real models:
  - fake embeddings, and fake chat models built from `RunnableLambda`
  - store: exact nearest neighbour, inclusive date bounds, empty range,
    save/load
  - retriever: cache hits, embedding-cache reuse across date ranges, cache
    bypass, reranker order
  - chain: citation mapping, invalid-citation removal, refusal detection, no
    LLM call for an empty range
  - data: source inference, cleaning, de-duplication, truncated CSV row,
    balanced selection
  - metrics: precision, hit rate, MRR, percentiles
  - UI: Streamlit `AppTest` runs `app.py` headlessly with fakes and checks
    that the cited answer, links and passages render
