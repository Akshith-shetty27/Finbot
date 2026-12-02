"""Build the FAISS index from the raw dataset slice.

    python -m finbot.ingest --dry-run   # free: counts passages and estimates cost
    python -m finbot.ingest             # embeds with OpenAI (costs money) and saves index/

Steps: load + clean articles -> pick a ticker-balanced subset until
`max_passages` -> split into passages -> sort by date -> embed -> save.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import tiktoken

from .chunking import chunk_article, make_splitter
from .config import get_settings
from .data import load_articles, select_articles
from .embeddings import embed_texts, make_embedder
from .store import PassageStore, sort_passages

# USD per 1M input tokens, as listed on openai.com/api/pricing when this was
# written. Only used for the printed estimate; check the page for current prices.
EMBEDDING_PRICE_PER_M = {"text-embedding-3-small": 0.02, "text-embedding-3-large": 0.13}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-passages", type=int, default=settings.max_passages)
    parser.add_argument("--dry-run", action="store_true", help="count passages and estimate cost; no API calls")
    args = parser.parse_args(argv)

    print(f"Loading {settings.raw_csv} ...")
    articles = load_articles(settings.raw_csv, min_words=settings.min_article_words)
    print(f"  {len(articles):,} clean, de-duplicated articles")

    splitter = make_splitter(settings.chunk_size, settings.chunk_overlap)
    chunk_cache: dict[str, list] = {}

    def passages_in(article) -> int:
        chunk_cache[article.article_id] = chunk_article(article, splitter)
        return len(chunk_cache[article.article_id])

    chosen = select_articles(articles, args.max_passages, passages_in, seed=settings.seed)
    passages = sort_passages([p for a in chosen for p in chunk_cache[a.article_id]])

    encoder = tiktoken.get_encoding("cl100k_base")
    texts = [p.embedding_text() for p in passages]
    n_tokens = sum(len(encoder.encode(t)) for t in texts)
    price = EMBEDDING_PRICE_PER_M.get(settings.embedding_model)
    cost = f"~${n_tokens / 1e6 * price:.3f}" if price else "unknown (model not in price table)"

    tickers = sorted({a.ticker for a in chosen})
    sources: dict[str, int] = {}
    for a in chosen:
        sources[a.source] = sources.get(a.source, 0) + 1
    print(f"  selected {len(chosen):,} articles from {len(tickers)} tickers -> {len(passages):,} passages")
    print(f"  dates {passages[0].date} .. {passages[-1].date}")
    print(f"  sources: {dict(sorted(sources.items(), key=lambda kv: -kv[1]))}")
    print(f"  {n_tokens:,} tokens to embed with {settings.embedding_model}: estimated cost {cost}")
    if args.dry_run:
        print("Dry run: nothing embedded.")
        return

    embedder = make_embedder(settings)
    t0 = time.perf_counter()
    vectors = embed_texts(
        embedder, texts, progress=lambda done, total: print(f"  embedded {done:,}/{total:,}", flush=True)
    )
    elapsed = time.perf_counter() - t0

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "FNSPID (Zihan1004/FNSPID, CC BY-NC 4.0), slice of Stock_news/nasdaq_exteral_data.csv",
        "raw_csv_sha256": file_sha256(settings.raw_csv),
        "articles": len(chosen),
        "passages": len(passages),
        "tickers": tickers,
        "sources": sources,
        "date_min": passages[0].date,
        "date_max": passages[-1].date,
        "embedding_model": settings.embedding_model,
        "embedding_dim": int(vectors.shape[1]),
        "embedded_tokens": n_tokens,
        "embedding_seconds": round(elapsed, 1),
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "seed": settings.seed,
    }
    store = PassageStore.build(passages, vectors, manifest)
    store.save(settings.index_dir)
    print(f"Saved {len(store):,} passages to {settings.index_dir} in {elapsed:.0f}s")
    print(json.dumps({k: v for k, v in manifest.items() if k != "tickers"}, indent=2))


if __name__ == "__main__":
    main()
