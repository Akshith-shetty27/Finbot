"""Retrieval: embed query -> FAISS date-filtered search -> rerank -> cache.

Two caches, both in memory:

* Result cache, keyed on (normalised query, date range, k, rerank on/off).
  A repeated question skips everything: no API call, no search, no rerank.
* Query-embedding cache, keyed on the normalised query only. The same
  question asked with a different date range still skips the OpenAI
  embedding call, which is by far the slowest step (a network round trip).

Every result carries per-stage timings so the UI and the benchmark can show
where the time goes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
from langchain_core.embeddings import Embeddings

from .cache import LRUCache
from .rerank import Reranker
from .schema import Passage
from .store import PassageStore


@dataclass(frozen=True)
class RetrievedPassage:
    passage: Passage
    dense_score: float  # cosine similarity from FAISS
    rerank_score: float | None  # cross-encoder score, None if reranking is off
    rank: int  # 1-based position in the final list


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    start: date | None
    end: date | None
    passages: list[RetrievedPassage]
    timings_ms: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False


def normalise_query(query: str) -> str:
    """Case- and whitespace-insensitive cache key."""
    return " ".join(query.lower().split())


class FinBotRetriever:
    def __init__(
        self,
        store: PassageStore,
        embedder: Embeddings,
        reranker: Reranker | None = None,
        fetch_k: int = 30,
        cache_size: int = 512,
    ):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.fetch_k = fetch_k
        self.result_cache = LRUCache(cache_size)
        self.embedding_cache = LRUCache(cache_size * 4)  # vectors are small; keep more

    def clear_caches(self) -> None:
        self.result_cache.clear()
        self.embedding_cache.clear()

    def _embed_query(self, query: str, use_cache: bool) -> tuple[np.ndarray, bool]:
        key = normalise_query(query)
        if use_cache:
            found, vector = self.embedding_cache.get(key)
            if found:
                return vector, True
        vector = np.asarray(self.embedder.embed_query(query.strip()), dtype="float32")
        if use_cache:
            self.embedding_cache.put(key, vector)
        return vector, False

    def retrieve(
        self,
        query: str,
        k: int = 5,
        start: date | None = None,
        end: date | None = None,
        rerank: bool = True,
        use_cache: bool = True,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        do_rerank = rerank and self.reranker is not None
        key = (normalise_query(query), start, end, k, do_rerank)

        if use_cache:
            found, cached = self.result_cache.get(key)
            if found:
                total = (time.perf_counter() - t0) * 1000
                return replace(cached, query=query, cache_hit=True, timings_ms={"total": total})

        timings: dict[str, float] = {}
        t = time.perf_counter()
        vector, embed_hit = self._embed_query(query, use_cache)
        timings["embed"] = (time.perf_counter() - t) * 1000
        timings["embed_cache_hit"] = float(embed_hit)

        t = time.perf_counter()
        hits = self.store.search(vector, self.fetch_k if do_rerank else k, start, end)
        timings["search"] = (time.perf_counter() - t) * 1000

        if do_rerank and hits:
            t = time.perf_counter()
            scores = self.reranker.score(query, [h.passage for h in hits])
            timings["rerank"] = (time.perf_counter() - t) * 1000
            # Sort by rerank score; break ties with the dense score.
            order = sorted(range(len(hits)), key=lambda i: (scores[i], hits[i].score), reverse=True)
            ranked = [(hits[i], scores[i]) for i in order[:k]]
        else:
            ranked = [(h, None) for h in hits[:k]]

        passages = [
            RetrievedPassage(h.passage, h.score, s, rank)
            for rank, (h, s) in enumerate(ranked, start=1)
        ]
        timings["total"] = (time.perf_counter() - t0) * 1000
        result = RetrievalResult(query, start, end, passages, timings, cache_hit=False)
        if use_cache:
            self.result_cache.put(key, result)
        return result
