from datetime import date

from finbot.cache import LRUCache
from finbot.retriever import FinBotRetriever


class ReverseAlphabetReranker:
    """Fake reranker with a predictable order: titles in reverse A-Z."""

    name = "fake"

    def score(self, query, passages):
        order = sorted(passages, key=lambda p: p.title)
        return [float(order.index(p)) for p in passages]


def test_repeated_query_is_served_from_cache(store, embedder):
    r = FinBotRetriever(store, embedder)
    first = r.retrieve("airline traffic", k=3)
    second = r.retrieve("  Airline   TRAFFIC ", k=3)  # same after normalisation
    assert not first.cache_hit and second.cache_hit
    assert embedder.query_calls == 1
    assert [p.passage.passage_id for p in first.passages] == [p.passage.passage_id for p in second.passages]
    assert r.result_cache.stats()["hits"] == 1


def test_new_date_range_reuses_query_embedding(store, embedder):
    r = FinBotRetriever(store, embedder)
    r.retrieve("airline traffic", k=3)
    res = r.retrieve("airline traffic", k=3, start=date(2021, 1, 1), end=date(2021, 12, 31))
    assert not res.cache_hit  # different filter -> new search
    assert embedder.query_calls == 1  # ... but no second embedding call
    assert all(p.passage.date.startswith("2021") for p in res.passages)


def test_cache_can_be_bypassed(store, embedder):
    r = FinBotRetriever(store, embedder)
    r.retrieve("airline traffic", use_cache=False)
    r.retrieve("airline traffic", use_cache=False)
    assert embedder.query_calls == 2
    assert len(r.result_cache) == 0


def test_reranker_reorders_candidates(store, embedder):
    r = FinBotRetriever(store, embedder, reranker=ReverseAlphabetReranker(), fetch_k=6)
    res = r.retrieve("anything", k=3)
    titles = [p.passage.title for p in res.passages]
    assert titles == sorted([p.title for p in store.passages], reverse=True)[:3]
    assert all(p.rerank_score is not None for p in res.passages)
    assert [p.rank for p in res.passages] == [1, 2, 3]
    assert "rerank" in res.timings_ms


def test_rerank_flag_off_skips_reranker(store, embedder):
    r = FinBotRetriever(store, embedder, reranker=ReverseAlphabetReranker())
    res = r.retrieve("anything", k=3, rerank=False)
    assert all(p.rerank_score is None for p in res.passages)


def test_lru_cache_evicts_least_recently_used():
    c = LRUCache(maxsize=2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == (True, 1)  # "a" is now most recent
    c.put("c", 3)  # evicts "b"
    assert c.get("b") == (False, None)
    assert c.stats() == {"size": 2, "hits": 1, "misses": 1, "hit_rate": 0.5}


def test_local_embeddings_prefix_queries_only(monkeypatch, tmp_path):
    """BGE needs an instruction in front of queries but not passages."""
    import numpy as np

    import finbot.embeddings as emb

    seen: list[str] = []

    class FakeTextEmbedding:
        def __init__(self, model_name, cache_dir):
            pass

        def embed(self, texts, batch_size=64):
            for t in texts:
                seen.append(t)
                yield np.ones(3, dtype="float32")

    import fastembed

    monkeypatch.setattr(fastembed, "TextEmbedding", FakeTextEmbedding)
    e = emb.LocalEmbeddings("fake", tmp_path, query_prefix="Q: ")
    e.embed_documents(["passage text"])
    e.embed_query("what happened?")
    assert seen == ["passage text", "Q: what happened?"]
