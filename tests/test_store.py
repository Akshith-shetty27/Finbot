from datetime import date

import numpy as np
import pytest

from finbot.store import PassageStore


def test_exact_text_is_its_own_nearest_neighbour(store, embedder, passages):
    target = passages[2]
    hits = store.search(np.array(embedder.embed_query(target.embedding_text())), k=3)
    assert hits[0].passage.passage_id == target.passage_id
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)  # cosine of a vector with itself


def test_date_filter_only_returns_passages_in_range(store, embedder):
    q = np.array(embedder.embed_query("anything"))
    start, end = date(2022, 1, 1), date(2022, 12, 31)
    hits = store.search(q, k=10, start=start, end=end)
    assert len(hits) == 2  # exactly the two 2022 passages, even with k=10
    assert all("2022" in h.passage.date for h in hits)


def test_date_filter_bounds_are_inclusive(store, embedder):
    q = np.array(embedder.embed_query("anything"))
    hits = store.search(q, k=10, start=date(2023, 5, 24), end=date(2023, 5, 24))
    assert [h.passage.date for h in hits] == ["2023-05-24"]


def test_empty_date_range_returns_nothing(store, embedder):
    q = np.array(embedder.embed_query("anything"))
    assert store.search(q, k=5, start=date(2019, 1, 1), end=date(2019, 12, 31)) == []


def test_save_and_load_round_trip(tmp_path, store, embedder):
    store.save(tmp_path)
    loaded = PassageStore.load(tmp_path)
    q = np.array(embedder.embed_query("airline traffic"))
    assert [h.passage.passage_id for h in loaded.search(q, k=3)] == [h.passage.passage_id for h in store.search(q, k=3)]
    assert loaded.manifest == {"articles": 6}
    assert loaded.date_range == (date(2021, 1, 5), date(2023, 5, 24))


def test_unsorted_passages_are_rejected(passages):
    vectors = np.random.rand(len(passages), 8).astype("float32")
    with pytest.raises(ValueError):
        PassageStore.build(list(reversed(passages)), vectors)
