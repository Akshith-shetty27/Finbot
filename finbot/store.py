"""The FAISS passage index with exact date-range filtering.

Design: passages are stored in the index sorted by date. FAISS ids are
positions 0..n-1, so any date range [start, end] maps to one contiguous id
range [lo, hi), found with two binary searches. FAISS's `IDSelectorRange`
then restricts the search to exactly those ids *during* the search.

Why not the usual "search top-N, then drop results outside the dates"?
Post-filtering can return fewer than k results (or none) when the date range
is narrow, because the best matches overall may all be outside it. Range
pre-filtering always returns the best k passages inside the range.

Vectors are L2-normalised and searched with inner product, so the score is
cosine similarity (higher is better). IndexFlatIP is exact (brute force);
at ~12K x 1536 floats (~74 MB) a search takes a few milliseconds, so an
approximate index (IVF/HNSW) would add tuning work and recall loss for no
real gain at this size.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import faiss
import numpy as np

from .schema import Passage

INDEX_FILE = "faiss.index"
PASSAGES_FILE = "passages.jsonl"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class SearchHit:
    passage: Passage
    score: float  # cosine similarity


def sort_passages(passages: list[Passage]) -> list[Passage]:
    """Canonical order: by date, then id. Must be applied before embedding."""
    return sorted(passages, key=lambda p: (p.date, p.passage_id))


class PassageStore:
    def __init__(self, index: faiss.Index, passages: list[Passage], manifest: dict | None = None):
        if index.ntotal != len(passages):
            raise ValueError(f"index has {index.ntotal} vectors but {len(passages)} passages")
        self.index = index
        self.passages = passages
        self.manifest = manifest or {}
        self._ordinals = [date.fromisoformat(p.date).toordinal() for p in passages]
        if self._ordinals != sorted(self._ordinals):
            raise ValueError("passages must be sorted by date (use sort_passages)")
        self._by_id = {p.passage_id: i for i, p in enumerate(passages)}

    # ---------- building and persistence ----------

    @classmethod
    def build(cls, passages: list[Passage], vectors: np.ndarray, manifest: dict | None = None) -> "PassageStore":
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(index, passages, manifest)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / INDEX_FILE))
        with open(directory / PASSAGES_FILE, "w", encoding="utf-8") as f:
            for p in self.passages:
                f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
        (directory / MANIFEST_FILE).write_text(json.dumps(self.manifest, indent=2))

    @classmethod
    def load(cls, directory: Path) -> "PassageStore":
        index = faiss.read_index(str(directory / INDEX_FILE))
        with open(directory / PASSAGES_FILE, encoding="utf-8") as f:
            passages = [Passage.from_dict(json.loads(line)) for line in f]
        manifest_path = directory / MANIFEST_FILE
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        return cls(index, passages, manifest)

    @staticmethod
    def exists(directory: Path) -> bool:
        return (directory / INDEX_FILE).exists() and (directory / PASSAGES_FILE).exists()

    # ---------- queries ----------

    def __len__(self) -> int:
        return len(self.passages)

    def get(self, passage_id: str) -> Passage:
        return self.passages[self._by_id[passage_id]]

    @property
    def date_range(self) -> tuple[date, date]:
        return date.fromisoformat(self.passages[0].date), date.fromisoformat(self.passages[-1].date)

    def id_range(self, start: date | None = None, end: date | None = None) -> tuple[int, int]:
        """Half-open id range [lo, hi) of passages dated within [start, end]."""
        lo = 0 if start is None else bisect.bisect_left(self._ordinals, start.toordinal())
        hi = len(self._ordinals) if end is None else bisect.bisect_right(self._ordinals, end.toordinal())
        return lo, max(lo, hi)

    def search(
        self, query_vector: np.ndarray, k: int, start: date | None = None, end: date | None = None
    ) -> list[SearchHit]:
        lo, hi = self.id_range(start, end)
        if hi == lo or k <= 0:
            return []
        q = np.ascontiguousarray(query_vector, dtype="float32").reshape(1, -1)
        faiss.normalize_L2(q)
        params = None
        if (lo, hi) != (0, len(self.passages)):
            params = faiss.SearchParameters(sel=faiss.IDSelectorRange(lo, hi))
        scores, ids = self.index.search(q, min(k, hi - lo), params=params)
        return [
            SearchHit(self.passages[i], float(s))
            for s, i in zip(scores[0], ids[0])
            if i != -1
        ]
