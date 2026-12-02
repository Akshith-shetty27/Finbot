"""Second-stage reranking with a cross-encoder (FlashRank).

Why rerank? The FAISS stage is a *bi-encoder*: query and passage are embedded
separately, so the score cannot look at how specific query words line up with
specific passage words. A *cross-encoder* reads (query, passage) together and
scores relevance much more precisely, but it is too slow to run over 12K
passages. So: FAISS fetches `fetch_k` candidates cheaply, the cross-encoder
reorders them, and we keep the top `k`.

FlashRank runs small MS MARCO cross-encoders with ONNX Runtime on the CPU: no
PyTorch, no GPU, no API cost. The model file (a few MB to ~35 MB) is
downloaded once into `models/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .config import Settings
from .schema import Passage


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[Passage]) -> list[float]:
        """Relevance scores aligned with `passages` (higher is better)."""
        ...


class FlashRankReranker:
    def __init__(self, model_name: str, cache_dir: Path, max_length: int = 384):
        from flashrank import Ranker

        cache_dir.mkdir(parents=True, exist_ok=True)
        self.name = model_name
        self._ranker = Ranker(model_name=model_name, cache_dir=str(cache_dir), max_length=max_length)

    def score(self, query: str, passages: list[Passage]) -> list[float]:
        from flashrank import RerankRequest

        if not passages:
            return []
        request = RerankRequest(
            query=query,
            passages=[{"id": i, "text": p.embedding_text()} for i, p in enumerate(passages)],
        )
        scores = [0.0] * len(passages)
        for item in self._ranker.rerank(request):
            scores[item["id"]] = float(item["score"])
        return scores


def make_reranker(settings: Settings, model_name: str | None = None) -> Reranker | None:
    name = model_name or settings.reranker_model
    if not name or name.lower() == "none":
        return None
    return FlashRankReranker(name, settings.models_dir, settings.rerank_max_length)
