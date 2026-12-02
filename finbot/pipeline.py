"""Wire the pieces together from Settings (used by the app and scripts)."""

from __future__ import annotations

from .chain import RagAnswerer, make_chat_model
from .config import Settings
from .embeddings import make_embedder
from .rerank import make_reranker
from .retriever import FinBotRetriever
from .store import PassageStore


def build_retriever(settings: Settings, reranker_model: str | None = None) -> FinBotRetriever:
    if not PassageStore.exists(settings.index_dir):
        raise FileNotFoundError(
            f"No index in {settings.index_dir}. Build it first: python -m finbot.ingest"
        )
    store = PassageStore.load(settings.index_dir)
    return FinBotRetriever(
        store,
        make_embedder(settings),
        make_reranker(settings, reranker_model),
        fetch_k=settings.fetch_k,
        cache_size=settings.cache_size,
    )


def build_answerer(settings: Settings) -> RagAnswerer:
    return RagAnswerer(build_retriever(settings), make_chat_model(settings.chat_model, settings.reasoning_effort))
