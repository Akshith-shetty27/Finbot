"""OpenAI embeddings through LangChain, plus batching for ingestion."""

from __future__ import annotations

from typing import Callable

import numpy as np
from langchain_core.embeddings import Embeddings

from .config import Settings


def make_embedder(settings: Settings) -> Embeddings:
    # Imported here so tests (which use fake embeddings) never need the key.
    from langchain_openai import OpenAIEmbeddings

    # chunk_size = texts per API request. 256 passages x ~300 tokens stays far
    # below OpenAI's per-request token limit. max_retries covers rate limits.
    return OpenAIEmbeddings(model=settings.embedding_model, chunk_size=256, max_retries=6)


def embed_texts(
    embedder: Embeddings,
    texts: list[str],
    batch_size: int = 1024,
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Embed many texts in batches and return a float32 matrix."""
    rows: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        rows.extend(embedder.embed_documents(texts[start : start + batch_size]))
        if progress:
            progress(min(start + batch_size, len(texts)), len(texts))
    return np.asarray(rows, dtype="float32")
