"""Local text embeddings (FastEmbed) behind LangChain's Embeddings interface.

Why local? Groq serves chat LLMs but has no embeddings endpoint, and a local
model makes ingestion free and query embedding fast (no network round trip).

Model: BAAI/bge-small-en-v1.5 — 384 dimensions, ~67 MB ONNX file, strong on
the MTEB retrieval benchmark for its size. FastEmbed runs it with ONNX
Runtime on the CPU, so there is no PyTorch dependency.

BGE models are trained with an instruction in front of *queries only*
("Represent this sentence for searching relevant passages: "); passages are
embedded as they are. `embed_query` adds it, `embed_documents` does not.

Implementing LangChain's `Embeddings` interface means the rest of the code
(and the tests, which use LangChain's fake embeddings) does not care which
model is behind it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from langchain_core.embeddings import Embeddings

from .config import Settings


class LocalEmbeddings(Embeddings):
    def __init__(self, model_name: str, cache_dir: Path, query_prefix: str = "", batch_size: int = 64):
        from fastembed import TextEmbedding

        cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts, batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.embed([self.query_prefix + text]))).tolist()


def make_embedder(settings: Settings) -> Embeddings:
    return LocalEmbeddings(settings.embedding_model, settings.models_dir, settings.query_prefix)


def embed_texts(
    embedder: Embeddings,
    texts: list[str],
    batch_size: int = 512,
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Embed many texts in batches (for progress output) and return a float32 matrix."""
    rows: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        rows.extend(embedder.embed_documents(texts[start : start + batch_size]))
        if progress:
            progress(min(start + batch_size, len(texts)), len(texts))
    return np.asarray(rows, dtype="float32")
