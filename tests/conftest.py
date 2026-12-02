"""Shared fixtures. Nothing here calls Groq or loads a real model: embeddings are LangChain's
DeterministicFakeEmbedding (a hash of the text -> a fixed random vector) and
chat models are fakes defined in the tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Make sure no test can reach the real API by accident.
os.environ["GROQ_API_KEY"] = "test-key-not-real"

from finbot.embeddings import embed_texts  # noqa: E402
from finbot.schema import Passage  # noqa: E402
from finbot.store import PassageStore, sort_passages  # noqa: E402

DIM = 32


class CountingEmbedder(DeterministicFakeEmbedding):
    """Fake embedder that counts query-embedding calls (to test caching)."""

    query_calls: int = 0

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return super().embed_query(text)


def make_passage(i: int, day: str, title: str, text: str, ticker: str = "AAL") -> Passage:
    aid = f"art{i:04d}"
    return Passage(
        passage_id=f"{aid}-00",
        article_id=aid,
        title=title,
        source="Reuters",
        date=day,
        ticker=ticker,
        url=f"https://example.com/{aid}",
        chunk_index=0,
        text=text,
    )


@pytest.fixture
def passages() -> list[Passage]:
    rows = [
        ("2021-01-05", "Airline traffic falls", "American Airlines said January traffic fell 40%."),
        ("2021-06-10", "Airline adds summer routes", "American Airlines adds 20 summer routes."),
        ("2022-02-01", "Alcoa beats estimates", "Alcoa reported quarterly profit above estimates."),
        ("2022-07-15", "Advance Auto Parts cuts guidance", "Advance Auto Parts lowered its sales outlook."),
        ("2023-03-03", "Agilent raises dividend", "Agilent Technologies raised its quarterly dividend."),
        ("2023-05-24", "Stocks slip on debt ceiling", "Wall Street fell as debt ceiling talks dragged on."),
    ]
    return sort_passages([make_passage(i, d, t, x) for i, (d, t, x) in enumerate(rows)])


@pytest.fixture
def embedder() -> CountingEmbedder:
    return CountingEmbedder(size=DIM)


@pytest.fixture
def store(passages, embedder) -> PassageStore:
    vectors = embed_texts(embedder, [p.embedding_text() for p in passages])
    return PassageStore.build(passages, vectors, {"articles": len(passages)})
