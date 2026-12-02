"""Plain data types shared by every stage of the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date


@dataclass(frozen=True)
class Article:
    """One cleaned news article from the dataset."""

    article_id: str  # stable id: first 12 hex chars of sha1(url)
    title: str
    date: date  # publication date (UTC day)
    source: str  # original publisher, inferred from the text (see data.py)
    ticker: str  # stock symbol the dataset filed the article under
    url: str
    text: str


@dataclass(frozen=True)
class Passage:
    """A chunk of an article: the unit we embed, retrieve and cite."""

    passage_id: str  # "<article_id>-<chunk_index>", stable across rebuilds
    article_id: str
    title: str
    source: str
    date: str  # ISO "YYYY-MM-DD" (a string so it serialises to JSON as-is)
    ticker: str
    url: str
    chunk_index: int
    text: str

    def embedding_text(self) -> str:
        """Text that is embedded and reranked.

        The title, source and date are prepended to every chunk. A chunk from
        the middle of an article often never names the company or the event;
        the header gives the embedding that context ("contextual chunk header").
        """
        return f"{self.title}\nSource: {self.source} | Date: {self.date}\n\n{self.text}"

    def citation_label(self) -> str:
        return f"{self.title} — {self.source}, {self.date}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Passage":
        return cls(**d)
