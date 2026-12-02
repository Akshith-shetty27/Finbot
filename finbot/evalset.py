"""The labelled test-query set: data type plus load/save helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

QUERIES_FILE = "queries.jsonl"
LABELS_MANIFEST_FILE = "labels_manifest.json"


@dataclass
class Judgement:
    passage_id: str
    relevant: bool
    reason: str


@dataclass
class EvalQuery:
    qid: str
    question: str
    start: str | None  # ISO date or None (no date filter)
    end: str | None
    seed_article_id: str  # article the question was written from
    seed_title: str
    judgements: list[Judgement] = field(default_factory=list)

    @property
    def start_date(self) -> date | None:
        return date.fromisoformat(self.start) if self.start else None

    @property
    def end_date(self) -> date | None:
        return date.fromisoformat(self.end) if self.end else None

    @property
    def date_filtered(self) -> bool:
        return self.start is not None or self.end is not None

    @property
    def relevant(self) -> set[str]:
        return {j.passage_id for j in self.judgements if j.relevant}

    @property
    def judged(self) -> set[str]:
        return {j.passage_id for j in self.judgements}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EvalQuery":
        d = dict(d)
        d["judgements"] = [Judgement(**j) for j in d.get("judgements", [])]
        return cls(**d)


def save_queries(queries: list[EvalQuery], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")


def load_queries(path: Path) -> list[EvalQuery]:
    with open(path, encoding="utf-8") as f:
        return [EvalQuery.from_dict(json.loads(line)) for line in f if line.strip()]
