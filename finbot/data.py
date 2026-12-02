"""Load and clean articles from the FNSPID financial-news dataset.

Dataset: FNSPID (Dong, Fan & Peng, 2024), https://huggingface.co/datasets/Zihan1004/FNSPID
Licence: CC BY-NC 4.0 (non-commercial use with attribution).

We use a slice of `Stock_news/nasdaq_exteral_data.csv` (the file with full
article text). The slice is downloaded with an HTTP range request, so it is
cut off in the middle of a row; `read_fnspid_csv` drops that partial row.

The CSV's `Publisher` column is empty for these Nasdaq.com articles, so the
original publisher (Reuters, Zacks, Motley Fool, ...) is inferred from
signatures inside the text. Anything unrecognised is labelled "Nasdaq.com",
the site the dataset scraped.
"""

from __future__ import annotations

import csv
import hashlib
import random
import re
import sys
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Iterable, Iterator

from .schema import Article

DEFAULT_SOURCE = "Nasdaq.com"

# Checked in order; the first match wins. Datelines such as "(Reuters) -" are
# the most reliable signal, so they come first. "Zacks" alone is too loose
# (other publishers mention Zacks ratings), so we require a Zacks signature.
SOURCE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Reuters", re.compile(r"\(Reuters\) -")),
    ("RTTNews", re.compile(r"\(RTTNews\)")),
    ("The Motley Fool", re.compile(r"The Motley Fool")),
    ("Zacks", re.compile(r"Zacks (Investment Research|Rank|Equity Research|Premium)")),
    ("InvestorPlace", re.compile(r"InvestorPlace")),
    ("Stock Options Channel", re.compile(r"Stock Options Channel")),
    ("Dividend Channel", re.compile(r"Dividend Channel")),
    ("ETF Channel", re.compile(r"ETF Channel")),
    ("Benzinga", re.compile(r"Benzinga")),
]

# Text that appears in thousands of articles and would only add noise.
_BOILERPLATE = [
    re.compile(
        r"The views and opinions expressed herein are the views and opinions of the "
        r"author and do not necessarily reflect those of Nasdaq, Inc\.?"
    ),
    re.compile(r"\(\([^()]*\)\)"),  # Reuters reporter contact block: ((name@...))
]


def infer_source(text: str) -> str:
    for name, pattern in SOURCE_PATTERNS:
        if pattern.search(text):
            return name
    return DEFAULT_SOURCE


def clean_text(text: str) -> str:
    for pattern in _BOILERPLATE:
        text = pattern.sub("", text)
    text = text.replace("\x95", "•").replace("\r", "\n")
    # Collapse runs of spaces/tabs, keep line breaks (they help the splitter).
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def article_id_for(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def read_fnspid_csv(path: Path, drop_last_row: bool = True) -> Iterator[dict]:
    """Yield raw CSV rows as dicts.

    `drop_last_row=True` because a range-request slice ends mid-row: the final
    row parses but its article text is cut short. A malformed tail (an
    unterminated quote) raises csv.Error, which we treat as end of file.
    """
    csv.field_size_limit(sys.maxsize)  # some articles are longer than csv's default limit
    previous: dict | None = None
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        try:
            for row in reader:
                if previous is not None:
                    yield previous
                previous = row
        except csv.Error:
            pass
    if previous is not None and not drop_last_row:
        yield previous


def parse_date(value: str) -> date:
    # Dataset format: "2023-12-16 23:00:00 UTC". We keep the UTC day.
    return datetime.strptime(value.strip()[:10], "%Y-%m-%d").date()


def rows_to_articles(rows: Iterable[dict], min_words: int = 80) -> list[Article]:
    """Clean rows into Articles, dropping short, undated and duplicate ones.

    Duplicates: the same URL can be filed under several tickers, and
    syndicated stories reappear under new URLs with the same title and day.
    """
    seen_urls: set[str] = set()
    seen_title_day: set[tuple[str, date]] = set()
    articles: list[Article] = []
    for row in rows:
        url = (row.get("Url") or "").strip()
        title = " ".join((row.get("Article_title") or "").split())
        raw_text = row.get("Article") or ""
        if not url or not title or not raw_text.strip():
            continue
        try:
            day = parse_date(row.get("Date") or "")
        except ValueError:
            continue
        text = clean_text(raw_text)
        if len(text.split()) < min_words:
            continue
        key = (title.lower(), day)
        if url in seen_urls or key in seen_title_day:
            continue
        seen_urls.add(url)
        seen_title_day.add(key)
        articles.append(
            Article(
                article_id=article_id_for(url),
                title=title,
                date=day,
                source=infer_source(raw_text),
                ticker=(row.get("Stock_symbol") or "").strip(),
                url=url,
                text=text,
            )
        )
    return articles


def load_articles(path: Path, min_words: int = 80) -> list[Article]:
    return rows_to_articles(read_fnspid_csv(path), min_words=min_words)


def select_articles(
    articles: list[Article],
    max_passages: int,
    passages_in: Callable[[Article], int],
    seed: int = 42,
) -> list[Article]:
    """Pick articles until `max_passages` passages are reached.

    The slice is sorted by ticker and is dominated by one company (AAL), so
    taking the first N articles would give a lopsided corpus. Instead we
    shuffle each ticker's articles (seeded, so the result is reproducible)
    and take them round-robin across tickers.
    """
    rng = random.Random(seed)
    by_ticker: dict[str, list[Article]] = defaultdict(list)
    for a in articles:
        by_ticker[a.ticker].append(a)
    queues = []
    for ticker in sorted(by_ticker):
        group = sorted(by_ticker[ticker], key=lambda a: a.article_id)
        rng.shuffle(group)
        queues.append(group)

    chosen: list[Article] = []
    total = 0
    while total < max_passages and any(queues):
        for queue in queues:
            if not queue or total >= max_passages:
                continue
            article = queue.pop()
            chosen.append(article)
            total += passages_in(article)
    return chosen
