from datetime import date

from finbot.chunking import chunk_article, make_splitter
from finbot.data import (
    DEFAULT_SOURCE,
    clean_text,
    infer_source,
    read_fnspid_csv,
    rows_to_articles,
    select_articles,
)
from finbot.schema import Article

LONG = " ".join(["word"] * 120)


def row(url, title="Title", day="2023-05-24 10:00:00 UTC", text=LONG, ticker="AAL"):
    return {"Url": url, "Article_title": title, "Date": day, "Article": text, "Stock_symbol": ticker}


def test_infer_source_prefers_dateline_and_falls_back():
    assert infer_source("May 24 (Reuters) - Stocks fell. Zacks Rank #3") == "Reuters"
    assert infer_source("Our Zacks Rank #2 (Buy) stock ...") == "Zacks"
    assert infer_source("analysts at Zacks think") == DEFAULT_SOURCE  # bare mention is not enough
    assert infer_source("nothing to see") == DEFAULT_SOURCE


def test_clean_text_strips_boilerplate_and_contact_blocks():
    raw = "Fact one.\n((jane@thomsonreuters.com; +1 555))\nThe views and opinions expressed herein are the views and opinions of the author and do not necessarily reflect those of Nasdaq, Inc."
    assert clean_text(raw) == "Fact one."


def test_rows_to_articles_dedupes_and_filters():
    rows = [
        row("u1", "Same title"),
        row("u1", "Same title"),  # duplicate URL
        row("u2", "same TITLE"),  # same title, same day, new URL (syndicated copy)
        row("u3", "Other", day="2023-05-25 00:00:00 UTC"),
        row("u4", "Short", text="too short"),
        row("u5", "Bad date", day="not a date"),
    ]
    arts = rows_to_articles(rows, min_words=80)
    assert [a.url for a in arts] == ["u1", "u3"]
    assert arts[0].date == date(2023, 5, 24)


def test_read_csv_drops_cut_off_last_row(tmp_path):
    path = tmp_path / "slice.csv"
    path.write_text(
        'Date,Article_title,Url,Article\n'
        '2023-01-01 00:00:00 UTC,A,u1,"full text"\n'
        '2023-01-02 00:00:00 UTC,B,u2,"cut off mid'
    )
    rows = list(read_fnspid_csv(path))
    assert [r["Url"] for r in rows] == ["u1"]


def test_select_articles_is_balanced_and_reproducible():
    arts = [
        Article(f"{t}{i}", f"T{i}", date(2023, 1, 1), "Reuters", t, f"u{t}{i}", "x")
        for t, n in [("AAL", 10), ("A", 2)]
        for i in range(n)
    ]
    first = select_articles(arts, max_passages=4, passages_in=lambda a: 1, seed=1)
    again = select_articles(arts, max_passages=4, passages_in=lambda a: 1, seed=1)
    assert first == again
    assert {a.ticker for a in first} == {"AAL", "A"}  # both tickers represented
    assert len(first) == 4


def test_chunk_ids_are_stable_and_carry_metadata():
    art = Article("abc", "Title", date(2023, 1, 1), "Reuters", "AAL", "u", "Sentence. " * 300)
    chunks = chunk_article(art, make_splitter(500, 50))
    assert len(chunks) > 1
    assert chunks[0].passage_id == "abc-00" and chunks[1].passage_id == "abc-01"
    assert all(c.date == "2023-01-01" and c.source == "Reuters" for c in chunks)
    assert all(len(c.text) <= 500 for c in chunks)
    assert chunks[0].embedding_text().startswith("Title\nSource: Reuters | Date: 2023-01-01")
