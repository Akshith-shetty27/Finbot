"""Split articles into passages with LangChain's recursive splitter."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .schema import Article, Passage


def make_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    # Try to break on paragraphs, then lines, then sentences, then words, so a
    # passage rarely ends mid-sentence. The overlap keeps a fact that straddles
    # a boundary readable in at least one passage.
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_article(article: Article, splitter: RecursiveCharacterTextSplitter) -> list[Passage]:
    return [
        Passage(
            passage_id=f"{article.article_id}-{i:02d}",
            article_id=article.article_id,
            title=article.title,
            source=article.source,
            date=article.date.isoformat(),
            ticker=article.ticker,
            url=article.url,
            chunk_index=i,
            text=chunk,
        )
        for i, chunk in enumerate(splitter.split_text(article.text))
    ]
