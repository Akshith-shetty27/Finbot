"""The RAG answer chain: retrieved passages -> cited answer (or a refusal).

Built with LangChain Expression Language: prompt | chat model | string parser.
The passages are numbered [1]..[k] in the prompt; the model must cite them by
number, and we map the numbers back to (title, source, date, url).

Guardrails against unsupported answers:
1. If retrieval returns nothing (e.g. an empty date range) we refuse without
   calling the LLM at all.
2. The prompt tells the model to answer only from the numbered passages and to
   reply with an exact refusal sentence when they do not contain the answer.
3. After generation we drop citation numbers that point at no passage, and
   flag answers that cite nothing so the analyst knows to be careful.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .retriever import FinBotRetriever, RetrievalResult, RetrievedPassage

REFUSAL = "I can't answer that from the indexed articles."

SYSTEM_PROMPT = f"""You are FinBot, a research assistant for financial analysts.
Answer the question using ONLY the numbered news passages provided.

Rules:
- Every sentence that states a fact must end with the number of the passage(s) it comes from, like [2] or [1][3].
- Do not use outside knowledge, and do not guess numbers that are not in the passages.
- Passages have dates. Say when something was reported ("In May 2023, ..."). If passages disagree, prefer the most recent one and point out the difference.
- Attribute every figure to whoever the passage says gave it (the company's own guidance, analysts' consensus, a named firm). Never turn a company forecast into an analyst estimate or the reverse; if the passages lack what the question asks for, say so.
- If the passages answer the question only in part, give what they do say (cited) and state briefly what is not covered.
- Only if NONE of the passages contains information relevant to the question, reply with exactly: "{REFUSAL}" and nothing else.
- Be concise: at most 5 sentences or 5 bullet points."""

HUMAN_PROMPT = """Date range searched: {date_scope}

Passages:
{context}

Question: {question}"""

# Matches [3] and also grouped citations like [1, 3] or [1,3].
_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class Citation:
    number: int  # the [n] used in the answer
    title: str
    source: str
    date: str
    url: str
    passage_id: str


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation]
    retrieval: RetrievalResult
    refused: bool
    uncited: bool  # answered but cited nothing: treat with caution
    timings_ms: dict[str, float] = field(default_factory=dict)


def format_context(passages: list[RetrievedPassage]) -> str:
    blocks = []
    for rp in passages:
        p = rp.passage
        blocks.append(f"[{rp.rank}] {p.title} — {p.source}, {p.date}\n{p.text}")
    return "\n\n".join(blocks)


def date_scope(start: date | None, end: date | None) -> str:
    if start is None and end is None:
        return "all dates"
    return f"{start.isoformat() if start else 'earliest'} to {end.isoformat() if end else 'latest'}"


def extract_citation_numbers(text: str, n_passages: int) -> list[int]:
    """Valid citation numbers in order of first appearance."""
    seen: list[int] = []
    for group in _CITATION_RE.findall(text):
        for part in group.split(","):
            n = int(part)
            if 1 <= n <= n_passages and n not in seen:
                seen.append(n)
    return seen


def remove_invalid_citations(text: str, n_passages: int) -> str:
    """Drop citation numbers that point at no passage (e.g. [9] when k=5)."""

    def fix(match: re.Match) -> str:
        valid = [p.strip() for p in match.group(1).split(",") if 1 <= int(p) <= n_passages]
        return "".join(f"[{v}]" for v in valid)

    return _CITATION_RE.sub(fix, text)


def is_refusal(text: str) -> bool:
    return text.strip().strip('"').startswith(REFUSAL.rstrip("."))


def make_chat_model(model: str, reasoning_effort: str | None = "low"):
    """A Groq-hosted chat model through LangChain (needs GROQ_API_KEY).

    temperature=0 keeps answers (and eval labels) as repeatable as possible.
    max_retries lets the Groq client back off and retry on rate limits (429).
    reasoning_effort applies to reasoning models such as gpt-oss: "low" keeps
    the hidden thinking short, which cuts latency and tokens (Groq's free tier
    allows 8K tokens per minute).
    """
    from langchain_groq import ChatGroq

    extra = {"reasoning_effort": reasoning_effort} if reasoning_effort and "gpt-oss" in model else {}
    return ChatGroq(model=model, temperature=0, max_retries=8, **extra)


class RagAnswerer:
    def __init__(self, retriever: FinBotRetriever, llm: BaseChatModel):
        self.retriever = retriever
        prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])
        self.chain = prompt | llm | StrOutputParser()

    def answer(
        self,
        question: str,
        k: int = 5,
        start: date | None = None,
        end: date | None = None,
        rerank: bool = True,
        use_cache: bool = True,
    ) -> Answer:
        retrieval = self.retriever.retrieve(question, k=k, start=start, end=end, rerank=rerank, use_cache=use_cache)
        timings = {"retrieval": retrieval.timings_ms.get("total", 0.0)}
        if not retrieval.passages:
            return Answer(question, REFUSAL, [], retrieval, refused=True, uncited=False, timings_ms=timings)

        t = time.perf_counter()
        raw = self.chain.invoke(
            {
                "question": question,
                "context": format_context(retrieval.passages),
                "date_scope": date_scope(start, end),
            }
        )
        timings["generation"] = (time.perf_counter() - t) * 1000

        n = len(retrieval.passages)
        if is_refusal(raw):
            return Answer(question, REFUSAL, [], retrieval, refused=True, uncited=False, timings_ms=timings)

        text = remove_invalid_citations(raw.strip(), n)
        numbers = extract_citation_numbers(text, n)
        by_rank = {rp.rank: rp.passage for rp in retrieval.passages}
        citations = [
            Citation(num, by_rank[num].title, by_rank[num].source, by_rank[num].date, by_rank[num].url, by_rank[num].passage_id)
            for num in numbers
        ]
        return Answer(question, text, citations, retrieval, refused=False, uncited=not citations, timings_ms=timings)
