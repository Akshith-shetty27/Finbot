from datetime import date

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from finbot.chain import (
    REFUSAL,
    RagAnswerer,
    extract_citation_numbers,
    remove_invalid_citations,
)
from finbot.retriever import FinBotRetriever


class FakeLLM:
    """Stands in for ChatOpenAI: records each prompt and returns a fixed reply."""

    def __init__(self, reply: str):
        self.reply = reply
        self.prompts: list[str] = []

    def runnable(self):
        def call(prompt_value):
            self.prompts.append(prompt_value.to_string())
            return AIMessage(content=self.reply)

        return RunnableLambda(call)


def make(store, embedder, reply):
    llm = FakeLLM(reply)
    return RagAnswerer(FinBotRetriever(store, embedder), llm.runnable()), llm


def test_citations_are_mapped_to_articles(store, embedder):
    answerer, llm = make(store, embedder, "Traffic fell 40% [1]. Routes were added [2, 9].")
    ans = answerer.answer("What happened to airline traffic?", k=3)
    assert not ans.refused and not ans.uncited
    assert [c.number for c in ans.citations] == [1, 2]
    assert "[9]" not in ans.text and "[2]" in ans.text  # out-of-range number dropped
    top = ans.retrieval.passages[0].passage
    assert (ans.citations[0].title, ans.citations[0].url, ans.citations[0].date) == (top.title, top.url, top.date)
    # The prompt numbered the passages and carried their source and date.
    assert f"[1] {top.title} — {top.source}, {top.date}" in llm.prompts[0]


def test_model_refusal_is_detected(store, embedder):
    answerer, _ = make(store, embedder, REFUSAL)
    ans = answerer.answer("What is Tesla's market cap?")
    assert ans.refused and ans.citations == []


def test_empty_date_range_refuses_without_calling_llm(store, embedder):
    answerer, llm = make(store, embedder, "should not be used [1]")
    ans = answerer.answer("airline traffic", start=date(2015, 1, 1), end=date(2015, 12, 31))
    assert ans.refused
    assert llm.prompts == []  # no LLM call, no cost


def test_uncited_answer_is_flagged(store, embedder):
    answerer, _ = make(store, embedder, "Airlines did fine.")
    ans = answerer.answer("airline traffic")
    assert ans.uncited and not ans.refused


def test_date_scope_is_passed_to_prompt(store, embedder):
    answerer, llm = make(store, embedder, "x [1]")
    answerer.answer("airline traffic", start=date(2021, 1, 1), end=date(2021, 12, 31))
    assert "Date range searched: 2021-01-01 to 2021-12-31" in llm.prompts[0]


def test_citation_helpers():
    assert extract_citation_numbers("a [2] b [1][2] c [3, 4] d [7]", n_passages=5) == [2, 1, 3, 4]
    assert remove_invalid_citations("a [1, 8] b [9]", n_passages=5) == "a [1] b "
