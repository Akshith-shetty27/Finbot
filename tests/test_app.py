"""Smoke test of the Streamlit UI with fake retrieval and a fake LLM.

Streamlit's AppTest runs app.py headlessly. We replace the two factory
functions the app imports so no index, key or network is needed.
"""

from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

import finbot.chain
import finbot.pipeline
from finbot.retriever import FinBotRetriever

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_shows_cited_answer_and_passages(monkeypatch, store, embedder):
    monkeypatch.setattr(finbot.pipeline, "build_retriever", lambda settings: FinBotRetriever(store, embedder))
    monkeypatch.setattr(
        finbot.chain,
        "make_chat_model",
        lambda model, effort=None: RunnableLambda(lambda _: AIMessage(content="January traffic fell 40% [1].")),
    )
    st.cache_resource.clear()

    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.text_input[0].input("How did airline traffic change?")
    at.button[0].click().run()
    assert not at.exception

    markdown = " ".join(m.value for m in at.markdown)
    assert "January traffic fell 40%" in markdown
    assert "](https://example.com/" in markdown  # [1] became a clickable link
    assert any("Retrieved passages" in s.value for s in at.subheader)
    assert len(at.expander) == 5
