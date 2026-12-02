"""FinBot Streamlit UI.

    streamlit run app.py

Layout: sidebar with filters and options; main area with the question box,
the cited answer, the citation list, and every retrieved passage for review.
"""

from __future__ import annotations

import os
import re
from datetime import date

import streamlit as st

from finbot.chain import REFUSAL, Answer, RagAnswerer, make_chat_model
from finbot.config import get_settings
from finbot.pipeline import build_retriever
from finbot.retriever import FinBotRetriever

st.set_page_config(page_title="FinBot — Financial Research Assistant", page_icon="📈", layout="wide")
settings = get_settings()


# st.cache_resource keeps ONE retriever per server process, shared by every
# browser session. That is what makes the result cache useful: a question one
# analyst asked is instant for the next one.
@st.cache_resource(show_spinner="Loading the FAISS index and reranker ...")
def get_retriever() -> FinBotRetriever:
    return build_retriever(settings)


@st.cache_resource
def get_answerer() -> RagAnswerer:
    return RagAnswerer(get_retriever(), make_chat_model(settings.chat_model, settings.reasoning_effort))


def link_citations(answer: Answer) -> str:
    """Turn [n] in the answer into Markdown links to the cited article."""
    urls = {rp.rank: rp.passage.url for rp in answer.retrieval.passages}

    def to_link(match: re.Match) -> str:
        n = int(match.group(1))
        return f"[\\[{n}\\]]({urls[n]})" if n in urls else match.group(0)

    return re.sub(r"\[(\d+)\]", to_link, answer.text)


# ---------------- guard rails for a missing key or index ----------------
if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is not set. Copy .env.example to .env and add your key, then restart.")
    st.stop()
try:
    retriever = get_retriever()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

store = retriever.store
min_date, max_date = store.date_range

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Filters")
    date_range = st.date_input(
        "Published between",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    k = st.slider("Passages to use", 1, 10, settings.top_k)
    use_rerank = st.toggle(
        "Rerank with cross-encoder", value=retriever.reranker is not None, disabled=retriever.reranker is None
    )
    use_cache = st.toggle("Use cache", value=True)
    st.divider()
    st.caption(
        f"{len(store):,} passages · {store.manifest.get('articles', '?'):,} articles · "
        f"{min_date} → {max_date}  \n"
        f"Embeddings: {settings.embedding_model} (local) · LLM: {settings.chat_model} on Groq  \n"
        f"Reranker: {retriever.reranker.name if retriever.reranker else 'off'}"
    )
    stats = retriever.result_cache.stats()
    st.caption(f"Cache: {stats['hits']} hits / {stats['misses']} misses")
    st.caption("Data: FNSPID (Dong et al., 2024), CC BY-NC 4.0")

# st.date_input returns a 1-tuple while the user is still picking the range.
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start, end = date_range
else:
    start, end = min_date, max_date
# Searching the full range is the same as no filter; pass None so the cache key matches.
start_arg: date | None = None if start <= min_date else start
end_arg: date | None = None if end >= max_date else end

# ---------------- main area ----------------
st.title("📈 FinBot")
st.caption("Ask a question about the indexed financial news. Every claim is cited to an article.")

with st.form("ask"):
    question = st.text_input(
        "Question",
        placeholder="e.g. What did analysts expect for American Airlines' Q2 2023 earnings?",
    )
    submitted = st.form_submit_button("Ask", type="primary")

if submitted and question.strip():
    with st.spinner("Searching and writing a cited answer ..."):
        answer = get_answerer().answer(
            question, k=k, start=start_arg, end=end_arg, rerank=use_rerank, use_cache=use_cache
        )

    st.subheader("Answer")
    if answer.refused:
        st.warning(REFUSAL + " Try widening the date range or rephrasing.")
    else:
        st.markdown(link_citations(answer))
        if answer.uncited:
            st.warning("This answer cites no passage. Check it against the passages below.")

    if answer.citations:
        st.subheader("Sources")
        for c in answer.citations:
            st.markdown(f"**[{c.number}]** [{c.title}]({c.url}) — {c.source}, {c.date}")

    t = answer.retrieval.timings_ms
    parts = [f"retrieval {answer.timings_ms.get('retrieval', 0):.0f} ms"]
    if answer.retrieval.cache_hit:
        parts.append("cache hit")
    else:
        parts += [f"{name} {t[name]:.0f} ms" for name in ("embed", "search", "rerank") if name in t]
    if "generation" in answer.timings_ms:
        parts.append(f"LLM {answer.timings_ms['generation']:.0f} ms")
    st.caption(" · ".join(parts))

    st.subheader(f"Retrieved passages ({len(answer.retrieval.passages)})")
    for rp in answer.retrieval.passages:
        p = rp.passage
        score = f"cosine {rp.dense_score:.3f}"
        if rp.rerank_score is not None:
            score += f" · rerank {rp.rerank_score:.3f}"
        with st.expander(f"[{rp.rank}] {p.title} — {p.source}, {p.date}  ({score})"):
            st.write(p.text)
            st.caption(f"[Open article]({p.url}) · ticker {p.ticker} · passage {p.passage_id}")
elif submitted:
    st.info("Type a question first.")
