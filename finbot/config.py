"""Central configuration for FinBot.

Every tunable value lives here and can be overridden with an environment
variable (or a line in `.env`), so no magic numbers are buried in the code.
`get_settings()` reads the environment each time it is called, which keeps
tests simple: they can set an env var and get a fresh Settings object.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env once at import time. Real environment variables win over .env.
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


@dataclass(frozen=True)
class Settings:
    # --- Models ---
    embedding_model: str  # local FastEmbed (ONNX) model, runs on the CPU, free
    query_prefix: str  # instruction BGE models expect in front of search queries
    chat_model: str  # Groq-hosted LLM that writes the answers
    judge_model: str  # Groq-hosted LLM used only by the eval-labelling script
    reasoning_effort: str  # gpt-oss models think before answering; "low" = faster, fewer tokens

    # --- Paths ---
    raw_csv: Path
    index_dir: Path
    eval_dir: Path
    reports_dir: Path
    models_dir: Path  # where FastEmbed and FlashRank cache their ONNX models

    # --- Ingestion ---
    chunk_size: int  # characters per passage
    chunk_overlap: int  # characters shared between neighbouring passages
    max_passages: int  # stop adding articles once this many passages exist
    min_article_words: int
    seed: int

    # --- Retrieval ---
    top_k: int  # passages shown to the LLM / analyst
    fetch_k: int  # dense candidates handed to the reranker
    reranker_model: str  # FlashRank model name, or "none" to disable
    rerank_max_length: int  # reranker token limit per (query, passage) pair
    cache_size: int  # entries in the retrieval-result LRU cache


def get_settings() -> Settings:
    root = Path(_env("FINBOT_ROOT", str(PROJECT_ROOT)))
    return Settings(
        embedding_model=_env("FINBOT_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        query_prefix=_env("FINBOT_QUERY_PREFIX", "Represent this sentence for searching relevant passages: "),
        chat_model=_env("FINBOT_CHAT_MODEL", "openai/gpt-oss-120b"),
        judge_model=_env("FINBOT_JUDGE_MODEL", "openai/gpt-oss-120b"),
        reasoning_effort=_env("FINBOT_REASONING_EFFORT", "low"),
        raw_csv=Path(_env("FINBOT_RAW_CSV", str(root / "data/raw/fnspid_nasdaq_slice.csv"))),
        index_dir=Path(_env("FINBOT_INDEX_DIR", str(root / "index"))),
        eval_dir=Path(_env("FINBOT_EVAL_DIR", str(root / "eval"))),
        reports_dir=Path(_env("FINBOT_REPORTS_DIR", str(root / "reports"))),
        models_dir=Path(_env("FINBOT_MODELS_DIR", str(root / "models"))),
        chunk_size=_env_int("FINBOT_CHUNK_SIZE", 1200),
        chunk_overlap=_env_int("FINBOT_CHUNK_OVERLAP", 150),
        max_passages=_env_int("FINBOT_MAX_PASSAGES", 12000),
        min_article_words=_env_int("FINBOT_MIN_ARTICLE_WORDS", 80),
        seed=_env_int("FINBOT_SEED", 42),
        top_k=_env_int("FINBOT_TOP_K", 5),
        fetch_k=_env_int("FINBOT_FETCH_K", 30),
        reranker_model=_env("FINBOT_RERANKER", "ms-marco-MiniLM-L-12-v2"),
        rerank_max_length=_env_int("FINBOT_RERANK_MAX_LENGTH", 384),
        cache_size=_env_int("FINBOT_CACHE_SIZE", 512),
    )
