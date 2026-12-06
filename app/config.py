"""Central configuration and hyperparameters for the Self-Corrective Agentic RAG pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
CURATED_DIR = DATA_DIR / "curated"
UPLOADS_DIR = DATA_DIR / "uploads"
CHROMA_PERSIST_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", str(DATA_DIR / "chroma_db")))
if not CHROMA_PERSIST_DIR.is_absolute():
    CHROMA_PERSIST_DIR = (PROJECT_ROOT / CHROMA_PERSIST_DIR).resolve()

# Ensure runtime directories exist
for _dir in (DATA_DIR, CURATED_DIR, UPLOADS_DIR, CHROMA_PERSIST_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# LLM & Execution Mode Settings
RAG_MODE = os.getenv("RAG_MODE", "auto").lower()
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

DEFAULT_MODELS = {
    "gemini": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    "openai": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    "groq": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
}

# Embedding & Local NLI Models
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
NLI_MODEL = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-small")

# Chunking Hyperparameters (Justified in Task A Report)
# 750 chars (~135-160 tokens) preserves journalistic paragraph claims + attribution
# without diluting semantic vectors or starving the Relevance Grader of context.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "750"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
LONG_PDF_PAGE_THRESHOLD = 12  # >= 12 pages -> long_pdf; < 12 pages -> short_pdf

# Retrieval & Self-Correction Hyperparameters
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "6"))
DEFAULT_MAX_RETRIES = int(os.getenv("DEFAULT_MAX_RETRIES", "2"))
RELEVANCE_SCORE_THRESHOLD = float(os.getenv("RELEVANCE_SCORE_THRESHOLD", "0.50"))
GROUNDEDNESS_THRESHOLD = float(os.getenv("GROUNDEDNESS_THRESHOLD", "0.75"))
MIN_RELEVANT_CHUNKS = int(os.getenv("MIN_RELEVANT_CHUNKS", "1"))

COLLECTION_NAME = "news_media_verification_corpus"
