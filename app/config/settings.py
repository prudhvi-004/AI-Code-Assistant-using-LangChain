import os
from pathlib import Path

# ── Base Paths ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
SQLITE_DB_PATH = DATA_DIR / "chat.db"

# ── OpenRouter / DeepSeek ───────────────────────────────────
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# ✅ USE CODER MODEL
DEEPSEEK_MODEL = "deepseek/deepseek-coder"

# ── LLM Params ──────────────────────────────────────────────
LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS = 2048

# ── Embeddings (CodeBERT) ───────────────────────────────────
CODEBERT_MODEL = "microsoft/codebert-base"
EMBEDDING_DIM = 768
EMBEDDING_DEVICE = "cpu"

# ── FAISS / Retrieval ───────────────────────────────────────
RETRIEVER_K = 5
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

# ── Memory ──────────────────────────────────────────────────
MEMORY_WINDOW_K = 10
SESSION_ID_DEFAULT = "default_session"

# ── UI ──────────────────────────────────────────────────────
APP_TITLE = "AI Code Assistant"
APP_ICON = "🤖"