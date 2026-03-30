import os
from pathlib import Path
from dotenv import load_dotenv

# 🔥 PROJECT ROOT
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# 🔥 FORCE LOAD .env (VERY IMPORTANT)
load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)

# 🔍 DEBUG (remove later)
print("PROJECT ROOT:", BASE_DIR)
print("ENV FILE PATH:", BASE_DIR / ".env")
print("ENV EXISTS:", (BASE_DIR / ".env").exists())

# 🔥 API KEY
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# 🔍 DEBUG
print("LOADED API KEY:", OPENROUTER_API_KEY)

# ── API CONFIG ─────────────────────────────
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# ── MODEL ─────────────────────────────────
DEEPSEEK_MODEL = "deepseek/deepseek-chat"

# ── OTHER SETTINGS ─────────────────────────
DATA_DIR = BASE_DIR / "data"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
SQLITE_DB_PATH = DATA_DIR / "chat.db"

LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS = 2048

CODEBERT_MODEL = "microsoft/codebert-base"
EMBEDDING_DEVICE = "cpu"

RETRIEVER_K = 5
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

MEMORY_WINDOW_K = 10
SESSION_ID_DEFAULT = "default_session"

APP_TITLE = "AI Code Assistant"
APP_ICON = "🤖"