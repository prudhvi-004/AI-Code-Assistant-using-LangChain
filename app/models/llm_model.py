from langchain_openai import ChatOpenAI
from app.config.settings import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    DEEPSEEK_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
)


def get_llm() -> ChatOpenAI:
    if not OPENROUTER_API_KEY:
        raise ValueError("❌ OPENROUTER_API_KEY is missing")

    return ChatOpenAI(
        model=DEEPSEEK_MODEL,
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_BASE_URL,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        default_headers={
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "AI Code Assistant",
        },
    )