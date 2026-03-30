from langchain_openai import ChatOpenAI
import httpx

from app.config.settings import OPENROUTER_API_KEY

# 🔍 DEBUG
print("FINAL API KEY USED:", OPENROUTER_API_KEY)


def get_llm() -> ChatOpenAI:
    if not OPENROUTER_API_KEY:
        raise ValueError("❌ OPENROUTER_API_KEY is missing")

    # 🔥 FIX SSL ISSUE
    client = httpx.Client(verify=False)

    return ChatOpenAI(
        model="deepseek/deepseek-chat",

        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base="https://openrouter.ai/api/v1",

        temperature=0.2,
        max_tokens=2048,

        request_timeout=60,
        max_retries=3,

        http_client=client,

        default_headers={
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "AI Code Assistant",
        },
    )