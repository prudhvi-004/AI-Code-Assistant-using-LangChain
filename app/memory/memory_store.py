from langchain.memory import ConversationBufferWindowMemory
from app.config.settings import MEMORY_WINDOW_K


def get_memory(session_id: str):
    return ConversationBufferWindowMemory(
        k=MEMORY_WINDOW_K,
        return_messages=True,
        output_key="answer",   # 🔥 FIX
    )


def clear_memory(session_id: str):
    pass


def list_sessions():
    return []