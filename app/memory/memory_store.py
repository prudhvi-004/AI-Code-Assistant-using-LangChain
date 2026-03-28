"""
Persistent conversation memory backed by SQLite.

Uses LangChain's SQLChatMessageHistory so the full history survives
app restarts — this was the root cause of the previous memory issue.
"""

from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain.memory import ConversationBufferWindowMemory

from app.config.settings import SQLITE_DB_PATH, MEMORY_WINDOW_K, SESSION_ID_DEFAULT


def get_sql_history(session_id: str = SESSION_ID_DEFAULT) -> SQLChatMessageHistory:
    """
    Return a SQLChatMessageHistory tied to *session_id*.
    Each unique session_id gets its own isolated conversation thread.
    """
    return SQLChatMessageHistory(
        session_id=session_id,
        connection=f"sqlite:///{SQLITE_DB_PATH}",
    )


def get_memory(session_id: str = SESSION_ID_DEFAULT) -> ConversationBufferWindowMemory:
    """
    Return a LangChain memory object backed by the SQLite history.

    ConversationBufferWindowMemory keeps only the last K exchanges in the
    prompt context while the full history is safely stored in SQLite.
    """
    history = get_sql_history(session_id)

    memory = ConversationBufferWindowMemory(
        chat_memory=history,
        k=MEMORY_WINDOW_K,
        memory_key="chat_history",
        return_messages=True,   # needed for ConversationalRetrievalChain
        output_key="answer",
    )
    return memory


def clear_memory(session_id: str = SESSION_ID_DEFAULT) -> None:
    """Wipe the conversation history for *session_id*."""
    history = get_sql_history(session_id)
    history.clear()


def list_sessions() -> list[str]:
    """Return all session IDs stored in SQLite."""
    import sqlite3, os
    if not os.path.exists(SQLITE_DB_PATH):
        return []
    conn = sqlite3.connect(SQLITE_DB_PATH)
    cur = conn.execute(
        "SELECT DISTINCT session_id FROM message_store ORDER BY session_id"
    )
    rows = [r[0] for r in cur.fetchall()]
    conn.close()
    return rows
