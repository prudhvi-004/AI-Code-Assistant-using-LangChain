"""
ChatService — the single entry-point for the UI layer.

Responsibilities:
  • Maintain a per-session RAG chain (cached in memory)
  • Route queries through the ConversationalRetrievalChain
  • Expose helper methods for knowledge-base management
"""

from __future__ import annotations

from typing import Optional
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.chains.rag_chain import build_rag_chain
from app.vectorstore.faiss_store import (
    build_vectorstore,
    save_vectorstore,
    load_vectorstore,
    add_documents,
    get_retriever,
)
from app.memory.memory_store import clear_memory, list_sessions
from app.utils.helpers import load_file, load_directory, load_text_snippet
from app.config.settings import RETRIEVER_K


class ChatService:
    """
    Stateful service that holds the FAISS vectorstore and one RAG chain
    per session.  Instantiate once and share across Streamlit re-runs via
    st.session_state.
    """

    def __init__(self) -> None:
        self._vectorstore: Optional[FAISS] = load_vectorstore()
        self._chains: dict = {}          # session_id → ConversationalRetrievalChain

    # ── Knowledge-base management ─────────────────────────────────────────────

    def _rebuild_chains(self) -> None:
        """Called whenever the vectorstore changes — invalidate cached chains."""
        self._chains.clear()

    def ingest_file(self, file_path: str) -> int:
        """Load a file, chunk it, add to FAISS. Returns chunk count."""
        docs = load_file(file_path)
        self._upsert_docs(docs)
        return len(docs)

    def ingest_directory(self, dir_path: str) -> int:
        """Recursively ingest all files in a directory. Returns chunk count."""
        docs = load_directory(dir_path)
        self._upsert_docs(docs)
        return len(docs)

    def ingest_text(self, text: str, source: str = "user_input") -> int:
        """Ingest a raw text / code snippet. Returns chunk count."""
        docs = load_text_snippet(text, source)
        self._upsert_docs(docs)
        return len(docs)

    def _upsert_docs(self, docs: list[Document]) -> None:
        if not docs:
            return
        if self._vectorstore is None:
            self._vectorstore = build_vectorstore(docs)
        else:
            self._vectorstore = add_documents(self._vectorstore, docs)
        save_vectorstore(self._vectorstore)
        self._rebuild_chains()

    @property
    def has_knowledge_base(self) -> bool:
        return self._vectorstore is not None

    # ── Chat ──────────────────────────────────────────────────────────────────

    def _get_chain(self, session_id: str):
        if session_id not in self._chains:
            if self._vectorstore is None:
                raise ValueError(
                    "Knowledge base is empty. Please upload files first."
                )
            retriever = get_retriever(self._vectorstore, k=RETRIEVER_K)
            self._chains[session_id] = build_rag_chain(retriever, session_id)
        return self._chains[session_id]

    def chat(self, question: str, session_id: str) -> dict:
        """
        Send *question* through the RAG chain and return a result dict:
          {
            "answer": str,
            "source_documents": List[Document],
          }
        """
        chain = self._get_chain(session_id)
        result = chain.invoke({"question": question})
        return {
            "answer": result.get("answer", ""),
            "source_documents": result.get("source_documents", []),
        }

    # ── Session helpers ───────────────────────────────────────────────────────

    def clear_session(self, session_id: str) -> None:
        """Clear the conversation history for *session_id*."""
        clear_memory(session_id)
        self._chains.pop(session_id, None)

    @staticmethod
    def list_sessions() -> list[str]:
        return list_sessions()
