from __future__ import annotations

from typing import Optional
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.chains.rag_chain import build_rag_chain, build_llm_only_chain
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

    def __init__(self) -> None:
        self._vectorstore: Optional[FAISS] = load_vectorstore()
        self._chains: dict = {}

    def _rebuild_chains(self) -> None:
        self._chains.clear()

    def ingest_file(self, file_path: str) -> int:
        docs = load_file(file_path)
        self._upsert_docs(docs)
        return len(docs)

    def ingest_directory(self, dir_path: str) -> int:
        docs = load_directory(dir_path)
        self._upsert_docs(docs)
        return len(docs)

    def ingest_text(self, text: str, source: str = "user_input") -> int:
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

    def _get_rag_chain(self, session_id: str):
        key = f"rag_{session_id}"
        if key not in self._chains:
            retriever = get_retriever(self._vectorstore, k=RETRIEVER_K)
            self._chains[key] = build_rag_chain(retriever, session_id)
        return self._chains[key]

    def _get_llm_chain(self, session_id: str):
        key = f"llm_{session_id}"
        if key not in self._chains:
            self._chains[key] = build_llm_only_chain(session_id)
        return self._chains[key]

    def chat(self, question: str, session_id: str) -> dict:

        if self._vectorstore is not None:
            chain = self._get_rag_chain(session_id)
            result = chain.invoke({"question": question})

            answer = result.get("answer") or result.get("text") or ""

            return {
                "answer": answer,
                "source_documents": result.get("source_documents", []),
                "mode": "rag",
            }

        else:
            chain = self._get_llm_chain(session_id)
            result = chain.invoke({"question": question})

            answer = result.get("answer") or result.get("text") or ""

            return {
                "answer": answer,
                "source_documents": [],
                "mode": "llm",
            }

    def clear_session(self, session_id: str) -> None:
        clear_memory(session_id)
        self._chains.pop(f"rag_{session_id}", None)
        self._chains.pop(f"llm_{session_id}", None)

    @staticmethod
    def list_sessions() -> list[str]:
        return list_sessions()