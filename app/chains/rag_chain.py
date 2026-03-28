"""
RAG pipeline using LangChain's ConversationalRetrievalChain.

Two modes:
  ① RAG mode  (files uploaded) — retrieves relevant chunks, then answers
  ② LLM-only  (no files)      — answers general coding questions directly

Flow (RAG):
  user question
      │
      ▼
  condense_question_llm   ← rewrites question using chat_history
      │
      ▼
  FAISS retriever          ← finds top-k relevant documents
      │
      ▼
  combine_docs_chain       ← stuffs docs + history into final prompt
      │
      ▼
  DeepSeek LLM             ← generates the answer

Flow (LLM-only):
  user question + chat_history → DeepSeek LLM → answer
"""

from __future__ import annotations

from langchain.chains import ConversationalRetrievalChain, LLMChain
from langchain.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
)
from langchain_core.vectorstores import VectorStoreRetriever

from app.models.llm_model import get_llm
from app.memory.memory_store import get_memory
from app.config.settings import RETRIEVER_K


# ── Shared prompts ────────────────────────────────────────────────────────────

CONDENSE_QUESTION_PROMPT = PromptTemplate.from_template(
    """Given the following conversation history and a follow-up question,
rephrase the follow-up question to be a standalone question that fully captures
the intent without needing the history.

Chat History:
{chat_history}

Follow-up Question: {question}

Standalone Question:"""
)

# RAG system prompt — answers grounded in retrieved context
RAG_SYSTEM_TEMPLATE = """You are an expert AI Code Assistant. Your job is to help
developers understand, write, debug, and optimise code.

Use the context snippets below to answer. If the answer is not in the context,
use your general knowledge but say so. Format code with proper markdown code
fences and specify the language.

Context:
{context}
"""

RAG_CHAT_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(RAG_SYSTEM_TEMPLATE),
    HumanMessagePromptTemplate.from_template("{question}"),
])

# LLM-only system prompt — general coding assistant
LLM_ONLY_SYSTEM = """You are an expert AI Code Assistant. Your job is to help
developers understand, write, debug, and optimise code across all programming
languages and frameworks. Be thorough, accurate, and always format code with
proper markdown code fences specifying the language."""

LLM_ONLY_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(LLM_ONLY_SYSTEM),
    MessagesPlaceholder(variable_name="chat_history"),
    HumanMessagePromptTemplate.from_template("{question}"),
])


# ── Chain factories ───────────────────────────────────────────────────────────

def build_rag_chain(
    retriever: VectorStoreRetriever,
    session_id: str,
) -> ConversationalRetrievalChain:
    """
    RAG chain for when the knowledge base is populated.
    Rewrites follow-up questions into standalone ones before retrieval.
    """
    llm = get_llm()
    memory = get_memory(session_id)

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        condense_question_prompt=CONDENSE_QUESTION_PROMPT,
        combine_docs_chain_kwargs={"prompt": RAG_CHAT_PROMPT},
        return_source_documents=True,
        verbose=False,
    )
    return chain


def build_llm_only_chain(session_id: str) -> LLMChain:
    """
    Pure LLM chain for general coding questions when no KB is loaded.
    Still uses the same SQLite-backed memory so history is preserved.
    """
    llm = get_llm()
    memory = get_memory(session_id)

    chain = LLMChain(
        llm=llm,
        prompt=LLM_ONLY_PROMPT,
        memory=memory,
        verbose=False,
    )
    return chain
