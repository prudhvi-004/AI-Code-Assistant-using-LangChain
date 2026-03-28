"""
RAG pipeline using LangChain's ConversationalRetrievalChain.

Flow:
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
"""

from __future__ import annotations

from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate, ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.vectorstores import VectorStoreRetriever

from app.models.llm_model import get_llm
from app.memory.memory_store import get_memory
from app.config.settings import RETRIEVER_K


# ── Prompts ───────────────────────────────────────────────────────────────────

# Rewrites the follow-up question into a standalone question
CONDENSE_QUESTION_PROMPT = PromptTemplate.from_template(
    """Given the following conversation history and a follow-up question,
rephrase the follow-up question to be a standalone question that fully captures
the intent without needing the history.

Chat History:
{chat_history}

Follow-up Question: {question}

Standalone Question:"""
)

# System prompt for the final answer
SYSTEM_TEMPLATE = """You are an expert AI Code Assistant. Your job is to help
developers understand, write, debug, and optimise code.

Use ONLY the context snippets below to answer. If the answer is not in the context,
say so clearly — do not hallucinate. Format code with proper markdown code fences
and specify the language.

Context:
{context}
"""

CHAT_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(SYSTEM_TEMPLATE),
    HumanMessagePromptTemplate.from_template("{question}"),
])


# ── Chain factory ─────────────────────────────────────────────────────────────

def build_rag_chain(
    retriever: VectorStoreRetriever,
    session_id: str,
) -> ConversationalRetrievalChain:
    """
    Build and return a ConversationalRetrievalChain for *session_id*.

    A fresh memory object (backed by SQLite) is wired in so history
    persists across Streamlit re-runs.
    """
    llm = get_llm()
    memory = get_memory(session_id)

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        condense_question_prompt=CONDENSE_QUESTION_PROMPT,
        combine_docs_chain_kwargs={"prompt": CHAT_PROMPT},
        return_source_documents=True,
        verbose=False,
    )
    return chain
