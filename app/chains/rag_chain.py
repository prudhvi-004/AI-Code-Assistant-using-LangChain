from langchain.chains import LLMChain, ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate

from app.models.llm_model import get_llm
from app.memory.memory_store import get_memory
from app.config.settings import MEMORY_WINDOW_K


def build_llm_only_chain(session_id: str):

    llm = get_llm()

    prompt = PromptTemplate(
        input_variables=["question"],
        template="""
You are a helpful AI coding assistant.

User Question:
{question}

Answer:
"""
    )

    memory = ConversationBufferWindowMemory(
        k=MEMORY_WINDOW_K,
        return_messages=True,
        output_key="answer",   # 🔥 FIX
    )

    chain = LLMChain(
        llm=llm,
        prompt=prompt,
        memory=memory,
        output_key="answer",   # 🔥 FIX
    )

    return chain


def build_rag_chain(retriever, session_id: str):

    llm = get_llm()
    memory = get_memory(session_id)

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        output_key="answer",   # 🔥 FIX
    )

    return chain