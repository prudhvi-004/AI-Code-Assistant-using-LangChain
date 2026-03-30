"""
Streamlit UI for the AI Code Assistant.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import tempfile
import uuid
from pathlib import Path

import streamlit as st

from app.services.chat_service import ChatService
from app.config.settings import APP_TITLE, APP_ICON, SESSION_ID_DEFAULT


st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
)


# Init state
def _init_state():
    if "service" not in st.session_state:
        st.session_state.service = ChatService()
    if "session_id" not in st.session_state:
        st.session_state.session_id = SESSION_ID_DEFAULT
    if "messages" not in st.session_state:
        st.session_state.messages = []


_init_state()
service = st.session_state.service


# ================= SIDEBAR =================
with st.sidebar:
    st.title(f"{APP_ICON} {APP_TITLE}")
    st.markdown("---")

    st.subheader("Knowledge Base")

    uploaded = st.file_uploader(
        "Upload files",
        type=["py", "txt", "md", "pdf", "json"],
        accept_multiple_files=True,
    )

    if st.button("Ingest files"):
        if uploaded:
            for uf in uploaded:
                suffix = Path(uf.name).suffix

                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uf.getbuffer())
                    tmp_path = tmp.name

                try:
                    service.ingest_file(tmp_path)
                except Exception as e:
                    st.error(str(e))
                finally:
                    os.unlink(tmp_path)

            st.success("Files ingested!")

    # ✅ STATUS
    if service.has_knowledge_base:
        st.success("✅ RAG Mode Enabled")
    else:
        st.info("ℹ️ LLM Mode (No KB)")

    st.markdown("---")

    if st.button("New session"):
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.messages = []
        st.rerun()

    if st.button("Clear history"):
        service.clear_session(st.session_state.session_id)
        st.session_state.messages = []
        st.rerun()


# ================= MAIN =================
st.title("AI Code Assistant")

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"**You:** {msg['content']}")
    else:
        st.markdown(f"**AI:** {msg['content']}")


# ================= CHAT =================
if prompt := st.chat_input("Ask your code..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    try:
        result = service.chat(prompt, st.session_state.session_id)
        answer = result.get("answer", "")
        mode = result.get("mode", "llm")
    except Exception as e:
        import traceback
        answer = f"❌ {str(e)}\n\n{traceback.format_exc()}"
        mode = "error"

    if mode == "rag":
        answer = "📚 RAG Mode\n\n" + answer
    else:
        answer = "🤖 LLM Mode\n\n" + answer

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()