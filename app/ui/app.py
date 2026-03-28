"""
Streamlit UI for the AI Code Assistant.
"""

from __future__ import annotations

# Fix Python path
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import tempfile
import uuid
from pathlib import Path

import streamlit as st

from app.services.chat_service import ChatService
from app.config.settings import APP_TITLE, APP_ICON, SESSION_ID_DEFAULT


# Page config
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


# Initialize session state
def _init_state() -> None:
    if "service" not in st.session_state:
        st.session_state.service = ChatService()
    if "session_id" not in st.session_state:
        st.session_state.session_id = SESSION_ID_DEFAULT
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "ingested_files" not in st.session_state:
        st.session_state.ingested_files = []


_init_state()

service: ChatService = st.session_state.service


# Sidebar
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
        if not uploaded:
            st.warning("No files selected")
        else:
            for uf in uploaded:
                suffix = Path(uf.name).suffix

                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uf.getbuffer())
                    tmp_path = tmp.name

                try:
                    service.ingest_file(tmp_path)
                    st.session_state.ingested_files.append(uf.name)
                except Exception as e:
                    st.error(f"Error: {e}")
                finally:
                    os.unlink(tmp_path)

            st.success("Files ingested!")

    st.markdown("---")

    if st.button("New session"):
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.messages = []
        st.rerun()

    if st.button("Clear history"):
        service.clear_session(st.session_state.session_id)
        st.session_state.messages = []
        st.rerun()


# Main UI
st.title("AI Code Assistant")


# Show chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"**You:** {msg['content']}")
    else:
        st.markdown(f"**AI:** {msg['content']}")


# Chat input
if prompt := st.chat_input("Ask your code..."):
    if not service.has_knowledge_base:
        st.warning("Upload files first")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})

        try:
            result = service.chat(prompt, st.session_state.session_id)
            answer = result.get("answer", "No response")
        except Exception as e:
            answer = f"Error: {e}"

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()