import uuid

import streamlit as st
from ui.styles import load_css
from ui.components import (
    render_chat,
    render_chat_history,
    render_upload_section,
    render_actions,
    render_settings, render_filter, render_document_list,
    #   render_rerank_comparison
)

st.set_page_config(
    page_title="SmartDoc AI",
    page_icon="📚",
    layout="wide",
)

# Init state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

load_css()

# Sidebar
with st.sidebar:
    # Default values
    if "chunk_size" not in st.session_state:
        st.session_state.chunk_size = 1000
    if "chunk_overlap" not in st.session_state:
        st.session_state.chunk_overlap = 100
    if "documents" not in st.session_state:
        st.session_state.documents = []
    if "doc_filter" not in st.session_state:
        st.session_state.doc_filter = "All"
    render_upload_section()
    render_document_list()
    filter_metadata = render_filter()
    render_settings()
    render_chat_history()
    render_actions()
    render_settings()
    # render_rerank_comparison()

# Main UI
render_chat(filter_metadata)
