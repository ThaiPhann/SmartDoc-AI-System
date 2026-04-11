import streamlit as st
from dotenv import load_dotenv
import uuid

from ui.styles import load_css
from ui.components import (
    render_upload_section,
    render_chat_history,
    render_actions,
    render_settings,
    render_chat,
)

load_dotenv()

st.set_page_config(
    page_title="SmartDoc AI",
    page_icon="📚",
    layout="wide",
)

load_css()

# ====================== SESSION STATE ======================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# ====================== SIDEBAR ======================
with st.sidebar:
    if "chunk_size" not in st.session_state:
        st.session_state.chunk_size = 1000
    if "chunk_overlap" not in st.session_state:
        st.session_state.chunk_overlap = 100

    render_upload_section()
    render_chat_history()
    render_actions()
    render_settings()

# ====================== MAIN AREA ======================
render_chat()