import streamlit as st


def load_css():
    st.markdown("""
    <style>
    .block-container {
        padding-top: 1.5rem;
    }
    
    [data-testid="stChatMessage"] {
        border-radius: 16px;
        padding: 12px;
        margin-bottom: 10px;
    }

    button {
        border-radius: 10px !important;
    }
    </style>
    """, unsafe_allow_html=True)
