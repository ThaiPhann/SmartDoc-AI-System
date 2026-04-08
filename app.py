import streamlit as st
import os

from config import settings
from core.document_processor import load_and_split_pdf
from core.vector_store import build_and_save_index
from core.rag_pipeline import get_rag_chain

st.set_page_config(
    page_title="SmartDoc AI",
    page_icon="📚",
    layout="wide",
)

st.markdown("""
<style>
    .reportview-container .main .block-container{
        padding-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []


def process_uploaded_files(uploaded_files):
    if not uploaded_files:
        st.warning("Please upload at least one PDF.")
        return

    all_chunks = []
    progress_bar = st.progress(0, text="Starting document processing...")

    for i, uploaded_file in enumerate(uploaded_files):
        # Enforce size limit
        file_size_mb = uploaded_file.size / (1024 * 1024)
        if file_size_mb > settings.MAX_UPLOAD_SIZE_MB:
            st.error(f"File {uploaded_file.name} exceeds {settings.MAX_UPLOAD_SIZE_MB}MB limit.")
            continue

        progress_bar.progress((i) / len(uploaded_files), text=f"Processing: {uploaded_file.name}")

        # Save temp file
        temp_path = os.path.join(settings.UPLOAD_DIR, uploaded_file.name)
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        try:
            chunks = load_and_split_pdf(temp_path)
            all_chunks.extend(chunks)
        except Exception as e:
            st.error(f"Error processing {uploaded_file.name}: {e}")
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    if all_chunks:
        progress_bar.progress(0.9, text="Building and saving Vector Index (FAISS)...")
        build_and_save_index(all_chunks)
        progress_bar.progress(1.0, text="Ready!")
        st.success(f"Successfully processed and indexed {len(all_chunks)} chunks.")
    else:
        progress_bar.empty()


def main():
    st.title("📚 SmartDoc AI")
    st.subheader("Intelligent Document Q&A System")

    with st.sidebar:
        st.header("Document Upload")
        uploaded_files = st.file_uploader(
            "Upload PDF Documents",
            type="pdf",
            accept_multiple_files=True
        )
        if st.button("Process Documents"):
            with st.spinner("Processing..."):
                process_uploaded_files(uploaded_files)

        st.divider()
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()

    # Display Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User Input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add to state and display
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Generating..."):
                try:
                    # Query RAG Pipeline
                    rag_chain = get_rag_chain()
                    response = rag_chain.invoke(prompt)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    st.error(f"An error occurred: {str(e)}")


if __name__ == "__main__":
    main()