import uuid
from datetime import datetime

import streamlit as st
import os
import shutil

from core.document_processor import load_and_split_pdf
from core.vector_store import build_and_save_index
from config import settings
from core.rag_pipeline import get_rag_chain, compare_bi_vs_cross_encoder



# SIDE BAR
# Render Chat History
def render_chat_history():
    st.divider()
    st.markdown("### 💬 Chat History")
    st.caption("Recent conversations")

    total_messages = len(st.session_state.messages)

    container = st.container(height=350)

    with container:
        if total_messages == 0:
            st.info("No messages yet.")
        else:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])


# Render action buttons
def render_actions():
    st.divider()
    st.markdown("### ⚙️ Actions")

    # ===== Clear Chat History =====
    if "confirm_clear_chat" not in st.session_state:
        st.session_state.confirm_clear_chat = False

    if not st.session_state.confirm_clear_chat:
        if st.button("Clear Chat History", key="btn_clear_chat"):
            st.session_state.confirm_clear_chat = True
            st.rerun()
    else:
        st.warning("⚠️ Are you sure you want to delete ALL chat history?")
        col1, col2 = st.columns(2)

        with col1:
            if st.button("✅ Yes, delete", key="btn_confirm_clear_chat"):
                st.session_state.messages = []
                st.session_state.session_id = str(uuid.uuid4())
                st.session_state.confirm_clear_chat = False
                st.success("Chat history cleared!")
                st.rerun()

        with col2:
            if st.button("❌ Cancel", key="btn_cancel_clear_chat"):
                st.session_state.confirm_clear_chat = False
                st.rerun()

    # ===== Clear Vector Store =====
    if "confirm_clear_vector" not in st.session_state:
        st.session_state.confirm_clear_vector = False

    if not st.session_state.confirm_clear_vector:
        if st.button("Clear Vector Store", key="btn_clear_vector"):
            st.session_state.confirm_clear_vector = True
            st.rerun()
    else:
        st.warning("⚠️ This will delete ALL uploaded documents & embeddings!")

        col1, col2 = st.columns(2)

        with col1:
            if st.button("✅ Yes, delete all", key="btn_confirm_clear_vector"):
                try:
                    if os.path.exists(settings.FAISS_INDEX_DIR):
                        shutil.rmtree(settings.FAISS_INDEX_DIR)

                    os.makedirs(settings.FAISS_INDEX_DIR, exist_ok=True)
                    st.session_state.session_id = str(uuid.uuid4())
                    st.session_state.documents = []
                    st.session_state.confirm_clear_vector = False
                    st.success("Vector store cleared!")
                    st.rerun()

                except Exception as e:
                    st.error(f"Error: {e}")

        with col2:
            if st.button("❌ Cancel", key="btn_cancel_clear_vector"):
                st.session_state.confirm_clear_vector = False
                st.rerun()
# Render Upload Section
def render_upload_section():
    st.header("📂 Document Upload")

    uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type=["pdf", "docx"],
        accept_multiple_files=True
    )

    if st.button("⚡ Process Documents", use_container_width=True):
        process_uploaded_files(uploaded_files)


def render_document_list():
    st.divider()
    st.markdown("### 📂 Uploaded Documents")

    docs = st.session_state.get("documents", [])

    if not docs:
        st.info("No documents uploaded.")
        return

    for doc in docs:
        st.markdown(f"""
        📄 **{doc['name']}**  
        🕒 {doc['upload_date']}  
        🏷️ {doc['type']}
        """)


def render_filter():
    st.divider()
    st.markdown("### 🔍 Filter Documents")

    docs = st.session_state.get("documents", [])

    if not docs:
        st.info("No documents available.")
        return None

    options = ["All"] + [doc["name"] for doc in docs]

    if st.session_state.get("clear_filter", False):
        st.session_state.doc_filter = "All"
        st.session_state.clear_filter = False

    selected = st.selectbox(
        "Select document",
        options,
        key="doc_filter"
    )

    st.caption(f"{len(docs)} documents loaded")

    if selected != "All":
        st.success(f"Filtering by: {selected}")

        if st.button("Clear Filter", use_container_width=True):
            st.session_state.clear_filter = True
            st.rerun()

        return {"source": selected}

    return None


# Process Uploaded Files
def process_uploaded_files(uploaded_files):
    if not uploaded_files:
        st.warning("Please upload at least one PDF.")
        return

    disabled = st.session_state.chunk_overlap >= st.session_state.chunk_size

    if st.session_state.chunk_overlap >= st.session_state.chunk_size:
        st.error("Invalid settings: Overlap must be smaller than chunk size.")
        st.button("⚡ Process Documents", disabled=disabled)
        return

    all_chunks = []
    progress = st.progress(0, text="Processing...")

    for i, file in enumerate(uploaded_files):
        path = os.path.join(settings.UPLOAD_DIR, file.name)

        with open(path, "wb") as f:
            f.write(file.getbuffer())

        doc_meta = {
            "name": file.name,
            "upload_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "type": "PDF"
        }

        st.session_state.documents.append(doc_meta)

        try:
            chunks = load_and_split_pdf(
                path,
                st.session_state.chunk_size,
                st.session_state.chunk_overlap
            )
            all_chunks.extend(chunks)

        except Exception as e:
            st.error(f"Error processing {file.name}")
            continue

        finally:
            if os.path.exists(path):
                os.remove(path)

        progress.progress((i + 1) / len(uploaded_files))

    if all_chunks:
        build_and_save_index(all_chunks)
        st.success(f"✅ Processed {len(all_chunks)} chunks successfully!")
    else:
        st.warning("⚠️ No data processed.")

# def render_rerank_comparison():
#     st.divider()
#     st.markdown("### 🔎 Compare Bi-Encoder & Cross-Encoder")
#     st.caption("Compare the results of data retrieval and re-ranking for a question..")

#     with st.form("rerank_compare_form"):
#         query = st.text_input("Enter a question to compare:", key="rerank_compare_query")
#         top_k = st.slider("Number of results from bi-encoder", 3, 20, 8)
#         rerank_k = st.slider("Number of re-ranked results", 1, 10, 3)
#         submitted = st.form_submit_button("Compare")

#     if submitted and query:
#         with st.spinner("Comparing..."):
#             try:
#                 result = compare_bi_vs_cross_encoder(query, top_k=top_k, rerank_k=rerank_k)
#                 st.markdown("#### Bi-Encoder Results (Retrieval)")
#                 for i, doc in enumerate(result["bi_encoder"]):
#                     st.markdown(f"**{i+1}.** {doc[:300]}{'...' if len(doc)>300 else ''}")
#                 st.markdown("#### Cross-Encoder Results (Re-ranking)")
#                 for i, doc in enumerate(result["cross_encoder"]):
#                     st.markdown(f"**{i+1}.** {doc[:300]}{'...' if len(doc)>300 else ''}")
#             except Exception as e:
#                 st.error(f"Error while comparing: {e}")


def render_settings():
    st.divider()
    st.markdown("### ⚙️ Settings")

    preset = st.selectbox(
        "⚡ Preset",
        ["Custom", "Fast", "Balanced", "High Accuracy"],
        key="preset_selectbox_1"  # Thêm key duy nhất
    )

    if preset == "Fast":
        st.session_state.chunk_size = 1500
        st.session_state.chunk_overlap = 50

    elif preset == "Balanced":
        st.session_state.chunk_size = 1000
        st.session_state.chunk_overlap = 100

    elif preset == "High Accuracy":
        st.session_state.chunk_size = 400
        st.session_state.chunk_overlap = 150

    # Slider chunk size
    chunk_size = st.slider(
        "Chunk Size",
        min_value=100,
        max_value=2000,
        step=100,
        value=st.session_state.chunk_size,
        help="Size of each text chunk"
    )

    # Slider overlap
    chunk_overlap = st.slider(
        "Chunk Overlap",
        min_value=0,
        max_value=500,
        step=10,
        value=st.session_state.chunk_overlap,
        help="Overlap between chunks"
    )

    # Validation
    if chunk_overlap >= chunk_size:
        st.warning("⚠️ Overlap must be smaller than chunk size")

    # Save lại state
    st.session_state.chunk_size = chunk_size
    st.session_state.chunk_overlap = chunk_overlap

    # Info
    st.caption(f"Chunk Size: {chunk_size} | Overlap: {chunk_overlap}")

    # Tips
    st.info("""
    💡 Tips:
    - Smaller chunks → better precision
    - Larger chunks → better context
    """)
# =====================================================================
# Main Side
def detect_language(text):
    if any(char in text for char in "ăâđêôơưáàảãạ"):
        return "vi"
    return "en"

def _render_confidence_badge(meta: dict):
    """Badge hiển thị confidence scores bên dưới mỗi câu trả lời."""
    score   = meta.get("confidence_score", 0.0)
    label   = meta.get("confidence_label", "medium")
    hops    = meta.get("total_hops", 1)
    retried = meta.get("retry_attempted", False)

    icon  = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(label, "🟡")
    title = (
        f"{icon} Confidence: {score:.0%}  ·  Hops: {hops}"
        + ("  ·  🔄 Retried" if retried else "")
    )

    with st.expander(title, expanded=False):
        col1, col2, col3 = st.columns(3)
        col1.metric("Relevance",  f"{meta.get('relevance_score', 0):.0%}")
        col2.metric("Support",    f"{meta.get('support_score', 0):.0%}")
        col3.metric("Confidence", f"{score:.0%}")

        if meta.get("rewritten_query"):
            st.caption(f"🔍 Rewritten: *{meta['rewritten_query']}*")
        if meta.get("reasoning"):
            st.caption(f"💭 Evaluator: {meta['reasoning']}")


def render_chat(filter_metadata):
    st.markdown("# 📚 SmartDoc AI")
    st.caption("🚀 Self-RAG · Multi-hop · Confidence Scoring")

    # ── Lịch sử chat ─────────────────────────────────────────────────────────
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "meta" in msg:
                _render_confidence_badge(msg["meta"])

    # ── Input ─────────────────────────────────────────────────────────────────
    if prompt := st.chat_input("Ask something..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            status = st.status("🔍 Processing...", expanded=False)

            try:
                with status:
                    st.write("✏️ Rewriting query...")

                # filter "All" → None (không filter)
                active_filter = (
                    filter_metadata
                    if filter_metadata and filter_metadata != "All"
                    else None
                )

                chain  = get_rag_chain(active_filter, st.session_state.session_id)
                result = chain.invoke(
                    {"input": prompt},
                    config={"configurable": {"session_id": st.session_state.session_id}},
                )

                answer = result["answer"]
                meta   = result.get("meta", {})

                status.update(
                    label=(
                        f"✅ Done — {meta.get('total_hops', 1)} hop(s)"
                        + (" · 🔄 Retried" if meta.get('retry_attempted') else "")
                    ),
                    state="complete",
                )

                # Warning nếu confidence thấp sau retry
                if meta.get("warning"):
                    st.warning(meta["warning"])

                # Câu trả lời
                st.markdown(answer)

                # Confidence badge
                _render_confidence_badge(meta)

                # Lưu session
                st.session_state.messages.append({
                    "role":    "assistant",
                    "content": answer,
                    "meta":    meta,
                })

            except ValueError:
                status.update(label="❌ Error", state="error")
                st.warning("Please upload and process documents first before asking questions.")
            except Exception as e:
                status.update(label="❌ Error", state="error")
                st.error("⚠️ Something went wrong. Please try again later.")
                if st.checkbox("View error details"):
                    st.exception(e)


