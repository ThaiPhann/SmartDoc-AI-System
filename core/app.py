import os
import streamlit as st
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

from chat_history import ChatHistoryManager
from citation_tracker import CitationTracker
from multi_doc_store import MultiDocStore

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="SmartDoc AI", layout="wide")

# ── Session state init ────────────────────────────────────────────────────────
if "store" not in st.session_state:
    st.session_state.emb = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"  # 768-dim
    )
    st.session_state.store = MultiDocStore(st.session_state.emb)
    st.session_state.history = ChatHistoryManager()

history_mgr: ChatHistoryManager = st.session_state.history
doc_store: MultiDocStore = st.session_state.store

try:
    llm = OllamaLLM(model="qwen2.5:7b")
except Exception as e:
    st.error(f"❌ Không thể kết nối Ollama. Hãy kiểm tra Ollama đang chạy. Chi tiết: {e}")
    st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📂 Quản lý tài liệu")

    uploaded_files = st.file_uploader(
        "Upload PDF", type="pdf", accept_multiple_files=True
    )

    if st.button("⬆️ Nạp tài liệu"):
        if uploaded_files:
            progress = st.progress(0)
            for idx, f in enumerate(uploaded_files):
                tmp_path = f"tmp_{f.name}"
                try:
                    # Ghi file tạm
                    with open(tmp_path, "wb") as tmp:
                        tmp.write(f.getbuffer())

                    # Loading
                    loader = PDFPlumberLoader(tmp_path)
                    raw_docs = loader.load()

                    # Splitting
                    with st.spinner(f"Splitting '{f.name}'..."):
                        splitter = RecursiveCharacterTextSplitter(
                            chunk_size=1000, chunk_overlap=100  # đúng theo tài liệu
                        )
                        splits = splitter.split_documents(raw_docs)

                    # Creating embeddings + indexing
                    with st.spinner(f"Creating embeddings '{f.name}'..."):
                        doc_store.add_documents(splits, f.name)

                except Exception as e:
                    st.error(f"❌ Lỗi khi xử lý '{f.name}': {e}. Kiểm tra định dạng file (phải là PDF).")
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

                progress.progress((idx + 1) / len(uploaded_files))

            st.success(f"✅ PDF uploaded successfully! Đã nạp {len(uploaded_files)} tài liệu.")
        else:
            st.warning("Vui lòng chọn ít nhất 1 file PDF.")

    st.divider()

    # ── Filter theo metadata ──────────────────────────────────────────────────
    st.subheader("🔍 Lọc tài liệu")

    available_files = doc_store.list_files()
    selected_file = st.selectbox(
        "Theo tên file:", ["Tất cả"] + available_files
    )

    available_dates = doc_store.list_upload_dates()
    selected_date = st.selectbox(
        "Theo ngày upload:", ["Tất cả"] + available_dates
    )

    # ── Metadata từng document ────────────────────────────────────────────────
    doc_meta_list = doc_store.list_documents_metadata()
    if doc_meta_list:
        st.divider()
        st.subheader("📋 Tài liệu đã nạp")
        for doc_meta in doc_meta_list:
            with st.expander(f"📄 {doc_meta['source']}", expanded=False):
                st.markdown(
                    f"- **Tên file:** `{doc_meta['source']}`\n"
                    f"- **Ngày upload:** {doc_meta['upload_date']}\n"
                    f"- **Loại:** {doc_meta['file_type']}"
                )

    # Lịch sử hỏi đáp
    history_mgr.display_sidebar()

# ── Main area ─────────────────────────────────────────────────────────────────
st.title("🤖 SmartDoc AI — RAG System")

if not doc_store.list_files():
    st.info("👆 Hãy upload và nạp tài liệu PDF ở sidebar để bắt đầu.")

# Hiển thị toàn bộ lịch sử hội thoại (kèm citations)
history_mgr.display_chat_interface()

# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Nhập câu hỏi của bạn..."):

    with st.chat_message("user"):
        st.markdown(prompt)

    # ── RAG: retrieve relevant chunks ─────────────────────────────────────────
    relevant_docs = doc_store.search(
        prompt,
        filter_file=selected_file,
        filter_date=selected_date,
    )
    citations = CitationTracker.extract_sources(relevant_docs) if relevant_docs else []
    context_text = "\n\n---\n\n".join([d.page_content for d in relevant_docs])

    doc_sources = (
        ", ".join(sorted(set(c["file"] for c in citations)))
        if citations else "không có"
    )

    # ── Prompt engineering ─────────────────────────────────────────────────────
    if context_text.strip():
        full_prompt = f"""Bạn là trợ lý AI chỉ trả lời dựa trên tài liệu được cung cấp.

QUY TẮC BẮT BUỘC:
1. Chỉ sử dụng thông tin trong phần [CONTEXT] bên dưới để trả lời.
2. Nếu câu hỏi không liên quan đến context hoặc context không đủ thông tin, \
bạn PHẢI trả lời đúng câu này (không thêm gì): \
"Tôi xin lỗi, thông tin này không có trong tài liệu bạn đã cung cấp."
3. Không được bịa đặt, không dùng kiến thức bên ngoài tài liệu.
4. Tài liệu đang dùng: {doc_sources}

[CONTEXT]
{context_text}

[CÂU HỎI]
{prompt}

[TRẢ LỜI]"""
    else:
        full_prompt = None

    # ── Gọi LLM ───────────────────────────────────────────────────────────────
    REFUSAL_PHRASE = "Tôi xin lỗi, thông tin này không có trong tài liệu bạn đã cung cấp."

    if full_prompt is None:
        response = REFUSAL_PHRASE
    else:
        try:
            with st.spinner("Processing your query..."):
                response = llm.invoke(full_prompt)
        except Exception as e:
            response = REFUSAL_PHRASE
            st.error(f"❌ Lỗi khi gọi LLM: {e}. Kiểm tra Ollama đang chạy.")

    # ── Response + Citations ───────────────────────────────────────────────────
    is_refusal = REFUSAL_PHRASE in response or response.strip() == REFUSAL_PHRASE
    final_citations = None if is_refusal else (citations if citations else None)

    with st.chat_message("assistant"):
        st.markdown("**Response**")
        st.markdown(response)
        if final_citations:
            CitationTracker.display_with_highlight(final_citations, query=prompt)

    history_mgr.add_message("user", prompt)
    history_mgr.add_message("assistant", response, final_citations)

    st.rerun()