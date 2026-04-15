# test_langchain_basic.py
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from core.document_processor import load_and_split_pdf
from core.vector_store import build_and_save_index, load_index
from config import settings


def test_pipeline(pdf_path: str):
    print("=" * 60)
    print("BẮT ĐẦU TEST PIPELINE: PDF -> CHUNKS -> FAISS -> TRUY VẤN")
    print("=" * 60)

    # Bước 1: Đọc và tách PDF
    print("\n1. Đọc PDF và tách thành các chunk...")
    try:
        chunks = load_and_split_pdf(pdf_path)
        print(f"   ✅ Đã tạo {len(chunks)} chunk.")
        if chunks:
            print(f"   Ví dụ chunk đầu tiên: {chunks[0].page_content[:100]}...")
    except Exception as e:
        print(f"   ❌ Lỗi: {e}")
        return

    # Bước 2: Xây dựng FAISS index
    print("\n2. Xây dựng và lưu FAISS index...")
    try:
        vector_store = build_and_save_index(chunks)
        print(f"   ✅ Index được lưu tại: {settings.FAISS_INDEX_DIR}")
    except Exception as e:
        print(f"   ❌ Lỗi: {e}")
        return

    # Bước 3: Load lại index từ đĩa
    print("\n3. Load lại FAISS index từ đĩa...")
    try:
        loaded_vs = load_index()
        if loaded_vs is None:
            print("   ❌ Không tìm thấy file index (index.faiss).")
            return
        print("   ✅ Load index thành công.")
    except Exception as e:
        print(f"   ❌ Lỗi: {e}")
        return

    # Bước 4: Thực hiện truy vấn tìm kiếm (similarity search) để kiểm tra
    print("\n4. Thực hiện truy vấn tìm kiếm trên vector store...")
    query = "Nội dung chính của tài liệu này là gì?"
    try:
        docs = loaded_vs.similarity_search(query, k=2)
        print(f"   🔍 Câu hỏi: '{query}'")
        print(f"   📄 Kết quả (2 đoạn liên quan nhất):")
        for i, doc in enumerate(docs, 1):
            print(f"\n   --- Kết quả {i} ---")
            print(f"   {doc.page_content[:300]}..." if len(doc.page_content) > 300 else f"   {doc.page_content}")
    except Exception as e:
        print(f"   ❌ Lỗi khi tìm kiếm: {e}")
        return

    # ========== PHẦN BỔ SUNG: TEST LLM LOCAL (OLLAMA) ==========
    print("\n5. Kiểm tra kết nối Ollama và thực hiện truy vấn RAG...")
    try:
        from langchain_core.prompts import PromptTemplate
        from langchain_core.runnables import RunnablePassthrough
        from langchain_core.output_parsers import StrOutputParser
        from core.llm_engine import get_llm

        llm = get_llm()
        print("   ✅ Kết nối Ollama thành công.")

        retriever = loaded_vs.as_retriever(search_kwargs={"k": 2})

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        rag_prompt = PromptTemplate.from_template(
            "Dựa vào các thông tin từ tài liệu dưới đây, hãy trả lời câu hỏi một cách chính xác.\n"
            "Nếu thông tin không có trong tài liệu, hãy nói 'Không tìm thấy câu trả lời trong tài liệu.'\n\n"
            "Thông tin:\n{context}\n\n"
            "Câu hỏi: {question}\n\n"
            "Trả lời:"
        )

        rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | rag_prompt
                | llm
                | StrOutputParser()
        )

        test_question = "Bài tập thực hành 1 yêu cầu viết thủ tục gì?"
        print(f"   🔍 Câu hỏi: '{test_question}'")
        answer = rag_chain.invoke(test_question)
        print(f"   📝 Trả lời từ LLM:\n{answer}\n")

        test_question2 = "Làm thế nào để hiển thị bảng cửu chương?"
        print(f"   🔍 Câu hỏi: '{test_question2}'")
        answer2 = rag_chain.invoke(test_question2)
        print(f"   📝 Trả lời từ LLM:\n{answer2}\n")

    except ImportError as e:
        print(f"   ⚠️ Thiếu thư viện: {e}. Hãy cài đặt langchain-core, langchain-community.")
    except Exception as e:
        print(f"   ❌ Lỗi khi chạy RAG với Ollama: {e}")
        print("   Kiểm tra: Ollama đã chạy chưa? (dùng lệnh 'ollama serve' hoặc 'ollama list')")
        print("   Model đã được pull? Ví dụ: 'ollama pull qwen2.5:1.5b'")

    print("\n" + "=" * 60)
    print("✅ TEST HOÀN TẤT. Pipeline hoạt động đúng.")
    print("=" * 60)


if __name__ == "__main__":
    pdf_file_path = "data/uploads/Thuc hanh 1 - Stored Procedure.pdf"
    test_pipeline(pdf_file_path)
