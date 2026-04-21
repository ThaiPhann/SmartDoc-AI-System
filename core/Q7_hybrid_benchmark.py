import os
import pandas as pd

from config import settings
from core.document_processor import load_and_split_document
from core.vector_store import build_and_save_index, load_index
from core.rag_pipeline import create_bm25_retriever

from langchain.retrievers import EnsembleRetriever

# =========================
# CONFIG TEST
# =========================

CHUNK_SIZES = [500, 1000, 1500, 2000]
OVERLAPS = [50, 100, 200]

TEST_QUESTIONS = [
    "Workflow trong N8N gồm những thành phần nào và cách hoạt động của nó ra sao",
    "Trigger Node và Action Node khác nhau như thế nào trong workflow N8N",
    "Conditional Node giúp workflow trở nên thông minh và linh hoạt như thế nào",
    "Trong bài toán quản lý chi tiêu, workflow xử lý dữ liệu qua những bước nào",
    "N8N có những ưu điểm gì và được ứng dụng trong các lĩnh vực nào",
    "Vì sao cần chia nhỏ workflow và xử lý lỗi khi sử dụng N8N",
    "Quy trình xây dựng một workflow hoàn chỉnh trong N8N gồm những bước nào",
    "Webhook, Cron và Email Trigger khác nhau ở điểm nào",
    "Data Flow trong N8N hoạt động như thế nào và tại sao lại quan trọng",
    "Tại sao N8N phù hợp với developer hơn so với các công cụ như Zapier"
]

TEST_FILE = os.path.join(settings.DATA_DIR, "Q4_test.docx")

STOPWORDS = [
    "là", "gì", "các", "trong", "những",
    "và", "của", "được", "cho", "với"
]

# =========================
# HELPER
# =========================

def extract_keywords(question):
    words = question.lower().split()
    return [w for w in words if w not in STOPWORDS]


def evaluate(retriever, questions):
    score = 0

    for q in questions:
        docs = retriever.get_relevant_documents(q)
        context = " ".join([d.page_content for d in docs]).lower()

        keywords = extract_keywords(q)

        match_count = sum(1 for kw in keywords if kw in context)

        if len(keywords) > 0 and (match_count / len(keywords)) >= 0.6:
            score += 1

    return score / len(questions)


# =========================
# MAIN
# =========================

def run_benchmark():
    results = []

    for size in CHUNK_SIZES:
        for overlap in OVERLAPS:
            print(f"\n🔍 Testing chunk_size={size}, overlap={overlap}")

            # 1. Chunking
            chunks = load_and_split_document(
                TEST_FILE,
                chunk_size=size,
                chunk_overlap=overlap
            )

            print(f"📄 Total chunks: {len(chunks)}")

            # 2. Build index
            build_and_save_index(chunks)
            vector_store = load_index()

            # =========================
            # VECTOR ONLY
            # =========================
            vector_retriever = vector_store.as_retriever(
                search_kwargs={"k": 3}
            )

            vector_acc = evaluate(vector_retriever, TEST_QUESTIONS)

            # =========================
            # HYBRID (VECTOR + BM25)
            # =========================
            bm25 = create_bm25_retriever(vector_store)

            hybrid_retriever = EnsembleRetriever(
                retrievers=[vector_retriever, bm25],
                weights=[0.5, 0.5]
            )

            hybrid_acc = evaluate(hybrid_retriever, TEST_QUESTIONS)

            print(f"🎯 Vector Accuracy : {vector_acc:.2f}")
            print(f"🚀 Hybrid Accuracy: {hybrid_acc:.2f}")

            results.append({
                "chunk_size": size,
                "overlap": overlap,
                "num_chunks": len(chunks),
                "vector_acc": round(vector_acc, 2),
                "hybrid_acc": round(hybrid_acc, 2)
            })

    # =========================
    # SAVE CSV
    # =========================
    df = pd.DataFrame(results)
    output_path = os.path.join(settings.DATA_DIR, "Q7_hybrid_results.csv")
    df.to_csv(output_path, index=False)

    print("\n✅ DONE Q7!")
    print(df)


if __name__ == "__main__":
    run_benchmark()

## dùng lệnh: python -m core.Q7_hybrid_benchmark  chạy trong terminal để test