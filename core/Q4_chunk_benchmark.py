import os
import pandas as pd

from config import settings
from core.document_processor import load_and_split_document
from core.vector_store import build_and_save_index, load_index

# =========================
# CONFIG TEST
# =========================

CHUNK_SIZES = [500, 1000, 1500, 2000]
OVERLAPS = [50, 100, 200]

TEST_QUESTIONS = [
     # 1. cần combine nhiều phần
    "Workflow trong N8N gồm những thành phần nào và hoạt động ra sao",

    # 2. phải lấy từ nhiều section
    "Trigger Node và Action Node khác nhau ở vai trò trong workflow như thế nào",

    # 3. cần đọc cả phần logic + ví dụ
    "Conditional Node giúp workflow thông minh hơn như thế nào",

    # 4. phải kết hợp demo + lý thuyết
    "Trong ví dụ quản lý chi tiêu, workflow hoạt động qua những bước nào",

    # 5. cần lấy từ nhiều mục khác nhau
    "N8N có ưu điểm gì và được ứng dụng trong những lĩnh vực nào",

    # 6. câu này rất quan trọng (khó hơn)
    "Vì sao cần chia nhỏ workflow và xử lý lỗi trong N8N"
]

TEST_FILE = os.path.join(settings.DATA_DIR, "Q4_test.docx")

# Stopwords đơn giản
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

        # đếm số keyword match
        match_count = sum(1 for kw in keywords if kw in context)

        # nếu match >= 60% keyword thì tính đúng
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
            retriever = vector_store.as_retriever(
                search_kwargs={"k": 1}
            )

            # 3. Evaluate
            accuracy = evaluate(retriever, TEST_QUESTIONS)

            print(f"🎯 Accuracy: {accuracy:.2f}")

            results.append({
                "chunk_size": size,
                "overlap": overlap,
                "num_chunks": len(chunks),
                "accuracy": round(accuracy, 2)
            })

    # Save CSV
    df = pd.DataFrame(results)
    output_path = os.path.join(settings.DATA_DIR, "Q4_chunk_results.csv")
    df.to_csv(output_path, index=False)

    print("\n✅ Done!")
    print(df)


if __name__ == "__main__":
    run_benchmark()

# dùng lệnh: python -m core.Q4_chunk_benchmark  chạy trong terminal để test