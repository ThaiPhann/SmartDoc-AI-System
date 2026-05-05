import os
import pandas as pd
from config import settings
from core.document_processor import load_and_split_document
from core.vector_store import build_and_save_index, load_index
from core.rag_pipeline import re_rank_documents, get_bi_encoder_results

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

# Chỉ nạp 1 file duy nhất theo yêu cầu
TEST_FILE = os.path.join(settings.DATA_DIR, "Q4_test.docx")

STOPWORDS = ["là", "gì", "các", "trong", "những", "và", "của", "được", "cho", "với"]

# =========================
# HELPER
# =========================

def extract_keywords(question):
    words = question.lower().split()
    return [w for w in words if w not in STOPWORDS]

def evaluate_top_1(query, docs):
    """
    Tính điểm chính xác dựa trên tài liệu đứng ĐẦU TIÊN (Top-1).
    Đây là cách duy nhất để thấy sự khác biệt khi Bi và Cross dùng chung tập dữ liệu.
    """
    if not docs: return 0
    
    # Chỉ lấy content của document ở vị trí số 0
    top_content = docs[0].lower()
    keywords = extract_keywords(query)
    
    if not keywords: return 0
    
    match_count = sum(1 for kw in keywords if kw in top_content)
    # Trả về 1 nếu tài liệu hạng 1 khớp >= 60% từ khóa
    return 1 if (match_count / len(keywords)) >= 0.6 else 0

# =========================
# MAIN
# =========================

def run_benchmark():
    results = []

    for size in CHUNK_SIZES:
        for overlap in OVERLAPS:
            print(f"\n🔍 Testing chunk_size={size}, overlap={overlap}")

            # 1. Chunking & Indexing
            if not os.path.exists(TEST_FILE):
                print(f"❌ Không tìm thấy file: {TEST_FILE}")
                continue
                
            chunks = load_and_split_document(TEST_FILE, chunk_size=size, chunk_overlap=overlap)
            print(f"📄 Total chunks: {len(chunks)}")

            build_and_save_index(chunks)
            
            bi_total_score = 0
            cross_total_score = 0

            # 2. Chạy test từng câu hỏi
            for q in TEST_QUESTIONS:
                # Lấy Top 5 từ Bi-Encoder
                bi_docs = get_bi_encoder_results(q, top_k=5)
                # Chuyển object sang text để tính điểm
                bi_contents = [d.page_content for d in bi_docs]
                bi_total_score += evaluate_top_1(q, bi_contents)

                # Re-rank chính 5 cái đó bằng Cross-Encoder
                cross_docs = re_rank_documents(q, bi_docs, top_k=5)
                cross_contents = [d.page_content for d in cross_docs]
                cross_total_score += evaluate_top_1(q, cross_contents)

            # 3. Tính accuracy trung bình cho batch này
            bi_acc = bi_total_score / len(TEST_QUESTIONS)
            cross_acc = cross_total_score / len(TEST_QUESTIONS)

            print(f"🚀 Bi-Encoder Top-1 Acc: {bi_acc:.2f}")
            print(f"🎯 Cross-Encoder Top-1 Acc: {cross_acc:.2f}")

            results.append({
                "chunk_size": size,
                "overlap": overlap,
                "num_chunks": len(chunks),
                "bi_encoder_acc": round(bi_acc, 2),
                "cross_encoder_acc": round(cross_acc, 2)
            })

    # Lưu kết quả
    df = pd.DataFrame(results)
    output_path = os.path.join(settings.DATA_DIR, "Q9_cross_bi_results_final.csv")
    df.to_csv(output_path, index=False)

    print("\n✅ DONE Benchmarking!")
    print(df)

if __name__ == "__main__":
    run_benchmark()