from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from core.vector_store import load_index
from core.llm_engine import get_llm
from config import settings

from sentence_transformers.cross_encoder import CrossEncoder

import threading


RAG_PROMPT_TEMPLATE = """
You are a helpful and intelligent document assistant. Use the following retrieved context to answer the user's question accurately.
If the answer is not contained in the context, say "I don't know based on the provided document." Do not try to make up an answer.
Answer in the same language as the user's question.

Context:
{context}

Question: {question}

Answer:
"""

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# Singleton pattern cho CrossEncoder
_cross_encoder_model = None
_cross_encoder_lock = threading.Lock()
def get_cross_encoder(device="cpu"):
    global _cross_encoder_model
    if _cross_encoder_model is None:
        with _cross_encoder_lock:
            if _cross_encoder_model is None:
                _cross_encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device=device)
    return _cross_encoder_model



def re_rank_documents(query, documents, top_k=5, device="cpu"):
    """
    Sắp xếp lại thứ hạng các tài liệu dựa trên mức độ liên quan đến truy vấn bằng Cross-Encoder.
    """
    try:
        cross_encoder_model = get_cross_encoder(device=device)
        pairs = [(query, doc.page_content) for doc in documents]
        scores = cross_encoder_model.predict(pairs)
        scored_docs = zip(scores, documents)
        sorted_docs = sorted(scored_docs, reverse=True)
        ranked_documents = [doc for _, doc in sorted_docs][:top_k]
        return ranked_documents
    except Exception as e:
        print(f"[CrossEncoder] Error in re-ranking: {str(e)}")
        raise


import time
def get_rag_chain(query, log_latency=False):
    """
    Builds the Retrieval-Augmented Generation chain with Cross-Encoder re-ranking.
    Nếu log_latency=True, sẽ in thời gian từng bước.
    """
    try:
        t0 = time.time() if log_latency else None
        vector_store = load_index()
        if not vector_store:
            raise ValueError("FAISS index not found. Please upload and process a document first.")

        initial_k = getattr(settings, "TOP_K_RETRIEVAL", 15)
        rerank_k = getattr(settings, "TOP_K_RERANK", 5)
        device = getattr(settings, "CROSS_ENCODER_DEVICE", "cpu")

        retriever = vector_store.as_retriever(search_kwargs={"k": initial_k})
        retrieved_docs = retriever.get_relevant_documents(query)
        t1 = time.time() if log_latency else None

        re_ranked_docs = re_rank_documents(query, retrieved_docs, top_k=rerank_k, device=device)
        t2 = time.time() if log_latency else None

        llm = get_llm()
        prompt = PromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

        rag_chain = (
            {"context": RunnableLambda(lambda x: format_docs(re_ranked_docs)), "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

        if log_latency:
            print(f"[Latency] Retrieval: {(t1-t0):.3f}s | Re-rank: {(t2-t1):.3f}s | Total: {(t2-t0):.3f}s")

        return rag_chain
    except Exception as e:
        print(f"Error in creating RAG chain: {str(e)}")
        raise

# Hàm trả về kết quả chỉ dùng bi-encoder (không re-rank)
def get_bi_encoder_results(query, top_k=5):
    """
    Trả về danh sách tài liệu từ bi-encoder (vector search) không qua re-rank.
    """
    try:
        vector_store = load_index()
        if not vector_store:
            raise ValueError("FAISS index not found. Please upload and process a document first.")
        retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
        retrieved_docs = retriever.get_relevant_documents(query)
        return retrieved_docs
    except Exception as e:
        print(f"Error in bi-encoder retrieval: {str(e)}")
        raise

# Hàm so sánh kết quả bi-encoder và cross-encoder
def compare_bi_vs_cross_encoder(query, top_k=10, rerank_k=5, device="cpu"):
    """
    So sánh kết quả giữa bi-encoder và cross-encoder re-ranking.
    Trả về dict với hai danh sách tài liệu.
    """
    try:
        bi_docs = get_bi_encoder_results(query, top_k=top_k)
        cross_docs = re_rank_documents(query, bi_docs, top_k=rerank_k, device=device)
        return {
            "bi_encoder": [doc.page_content for doc in bi_docs],
            "cross_encoder": [doc.page_content for doc in cross_docs]
        }
    except Exception as e:
        print(f"Error in compare_bi_vs_cross_encoder: {str(e)}")
        raise

def rewrite_query(query):
    """
    Tùy chọn: Sử dụng LLM để viết lại truy vấn nếu cần thiết, giúp cải thiện kết quả retrieval.
    """
    try:
        llm = get_llm()
        rewrite_prompt = f"Hãy viết lại câu hỏi sau cho rõ ràng, cụ thể và dễ truy xuất thông tin hơn:\n{query}"
        rewritten_query = llm.invoke(rewrite_prompt)
        return rewritten_query.strip()
    except Exception as e:
        print(f"Error in rewriting query: {str(e)}")
        raise

def get_self_rag_chain(query, max_iterations=3, log_latency=False):
    """
    RAG chain có khả năng tự cải thiện bằng cách sử dụng phản hồi của chính nó.
    """
    try:
        for i in range(max_iterations):
            rag_chain = get_rag_chain(query, log_latency=log_latency)
            answer = rag_chain.invoke(query)
            print(f"Iteration {i+1} - Answer: {answer}")

            # Đánh giá phản hồi và nếu không đủ tốt, có thể điều chỉnh truy vấn hoặc cách lấy tài liệu
            review_prompt = f"Đánh giá câu trả lời sau dựa trên context: {answer}\nCâu trả lời có chính xác, đầy đủ không? Nếu không, hãy đề xuất cải thiện."
            review_llm = get_llm()
            review = review_llm.invoke(review_prompt)

            if "đầy đủ" in review.lower() or "chính xác" in review.lower():
                return answer
            # Viết lại truy vấn để cải thiện kết quả retrieval cho lần tiếp theo
            query = rewrite_query(query)
        return answer
    except Exception as e:
        print(f"Error in creating self-improving RAG chain: {str(e)}")
        raise