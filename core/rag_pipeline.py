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
        raise


def get_rag_chain(query):
    """
    Builds the Retrieval-Augmented Generation chain.
    """
    try:
        # Tải index và retriever
        vector_store = load_index()
        if not vector_store:
            raise ValueError("FAISS index not found. Please upload and process a document first.")

        # Tăng số lượng tài liệu lấy từ retriever để re-rank
        initial_k = getattr(settings, "TOP_K_RETRIEVAL", 15)
        rerank_k = getattr(settings, "TOP_K_RERANK", 5)
        device = getattr(settings, "CROSS_ENCODER_DEVICE", "cpu")

        retriever = vector_store.as_retriever(search_kwargs={"k": initial_k})
        retrieved_docs = retriever.get_relevant_documents(query)

        # Re-rank chỉ top rerank_k tài liệu tốt nhất
        re_ranked_docs = re_rank_documents(query, retrieved_docs, top_k=rerank_k, device=device)

        llm = get_llm()
        prompt = PromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

        rag_chain = (
            {"context": RunnableLambda(lambda x: format_docs(re_ranked_docs)), "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

        return rag_chain
    except Exception as e:
        print(f"Error in creating RAG chain: {str(e)}")  # In lỗi chi tiết nếu có
        raise