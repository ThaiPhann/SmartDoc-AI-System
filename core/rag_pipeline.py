from langchain.chains import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

from core.vector_store import load_index
from core.llm_engine import get_llm
from core.query_rewriter import rewrite_query
from core.self_rag_evaluator import evaluate_answer
from core.multi_hop import run_multi_hop_retrieval
from config import settings

from sentence_transformers.cross_encoder import CrossEncoder
from sentence_transformers import SentenceTransformer

import faiss
import numpy as np

import threading


import logging
logger = logging.getLogger(__name__)
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ── Session store ─────────────────────────────────────────────────────────────
_session_store: dict[str, BaseChatMessageHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in _session_store:
        _session_store[session_id] = ChatMessageHistory()
    return _session_store[session_id]


# ── Prompts (giữ nguyên của bạn) ─────────────────────────────────────────────
CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a question rewriter for a document assistant.\n\n"
     "CRITICAL RULES (MUST FOLLOW):\n"
     "- ONLY output the rewritten question.\n"
     "- DO NOT answer the question.\n"
     "- DO NOT explain anything.\n"
     "- DO NOT add any extra text.\n"
     "- DO NOT change the language.\n"
     "- NEVER translate the question.\n"
     "LANGUAGE RULE:\n"
     "- Detect the language of the user's question.\n"
     "- The output MUST be in the SAME language.\n"
     "TASK:\n"
     "Given the chat history and the latest user question, rewrite the question "
     "so that it is fully standalone and can be understood without the chat history.\n"
     "If the question is already clear, return it unchanged.\n\n"
     "OUTPUT FORMAT:\n"
     "- Return ONLY the final rewritten question.\n"
     "- No prefix, no explanation, no quotation marks."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful and intelligent document assistant.\n\n"
     "CRITICAL LANGUAGE RULE:\n"
     "- Detect the language of the user's question.\n"
     "- You MUST answer in that language.\n"
     "- This rule OVERRIDES all other instructions.\n"
     "- Even if the context is in a different language, DO NOT switch language.\n"
     "STRICT RULE:\n"
     "- ONLY use the provided context to answer.\n"
     "- DO NOT use external knowledge.\n"
     "- DO NOT make up information.\n"
     "FALLBACK RULE:\n"
     "- If the answer is NOT found in the context, say EXACTLY:\n"
     "\"I don't know based on the provided document.\"\n"
     "ANSWER STYLE:\n"
     "- Be concise and clear.\n"
     "- Do not repeat the question.\n"
     "- Do not include irrelevant information.\n\n"
     "Context:\n{context}"),
    ("human", "{input}"),
])


def _format_chat_history(history: BaseChatMessageHistory) -> str:
    """Dùng để truyền vào query_rewriter (plain text)."""
    messages = history.messages[-6:]
    if not messages:
        return ""
    return "\n".join(
        f"{'User' if m.type == 'human' else 'Assistant'}: {m.content}"
        for m in messages
    )


def _build_retriever(vector_store, filter_metadata):
    """Tạo retriever với hoặc không có filter."""
    search_kwargs = {"k": settings.TOP_K_RETRIEVAL}
    if filter_metadata:
        search_kwargs["filter"] = filter_metadata
    return vector_store.as_retriever(search_kwargs=search_kwargs)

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
def get_rag_chain(filter_metadata=None, session_id: str = "default", log_latency=False):
    try:
        """
        Advanced RAG chain tích hợp:
        - Cross-Encoder re-ranking
        - Query Rewriting
        - Multi-hop Retrieval (tối đa 3 vòng)
        - Self-RAG Evaluation + Retry
        - Conversational Memory

        Trả về dict: {"answer": str, "docs": list, "meta": dict}
        Nếu log_latency=True, sẽ in thời gian từng bước.
        """   
        t0 = time.time() if log_latency else None
        vector_store = load_index()
        if not vector_store:
            raise ValueError("FAISS index not found. Please upload and process a document first.")
        llm       = get_llm()
        retriever = _build_retriever(vector_store, filter_metadata)
        history   = get_session_history(session_id)

        # Dùng CONTEXTUALIZE_PROMPT gốc của bạn cho history-aware retriever
        history_aware_retriever = create_history_aware_retriever(
            llm, retriever, CONTEXTUALIZE_PROMPT
        )
        
        if log_latency:
            t1 = time.time()  # Ghi lại thời gian sau khi load dữ liệu
            print(f"Time to load vector store and setup: {(t1 - t0):.3f}s")
        
        def _run_advanced(inputs: dict) -> dict:
            """
            Hàm xử lý chính — chạy toàn bộ Advanced RAG pipeline.
            Được gọi bên trong RunnableWithMessageHistory nên
            chat_history đã được inject tự động vào inputs.
            """
            question    = inputs["input"]
            chat_msgs   = inputs.get("chat_history", [])

            # Chuyển chat_history (list of BaseMessage) sang plain text
            # để truyền vào query_rewriter
            chat_text = "\n".join(
                f"{'User' if m.type == 'human' else 'Assistant'}: {m.content}"
                for m in chat_msgs[-6:]
            )

            # ── 1. Query Rewriting ────────────────────────────────────────────
            rewritten = rewrite_query(question, chat_context=chat_text)
            logger.info(f"Rewritten: '{question}' → '{rewritten}'")

            # ── 2. Multi-hop Retrieval (vòng 1) ──────────────────────────────
            t2 = time.time()  # Ghi lại thời gian sau Multi-hop retrieval
            hop_result = run_multi_hop_retrieval(
                original_question=question,
                rewritten_query=rewritten,
                retriever=retriever,
                llm=llm,
                needs_more_info=False,
            )
            docs    = hop_result.all_docs
            context = hop_result.combined_context

            if log_latency:
                t3 = time.time()  # Thời gian sau Multi-hop retrieval
                print(f"Time to complete Multi-hop Retrieval: {(t3 - t2):.3f}s")


            # ── 3. Sinh câu trả lời lần đầu ──────────────────────────────────
            answer = (QA_PROMPT | llm | StrOutputParser()).invoke({
                "input": question,
                "context": context,
            })

            # ── 4. Self-RAG Evaluation ────────────────────────────────────────
            eval_result = evaluate_answer(
                question=question,
                context=context,
                answer=answer,
            )
            logger.info(f"Eval #1 — confidence: {eval_result.confidence_score:.2f}")

            retry_attempted = False
            warning         = None

            
            # ── 5. Retry nếu cần ─────────────────────────────────────────────
            if eval_result.needs_retry:
                retry_attempted = True
                logger.info("Retrying with multi-hop...")

                hop_retry = run_multi_hop_retrieval(
                    original_question=question,
                    rewritten_query=rewritten,
                    retriever=retriever,
                    llm=llm,
                    needs_more_info=True,
                )

                answer_retry = (QA_PROMPT | llm | StrOutputParser()).invoke({
                    "input": question,
                    "context": hop_retry.combined_context,
                })

                eval_retry = evaluate_answer(
                    question=question,
                    context=hop_retry.combined_context,
                    answer=answer_retry,
                )
                logger.info(f"Eval #2 — confidence: {eval_retry.confidence_score:.2f}")

                # Giữ kết quả tốt hơn
                if eval_retry.confidence_score >= eval_result.confidence_score:
                    answer      = answer_retry
                    eval_result = eval_retry
                    docs        = hop_retry.all_docs

                if not eval_result.is_sufficient:
                    warning = (
                        f"⚠️ Độ tin cậy thấp ({eval_result.confidence_score:.0%}). "
                        "Tài liệu có thể không chứa đủ thông tin."
                    )

                # # ── 6. Re-rank documents using Cross-Encoder (Sắp xếp lại tài liệu dựa trên câu hỏi và câu trả lời)
                # ranked_docs = re_rank_documents(question, docs, top_k=5, device="cpu")
                # ranked_context = format_docs(ranked_docs)  # Sử dụng tài liệu đã xếp hạng lại

                # # ── 7. Sinh câu trả lời từ context đã re-rank (Câu trả lời cuối cùng) ─────────────────
                # final_answer = (QA_PROMPT | llm | StrOutputParser()).invoke({
                #     "input": question,
                #     "context": ranked_context,
                # })

                # if log_latency:
                #     t4 = time.time()  # Thời gian sau khi re-ranking và sinh câu trả lời
                #     print(f"Time to complete re-ranking and generate final answer: {(t4 - t3):.3f}s")

            return {
                "answer": answer,
                "docs":   docs,
                "meta": {
                    "confidence_score":  eval_result.confidence_score,
                    "relevance_score":   eval_result.relevance_score,
                    "support_score":     eval_result.support_score,
                    "confidence_label":  eval_result.confidence_score >= 0.75 and "high"
                                        or eval_result.confidence_score >= 0.5 and "medium"
                                        or "low",
                    "rewritten_query":   rewritten,
                    "total_hops":        hop_result.total_hops,
                    "retry_attempted":   retry_attempted,
                    "reasoning":         eval_result.reasoning,
                    "warning":           warning,
                }
            }

        # Bọc bằng RunnableWithMessageHistory để tự động quản lý memory
        chain = RunnableWithMessageHistory(
            # Dùng RunnablePassthrough để bridge vào _run_advanced
            RunnablePassthrough() | _run_advanced,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )
        
        return chain
    except Exception as e:
        logger.error(f"Error in get_rag_chain: {str(e)}")
        raise
    
    

# Hàm trả về kết quả chỉ dùng bi-encoder (không re-rank)
def get_bi_encoder_results(query, documents, top_k=5):
    """
    Trả về danh sách tài liệu từ bi-encoder (vector search) không qua re-rank.
    Sử dụng FAISS để tìm kiếm tài liệu có liên quan nhất dựa trên embedding của câu hỏi.
    """
    try:
        # Tải mô hình Bi-Encoder (sentence-transformer)
        model = SentenceTransformer('sts-GBERT-bi-encoder')  # Hoặc mô hình khác như 'paraphrase-MiniLM-L6-v2'

        # Tạo các vector embedding từ câu hỏi và tài liệu
        query_embedding = model.encode([query])[0]  # Encoding câu hỏi
        doc_embeddings = model.encode(documents)  # Encoding tài liệu

        # Tạo index FAISS cho việc tìm kiếm k-NN
        index = faiss.IndexFlatL2(doc_embeddings.shape[1])  # Dùng L2 distance để tính độ tương đồng
        index.add(np.array(doc_embeddings))  # Thêm các embedding tài liệu vào FAISS

        # Tìm các tài liệu gần nhất với câu hỏi
        D, I = index.search(np.array([query_embedding]), top_k)  # Tìm kiếm k tài liệu gần nhất

        # Trả về các tài liệu đã tìm được
        ranked_docs = [documents[i] for i in I[0]]  # Lấy các tài liệu tương ứng
        return ranked_docs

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

