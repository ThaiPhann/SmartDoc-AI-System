from langchain.chains import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain.retrievers import BM25Retriever, EnsembleRetriever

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
import time
import logging
import torch

from huggingface_hub import login
login(token=settings.HF_TOKEN)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logger = logging.getLogger(__name__)


# ── Prompts ───────────────────────────────────────────────────────────────────

RAG_PROMPT_TEMPLATE = """
You are a helpful and intelligent document assistant.

STRICT RULE:
- ALWAYS answer in the SAME language as the user's question.
- NEVER switch language.
- If the question is in Vietnamese, answer ONLY in Vietnamese.
- If the question is in English, answer ONLY in English.

If the answer is not in the context, say:
"I don't know based on the provided document."

Context:
{context}

Question: {question}

Answer:
"""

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


# ── Session store ─────────────────────────────────────────────────────────────

_session_store: dict[str, BaseChatMessageHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in _session_store:
        _session_store[session_id] = ChatMessageHistory()
    return _session_store[session_id]


# ── Helpers ───────────────────────────────────────────────────────────────────

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def _format_chat_history(history: BaseChatMessageHistory) -> str:
    messages = history.messages[-6:]
    if not messages:
        return ""
    return "\n".join(
        f"{'User' if m.type == 'human' else 'Assistant'}: {m.content}"
        for m in messages
    )


def _build_retriever(vector_store, filter_metadata):
    search_kwargs = {"k": settings.TOP_K_RETRIEVAL}
    if filter_metadata:
        search_kwargs["filter"] = filter_metadata
    return vector_store.as_retriever(search_kwargs=search_kwargs)


def create_bm25_retriever(vector_store):
    docs = vector_store.docstore._dict.values()
    bm25 = BM25Retriever.from_documents(list(docs))
    bm25.k = settings.TOP_K_RETRIEVAL
    return bm25


# ── Cross-Encoder (singleton) ─────────────────────────────────────────────────

_cross_encoder_model = None
_cross_encoder_lock = threading.Lock()


def get_cross_encoder(device=DEVICE):
    global _cross_encoder_model
    if _cross_encoder_model is None:
        with _cross_encoder_lock:
            if _cross_encoder_model is None:
                _cross_encoder_model = CrossEncoder(
                    "cross-encoder/ms-marco-MiniLM-L6-v2", device=device
                )
    return _cross_encoder_model


def re_rank_documents(query, documents, top_k=2, device=DEVICE):
    """Sắp xếp lại thứ hạng tài liệu bằng Cross-Encoder."""
    try:
        cross_encoder_model = get_cross_encoder(device=device)
        pairs = [(query, doc.page_content) for doc in documents]
        scores = cross_encoder_model.predict(pairs)
        scored_docs = zip(scores, documents)
        sorted_docs = sorted(scored_docs, reverse=True)
        return [doc for _, doc in sorted_docs][:top_k]
    except Exception as e:
        print(f"[CrossEncoder] Error in re-ranking: {str(e)}")
        raise


# ── Main RAG chain ────────────────────────────────────────────────────────────

def get_rag_chain(filter_metadata=None, session_id: str = "default", log_latency=False):
    """
    Advanced RAG chain tích hợp:
    - Hybrid retrieval (Vector + BM25)
    - Cross-Encoder re-ranking
    - Query Rewriting
    - Multi-hop Retrieval (tối đa 3 vòng)
    - Self-RAG Evaluation + Retry
    - Conversational Memory

    Trả về dict: {"answer": str, "docs": list, "meta": dict}
    """
    try:
        t0 = time.time() if log_latency else None

        vector_store = load_index()
        if not vector_store:
            raise ValueError("FAISS index not found. Please upload and process a document first.")

        llm = get_llm()
        retriever = _build_retriever(vector_store, filter_metadata)

        history_aware_retriever = create_history_aware_retriever(
            llm, retriever, CONTEXTUALIZE_PROMPT
        )

        if log_latency:
            print(f"[Latency] Setup: {(time.time() - t0):.3f}s")

        def _run_advanced(inputs: dict) -> dict:
            question = inputs["input"]
            chat_msgs = inputs.get("chat_history", [])

            chat_text = "\n".join(
                f"{'User' if m.type == 'human' else 'Assistant'}: {m.content}"
                for m in chat_msgs[-6:]
            )

            # ── 1. Query Rewriting ────────────────────────────────────────────
            rewritten = rewrite_query(question, chat_context=chat_text)
            logger.info(f"Rewritten: '{question}' → '{rewritten}'")

            # ── 2. Multi-hop Retrieval ────────────────────────────────────────
            t2 = time.time() if log_latency else None
            hop_result = run_multi_hop_retrieval(
                original_question=question,
                rewritten_query=rewritten,
                retriever=retriever,
                llm=llm,
                needs_more_info=False,
            )
            docs = hop_result.all_docs
            context = hop_result.combined_context

            if log_latency:
                print(f"[Latency] Multi-hop: {(time.time() - t2):.3f}s")

            # ── 3. Generate answer ────────────────────────────────────────────
            answer = (QA_PROMPT | llm | StrOutputParser()).invoke({
                "input": question,
                "context": context,
            })
            logger.info(f"Answer (first pass): {answer}")

            # ── 4. Self-RAG Evaluation ────────────────────────────────────────
            eval_result = evaluate_answer(
                question=question,
                context=context,
                answer=answer,
            )
            logger.info(f"Eval #1 — confidence: {eval_result.confidence_score:.2f}")

            retry_attempted = False
            warning = None

            # ── 5. Retry if needed ────────────────────────────────────────────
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

                if eval_retry.confidence_score >= eval_result.confidence_score:
                    answer = answer_retry
                    eval_result = eval_retry
                    docs = hop_retry.all_docs

                if not eval_result.is_sufficient:
                    warning = (
                        f"⚠️ Độ tin cậy thấp ({eval_result.confidence_score:.0%}). "
                        "Tài liệu có thể không chứa đủ thông tin."
                    )

            return {
                "answer": answer,
                "docs": docs,
                "meta": {
                    "confidence_score": eval_result.confidence_score,
                    "relevance_score": eval_result.relevance_score,
                    "support_score": eval_result.support_score,
                    "confidence_label": (
                        "high" if eval_result.confidence_score >= 0.75
                        else "medium" if eval_result.confidence_score >= 0.5
                        else "low"
                    ),
                    "rewritten_query": rewritten,
                    "total_hops": hop_result.total_hops,
                    "retry_attempted": retry_attempted,
                    "reasoning": eval_result.reasoning,
                    "warning": warning,
                }
            }

        chain = RunnableWithMessageHistory(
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


# ── Comparison utilities ──────────────────────────────────────────────────────

def get_bi_encoder_results(query, top_k=5):
    """Chỉ trả về tài liệu từ Bi-Encoder (Vector Search)."""
    try:
        vector_store = load_index()
        if vector_store is None:
            return []
        
        # Lấy trực tiếp danh sách Document object
        docs = vector_store.similarity_search(query, k=top_k)
        return docs
    except Exception as e:
        print(f"Error in bi-encoder retrieval: {e}")
        return []


def compare_bi_vs_cross_encoder(query, top_k=10, rerank_k=5, device="cpu"):
    """So sánh kết quả bi-encoder và cross-encoder re-ranking."""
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