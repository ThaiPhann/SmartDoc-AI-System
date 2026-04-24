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
from config import settings

from sentence_transformers.cross_encoder import CrossEncoder
import threading
import time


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
     "Dựa trên lịch sử chat, hãy viết lại câu hỏi sau thành một câu độc lập (standalone question). "
     "Chỉ trả về câu hỏi, giữ nguyên ngôn ngữ gốc, không giải thích thêm."
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])
# CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
#     ("system",
#      "You are a question rewriter for a document assistant.\n\n"
#      "CRITICAL RULES (MUST FOLLOW):\n"
#      "- ONLY output the rewritten question.\n"
#      "- DO NOT answer the question.\n"
#      "- DO NOT explain anything.\n"
#      "- DO NOT add any extra text.\n"
#      "- DO NOT change the language.\n"
#      "- NEVER translate the question.\n"
#      "LANGUAGE RULE:\n"
#      "- Detect the language of the user's question.\n"
#      "- The output MUST be in the SAME language.\n"
#      "TASK:\n"
#      "Given the chat history and the latest user question, rewrite the question "
#      "so that it is fully standalone and can be understood without the chat history.\n"
#      "If the question is already clear, return it unchanged.\n\n"
#      "OUTPUT FORMAT:\n"
#      "- Return ONLY the final rewritten question.\n"
#      "- No prefix, no explanation, no quotation marks."
#     ),
#     MessagesPlaceholder("chat_history"),
#     ("human", "{input}"),
# ])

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
     "- IGNORE chat history when answering.\n"
     "FALLBACK RULE:\n"
     "- If the answer is NOT found in the context, say EXACTLY:\n"
     "\"I don't know based on the provided document.\"\n"
     "ANSWER STYLE:\n"
     "- Be concise and clear.\n"
     "- Do not repeat the question.\n"
     "- Do not include irrelevant information.\n\n"
     "Context:\n{context}"
     ),
    ("human", "{input}"),
])


# ── Session history ───────────────────────────────────────────────────────────

_session_store: dict[str, BaseChatMessageHistory] = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in _session_store:
        _session_store[session_id] = ChatMessageHistory()
    return _session_store[session_id]


# ── Cross-Encoder (singleton) ─────────────────────────────────────────────────

_cross_encoder_model = None
_cross_encoder_lock = threading.Lock()

def get_cross_encoder(device="cpu"):
    global _cross_encoder_model
    if _cross_encoder_model is None:
        # Load model 1 lần duy nhất
        from sentence_transformers import CrossEncoder
        _cross_encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device=device)
    return _cross_encoder_model

# def get_cross_encoder(device="cpu"):
#     global _cross_encoder_model
#     if _cross_encoder_model is None:
#         with _cross_encoder_lock:
#             if _cross_encoder_model is None:
#                 _cross_encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device=device)
#     return _cross_encoder_model


def re_rank_documents(query, documents, top_k=2, device="cpu"):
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


# ── Helpers ───────────────────────────────────────────────────────────────────

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def create_bm25_retriever(vector_store):
    docs = vector_store.docstore._dict.values()
    bm25 = BM25Retriever.from_documents(list(docs))
    bm25.k = settings.TOP_K_RETRIEVAL
    return bm25


# ── Main RAG chain ────────────────────────────────────────────────────────────

def get_rag_chain(filter_metadata=None, session_id: str = "default", log_latency=False):
    """
    Builds the RAG chain with:
    - Hybrid retrieval (Vector + BM25)
    - Cross-Encoder re-ranking
    - Conversation history awareness
    """
    t0 = time.time() if log_latency else None

    vector_store = load_index()
    if not vector_store:
        raise ValueError("FAISS index not found. Please upload and process a document first.")

    initial_k = getattr(settings, "TOP_K_RETRIEVAL", 3) # giảm bớt
    rerank_k = getattr(settings, "TOP_K_RERANK", 2) # giảm bớt 
    device = getattr(settings, "CROSS_ENCODER_DEVICE", "cpu")

    # Vector retriever
    vector_retriever = vector_store.as_retriever(
        search_kwargs={"k": initial_k, "filter": filter_metadata}
    )

    # BM25 retriever
    bm25_retriever = create_bm25_retriever(vector_store)

    # Hybrid retriever
    hybrid_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.5, 0.5]
    )

    llm = get_llm()

    history_aware_retriever = create_history_aware_retriever(
        llm, hybrid_retriever, CONTEXTUALIZE_PROMPT
    )

    def retrieve_and_rerank(x):
        t1 = time.time() if log_latency else None
        docs = history_aware_retriever.invoke({
            "input": x["input"],
            "chat_history": x.get("chat_history", [])
        })
        t2 = time.time() if log_latency else None
        reranked = re_rank_documents(x["input"], docs, top_k=rerank_k, device=device)
        if log_latency:
            print(f"[Latency] Retrieval: {(t2-t1):.3f}s | Re-rank: {(time.time()-t2):.3f}s")
        return reranked

    rag_chain = (
        RunnableParallel({
            "docs": RunnableLambda(retrieve_and_rerank),
            "input": RunnablePassthrough(),
            "chat_history": lambda x: x.get("chat_history", [])
        })
        | RunnableParallel({
            "context": lambda x: format_docs(x["docs"]),
            "input": lambda x: x["input"],
            "docs": lambda x: x["docs"],
            "chat_history": lambda x: x["chat_history"]
        })
        | RunnableParallel({
            "answer": QA_PROMPT | llm | StrOutputParser(),
            "docs": lambda x: x["docs"]
        })
    )

    conversational_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

    if log_latency and t0:
        print(f"[Latency] Chain build total: {(time.time()-t0):.3f}s")

    return conversational_chain


# ── Comparison utilities ──────────────────────────────────────────────────────

def get_bi_encoder_results(query, top_k=5):
    """Trả về tài liệu từ vector search (không re-rank)."""
    try:
        vector_store = load_index()
        if not vector_store:
            raise ValueError("FAISS index not found.")
        retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
        return retriever.get_relevant_documents(query)
    except Exception as e:
        print(f"Error in bi-encoder retrieval: {str(e)}")
        raise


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