from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain.chains import RetrievalQA

from langchain.retrievers import BM25Retriever, EnsembleRetriever # để kết hợp thêm cách tìm kiếm theo từ khoá, nhớ pip install rank_bm25

from core.vector_store import load_index
from core.llm_engine import get_llm
from config import settings

def create_bm25_retriever(vector_store):
    docs = vector_store.docstore._dict.values()
    bm25 = BM25Retriever.from_documents(list(docs))
    bm25.k = settings.TOP_K_RETRIEVAL
    return bm25

_session_store: dict[str, BaseChatMessageHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in _session_store:
        _session_store[session_id] = ChatMessageHistory()
    return _session_store[session_id]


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

# ── Prompt 1: Reformulate câu hỏi dựa trên lịch sử ──────────────────────────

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
     "- No prefix, no explanation, no quotation marks."
    ),

    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# ── Prompt 2: Trả lời dựa trên context + lịch sử ─────────────────────────────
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


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def get_rag_chain(filter_metadata=None, session_id: str = "default"):
    """
    Builds the Retrieval-Augmented Generation chain.
    """
    vector_store = load_index()
    if not vector_store:
        raise ValueError("FAISS index not found. Please upload and process a document first.")

    # Nếu muốn dùng riêng vector retriever, không kết hợp với BM25:
    # retriever = vector_store.as_retriever(
    #     search_kwargs={
    #         "k": settings.TOP_K_RETRIEVAL,
    #         "filter": filter_metadata
    #     }
    # )

    # Vector retriever
    vector_retriever = vector_store.as_retriever(
        search_kwargs={
            "k": settings.TOP_K_RETRIEVAL,
            "filter": filter_metadata
        }
    )

    # BM25 retriever
    bm25_retriever = create_bm25_retriever(vector_store)

    # Hybrid retriever (kết hợp vector + BM25)
    retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.5, 0.5]
    )

    llm = get_llm()

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, CONTEXTUALIZE_PROMPT
    )

    def get_docs(x):
        return history_aware_retriever.invoke({
            "input": x["input"],
            "chat_history": x.get("chat_history", [])
        })

    def format_context(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
            RunnableParallel({
                "docs": get_docs,
                "input": RunnablePassthrough(),
                "chat_history": lambda x: x.get("chat_history", [])
            })
            | RunnableParallel({
        "context": lambda x: format_context(x["docs"]),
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

    return conversational_chain
