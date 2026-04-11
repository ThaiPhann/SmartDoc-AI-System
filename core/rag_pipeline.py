from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

from core.vector_store import load_index
from core.llm_engine import get_llm
from config import settings

# ── In-memory store theo session_id ──────────────────────────────────────────
_session_store: dict[str, BaseChatMessageHistory] = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in _session_store:
        _session_store[session_id] = ChatMessageHistory()
    return _session_store[session_id]


# ── Prompt 1: Reformulate câu hỏi dựa trên lịch sử ──────────────────────────
CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Given a chat history and the latest user question which might reference "
     "context in the chat history, formulate a standalone question which can be "
     "understood without the chat history. "
     "Do NOT answer the question — just reformulate it if needed, "
     "otherwise return it as is."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# ── Prompt 2: Trả lời dựa trên context + lịch sử ─────────────────────────────
QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful document assistant. "
     "Use the retrieved context below to answer the user's question accurately.\n"
     "If the answer is not in the context, say: "
     "'I don't know based on the provided document.'\n"
     "Answer in the same language as the user's question.\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


def get_rag_chain(session_id: str = "default"):
    """
    Builds a Conversational RAG chain with in-memory message history.

    Usage:
        chain = get_rag_chain(session_id="abc123")
        response = chain.invoke(
            {"input": "câu hỏi"},
            config={"configurable": {"session_id": "abc123"}}
        )
        answer = response["answer"]
    """
    vector_store = load_index()
    if not vector_store:
        raise ValueError("FAISS index not found. Please upload and process a document first.")

    retriever = vector_store.as_retriever(search_kwargs={"k": settings.TOP_K_RETRIEVAL})
    llm = get_llm()

    # Bước 1: Reformulate câu hỏi dựa trên lịch sử hội thoại
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, CONTEXTUALIZE_PROMPT
    )

    # Bước 2: Trả lời dựa trên docs đã retrieve + lịch sử
    question_answer_chain = create_stuff_documents_chain(llm, QA_PROMPT)

    # Ghép thành full RAG chain
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    # Bọc với memory tự động theo session_id
    conversational_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

    return conversational_chain