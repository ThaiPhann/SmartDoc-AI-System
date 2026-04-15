import logging
from langchain_core.prompts import ChatPromptTemplate
from core.llm_engine import get_llm

logger = logging.getLogger(__name__)

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     """You are an expert at reformulating search queries to improve document retrieval.

Your task: Rewrite the user's question to be more specific, clear, and likely to retrieve 
relevant information from a document database.

Rules:
- Keep the core intent intact
- Expand abbreviations if any
- Add relevant keywords that might appear in documents
- Remove filler words
- If the question references chat history context, make it self-contained
- Return ONLY the rewritten query — no explanation, no quotes, no extra text
"""),
    ("human",
     """Original question: {question}
Chat context (if any): {chat_context}

Rewritten query:"""),
])


def rewrite_query(question: str, chat_context: str = "") -> str:
    """
    Rewrite câu hỏi để tối ưu cho retrieval.
    Trả về câu hỏi gốc nếu rewrite thất bại (không crash app).
    """
    llm = get_llm()
    chain = REWRITE_PROMPT | llm

    try:
        result = chain.invoke({
            "question": question,
            "chat_context": chat_context or "None",
        })
        rewritten = result.content if hasattr(result, "content") else str(result)
        rewritten = rewritten.strip().strip('"').strip("'")

        logger.info(f"Query rewrite: '{question}' → '{rewritten}'")
        return rewritten if rewritten else question

    except Exception as e:
        logger.warning(f"Query rewrite failed, using original. Error: {e}")
        return question