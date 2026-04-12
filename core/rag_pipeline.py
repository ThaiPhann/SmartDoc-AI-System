from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain.chains import RetrievalQA

from core.vector_store import load_index
from core.llm_engine import get_llm
from config import settings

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


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def get_rag_chain(filter_metadata=None):
    """
    Builds the Retrieval-Augmented Generation chain.
    """
    vector_store = load_index()
    if not vector_store:
        raise ValueError("FAISS index not found. Please upload and process a document first.")

    retriever = vector_store.as_retriever(
        search_kwargs={
            "k": settings.TOP_K_RETRIEVAL,
            "filter": filter_metadata
        }
    )
    llm = get_llm()

    prompt = PromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    def get_docs(question):
        return retriever.get_relevant_documents(question)

    def format_context(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
            RunnableParallel({
                "docs": RunnablePassthrough() | get_docs,
                "question": RunnablePassthrough()
            })
            | RunnableParallel({
                "context": lambda x: format_context(x["docs"]),
                "question": lambda x: x["question"],
                "docs": lambda x: x["docs"]
            })
                    | RunnableParallel({
                "answer": prompt | llm | StrOutputParser(),
                "docs": lambda x: x["docs"]
            })
    )

    return rag_chain