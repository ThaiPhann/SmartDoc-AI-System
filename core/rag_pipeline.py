from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain.chains import RetrievalQA

from core.vector_store import load_index
from core.llm_engine import get_llm
from config import settings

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


def get_rag_chain():
    """
    Builds the Retrieval-Augmented Generation chain.
    """
    vector_store = load_index()
    if not vector_store:
        raise ValueError("FAISS index not found. Please upload and process a document first.")

    retriever = vector_store.as_retriever(search_kwargs={"k": settings.TOP_K_RETRIEVAL})
    llm = get_llm()

    prompt = PromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    # 🔥 Lấy docs
    def get_docs(question):
        return retriever.get_relevant_documents(question)

    # 🔥 Format context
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