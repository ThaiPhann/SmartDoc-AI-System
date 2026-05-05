import os
from typing import List
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from config import settings

_embeddings_model = None

def get_embeddings_model() -> HuggingFaceEmbeddings:
    global _embeddings_model
    if _embeddings_model is None:
        _embeddings_model = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL_NAME)
    return _embeddings_model
# def get_embeddings_model() -> HuggingFaceEmbeddings:
#     """
#     Initializes and returns the HuggingFace embeddings model.
#     """
#     return HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL_NAME)


def build_and_save_index(chunks: List[Document], index_path: str = str(settings.FAISS_INDEX_DIR)):
    """
    Builds a FAISS index from document chunks and saves it locally.

    Args:
        chunks (List[Document]): The text chunks to index.
        index_path (str): Directory where the index will be saved.
    """
    embeddings = get_embeddings_model()
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(index_path)
    return vector_store


def load_index(index_path: str = str(settings.FAISS_INDEX_DIR)):
    """
    Loads an existing FAISS index from the local directory.

    Args:
        index_path (str): Directory where the index is saved.

    Returns:
        FAISS vector store object or None if it doesn't exist.
    """
    if not os.path.exists(os.path.join(index_path, "index.faiss")):
        return None

    embeddings = get_embeddings_model()
    # allow_dangerous_deserialization is required for local FAISS loading
    vector_store = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    return vector_store