import os
from datetime import datetime
from typing import List
from langchain_community.document_loaders import PDFPlumberLoader, Docx2txtLoader #để load docx files, nhớ pip install docx2txt
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import settings

# đổi tên hàm để không chỉ load pdf mà còn load docx
def load_and_split_document(file_path: str, chunk_size: int = settings.CHUNK_SIZE,
                       chunk_overlap: int = settings.CHUNK_OVERLAP) -> List[Document]:
    """
    Loads a PDF file using PDFPlumber and splits it into precise chunks.

    Args:
        file_path (str): The path to the local PDF file.
        chunk_size (int): The max size of each text chunk.
        chunk_overlap (int): The character overlap between chunks.

    Returns:
        List[Document]: A list of Document objects containing the split text.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF file not found at path: {file_path}")

    # PDFPlumber preserves tables and layouts better than PyPDF
    # thêm hỗ trợ docx files
    file_ext = os.path.splitext(file_path)[-1].lower()

    if file_ext == ".pdf":
        loader = PDFPlumberLoader(file_path)
    elif file_ext == ".docx":
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_ext}")

    documents = loader.load()

    # thêm metadata
    for doc in documents:
        doc.metadata["source"] = file_path
        doc.metadata["file_type"] = file_ext


    # Standard chunking setup
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    filename = os.path.basename(file_path)
    file_ext = os.path.splitext(filename)[1].lower().replace(".", "")

    for chunk in chunks:
        chunk.metadata["source"] = filename
        chunk.metadata["full_path"] = file_path
        chunk.metadata["upload_date"] = datetime.now().strftime("%Y-%m-%d")
        chunk.metadata["doc_type"] = file_ext

    return chunks