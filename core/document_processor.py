import os
from typing import List
from langchain_community.document_loaders import PDFPlumberLoader,Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import settings


def load_and_split_file(file_path: str, chunk_size: int = settings.CHUNK_SIZE,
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
    # check file type
    print(f"{file_path}")
    file_type = check_file_type(file_path)
    match file_type:
        case "pdf":
            # PDFPlumber preserves tables and layouts better than PyPDF
            loader = PDFPlumberLoader(file_path)
        case "docx":
            # Docx2txtLoader
            loader = Docx2txtLoader(file_path)
        case "unknown":
            raise ValueError(f"Unsupported file type: {file_type}")

    documents = loader.load()
    # Standard chunking setup
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

def check_file_type(file_path):
    file_existence = os.path.splitext(file_path)[1].lower()

    match file_existence:
        case ".pdf":
            return "pdf"
        case ".docx":
            return "docx"
    return "unknown"
    
