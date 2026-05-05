import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(FAISS_INDEX_DIR, exist_ok=True)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "paraphrase-multilingual-mpnet-base-v2"
)


# Số lượng chunk lấy từ vector search (bi-encoder)
TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", 20))
# Số lượng chunk sau khi re-rank bằng cross-encoder
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", 5))



OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "qwen3.5:397b-cloud")

# Thiết bị cho cross-encoder (cpu/gpu)
CROSS_ENCODER_DEVICE = os.getenv("CROSS_ENCODER_DEVICE", "cpu")

MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", 15))

HF_TOKEN = os.getenv("HF_TOKEN", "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")