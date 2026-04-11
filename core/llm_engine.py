from langchain_community.chat_models import ChatOllama
from config import settings


def get_llm():
    """
    Initializes and returns the local Ollama Chat LLM.
    Dùng ChatOllama thay Ollama để hỗ trợ chat message history.
    """
    return ChatOllama(
        base_url=settings.OLLAMA_BASE_URL,
        model=settings.LLM_MODEL_NAME,
        temperature=0.1,
        top_p=0.9,
        repeat_penalty=1.1,
    )