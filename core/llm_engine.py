from langchain_community.llms import Ollama
from config import settings

def get_llm():
    """
    Initializes and returns the local Ollama LLM.
    """
    return Ollama(
        base_url=settings.OLLAMA_BASE_URL,
        model=settings.LLM_MODEL_NAME,
        temperature=0.1,
        top_p =0.9 ,
        repeat_penalty =1.1
    )